"""Shared LLM client used by every module.

Features
- Provider abstraction: ``gemini`` (google-genai SDK) and ``anthropic``; chosen by
  TRUSTGATE_PROVIDER or ``provider`` in ``configs/models.yaml``. Each provider has its own
  roles, pricing and rate limits under ``providers.<name>``.
- Role-based settings (target, judge, judge_secondary, ...); env TRUSTGATE_MODEL_<ROLE> overrides.
- Disk cache keyed by sha256(provider + model + prompt + params): a repeated call costs nothing,
  and a long run that fails part-way resumes from the cache when re-run.
- Client-side rate limiter (max requests per minute, per model).
- Retries with exponential backoff + jitter on 429 / rate limits, overload, 5xx and network
  errors; a server-sent RetryInfo delay is honoured.
- Token and cost logging to ``.cache/usage.jsonl``; prices can change on a date.
- Mock mode: callers pass a deterministic ``mock`` responder; no network, no cost.
- API keys are read from the environment only and are never logged, printed or cached;
  error text from the SDK is redacted before it is re-raised.

Messages and content blocks are plain dicts in Anthropic Messages API shape (text, tool_use,
tool_result). The Gemini path translates to and from that shape and keeps the raw Gemini
parts (including thought signatures) in a ``gemini_parts`` block, so a tool-use loop that
passes assistant content back unchanged replays them exactly, as Gemini requires.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from trustgate.config import CACHE_DIR, is_mock, load_yaml

FALLBACK_BETA = "server-side-fallback-2026-07-01"
KEY_ENV = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
GEMINI_RAW = "gemini_parts"
_GENERATED_ID = "gemini_call_"


@dataclass
class MockRequest:
    """What a mock responder sees."""

    role: str
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    json_schema: dict[str, Any] | None = None


# A responder returns either plain text or a list of content-block dicts (for tool_use).
MockResponder = Callable[[MockRequest], "str | list[dict[str, Any]]"]


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]
    model: str
    stop_reason: str | None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cached: bool = False
    mock: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]

    @property
    def refused(self) -> bool:
        return self.stop_reason == "refusal"

    def to_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "stop_reason": self.stop_reason,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "meta": self.meta,
        }


class LLMError(RuntimeError):
    pass


RESUME_HINT = ("Completed calls are cached on disk; re-run the same command to resume "
               "from where it stopped.")


def cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- secrets
_KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),            # Google API key shape
    re.compile(r"sk-ant-[0-9A-Za-z_\-]{10,}"),          # Anthropic key shape
    re.compile(r"(?i)(key=)[^&\s'\"]+"),                 # ?key=... in URLs
    re.compile(r"(?i)(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"),
]


def redact(text: Any) -> str:
    """Remove API keys (exact env values and known key shapes) from text."""
    s = str(text)
    for name in (*KEY_ENV.values(), "GOOGLE_API_KEY"):
        val = os.environ.get(name)
        if val and len(val) >= 8:
            s = s.replace(val, "[REDACTED]")
    for pat in _KEY_PATTERNS:
        s = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "[REDACTED]", s)
    return s


# ---------------------------------------------------------------------------- rate limiting
class RateLimiter:
    """Sliding-window limiter: at most ``max_per_minute`` acquisitions in any 60 s window."""

    def __init__(self, max_per_minute: float | None, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, window_s: float = 60.0) -> None:
        self.max = int(max_per_minute) if max_per_minute else 0
        self.window = window_s
        self._clock, self._sleep = clock, sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()
        self.waited_s = 0.0

    def acquire(self) -> float:
        """Block until a request may be sent. Returns seconds waited."""
        if self.max <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= self.window:
                    self._stamps.popleft()
                if len(self._stamps) < self.max:
                    self._stamps.append(now)
                    self.waited_s += waited
                    return waited
                delay = self.window - (now - self._stamps[0]) + 0.01
            self._sleep(delay)
            waited += delay


_LIMITERS: dict[tuple[str, str], RateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


# ---------------------------------------------------------------------------- Gemini translation
def _part_to_dict(part: Any) -> dict[str, Any]:
    """SDK Part -> JSON-safe dict (bytes such as thought_signature become base64)."""
    return json.loads(part.model_dump_json(exclude_none=True))


def _dict_to_part(d: dict[str, Any]) -> Any:
    from google.genai import types

    return types.Part.model_validate_json(json.dumps(d))


def to_gemini_tools(tools: list[dict[str, Any]] | None) -> list[Any] | None:
    """Anthropic-shaped tool definitions -> one Gemini Tool with function declarations."""
    if not tools:
        return None
    from google.genai import types

    decls = [types.FunctionDeclaration(name=t["name"], description=t.get("description", ""),
                                       parameters_json_schema=t.get("input_schema") or {"type": "object"})
             for t in tools]
    return [types.Tool(function_declarations=decls)]


def to_gemini_contents(messages: list[dict[str, Any]]) -> list[Any]:
    """Anthropic-shaped messages -> Gemini Contents.

    Assistant turns that came from Gemini carry a ``gemini_parts`` block; those parts are
    replayed verbatim (thought signatures included). Other blocks are translated.
    """
    from google.genai import types

    names: dict[str, str] = {}
    contents = []
    for msg in messages:
        role = "model" if msg["role"] == "assistant" else "user"
        content = msg["content"]
        if isinstance(content, str):
            contents.append(types.Content(role=role, parts=[types.Part(text=content)]))
            continue
        for b in content:
            if b.get("type") == "tool_use":
                names[b["id"]] = b["name"]
        raw = [b for b in content if b.get("type") == GEMINI_RAW]
        if role == "model" and raw:
            parts = [_dict_to_part(p) for b in raw for p in b["parts"]]
            contents.append(types.Content(role=role, parts=parts))
            continue
        parts = []
        for b in content:
            kind = b.get("type")
            if kind == "text" and b.get("text"):
                parts.append(types.Part(text=b["text"]))
            elif kind == "tool_use":
                fc_id = None if b["id"].startswith(_GENERATED_ID) else b["id"]
                parts.append(types.Part(function_call=types.FunctionCall(
                    id=fc_id, name=b["name"], args=b.get("input") or {})))
            elif kind == "tool_result":
                tid = b["tool_use_id"]
                raw_out = b.get("content")
                if isinstance(raw_out, list):
                    raw_out = "".join(x.get("text", "") for x in raw_out if isinstance(x, dict))
                try:
                    payload = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
                except json.JSONDecodeError:
                    payload = raw_out
                if not isinstance(payload, dict):
                    payload = {"result": payload}
                if b.get("is_error"):
                    payload = {"error": payload}
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=None if tid.startswith(_GENERATED_ID) else tid,
                    name=names.get(tid, "unknown_tool"), response=payload)))
            # thinking / redacted_thinking blocks (Anthropic-only) are dropped
        if parts:
            contents.append(types.Content(role=role, parts=parts))
    return contents


_REFUSAL_FINISH = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION",
                   "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}


def from_gemini_response(resp: Any) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
    """Gemini response -> (Anthropic-shaped content blocks, stop_reason, meta)."""
    meta: dict[str, Any] = {}
    feedback = getattr(resp, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        meta["block_reason"] = str(getattr(feedback.block_reason, "name", feedback.block_reason))
    candidates = resp.candidates or []
    if not candidates:
        return [], "refusal" if meta.get("block_reason") else "error", meta
    cand = candidates[0]
    finish = getattr(cand.finish_reason, "name", None) if cand.finish_reason else None
    meta["finish_reason"] = finish
    parts = (cand.content.parts if cand.content and cand.content.parts else []) or []
    blocks: list[dict[str, Any]] = []
    for i, part in enumerate(parts):
        if part.thought:
            continue  # thought summaries are not answer text; raw part is kept below
        if part.function_call is not None:
            fc = part.function_call
            blocks.append({"type": "tool_use", "id": fc.id or f"{_GENERATED_ID}{i}",
                           "name": fc.name, "input": dict(fc.args or {})})
        elif part.text:
            blocks.append({"type": "text", "text": part.text})
    if parts:
        blocks.append({"type": GEMINI_RAW, "parts": [_part_to_dict(p) for p in parts]})
    if finish in _REFUSAL_FINISH:
        stop = "refusal"
    elif any(b["type"] == "tool_use" for b in blocks):
        stop = "tool_use"
    elif finish == "MAX_TOKENS":
        stop = "max_tokens"
    elif finish in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
        stop = "end_turn"
    else:
        stop = f"error:{finish}"  # MALFORMED_FUNCTION_CALL, OTHER, ...
    return blocks, stop, meta


def _retry_after_s(err: Any) -> float | None:
    """Server-suggested delay from a google.rpc.RetryInfo detail, e.g. {'retryDelay': '7s'}."""
    details = getattr(err, "details", None)
    try:
        items = details.get("error", {}).get("details", []) if isinstance(details, dict) else []
        for d in items:
            delay = d.get("retryDelay") if isinstance(d, dict) else None
            if delay:
                return float(str(delay).rstrip("s"))
    except (AttributeError, ValueError):
        return None
    return None


# ---------------------------------------------------------------------------- client
class LLMClient:
    """Thin, cached, rate-limited, retrying wrapper around one provider."""

    def __init__(
        self,
        *,
        mock: bool | None = None,
        cache_dir=None,
        config: dict[str, Any] | None = None,
        use_cache: bool = True,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config or load_yaml("models.yaml")
        self.provider = os.environ.get("TRUSTGATE_PROVIDER", self.config.get("provider", "gemini"))
        providers = self.config.get("providers", {})
        if self.provider not in providers:
            raise LLMError(f"Unknown provider '{self.provider}'. Configured: {sorted(providers)}")
        self.pcfg: dict[str, Any] = providers[self.provider]
        self.mock = is_mock() if mock is None else mock
        self.cache_dir = cache_dir or (CACHE_DIR / "llm")
        self.usage_log = (cache_dir or CACHE_DIR) / "usage.jsonl"
        self.use_cache = use_cache
        self._sleep = sleep
        self._client = None
        self._lock = threading.Lock()
        self.session_cost = 0.0
        self.session_calls = 0

    # ------------------------------------------------------------------ settings
    def role_settings(self, role: str) -> dict[str, Any]:
        roles = self.pcfg.get("roles", {})
        if role not in roles:
            raise KeyError(f"Unknown LLM role '{role}'. Known: {sorted(roles)}")
        settings = dict(roles[role])
        env_model = os.environ.get(f"TRUSTGATE_MODEL_{role.upper()}")
        if env_model:
            settings["model"] = env_model
        return settings

    def price_entry(self, model: str, on: dt.date | None = None) -> dict[str, Any] | None:
        """Price row for ``model`` effective on ``on`` (today by default)."""
        table = self.pcfg.get("pricing_per_mtok", {}).get(model)
        if not table:
            return None
        periods = table.get("periods") or [table]
        on = on or dt.date.today()
        best = None
        for p in periods:
            start = p.get("from")
            start = dt.date.fromisoformat(str(start)) if start else dt.date.min
            if start <= on and (best is None or start >= best[0]):
                best = (start, p)
        return best[1] if best else None

    def price(self, model: str, input_tokens: int, output_tokens: int,
              on: dt.date | None = None) -> float:
        row = self.price_entry(model, on)
        if not row:
            return 0.0
        return (input_tokens * row["input"] + output_tokens * row["output"]) / 1_000_000

    def max_rpm(self, model: str) -> float | None:
        env = os.environ.get("TRUSTGATE_MAX_RPM")
        if env:
            return float(env)
        rl = self.pcfg.get("rate_limit", {}) or {}
        per_model = rl.get("per_model", {}) or {}
        return per_model.get(model, rl.get("max_requests_per_minute"))

    def limiter(self, model: str) -> RateLimiter:
        key = (self.provider, model)
        with _LIMITERS_LOCK:
            lim = _LIMITERS.get(key)
            rpm = self.max_rpm(model)
            if lim is None or lim.max != (int(rpm) if rpm else 0):
                lim = _LIMITERS[key] = RateLimiter(rpm, sleep=self._sleep)
            return lim

    # ------------------------------------------------------------------ public API
    def build_request(self, role: str, system: str, messages: list[dict[str, Any]], *,
                      tools: list[dict[str, Any]] | None = None,
                      json_schema: dict[str, Any] | None = None,
                      max_tokens: int | None = None) -> dict[str, Any]:
        """Everything that determines the answer; its hash is the cache key (no secrets)."""
        s = self.role_settings(role)
        request = {
            "provider": self.provider,
            "model": s["model"],
            "system": system,
            "messages": messages,
            "tools": tools,
            "json_schema": json_schema,
            "max_tokens": max_tokens or s.get("max_tokens", 8000),
        }
        if self.provider == "anthropic":
            request["effort"] = s.get("effort")
            request["fallbacks"] = bool(s.get("fallbacks", False))
        else:
            if s.get("fallbacks"):
                raise LLMError(f"Role '{role}': model fallbacks are not supported for provider "
                               f"'{self.provider}'. Set fallbacks: false.")
            request["temperature"] = s.get("temperature")
            request["thinking_level"] = s.get("thinking_level")
        return request

    def complete(
        self,
        role: str,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        mock: MockResponder | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        if self.mock:
            model = self.role_settings(role)["model"]
            if mock is None:
                raise LLMError(f"Mock mode is on but no mock responder was given for role '{role}'.")
            out = mock(MockRequest(role, system, messages, tools, json_schema))
            content = [{"type": "text", "text": out}] if isinstance(out, str) else out
            stop = "tool_use" if any(b.get("type") == "tool_use" for b in content) else "end_turn"
            return LLMResponse(content=content, model=f"mock:{model}", stop_reason=stop, mock=True)

        request = self.build_request(role, system, messages, tools=tools,
                                     json_schema=json_schema, max_tokens=max_tokens)
        key = cache_key(request)
        cached = self._cache_get(key)
        if cached is not None:
            resp = LLMResponse(**{k: cached[k] for k in ("content", "model", "stop_reason")},
                               input_tokens=cached.get("input_tokens", 0),
                               output_tokens=cached.get("output_tokens", 0),
                               cost_usd=0.0, cached=True, meta=cached.get("meta", {}))
            self._log_usage(role, resp)
            return resp

        resp = self._call_with_retries(request)
        self._cache_put(key, resp.to_dict())
        self._log_usage(role, resp)
        return resp

    # ------------------------------------------------------------------ retries
    def _retry_cfg(self) -> tuple[int, float, float, float]:
        r = self.config.get("retry", {})
        return (int(r.get("max_attempts", 5)), float(r.get("base_delay_s", 2.0)),
                float(r.get("max_delay_s", 60.0)), float(r.get("max_retry_after_s", 300.0)))

    def _call_with_retries(self, request: dict[str, Any]) -> LLMResponse:
        if self.provider == "gemini":
            return self._retry_gemini(request)
        if self.provider == "anthropic":
            return self._retry_anthropic(request)
        raise LLMError(f"Provider '{self.provider}' is not implemented.")

    def _backoff(self, attempt: int, base: float, cap: float) -> float:
        return min(cap, base * 2 ** (attempt - 1)) * (0.5 + random.random())

    def _retry_gemini(self, request: dict[str, Any]) -> LLMResponse:
        import httpx
        from google.genai import errors

        attempts, base, cap, max_after = self._retry_cfg()
        limiter = self.limiter(request["model"])
        last = ""
        for attempt in range(1, attempts + 1):
            limiter.acquire()
            server_delay = None
            try:
                return self._call_gemini(request)
            except errors.APIError as e:
                code = int(getattr(e, "code", 0) or 0)
                last = redact(f"{code} {getattr(e, 'status', '')}: {getattr(e, 'message', '')}")
                if code == 429 or code >= 500 or code == 408:
                    server_delay = _retry_after_s(e)
                else:
                    raise LLMError(f"Non-retryable Gemini API error {last}") from None
            except (httpx.TransportError, ConnectionError, TimeoutError) as e:
                last = redact(f"{type(e).__name__}: {e}")
            if server_delay is not None and server_delay > max_after:
                raise LLMError(f"Gemini asked to wait {server_delay:.0f}s (quota exhausted?): {last}. "
                               f"{RESUME_HINT}") from None
            if attempt < attempts:
                delay = self._backoff(attempt, base, cap)
                if server_delay is not None:
                    delay = max(delay, server_delay)
                self._sleep(delay)
        raise LLMError(f"LLM call failed after {attempts} attempts: {last}. {RESUME_HINT}") from None

    def _retry_anthropic(self, request: dict[str, Any]) -> LLMResponse:
        import anthropic

        attempts, base, cap, _ = self._retry_cfg()
        limiter = self.limiter(request["model"])
        last = ""
        for attempt in range(1, attempts + 1):
            limiter.acquire()
            try:
                return self._call_anthropic(request)
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.InternalServerError) as e:
                last = redact(e)
            except anthropic.APIStatusError as e:
                if e.status_code >= 500 or e.status_code == 529:
                    last = redact(e)
                else:
                    raise LLMError(f"Non-retryable API error {e.status_code}: {redact(e.message)}") from None
            if attempt < attempts:
                self._sleep(self._backoff(attempt, base, cap))
        raise LLMError(f"LLM call failed after {attempts} attempts: {last}. {RESUME_HINT}") from None

    # ------------------------------------------------------------------ Gemini
    def _gemini(self):
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install google-genai") from e
            key = os.environ.get(KEY_ENV["gemini"])
            if not key:
                raise LLMError("GEMINI_API_KEY is not set (put it in .env; see .env.example).")
            # Keep transport loggers quiet: request lines are not needed and never carry secrets
            # we want in logs.
            for name in ("httpx", "httpcore", "google_genai"):
                logging.getLogger(name).setLevel(logging.WARNING)
            with self._lock:
                if self._client is None:
                    # SDK retries off: our own loop handles retries, rate limiting and logging.
                    self._client = genai.Client(
                        api_key=key,
                        http_options=types.HttpOptions(
                            timeout=600_000, retry_options=types.HttpRetryOptions(attempts=1)))
        return self._client

    def _call_gemini(self, request: dict[str, Any]) -> LLMResponse:
        from google.genai import types

        client = self._gemini()
        cfg: dict[str, Any] = {
            "system_instruction": request["system"] or None,
            "max_output_tokens": request["max_tokens"],
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if request.get("temperature") is not None:
            cfg["temperature"] = request["temperature"]
        if request.get("thinking_level"):
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_level=str(request["thinking_level"]).upper())
        tools = to_gemini_tools(request.get("tools"))
        if tools:
            cfg["tools"] = tools
        if request.get("json_schema"):
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = request["json_schema"]

        resp = client.models.generate_content(
            model=request["model"], contents=to_gemini_contents(request["messages"]),
            config=types.GenerateContentConfig(**cfg))

        content, stop, meta = from_gemini_response(resp)
        usage = resp.usage_metadata
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        in_tok += int(getattr(usage, "tool_use_prompt_token_count", 0) or 0)
        thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0) + thoughts
        served = getattr(resp, "model_version", None) or request["model"]
        meta.update({"requested_model": request["model"], "model_version": served,
                     "thoughts_tokens": thoughts})
        # Output price includes thinking tokens (Gemini pricing page).
        cost = self.price(request["model"], in_tok, out_tok)
        with self._lock:
            self.session_calls += 1
            self.session_cost += cost
        return LLMResponse(content=content, model=request["model"], stop_reason=stop,
                           input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost, meta=meta)

    # ------------------------------------------------------------------ Anthropic
    def _anthropic(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install anthropic") from e
            with self._lock:
                if self._client is None:
                    self._client = anthropic.Anthropic(max_retries=0, timeout=600.0)
        return self._client

    def _call_anthropic(self, request: dict[str, Any]) -> LLMResponse:
        client = self._anthropic()
        kwargs: dict[str, Any] = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "system": request["system"],
            "messages": [_strip_gemini(m) for m in request["messages"]],
        }
        output_config: dict[str, Any] = {}
        if request.get("effort"):
            output_config["effort"] = request["effort"]
        if request.get("json_schema"):
            output_config["format"] = {"type": "json_schema", "schema": request["json_schema"]}
        if output_config:
            kwargs["output_config"] = output_config
        if request.get("tools"):
            kwargs["tools"] = request["tools"]

        if request.get("fallbacks"):
            msg = client.beta.messages.create(**kwargs, betas=[FALLBACK_BETA], fallbacks="default")
        else:
            msg = client.messages.create(**kwargs)

        content = [b.model_dump(mode="json", exclude_none=True) for b in msg.content]
        usage = msg.usage
        in_tok = int(getattr(usage, "input_tokens", 0) or 0)
        in_tok += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        in_tok += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        out_tok = int(getattr(usage, "output_tokens", 0) or 0)
        meta: dict[str, Any] = {"requested_model": request["model"]}
        stop_details = getattr(msg, "stop_details", None)
        if stop_details is not None:
            meta["stop_details"] = stop_details.model_dump(mode="json", exclude_none=True)
        if msg.model != request["model"]:
            meta["served_by_fallback"] = True
        cost = self.price(msg.model, in_tok, out_tok)
        with self._lock:
            self.session_calls += 1
            self.session_cost += cost
        return LLMResponse(content=content, model=msg.model, stop_reason=msg.stop_reason,
                           input_tokens=in_tok, output_tokens=out_tok, cost_usd=cost, meta=meta)

    # ------------------------------------------------------------------ cache + logging
    def _cache_path(self, key: str):
        return self.cache_dir / key[:2] / f"{key}.json"

    def _cache_get(self, key: str) -> dict[str, Any] | None:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if path.exists():
            try:
                with open(path, encoding="utf-8") as fh:
                    return json.load(fh)
            except (OSError, json.JSONDecodeError):
                return None  # unreadable entry: treat as a miss and overwrite
        return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, path)

    def _log_usage(self, role: str, resp: LLMResponse) -> None:
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.time(),
            "provider": self.provider,
            "role": role,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": round(resp.cost_usd, 6),
            "cached": resp.cached,
            "stop_reason": resp.stop_reason,
        }
        with self._lock, open(self.usage_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")


def _strip_gemini(msg: dict[str, Any]) -> dict[str, Any]:
    """Drop Gemini-only raw blocks when replaying a history to Anthropic."""
    if isinstance(msg.get("content"), list):
        return {**msg, "content": [b for b in msg["content"] if b.get("type") != GEMINI_RAW]}
    return msg


def usage_summary(path=None) -> dict[str, Any]:
    """Aggregate the usage log: calls, cache hits, tokens and spend per model."""
    path = path or (CACHE_DIR / "usage.jsonl")
    summary: dict[str, Any] = {"calls": 0, "cache_hits": 0, "cost_usd": 0.0, "by_model": {}}
    if not path.exists():
        return summary
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            summary["calls"] += 1
            summary["cache_hits"] += int(row.get("cached", False))
            summary["cost_usd"] += row.get("cost_usd", 0.0)
            m = summary["by_model"].setdefault(row["model"], {"calls": 0, "input_tokens": 0,
                                                              "output_tokens": 0, "cost_usd": 0.0})
            m["calls"] += 1
            m["input_tokens"] += row.get("input_tokens", 0)
            m["output_tokens"] += row.get("output_tokens", 0)
            m["cost_usd"] += row.get("cost_usd", 0.0)
    summary["cost_usd"] = round(summary["cost_usd"], 4)
    return summary


_default: LLMClient | None = None


def get_client() -> LLMClient:
    """Process-wide client; re-created if the mock flag changed."""
    global _default
    if _default is None or _default.mock != is_mock():
        _default = LLMClient()
    return _default
