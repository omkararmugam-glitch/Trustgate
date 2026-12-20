"""Shared LLM client used by every module.

Features
- Providers by kind: ``gemini`` (google-genai SDK), ``anthropic`` and ``openai_compatible``
  (Mistral, Groq, Cerebras, ...: base URL and key env var from config). The active profile is
  TRUSTGATE_PROVIDER or ``provider`` in ``configs/models.yaml``; a role may set ``provider:``
  to run on another provider (e.g. the second judge on a different vendor).
- Role-based settings (target, judge, judge_secondary, ...); env TRUSTGATE_MODEL_<ROLE> overrides.
- Disk cache keyed by sha256(provider + model + prompt + params): a repeated call costs nothing,
  and a long run that fails part-way resumes from the cache when re-run.
- Quota guard (``trustgate/quota.py``): requests and tokens per minute and per day; the daily
  counters persist in ``.cache/quota_state.json``. A used-up daily quota raises
  ``QuotaExhausted`` and the CLI stops cleanly ("daily quota reached, rerun tomorrow to resume").
- Retries with exponential backoff + jitter on 429 / rate limits, overload, 5xx and network
  errors; a server-sent delay (Retry-After header, Gemini RetryInfo) is honoured.
- Token and cost logging to ``.cache/usage.jsonl``; prices can change on a date.
- Mock mode: callers pass a deterministic ``mock`` responder; no network, no cost.
- API keys are read from the environment only and are never logged, printed or cached;
  error text from providers is redacted before it is re-raised.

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
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustgate import openai_compat as OC
from trustgate import quota as Q
from trustgate.config import CACHE_DIR, is_mock, load_yaml
from trustgate.errors import LLMError, ProviderError, QuotaExhausted
from trustgate.quota import RateLimiter
from trustgate.safe_io import append_text, atomic_write_text

log = logging.getLogger("trustgate.llm")

__all__ = [
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "QuotaExhausted",
    "RateLimiter",
    "cache_key",
    "get_client",
    "redact",
    "usage_summary",
]

FALLBACK_BETA = "server-side-fallback-2026-07-01"
KEY_ENV = {"gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
PROVIDER_KINDS = ("gemini", "anthropic", "openai_compatible")
# Env var names that hold secrets; configured providers add theirs (api_key_env) on load.
_SECRET_ENVS: set[str] = {
    *KEY_ENV.values(),
    "GOOGLE_API_KEY",
    "MISTRAL_API_KEY",
    "GROQ_API_KEY",
    "CEREBRAS_API_KEY",
    "OPENAI_API_KEY",
}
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


class _Retryable(Exception):
    """A provider error worth retrying. ``retry_after`` is the server's requested wait (s)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: float | None = None,
        daily: bool = False,
        rate_limited: bool = False,
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after, self.daily, self.rate_limited = retry_after, daily, rate_limited
        self.status = status


RESUME_HINT = (
    "Completed calls are cached on disk; re-run the same command to resume from where it stopped."
)


def cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- secrets
_KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),  # Google API key shape
    re.compile(r"sk-ant-[0-9A-Za-z_\-]{10,}"),  # Anthropic key shape
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),  # Groq key shape
    re.compile(r"csk-[0-9A-Za-z]{20,}"),  # Cerebras key shape
    re.compile(r"(?i)(key=)[^&\s'\"]+"),  # ?key=... in URLs
    re.compile(r"(?i)(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[^\s'\",}]+"),
    re.compile(r"(?i)(bearer\s+)[^\s'\",}]+"),  # Authorization: Bearer <key>
]


def redact(text: Any) -> str:
    """Remove API keys (exact env values and known key shapes) from text."""
    s = str(text)
    for name in sorted(_SECRET_ENVS):
        val = os.environ.get(name)
        if val and len(val) >= 8:
            s = s.replace(val, "[REDACTED]")
    for pat in _KEY_PATTERNS:
        s = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "[REDACTED]", s)
    return s


# ---------------------------------------------------------------------------- quota guards
# (state file, bucket) -> guard; shared by every client in the process so threads share limits.
_LIMITERS: dict[tuple[str, str], Q.QuotaGuard] = {}
_LIMITERS_LOCK = threading.Lock()


def estimate_tokens(request: dict[str, Any]) -> int:
    """Rough input-token estimate (~4 characters per token) for the per-minute token budget."""
    chars = len(request.get("system") or "") + len(json.dumps(request.get("messages"), default=str))
    chars += len(json.dumps(request.get("tools") or [])) + len(
        json.dumps(request.get("json_schema") or {})
    )
    return chars // 4 + 1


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

    decls = [
        types.FunctionDeclaration(
            name=t["name"],
            description=t.get("description", ""),
            parameters_json_schema=t.get("input_schema") or {"type": "object"},
        )
        for t in tools
    ]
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
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=fc_id, name=b["name"], args=b.get("input") or {}
                        )
                    )
                )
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
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=None if tid.startswith(_GENERATED_ID) else tid,
                            name=names.get(tid, "unknown_tool"),
                            response=payload,
                        )
                    )
                )
            # thinking / redacted_thinking blocks (Anthropic-only) are dropped
        if parts:
            contents.append(types.Content(role=role, parts=parts))
    return contents


_REFUSAL_FINISH = {
    "SAFETY",
    "PROHIBITED_CONTENT",
    "BLOCKLIST",
    "SPII",
    "RECITATION",
    "IMAGE_SAFETY",
    "IMAGE_PROHIBITED_CONTENT",
}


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
            blocks.append(
                {
                    "type": "tool_use",
                    "id": fc.id or f"{_GENERATED_ID}{i}",
                    "name": fc.name,
                    "input": dict(fc.args or {}),
                }
            )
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
        http_transport: Any = None,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self.config = config or load_yaml("models.yaml")
        # An empty TRUSTGATE_PROVIDER (e.g. "TRUSTGATE_PROVIDER=" in .env) means "use the config".
        self.provider = os.environ.get("TRUSTGATE_PROVIDER") or self.config.get(
            "provider", "gemini"
        )
        self.providers: dict[str, Any] = self.config.get("providers", {})
        if self.provider not in self.providers:
            raise LLMError(
                f"Unknown provider '{self.provider}'. Configured: {sorted(self.providers)}"
            )
        self.pcfg: dict[str, Any] = self.providers[self.provider]
        for p in self.providers.values():
            if p.get("api_key_env"):
                _SECRET_ENVS.add(p["api_key_env"])
        self.mock = is_mock() if mock is None else mock
        self.cache_dir = cache_dir or (CACHE_DIR / "llm")
        self.usage_log = (cache_dir or CACHE_DIR) / "usage.jsonl"
        self.quota_state = Path(cache_dir or CACHE_DIR) / "quota_state.json"
        self.use_cache = use_cache
        self._sleep = sleep
        self._clock = clock
        self._now = now or (lambda: dt.datetime.now(dt.UTC))
        self._client = None  # SDK client of the active provider (gemini/anthropic)
        self._sdk_clients: dict[str, Any] = {}  # SDK clients of other providers used by a role
        self._http: dict[str, Any] = {}  # httpx clients for openai_compatible providers
        self._http_transport = http_transport
        self._lock = threading.Lock()
        self.session_cost = 0.0
        self.session_calls = 0

    # ------------------------------------------------------------------ settings
    def role_settings(self, role: str) -> dict[str, Any]:
        """Settings for ``role``; ``provider`` is filled in with the provider that serves it."""
        roles = self.pcfg.get("roles", {})
        if role not in roles:
            raise KeyError(f"Unknown LLM role '{role}'. Known: {sorted(roles)}")
        settings = dict(roles[role])
        env_model = os.environ.get(f"TRUSTGATE_MODEL_{role.upper()}")
        if env_model:
            settings["model"] = env_model
        settings.setdefault("provider", self.provider)
        if settings["provider"] not in self.providers:
            raise LLMError(f"Role '{role}' uses unknown provider '{settings['provider']}'.")
        return settings

    def provider_cfg(self, name: str | None = None) -> dict[str, Any]:
        return self.providers[name or self.provider]

    def kind(self, name: str | None = None) -> str:
        name = name or self.provider
        kind = self.providers[name].get("kind", name)
        if kind not in PROVIDER_KINDS:
            raise LLMError(
                f"Provider '{name}' has unknown kind '{kind}'. Use one of {PROVIDER_KINDS}."
            )
        return kind

    def price_entry(
        self, model: str, on: dt.date | None = None, provider: str | None = None
    ) -> dict[str, Any] | None:
        """Price row for ``model`` effective on ``on`` (today by default)."""
        table = self.provider_cfg(provider).get("pricing_per_mtok", {}).get(model)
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

    def price(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        on: dt.date | None = None,
        provider: str | None = None,
    ) -> float:
        row = self.price_entry(model, on, provider)
        if not row:
            return 0.0
        return (input_tokens * row["input"] + output_tokens * row["output"]) / 1_000_000

    def limits(self, model: str, provider: str | None = None) -> Q.Limits:
        """Configured limits for ``model``; env TRUSTGATE_MAX_RPM overrides requests per minute."""
        lim = Q.limits_for(self.provider_cfg(provider), model)
        env = os.environ.get("TRUSTGATE_MAX_RPM")
        if env:
            lim.requests_per_minute = int(float(env))
            lim.verified["requests_per_minute"] = "env TRUSTGATE_MAX_RPM"
        return lim

    def max_rpm(self, model: str, provider: str | None = None) -> float | None:
        return self.limits(model, provider).requests_per_minute

    def guard(self, model: str, provider: str | None = None) -> Q.QuotaGuard:
        provider = provider or self.provider
        pcfg = self.provider_cfg(provider)
        bucket = Q.bucket_name(provider, pcfg, model)
        key = (str(self.quota_state), bucket)
        limits = self.limits(model, provider)
        with _LIMITERS_LOCK:
            g = _LIMITERS.get(key)
            if g is None or g.limits != limits:
                g = _LIMITERS[key] = Q.QuotaGuard(
                    bucket,
                    limits,
                    Q.get_store(self.quota_state),
                    lambda: Q.provider_day(pcfg, self._now()),
                    clock=self._clock,
                    sleep=self._sleep,
                )
            return g

    def limiter(self, model: str, provider: str | None = None) -> RateLimiter:
        """The requests-per-minute part of the guard (kept for callers and tests)."""
        return self.guard(model, provider).rpm

    # ------------------------------------------------------------------ public API
    def build_request(
        self,
        role: str,
        system: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Everything that determines the answer; its hash is the cache key (no secrets)."""
        s = self.role_settings(role)
        provider = s["provider"]
        kind = self.kind(provider)
        request = {
            "provider": provider,
            "model": s["model"],
            "system": system,
            "messages": messages,
            "tools": tools,
            "json_schema": json_schema,
            "max_tokens": max_tokens or s.get("max_tokens", 8000),
        }
        if kind == "anthropic":
            request["effort"] = s.get("effort")
            request["fallbacks"] = bool(s.get("fallbacks", False))
            return request
        if s.get("fallbacks"):
            raise LLMError(
                f"Role '{role}': model fallbacks are not supported for provider "
                f"'{provider}'. Set fallbacks: false."
            )
        request["temperature"] = s.get("temperature")
        if kind == "gemini":
            request["thinking_level"] = s.get("thinking_level")
        else:
            request["reasoning_effort"] = s.get("reasoning_effort")
            if json_schema and s.get("json_mode"):  # only when set, so other cache keys stay
                request["json_mode"] = s["json_mode"]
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
                raise LLMError(
                    f"Mock mode is on but no mock responder was given for role '{role}'."
                )
            out = mock(MockRequest(role, system, messages, tools, json_schema))
            content = [{"type": "text", "text": out}] if isinstance(out, str) else out
            stop = "tool_use" if any(b.get("type") == "tool_use" for b in content) else "end_turn"
            return LLMResponse(content=content, model=f"mock:{model}", stop_reason=stop, mock=True)

        request = self.build_request(
            role, system, messages, tools=tools, json_schema=json_schema, max_tokens=max_tokens
        )
        key = cache_key(request)
        cached = self._cache_get(key)
        if cached is not None:
            resp = LLMResponse(
                **{k: cached[k] for k in ("content", "model", "stop_reason")},
                input_tokens=cached.get("input_tokens", 0),
                output_tokens=cached.get("output_tokens", 0),
                cost_usd=0.0,
                cached=True,
                meta=cached.get("meta", {}),
            )
            self._log_usage(role, resp, request["provider"])
            return resp

        resp = self._call_with_retries(request, cache_key=key)  # cached inside, before bookkeeping
        if self.use_cache and not self._cache_path(key).exists():  # e.g. a test double
            self._cache_put(key, resp.to_dict())
        self._log_usage(role, resp, request["provider"])
        return resp

    # ------------------------------------------------------------------ retries
    def _retry_cfg(self) -> tuple[int, float, float, float]:
        r = self.config.get("retry", {})
        return (
            int(r.get("max_attempts", 5)),
            float(r.get("base_delay_s", 2.0)),
            float(r.get("max_delay_s", 60.0)),
            float(r.get("max_retry_after_s", 300.0)),
        )

    def _max_rate_limit_waits(self) -> int:
        return int(self.config.get("retry", {}).get("max_rate_limit_waits", 60))

    def notify(self, message: str) -> None:
        """One-line progress notice on stderr (rate-limit waits)."""
        print(message, file=sys.stderr, flush=True)

    def _call_with_retries(
        self, request: dict[str, Any], cache_key: str | None = None
    ) -> LLMResponse:
        """Quota guard + one provider call, retried on transient errors.

        Before sending, the prompt estimate plus ``max_tokens`` is reserved in the per-minute
        token window shared by every worker thread for this model, then reconciled with the
        real usage. Every attempt counts as a request against the daily quotas, as providers
        count them.

        - A per-minute 429 (TPM/RPM, e.g. Groq "Please try again in 7.66s") does NOT use up an
          attempt: wait Retry-After (or the "try again in" time) plus 1-2 s jitter, pausing the
          shared window so other workers wait too, then retry. Up to
          ``retry.max_rate_limit_waits`` consecutive waits (default 60).
        - A 429 that names a daily limit, or asks to wait longer than ``retry.max_retry_after_s``,
          marks the bucket exhausted and raises ``QuotaExhausted`` (exit 75, rerun resumes).
        - Other transient errors (5xx, timeouts) use the ``retry.max_attempts`` budget.
        """
        provider = request["provider"]
        model = request["model"]
        kind = self.kind(provider)
        call = {
            "gemini": self._attempt_gemini,
            "anthropic": self._attempt_anthropic,
            "openai_compatible": self._attempt_openai,
        }[kind]
        attempts, base, cap, max_after = self._retry_cfg()
        max_waits = self._max_rate_limit_waits()
        guard = self.guard(model, provider)
        prompt_est = estimate_tokens(request)
        est = prompt_est + int(
            self.provider_cfg(provider).get("tpm_output_reserve", 1000)
        )  # daily check
        tpm_est = prompt_est + int(request.get("max_tokens") or 0)  # per-minute
        last = ""
        attempt = 1
        rate_waits = 0
        while True:
            try:
                ticket = guard.before_request(est, tpm_tokens=tpm_est)
            except QuotaExhausted as e:
                raise e.named(provider, model) from None
            try:
                resp = call(request)
            except _Retryable as e:
                guard.after_response(ticket, 0)
                last = str(e)
                wait = e.retry_after if e.retry_after is not None else OC.parse_try_again(last)
                if e.rate_limited and (e.daily or (wait is not None and wait > max_after)):
                    why = "daily limit" if e.daily else f"server asked to wait {wait:.0f}s"
                    raise guard.server_exhausted(ticket, f"{why}: {last[:300]}").named(
                        provider, model
                    ) from None
                if e.rate_limited:  # per-minute limit: wait it out, no attempt used
                    rate_waits += 1
                    if rate_waits > max_waits:
                        raise LLMError(
                            f"LLM call still rate-limited after {max_waits} consecutive waits "
                            f"({provider} {model}): {last}. {RESUME_HINT}"
                        ) from None
                    delay = (
                        wait if wait is not None else self._backoff(min(rate_waits, 6), base, cap)
                    )
                    delay += random.uniform(1.0, 2.0)
                    guard.tpm.block_for(delay)
                    self.notify(
                        f"waiting {delay:.1f}s for rate limit ({provider} {model}; "
                        f"wait {rate_waits}/{max_waits})"
                    )
                    self._sleep(delay)
                    continue
                rate_waits = 0
                if wait is not None and wait > max_after:
                    wait = None  # not a quota signal: fall back to normal backoff
                if attempt >= attempts:
                    raise LLMError(
                        f"LLM call failed after {attempts} attempts: {last}. {RESUME_HINT}"
                    ) from None
                delay = self._backoff(attempt, base, cap)
                self._sleep(max(delay, wait) if wait is not None else delay)
                attempt += 1
                continue
            except BaseException:
                guard.after_response(ticket, 0)
                raise
            # A paid-for answer is saved first; quota bookkeeping comes after and can never
            # discard it (a locked state file, e.g. under OneDrive, only costs a warning).
            if cache_key is not None:
                self._cache_put(cache_key, resp.to_dict())
            try:
                guard.after_response(ticket, self._rate_counted_tokens(provider, resp))
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "quota bookkeeping failed after a successful %s call (%s); response kept",
                    provider,
                    e,
                )
            return resp

    def _rate_counted_tokens(self, provider: str, resp: LLMResponse) -> int:
        """Tokens this response counts against the TPM/TPD quotas. With the provider flag
        ``cached_tokens_exempt_from_limits`` (Groq: "cached tokens do not count towards your
        rate limits"), prompt tokens served from the provider's cache are left out."""
        total = resp.input_tokens + resp.output_tokens
        if self.provider_cfg(provider).get("cached_tokens_exempt_from_limits"):
            total -= int((resp.meta or {}).get("cached_prompt_tokens") or 0)
        return max(0, total)

    def _backoff(self, attempt: int, base: float, cap: float) -> float:
        return min(cap, base * 2 ** (attempt - 1)) * (0.5 + random.random())

    def _attempt_gemini(self, request: dict[str, Any]) -> LLMResponse:
        import httpx
        from google.genai import errors

        try:
            return self._call_gemini(request)
        except errors.APIError as e:
            code = int(getattr(e, "code", 0) or 0)
            msg = redact(f"{code} {getattr(e, 'status', '')}: {getattr(e, 'message', '')}")
            if code == 429 or code >= 500 or code == 408:
                raw = redact(getattr(e, "details", "") or "")
                raise _Retryable(
                    msg,
                    retry_after=_retry_after_s(e),
                    rate_limited=code == 429,
                    daily=code == 429 and OC.is_daily_limit(f"{msg} {raw}"),
                    status=code,
                ) from None
            raise ProviderError(f"Non-retryable Gemini API error {msg}", status=code) from None
        except (httpx.TransportError, ConnectionError, TimeoutError) as e:
            raise _Retryable(redact(f"{type(e).__name__}: {e}")) from None

    def _attempt_anthropic(self, request: dict[str, Any]) -> LLMResponse:
        import anthropic

        try:
            return self._call_anthropic(request)
        except anthropic.RateLimitError as e:
            headers = getattr(getattr(e, "response", None), "headers", None)
            msg = redact(e)
            raise _Retryable(
                msg,
                retry_after=OC.parse_retry_after(headers),
                rate_limited=True,
                daily=OC.is_daily_limit(msg),
                status=429,
            ) from None
        except (anthropic.APIConnectionError, anthropic.InternalServerError) as e:
            raise _Retryable(redact(e)) from None
        except anthropic.APIStatusError as e:
            if e.status_code >= 500 or e.status_code == 529:
                raise _Retryable(redact(e), status=e.status_code) from None
            raise ProviderError(
                f"Non-retryable API error {e.status_code}: {redact(e.message)}",
                status=e.status_code,
            ) from None

    # ------------------------------------------------------------------ Gemini
    def _sdk(self, provider: str, factory: Callable[[], Any]) -> Any:
        """SDK client for ``provider``: ``self._client`` for the active provider (tests inject a
        fake there), a per-provider slot for a provider that only some roles use."""
        current = self._client if provider == self.provider else self._sdk_clients.get(provider)
        if current is not None:
            return current
        with self._lock:
            current = self._client if provider == self.provider else self._sdk_clients.get(provider)
            if current is None:
                current = factory()
                if provider == self.provider:
                    self._client = current
                else:
                    self._sdk_clients[provider] = current
        return current

    def _key(self, provider: str) -> str:
        env = self.provider_cfg(provider).get("api_key_env") or KEY_ENV.get(self.kind(provider), "")
        key = os.environ.get(env) if env else None
        if not key:
            raise LLMError(
                f"{env or 'API key env var'} is not set (put it in .env; see .env.example)."
            )
        return key

    @staticmethod
    def _quiet_transport_logs() -> None:
        # Request lines are not needed, and a debug log could carry headers.
        for name in ("httpx", "httpcore", "google_genai"):
            logging.getLogger(name).setLevel(logging.WARNING)

    def _gemini(self, provider: str | None = None):
        provider = provider or self.provider

        def make():
            try:
                from google import genai
                from google.genai import types
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install google-genai") from e
            key = self._key(provider)
            self._quiet_transport_logs()
            # SDK retries off: our own loop handles retries, rate limiting and logging.
            return genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    timeout=600_000, retry_options=types.HttpRetryOptions(attempts=1)
                ),
            )

        return self._sdk(provider, make)

    def _call_gemini(self, request: dict[str, Any]) -> LLMResponse:
        from google.genai import types

        client = self._gemini(request["provider"])
        cfg: dict[str, Any] = {
            "system_instruction": request["system"] or None,
            "max_output_tokens": request["max_tokens"],
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if request.get("temperature") is not None:
            cfg["temperature"] = request["temperature"]
        if request.get("thinking_level"):
            cfg["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(str(request["thinking_level"]).upper())
            )
        tools = to_gemini_tools(request.get("tools"))
        if tools:
            cfg["tools"] = tools
        if request.get("json_schema"):
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = request["json_schema"]

        resp = client.models.generate_content(
            model=request["model"],
            contents=to_gemini_contents(request["messages"]),
            config=types.GenerateContentConfig(**cfg),
        )

        content, stop, meta = from_gemini_response(resp)
        usage = resp.usage_metadata
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        in_tok += int(getattr(usage, "tool_use_prompt_token_count", 0) or 0)
        thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0) + thoughts
        served = getattr(resp, "model_version", None) or request["model"]
        meta.update(
            {
                "requested_model": request["model"],
                "model_version": served,
                "thoughts_tokens": thoughts,
            }
        )
        # Output price includes thinking tokens (Gemini pricing page).
        cost = self.price(request["model"], in_tok, out_tok, provider=request["provider"])
        with self._lock:
            self.session_calls += 1
            self.session_cost += cost
        return LLMResponse(
            content=content,
            model=request["model"],
            stop_reason=stop,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            meta=meta,
        )

    # ------------------------------------------------------------------ Anthropic
    def _anthropic(self, provider: str | None = None):
        provider = provider or self.provider

        def make():
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install anthropic") from e
            return anthropic.Anthropic(max_retries=0, timeout=600.0)

        return self._sdk(provider, make)

    def _call_anthropic(self, request: dict[str, Any]) -> LLMResponse:
        client = self._anthropic(request["provider"])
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
        cost = self.price(msg.model, in_tok, out_tok, provider=request["provider"])
        with self._lock:
            self.session_calls += 1
            self.session_cost += cost
        return LLMResponse(
            content=content,
            model=msg.model,
            stop_reason=msg.stop_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            meta=meta,
        )

    # ------------------------------------------------------------------ OpenAI-compatible
    def _openai_http(self, provider: str):
        """httpx client for an OpenAI-compatible provider (base_url + Bearer key from config)."""
        import httpx

        with self._lock:
            client = self._http.get(provider)
            if client is None:
                pcfg = self.provider_cfg(provider)
                if not pcfg.get("base_url"):
                    raise LLMError(f"Provider '{provider}' needs base_url in configs/models.yaml.")
                key = self._key(provider)
                self._quiet_transport_logs()
                client = self._http[provider] = httpx.Client(
                    base_url=str(pcfg["base_url"]).rstrip("/") + "/",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    timeout=float(pcfg.get("timeout_s", 600)),
                    transport=self._http_transport,
                )
            return client

    def _attempt_openai(self, request: dict[str, Any]) -> LLMResponse:
        import httpx

        provider = request["provider"]
        pcfg = self.provider_cfg(provider)
        body = OC.build_body(request, pcfg)
        try:
            r = self._openai_http(provider).post("chat/completions", json=body)
        except (httpx.TransportError, ConnectionError, TimeoutError) as e:
            raise _Retryable(redact(f"{type(e).__name__}: {e}")) from None
        if r.status_code >= 400:
            msg = redact(f"{r.status_code}: {OC.error_message(r)}")
            if r.status_code == 429:
                raise _Retryable(
                    msg,
                    retry_after=OC.parse_retry_after(r.headers),
                    rate_limited=True,
                    daily=OC.is_daily_limit(msg),
                    status=429,
                ) from None
            if r.status_code >= 500 or r.status_code == 408:
                raise _Retryable(
                    msg, retry_after=OC.parse_retry_after(r.headers), status=r.status_code
                ) from None
            bad_output = OC.schema_failure(r)
            if bad_output is not None:
                # The model answered, but not in the requested JSON schema (Groq:
                # json_validate_failed). That is a model-quality outcome, not a transport
                # failure: return the raw output so the caller's parse-and-retry handles it.
                return LLMResponse(
                    content=[{"type": "text", "text": bad_output}] if bad_output else [],
                    model=request["model"],
                    stop_reason="error:json_validate_failed",
                    meta={"requested_model": request["model"], "provider_error": msg[:300]},
                )
            hint = (
                " The provider says this account has no paid API access (HTTP 402): add credits "
                "or move these roles to another provider."
                if r.status_code == 402
                else ""
            )
            raise ProviderError(
                f"Non-retryable {provider} API error {msg}.{hint}", status=r.status_code
            ) from None
        try:
            data = r.json()
        except ValueError:
            raise _Retryable(f"{provider}: response was not JSON") from None
        content, stop, meta, in_tok, out_tok = OC.from_openai_response(data)
        meta["requested_model"] = request["model"]
        cost = self.price(request["model"], in_tok, out_tok, provider=provider)
        with self._lock:
            self.session_calls += 1
            self.session_cost += cost
        return LLMResponse(
            content=content,
            model=request["model"],
            stop_reason=stop,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            meta=meta,
        )

    def smoke_targets(self, all_providers: bool = False) -> list[tuple[str, str]]:
        """(provider, model) pairs to smoke-test: one per provider used by the active profile's
        roles (the first role's model), or every configured provider with ``all_providers``."""
        seen: dict[str, str] = {}
        for role in self.pcfg.get("roles", {}):
            s = self.role_settings(role)
            seen.setdefault(s["provider"], s["model"])
        if all_providers:
            for name, p in self.providers.items():
                roles = p.get("roles") or {}
                if name not in seen and roles:
                    seen[name] = (roles.get("target") or next(iter(roles.values())))["model"]
        return list(seen.items())

    def smoke(self, provider: str, model: str) -> dict[str, Any]:
        """One tiny, uncached call. Returns {provider, model, outcome, detail}; outcome is
        OK | 402 | 429 | auth error | other. Counts against the quota like any request.
        Nothing returned contains a key: details are redacted, and outcomes are fixed words."""
        request: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "system": "Reply with the word OK.",
            "messages": [{"role": "user", "content": "ping"}],
            "tools": None,
            "json_schema": None,
            "max_tokens": 64,
            "temperature": None,
        }
        kind = self.kind(provider)
        if kind == "anthropic":
            request.update(effort=None, fallbacks=False)
        elif kind == "gemini":
            request["thinking_level"] = None
        else:
            request["reasoning_effort"] = None
        call = {
            "gemini": self._attempt_gemini,
            "anthropic": self._attempt_anthropic,
            "openai_compatible": self._attempt_openai,
        }[kind]
        out: dict[str, Any] = {"provider": provider, "model": model}
        guard = self.guard(model, provider)
        try:
            ticket = guard.before_request(estimate_tokens(request) + 64)
        except QuotaExhausted as e:
            return {
                **out,
                "outcome": "429",
                "detail": f"daily quota used up (local counter): {e.reason}",
            }
        tokens = 0
        try:
            resp = call(request)
            tokens = resp.input_tokens + resp.output_tokens
            out.update(outcome="OK", detail=f"{resp.stop_reason}, {tokens} tokens")
        except _Retryable as e:
            status = e.status
            if status == 429:
                kind_429 = "daily quota" if e.daily else "rate limited"
                out.update(outcome="429", detail=f"{kind_429}: {e}")
            else:
                out.update(outcome="other", detail=str(e))
        except ProviderError as e:
            if e.status == 402:
                out.update(outcome="402", detail="plan not activated or no credits")
            elif e.status in (401, 403):
                out.update(outcome="auth error", detail=str(e))
            else:
                out.update(outcome="other", detail=str(e))
        except LLMError as e:
            msg = str(e)
            out.update(outcome="auth error" if "is not set" in msg else "other", detail=msg)
        except Exception as e:  # anything else (SDK quirks): report, never raise
            out.update(outcome="other", detail=f"{type(e).__name__}: {e}")
        finally:
            try:
                guard.after_response(ticket, tokens)
            except Exception as e:  # noqa: BLE001 - bookkeeping never hides the smoke result
                log.warning("quota bookkeeping failed after smoke call: %s", e)
        out["detail"] = redact(out["detail"])[:300]
        return out

    def list_models(self, provider: str | None = None) -> list[str]:
        """Model ids the configured key can access (one call to the provider's model list)."""
        provider = provider or self.provider
        kind = self.kind(provider)
        if kind == "openai_compatible":
            r = self._openai_http(provider).get("models")
            if r.status_code >= 400:
                raise LLMError(
                    redact(f"{provider} model list failed: {r.status_code}: {OC.error_message(r)}")
                )
            data = r.json()
            rows = data.get("data", data) if isinstance(data, dict) else data
            return sorted(m["id"] for m in rows if isinstance(m, dict) and m.get("id"))
        if kind == "gemini":
            return sorted(
                str(m.name).removeprefix("models/") for m in self._gemini(provider).models.list()
            )
        return sorted(m.id for m in self._anthropic(provider).models.list())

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

    def _cache_put(self, key: str, value: dict[str, Any]) -> bool:
        """Save a response (atomic, retried). Never raises: an unsaved entry is only a future
        cache miss, while the response itself is still returned to the caller."""
        try:
            return atomic_write_text(
                self._cache_path(key), json.dumps(value, ensure_ascii=False), strict=False
            )
        except Exception as e:  # noqa: BLE001
            log.warning("could not cache LLM response %s: %s", key[:12], e)
            return False

    def _log_usage(self, role: str, resp: LLMResponse, provider: str | None = None) -> None:
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.time(),
            "provider": provider or self.provider,
            "role": role,
            "model": resp.model,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "cost_usd": round(resp.cost_usd, 6),
            "cached": resp.cached,
            "stop_reason": resp.stop_reason,
        }
        if not resp.cached and (resp.meta or {}).get("cached_prompt_tokens") is not None:
            row["provider_cached_tokens"] = resp.meta["cached_prompt_tokens"]
        try:
            append_text(self.usage_log, json.dumps(row) + "\n", strict=False)  # locked + retried
        except Exception as e:  # noqa: BLE001 - the usage log must never stop a run
            log.warning("could not write usage log: %s", e)


def _strip_gemini(msg: dict[str, Any]) -> dict[str, Any]:
    """Drop Gemini-only raw blocks when replaying a history to Anthropic."""
    if isinstance(msg.get("content"), list):
        return {**msg, "content": [b for b in msg["content"] if b.get("type") != GEMINI_RAW]}
    return msg


def usage_summary(path=None) -> dict[str, Any]:
    """Aggregate the usage log: calls, cache hits, tokens and spend per model."""
    path = path or (CACHE_DIR / "usage.jsonl")
    summary: dict[str, Any] = {
        "calls": 0,
        "cache_hits": 0,
        "cost_usd": 0.0,
        "provider_cached_tokens": 0,
        "by_model": {},
    }
    if not path.exists():
        return summary
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            summary["calls"] += 1
            summary["cache_hits"] += int(row.get("cached", False))
            summary["cost_usd"] += row.get("cost_usd", 0.0)
            m = summary["by_model"].setdefault(
                row["model"],
                {
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cost_usd": 0.0,
                    "provider_cached_tokens": 0,
                },
            )
            m["calls"] += 1
            pc = int(row.get("provider_cached_tokens", 0) or 0)
            m["provider_cached_tokens"] += pc
            summary["provider_cached_tokens"] += pc
            m["input_tokens"] += row.get("input_tokens", 0)
            m["output_tokens"] += row.get("output_tokens", 0)
            m["cost_usd"] += row.get("cost_usd", 0.0)
    summary["cost_usd"] = round(summary["cost_usd"], 4)
    return summary


_default: LLMClient | None = None


LOW_TPM = 20_000  # below this, parallel workers mostly collide on the per-minute token limit
DEFAULT_WORKERS = 4
_WORKER_NOTICES: set[tuple[str, ...]] = set()


def auto_workers(
    roles: list[str],
    requested: int | str | None = None,
    client: LLMClient | None = None,
    default: int = DEFAULT_WORKERS,
) -> int:
    """Worker threads for a phase that calls ``roles``.

    An explicit number (config or CLI) is used as given. ``None`` / ``"auto"`` / 0 means: 1 if
    any model these roles use has a tokens-per-minute limit under ``LOW_TPM`` (said once on
    stderr), else ``default``. Mock mode has no limits and keeps ``default``.
    """
    if requested not in (None, "auto", 0, "0"):
        return max(1, int(requested))
    client = client or get_client()
    if client.mock:
        return default
    low = []
    for role in roles:
        s = client.role_settings(role)
        tpm = client.limits(s["model"], s["provider"]).tokens_per_minute
        if tpm and tpm < LOW_TPM:
            low.append(f"{s['provider']} {s['model']} ({int(tpm):,} TPM)")
    if not low:
        return default
    key = tuple(sorted(set(low)))
    if key not in _WORKER_NOTICES:
        _WORKER_NOTICES.add(key)
        client.notify(
            f"workers=1: {', '.join(key)} is under {LOW_TPM:,} tokens/minute, so parallel "
            "workers would only trigger rate-limit waits. Set `workers:` to a number in the "
            "config (or --workers) to override."
        )
    return 1


def get_client() -> LLMClient:
    """Process-wide client; re-created if the mock flag changed."""
    global _default
    if _default is None or _default.mock != is_mock():
        _default = LLMClient()
    return _default
