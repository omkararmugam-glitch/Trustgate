"""Shared LLM client used by every module.

Features
- Provider abstraction (``anthropic`` implemented; selected by TRUSTGATE_PROVIDER).
- Role-based settings from ``configs/models.yaml`` (target, judge, judge_secondary, ...).
- Disk cache keyed by sha256(provider + model + prompt + params): a repeated call costs nothing.
- Retries with exponential backoff + jitter on rate limits, overload, 5xx and network errors.
- Token and cost logging to ``.cache/usage.jsonl``.
- Mock mode: callers pass a deterministic ``mock`` responder; no network, no cost.

Messages and content blocks are plain dicts in Anthropic Messages API shape, so tool-use
loops can pass blocks (including thinking blocks) back unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from trustgate.config import CACHE_DIR, is_mock, load_yaml

FALLBACK_BETA = "server-side-fallback-2026-07-01"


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


def cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class LLMClient:
    """Thin, cached, retrying wrapper around one provider."""

    def __init__(
        self,
        *,
        mock: bool | None = None,
        cache_dir=None,
        config: dict[str, Any] | None = None,
        use_cache: bool = True,
    ) -> None:
        self.config = config or load_yaml("models.yaml")
        self.provider = os.environ.get("TRUSTGATE_PROVIDER", self.config.get("provider", "anthropic"))
        self.mock = is_mock() if mock is None else mock
        self.cache_dir = cache_dir or (CACHE_DIR / "llm")
        self.usage_log = (cache_dir or CACHE_DIR) / "usage.jsonl"
        self.use_cache = use_cache
        self._client = None
        self._lock = threading.Lock()
        self.session_cost = 0.0
        self.session_calls = 0

    # ------------------------------------------------------------------ settings
    def role_settings(self, role: str) -> dict[str, Any]:
        roles = self.config.get("roles", {})
        if role not in roles:
            raise KeyError(f"Unknown LLM role '{role}'. Known: {sorted(roles)}")
        settings = dict(roles[role])
        env_model = os.environ.get(f"TRUSTGATE_MODEL_{role.upper()}")
        if env_model:
            settings["model"] = env_model
        return settings

    def price(self, model: str, input_tokens: int, output_tokens: int) -> float:
        table = self.config.get("pricing_per_mtok", {}).get(model)
        if not table:
            return 0.0
        return (input_tokens * table["input"] + output_tokens * table["output"]) / 1_000_000

    # ------------------------------------------------------------------ public API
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
        settings = self.role_settings(role)
        model = settings["model"]

        if self.mock:
            if mock is None:
                raise LLMError(f"Mock mode is on but no mock responder was given for role '{role}'.")
            out = mock(MockRequest(role, system, messages, tools, json_schema))
            content = [{"type": "text", "text": out}] if isinstance(out, str) else out
            stop = "tool_use" if any(b.get("type") == "tool_use" for b in content) else "end_turn"
            return LLMResponse(content=content, model=f"mock:{model}", stop_reason=stop, mock=True)

        request = {
            "provider": self.provider,
            "model": model,
            "system": system,
            "messages": messages,
            "tools": tools,
            "json_schema": json_schema,
            "effort": settings.get("effort"),
            "max_tokens": max_tokens or settings.get("max_tokens", 8000),
            "fallbacks": bool(settings.get("fallbacks", False)),
        }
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

    # ------------------------------------------------------------------ provider calls
    def _anthropic(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("pip install anthropic") from e
            # We implement our own retry/backoff so it is visible and configurable.
            with self._lock:
                if self._client is None:
                    self._client = anthropic.Anthropic(max_retries=0, timeout=600.0)
        return self._client

    def _call_with_retries(self, request: dict[str, Any]) -> LLMResponse:
        if self.provider != "anthropic":
            raise LLMError(f"Provider '{self.provider}' is not implemented (only 'anthropic').")
        import anthropic

        retry = self.config.get("retry", {})
        attempts = int(retry.get("max_attempts", 5))
        base = float(retry.get("base_delay_s", 2.0))
        cap = float(retry.get("max_delay_s", 60.0))
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return self._call_anthropic(request)
            except (anthropic.RateLimitError, anthropic.APIConnectionError,
                    anthropic.InternalServerError) as e:
                last_exc = e
            except anthropic.APIStatusError as e:
                if e.status_code >= 500 or e.status_code == 529:
                    last_exc = e
                else:
                    raise LLMError(f"Non-retryable API error {e.status_code}: {e.message}") from e
            if attempt < attempts:
                delay = min(cap, base * 2 ** (attempt - 1)) * (0.5 + random.random())
                time.sleep(delay)
        raise LLMError(f"LLM call failed after {attempts} attempts: {last_exc}") from last_exc

    def _call_anthropic(self, request: dict[str, Any]) -> LLMResponse:
        client = self._anthropic()
        kwargs: dict[str, Any] = {
            "model": request["model"],
            "max_tokens": request["max_tokens"],
            "system": request["system"],
            "messages": request["messages"],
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
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        return None

    def _cache_put(self, key: str, value: dict[str, Any]) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, path)

    def _log_usage(self, role: str, resp: LLMResponse) -> None:
        self.usage_log.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": time.time(),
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
