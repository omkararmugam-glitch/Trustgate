"""OpenAI-compatible Chat Completions provider (Mistral, Groq, Cerebras, ...).

One implementation for every service that speaks ``POST {base_url}/chat/completions``. The
base URL and the name of the env var holding the key come from ``configs/models.yaml``.
Plain ``httpx`` is used, so no vendor SDK is needed.

TrustGate keeps messages in Anthropic Messages shape (text / tool_use / tool_result blocks);
this module translates to OpenAI shape and back.
"""

from __future__ import annotations

import datetime as dt
import email.utils
import json
import re
from typing import Any

GEMINI_RAW = "gemini_parts"
DAILY_RE = re.compile(r"per[ _-]?day|daily|\bRPD\b|\bTPD\b|PerDay", re.I)


# ---------------------------------------------------------------------------- request
def to_openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(x.get("text", "") for x in content if isinstance(x, dict))
    return "" if content is None else json.dumps(content)


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "".join(b.get("text", "") for b in content if b.get("type") == "text")
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})},
                }
                for b in content
                if b.get("type") == "tool_use"
            ]
            m: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                m["tool_calls"] = calls
            out.append(m)
            continue
        # user turn: tool results become role=tool messages, text stays a user message
        texts = []
        for b in content:
            kind = b.get("type")
            if kind == "tool_result":
                body = _text_of(b.get("content"))
                if b.get("is_error"):
                    body = json.dumps({"error": body})
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": body})
            elif kind == "text" and b.get("text"):
                texts.append(b["text"])
        if texts:
            out.append({"role": "user", "content": "\n\n".join(texts)})
    return out


def build_body(request: dict[str, Any], pcfg: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": request["model"],
        "messages": to_openai_messages(request["system"], request["messages"]),
        pcfg.get("max_tokens_field", "max_tokens"): request["max_tokens"],
    }
    if request.get("temperature") is not None:
        body["temperature"] = request["temperature"]
    if request.get("reasoning_effort"):
        body["reasoning_effort"] = request["reasoning_effort"]
    tools = to_openai_tools(request.get("tools"))
    if tools:
        body["tools"] = tools
    fmt = response_format(request, pcfg)
    if fmt:
        body["response_format"] = fmt
    return body


JSON_MODES = ("strict", "schema", "object", "off")


def json_mode(request: dict[str, Any], pcfg: dict[str, Any]) -> str:
    """The structured-output mode for this request: the role's ``json_mode`` if set, else the
    provider's ``json_schema_strict`` (strict | schema)."""
    mode = request.get("json_mode") or ("strict" if pcfg.get("json_schema_strict") else "schema")
    if mode not in JSON_MODES:
        raise ValueError(f"json_mode must be one of {JSON_MODES}, got {mode!r}")
    return mode


def response_format(request: dict[str, Any], pcfg: dict[str, Any]) -> dict[str, Any] | None:
    """``response_format`` for a request that wants JSON.

    strict  json_schema with strict=true: constrained decoding where the model supports it
    schema  json_schema, best effort
    object  JSON mode: any valid JSON object (the prompt must describe the shape)
    off     no response_format; the caller parses free text
    """
    if not request.get("json_schema"):
        return None
    mode = json_mode(request, pcfg)
    if mode == "off":
        return None
    if mode == "object":
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "response",
            "schema": request["json_schema"],
            "strict": mode == "strict",
        },
    }


# ---------------------------------------------------------------------------- response
_STOP = {
    "stop": "end_turn",
    "eos": "end_turn",
    "end_turn": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "model_length": "max_tokens",
    "content_filter": "refusal",
}


def from_openai_response(
    data: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, dict[str, Any], int, int]:
    """Chat Completions JSON -> (content blocks, stop_reason, meta, input_tokens, output_tokens)."""
    choices = data.get("choices") or []
    meta: dict[str, Any] = {"model_version": data.get("model")}
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens", 0) or 0)
    cached_tok = cached_prompt_tokens(usage)
    if cached_tok is not None:
        meta["cached_prompt_tokens"] = cached_tok
    out_tok = int(usage.get("completion_tokens", 0) or 0)
    if not choices:
        return [], "error", meta, in_tok, out_tok
    choice = choices[0]
    msg = choice.get("message") or {}
    finish = choice.get("finish_reason")
    meta["finish_reason"] = finish
    blocks: list[dict[str, Any]] = []
    text = msg.get("content")
    if isinstance(text, list):  # Mistral can return typed chunks (text, thinking, ...)
        text = "".join(
            c.get("text", "") for c in text if isinstance(c, dict) and c.get("type") == "text"
        )
    if text:
        blocks.append({"type": "text", "text": text})
    for i, call in enumerate(msg.get("tool_calls") or []):
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                meta.setdefault("bad_tool_arguments", []).append(args[:200])
                args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"call_{i}",
                "name": fn.get("name", ""),
                "input": args if isinstance(args, dict) else {},
            }
        )
    if msg.get("refusal"):
        meta["refusal"] = msg["refusal"]
        return blocks, "refusal", meta, in_tok, out_tok
    if any(b["type"] == "tool_use" for b in blocks):
        stop = "tool_use"
    else:
        stop = _STOP.get(finish or "stop", f"error:{finish}")
    return blocks, stop, meta, in_tok, out_tok


def cached_prompt_tokens(usage: dict[str, Any]) -> int | None:
    """Prompt tokens the provider served from its prompt cache, or None if it does not say
    (``usage.prompt_tokens_details.cached_tokens``; Groq reports it for models with caching)."""
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict) or details.get("cached_tokens") is None:
        return None
    try:
        return int(details["cached_tokens"])
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------- errors
def parse_retry_after(headers: Any, now: dt.datetime | None = None) -> float | None:
    """Retry-After as seconds (``"7"``) or an HTTP date; ``retry-after-ms`` too. None if absent."""
    if headers is None:
        return None
    ms = headers.get("retry-after-ms")
    if ms:
        try:
            return float(ms) / 1000.0
        except ValueError:
            pass
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    now = now or dt.datetime.now(dt.UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.UTC)
    return max(0.0, (when - now).total_seconds())


def error_message(resp: Any) -> str:
    try:
        data = resp.json()
    except ValueError:
        return (resp.text or "")[:500]
    err = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(err, dict):
        return str(err.get("message") or err.get("detail") or err)[:500]
    return str(err)[:500]


SCHEMA_FAILURE_CODES = {"json_validate_failed"}


def schema_failure(resp: Any) -> str | None:
    """If a 400 means "the model's output did not fit the JSON schema", return that output
    ("" if the provider did not include it); otherwise None."""
    if resp.status_code != 400:
        return None
    try:
        err = (resp.json() or {}).get("error") or {}
    except ValueError:
        return None
    if not isinstance(err, dict):
        return None
    if (
        err.get("code") in SCHEMA_FAILURE_CODES
        or "failed to generate json" in str(err.get("message", "")).lower()
    ):
        return str(err.get("failed_generation") or "")
    return None


_TRY_AGAIN = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.I)
_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_try_again(message: str) -> float | None:
    """Seconds from a message such as Groq's "Please try again in 7.66s" (also "1m2.5s",
    "450ms", "2h3m"). None if the message has no such hint."""
    m = _TRY_AGAIN.search(message or "")
    if not m:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(v) * scale[u] for v, u in _DURATION_PART.findall(m.group(1)))


def is_daily_limit(message: str) -> bool:
    return bool(DAILY_RE.search(message or ""))
