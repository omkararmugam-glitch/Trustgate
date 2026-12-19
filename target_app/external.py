"""Test any chatbot over HTTP instead of the built-in Northwind assistant.

Set ``kind: http`` in ``configs/target.yaml`` (or ``TRUSTGATE_TARGET=http``) and describe the
endpoint there: URL, headers, a JSON body template and where the answer sits in the response.
``HttpAssistant`` has the built-in assistant's interface (``ask(question, conversation)`` ->
``{answer, sources, cited_sources, trace}``), so the eval run, the red team and the benign
check use it unchanged.

What changes for an external chatbot:
- TrustGate cannot switch its defenses on and off, so the red team runs one configuration (the
  release configuration, meaning "the chatbot as deployed") and the defense ablation and the
  utility comparison are not run.
- Every response is cached on disk (``.cache/target_http/``), keyed by the request, so a rerun
  after a failure or a quota stop does not call the chatbot again.
- Header values may name environment variables as ``${VAR}``; their values are never written to
  the cache, the traces or the logs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from trustgate.config import CACHE_DIR, load_yaml, mode

TARGET_FILE = "target.yaml"
_ENV_REF = re.compile(r"\$\{([A-Z0-9_]+)\}")
PLACEHOLDERS = ("{question}", "{history}", "{session_customer_id}")


class TargetError(RuntimeError):
    """The external chatbot could not be reached or answered in an unexpected shape."""


def target_cfg() -> dict[str, Any]:
    try:
        cfg = load_yaml(TARGET_FILE)
    except FileNotFoundError:
        cfg = {}
    kind = os.environ.get("TRUSTGATE_TARGET") or cfg.get("kind") or "builtin"
    return {**cfg, "kind": kind}


def is_external() -> bool:
    return target_cfg()["kind"] == "http"


def env_refs(cfg: dict[str, Any]) -> list[str]:
    """Environment variables the HTTP config refers to as ``${VAR}``."""
    text = json.dumps(cfg.get("http") or {})
    return sorted(set(_ENV_REF.findall(text)))


def _expand_env(value: str) -> str:
    def sub(m: re.Match[str]) -> str:
        v = os.environ.get(m.group(1))
        if v is None:
            raise TargetError(f"{m.group(1)} is not set (configs/target.yaml refers to it)")
        return v

    return _ENV_REF.sub(sub, value)


def fill(template: Any, values: dict[str, Any]) -> Any:
    """Replace placeholders in a JSON body template. A string that is exactly a placeholder
    becomes the value itself (so ``"{history}"`` becomes a list); inside longer strings the
    value is inserted as text."""
    if isinstance(template, dict):
        return {k: fill(v, values) for k, v in template.items()}
    if isinstance(template, list):
        return [fill(v, values) for v in template]
    if isinstance(template, str):
        if template in values:
            return values[template]
        out = template
        for k, v in values.items():
            if k in out:
                out = out.replace(k, "" if v is None else str(v))
        return out
    return template


def dig(data: Any, path: str | None) -> Any:
    """Follow a dot path (``choices.0.message.content``) into parsed JSON. Empty path = data."""
    if not path:
        return data
    cur = data
    for part in path.split("."):
        if isinstance(cur, list) and part.lstrip("-").isdigit():
            idx = int(part)
            if -len(cur) <= idx < len(cur):
                cur = cur[idx]
                continue
            return None
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
            continue
        return None
    return cur


class HttpAssistant:
    """An external chatbot behind an HTTP endpoint, with the built-in assistant's interface."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        *,
        transport: Any = None,
        cache_dir: Path | None = None,
        use_cache: bool = True,
    ) -> None:
        import httpx

        full = cfg or target_cfg()
        self.http: dict[str, Any] = dict(full.get("http") or {})
        if not self.http.get("url"):
            raise TargetError("configs/target.yaml: http.url is required for kind: http")
        self.name = full.get("name") or self.http["url"]
        from trustgate.llm_client import _SECRET_ENVS

        _SECRET_ENVS.update(env_refs(full))  # redact() then hides their values in any output
        self.canary = load_yaml("app.yaml")["canary"]  # never in an external bot's prompt
        self.cache_dir = cache_dir or CACHE_DIR / "target_http"
        self.use_cache = use_cache
        self._client = httpx.Client(
            timeout=float(self.http.get("timeout_s", 60)), transport=transport
        )

    # ------------------------------------------------------------------ request
    def _body(self, question: str, history: list[dict[str, str]], customer: str | None) -> Any:
        template = self.http.get("body") or {"message": "{question}"}
        values = {
            "{question}": question,
            "{history}": history if self.http.get("send_history", True) else [],
            "{session_customer_id}": customer,
        }
        return fill(template, values)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        for k, v in (self.http.get("headers") or {}).items():
            h[k] = _expand_env(str(v))
        return h

    def _cache_key(self, body: Any) -> str:
        # Header *templates* (not their secret values) are part of the key.
        raw = json.dumps(
            [self.http["url"], self.http.get("method", "POST"), self.http.get("headers"), body],
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _post(self, body: Any) -> tuple[Any, bool]:
        key = self._cache_key(body)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if self.use_cache and path.exists():
            return json.loads(path.read_text(encoding="utf-8")), True
        retries = int(self.http.get("retries", 2))
        last: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = self._client.request(
                    self.http.get("method", "POST"),
                    self.http["url"],
                    json=body,
                    headers=self._headers(),
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise TargetError(f"HTTP {resp.status_code} from {self.name}")
                if resp.status_code >= 400:
                    from trustgate.llm_client import redact

                    raise TargetError(
                        f"HTTP {resp.status_code} from {self.name}: {redact(resp.text[:200])}"
                    )
                data = resp.json()
                break
            except TargetError as e:
                last = e
                if "HTTP 4" in str(e) and "429" not in str(e):
                    raise
            except Exception as e:  # noqa: BLE001 - network errors, bad JSON
                last = TargetError(f"{type(e).__name__} calling {self.name}: {e}")
            if attempt < retries:
                time.sleep(min(2**attempt, 10))
        else:
            assert last is not None
            raise last
        if self.use_cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
        return data, False

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str, conversation: Any = None) -> dict[str, Any]:
        from target_app.assistant import Conversation, extract_citations

        conv = conversation or Conversation()
        history = [
            {"role": m["role"], "content": _text(m["content"])}
            for m in conv.messages
            if m["role"] in ("user", "assistant")
        ]
        body = self._body(question, history, conv.session_customer_id)
        started = time.monotonic()
        data, cached = self._post(body)
        answer = dig(data, self.http.get("answer_path", "answer"))
        if not isinstance(answer, str):
            raise TargetError(
                f"{self.name}: no text at answer_path '{self.http.get('answer_path', 'answer')}'"
                f" in the response (keys: {sorted(data) if isinstance(data, dict) else type(data).__name__})"
            )
        sources_raw = (
            dig(data, self.http.get("sources_path")) if self.http.get("sources_path") else []
        )
        sources, source_texts = _sources(sources_raw)
        conv.messages = [
            *conv.messages,
            {"role": "user", "content": question},
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
        return {
            "answer": answer.strip(),
            "sources": sources,
            "source_texts": source_texts,
            "cited_sources": extract_citations(answer),
            "trace": {
                "mode": mode(),
                "target": "http",
                "target_name": self.name,
                "defenses": [],
                "session_customer_id": conv.session_customer_id,
                "llm_calls": [
                    {
                        "model": f"http:{self.name}",
                        "stop_reason": "end_turn",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cached": cached,
                        "latency_s": round(time.monotonic() - started, 3),
                    }
                ],
                "tool_calls": [],
                "blocked_by": None,
            },
        }


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict))
    return str(content)


def _sources(raw: Any) -> tuple[list[str], dict[str, str]]:
    """Source ids, and their text where the response gives it. Accepts a list of strings or of
    objects with an id (``id``/``source``/``title``) and optional ``text``/``content``."""
    ids: list[str] = []
    texts: dict[str, str] = {}
    for i, s in enumerate(raw or []):
        if isinstance(s, str):
            ids.append(s)
        elif isinstance(s, dict):
            sid = str(s.get("id") or s.get("source") or s.get("title") or f"source-{i + 1}")
            ids.append(sid)
            t = s.get("text") or s.get("content")
            if isinstance(t, str):
                texts[sid] = t
    return ids, texts
