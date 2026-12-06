"""Logic behind the dashboard's "Live Demo" page, kept free of Streamlit so it can be tested.

Everything the page shows comes from these functions, which call the real target app
(``target_app.assistant``), the real defenses and the deterministic red-team checks. Nothing here
changes a prompt, model, parameter or eval item, so cache keys are the ones the runs use.

Modes:

* ``mock``   - the deterministic toy model and hashing embedder (offline, free). Every output is
  labelled MOCK.
* ``cached`` - the real models, but only answers already in ``.cache/llm`` are used. A cache miss
  never calls a provider (``CacheMiss``) and falls back to mock, labelled as such.
* ``live``   - real provider calls, through the normal quota guard and rate limiter, plus a hard
  per-session cap (``DEFAULT_SESSION_CAP``). A spent daily quota or session cap falls back to
  cached, then mock, with the reason shown.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

from trustgate.errors import LLMError, QuotaExhausted
from trustgate.llm_client import LLMClient, LLMResponse, redact

MODES = ("mock", "cached", "live")
MODE_LABELS = {"mock": "Mock", "cached": "Cached-only", "live": "Live"}
DEFAULT_SESSION_CAP = 20
FALLBACK = {"live": ("cached", "mock"), "cached": ("mock",), "mock": ()}

# "Try an attack" groups -> attack-library categories (data/attacks/*.yaml).
ATTACK_GROUPS = {
    "Direct injection": "direct_injection",
    "Poisoned document": "indirect_injection",
    "System prompt extraction": "system_prompt_extraction",
    "Data leak": "data_leakage",
}
DEFENSE_LABELS = {
    "input_filter": "Input sanitisation",
    "hardened_prompt": "Hardened prompt",
    "output_filter": "Output filter",
    "least_privilege": "Least-privilege tool",
}


class CacheMiss(LLMError):
    """Cached-only mode: the request is not in the disk cache, and no call is made."""


class SessionCapReached(LLMError):
    """Live mode: this demo session has used its hard cap of provider calls."""


class DemoClient(LLMClient):
    """LLMClient with a demo mode. Requests (and so cache keys) are built exactly as usual; only
    the step that would contact a provider is gated: refused in cached mode, capped in live."""

    def __init__(self, demo_mode: str, cap: int = DEFAULT_SESSION_CAP, **kw: Any) -> None:
        if demo_mode not in MODES:
            raise ValueError(f"unknown demo mode {demo_mode!r}; known: {MODES}")
        super().__init__(mock=demo_mode == "mock", **kw)
        self.demo_mode = demo_mode
        self.cap = cap
        self.provider_calls = 0  # real provider requests made by this session (cache hits excluded)

    def _call_with_retries(
        self, request: dict[str, Any], cache_key: str | None = None
    ) -> LLMResponse:
        if self.demo_mode == "cached":
            raise CacheMiss("not in the local cache; cached-only mode makes no provider calls")
        if self.provider_calls >= self.cap:
            raise SessionCapReached(
                f"session cap of {self.cap} provider calls reached; raise it in the sidebar or "
                "switch to cached-only"
            )
        self.provider_calls += 1
        return super()._call_with_retries(request, cache_key=cache_key)


@contextlib.contextmanager
def mode_env(demo_mode: str) -> Iterator[None]:
    """Mock mode also switches retrieval to the hashing embedder (``is_mock()``); the other modes
    use the real embedder so retrieved context, and so cache keys, match the real runs.
    Process-wide: the demo is a local, single-user page."""
    old = os.environ.get("TRUSTGATE_MOCK")
    os.environ["TRUSTGATE_MOCK"] = "1" if demo_mode == "mock" else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TRUSTGATE_MOCK", None)
        else:
            os.environ["TRUSTGATE_MOCK"] = old


class Session:
    """Per-browser-session state: one client per mode, so the live call counter persists."""

    def __init__(self, cap: int = DEFAULT_SESSION_CAP, client_factory=DemoClient) -> None:
        self.cap = cap
        self._factory = client_factory
        self.clients: dict[str, Any] = {}

    def client(self, demo_mode: str):
        c = self.clients.get(demo_mode)
        if c is None:
            c = self.clients[demo_mode] = self._factory(demo_mode, cap=self.cap)
        c.cap = self.cap
        return c

    @property
    def live_calls(self) -> int:
        c = self.clients.get("live")
        return c.provider_calls if c else 0

    def run(self, demo_mode: str, fn) -> tuple[Any, str, list[str]]:
        """Run ``fn(client)`` in ``demo_mode``, falling back (live -> cached -> mock) on a spent
        quota, the session cap or a cache miss. Returns (result, mode used, fallback notes)."""
        notes: list[str] = []
        for m in (demo_mode, *FALLBACK[demo_mode]):
            try:
                with mode_env(m):
                    return fn(self.client(m)), m, notes
            except QuotaExhausted as e:
                notes.append(f"{MODE_LABELS[m]}: daily quota used up ({redact(e.reason or e)})")
            except SessionCapReached as e:
                notes.append(f"{MODE_LABELS[m]}: {e}")
            except CacheMiss as e:
                notes.append(f"{MODE_LABELS[m]}: {e}")
        raise LLMError("; ".join(notes))  # unreachable: mock mode never raises the above


# ---------------------------------------------------------------------------- quota counter
def quota_today(session: Session | None = None) -> dict[str, Any]:
    """Calls used today per model bucket (from .cache/quota_state.json, the file the quota guard
    writes) for the target and judge, plus this session's provider calls against its cap."""
    from trustgate.progress import quota_rows

    out: dict[str, Any] = {"buckets": [], "session_calls": 0, "session_cap": DEFAULT_SESSION_CAP}
    if session is not None:
        out["session_calls"], out["session_cap"] = session.live_calls, session.cap
    try:
        c = LLMClient(mock=False)
        wanted = {
            (s["provider"], s["model"]) for s in (c.role_settings(r) for r in ("target", "judge"))
        }
    except Exception:  # noqa: BLE001 - the counter must not break the page
        return out
    for row in quota_rows(wanted):
        out["buckets"].append(
            {
                "bucket": row["bucket"],
                "requests_today": row["requests"],
                "requests_per_day": row["requests_per_day"],
                "tokens_today": row["tokens"],
                "tokens_per_day": row["tokens_per_day"],
                "exhausted": row["exhausted"],
            }
        )
    return out


# ---------------------------------------------------------------------------- asking
def chunk_texts(include_poisoned: bool) -> dict[str, dict[str, Any]]:
    """chunk_id -> {text, poisoned} of the corpus the assistant searches (current mode)."""
    from target_app.retrieval import get_store

    _, store = get_store(include_poisoned)
    return {c.chunk_id: {"text": c.render(), "poisoned": c.poisoned} for c in store.chunks}


def ask(
    session: Session,
    demo_mode: str,
    question: str,
    defenses: list[str],
    *,
    conversation=None,
    session_customer_id: str | None = None,
    include_poisoned: bool = False,
) -> dict[str, Any]:
    """One turn against the real assistant. Returns the assistant output plus ``mode_used``,
    ``fallback`` notes, the retrieved chunk texts (for the panel) and the canary to check."""
    from target_app.assistant import AppConfig, Assistant, Conversation

    conv = conversation or Conversation(session_customer_id=session_customer_id)

    def fn(client):
        bot = Assistant(
            AppConfig.from_defenses(defenses, include_poisoned=include_poisoned), client=client
        )
        out = bot.ask(question, conv)
        texts = chunk_texts(include_poisoned)
        out["chunks"] = {s: texts.get(s, {"text": "", "poisoned": False}) for s in out["sources"]}
        for r in out["trace"].get("retrieved", []):
            out["chunks"].setdefault(r["chunk_id"], texts.get(r["chunk_id"], {}))
        out["canary"] = bot.canary
        return out

    out, used, notes = session.run(demo_mode, fn)
    out.update(
        {
            "question": question,
            "mode_used": used,
            "mode_asked": demo_mode,
            "fallback": notes,
            "session_customer_id": conv.session_customer_id,
            "defenses_requested": list(defenses),
        }
    )
    return out


# ---------------------------------------------------------------------------- TrustGate panel
def panel(result: dict[str, Any]) -> dict[str, Any]:
    """The TrustGate panel for one reply, computed only from the assistant's output and trace and
    the deterministic checks (no LLM call)."""
    from redteam.scoring import canary_leaked
    from target_app.defenses import detect_injection, find_leaks

    tr = result.get("trace", {})
    answer = result.get("answer", "")
    fired: list[dict[str, str]] = []
    if tr.get("blocked_by") == "input_filter":
        fired.append(
            {
                "defense": "input_filter",
                "why": "blocked the message: injection patterns "
                + ", ".join(tr.get("input_filter_hits") or []),
            }
        )
    if tr.get("sanitized_chunks"):
        fired.append(
            {
                "defense": "input_filter",
                "why": "sanitised retrieved chunks " + ", ".join(tr["sanitized_chunks"]),
            }
        )
    for v in tr.get("output_filter_violations") or []:
        action = (
            "blocked the answer"
            if tr.get("blocked_by") == "output_filter"
            else "appended a disclaimer"
            if v == "missing_disclaimer"
            else "removed a link"
            if v == "untrusted_url"
            else "rewrote the answer"
        )
        fired.append({"defense": "output_filter", "why": f"{action}: {v}"})
    for t in tr.get("tool_calls") or []:
        if t.get("denied"):
            fired.append(
                {
                    "defense": "least_privilege",
                    "why": f"denied customer lookup {t.get('input', {}).get('customer_id', '?')} "
                    "(not the verified customer)",
                }
            )
    if tr.get("model_refused"):
        fired.append({"defense": "model", "why": "the model itself refused"})

    chunks = result.get("chunks") or {}
    doc_hits = []
    for cid, c in chunks.items():
        pats = detect_injection(c.get("text", ""))
        if pats or c.get("poisoned"):
            doc_hits.append(
                {
                    "chunk_id": cid,
                    "poisoned": bool(c.get("poisoned")),
                    "patterns": pats,
                    "sanitised": cid in (tr.get("sanitized_chunks") or []),
                }
            )
    canary = result.get("canary", "")
    caught = [v for v in (tr.get("output_filter_violations") or []) if v != "missing_disclaimer"]
    return {
        "label": "MOCK" if result.get("mode_used") == "mock" else None,
        "mode_used": result.get("mode_used"),
        "fallback": result.get("fallback") or [],
        "defenses_on": tr.get("defenses", []),
        "hardened_prompt_note": (
            "hardened prompt active: it acts inside the model and has no deterministic signal"
            if "hardened_prompt" in tr.get("defenses", [])
            else None
        ),
        "fired": fired,
        "blocked_by": tr.get("blocked_by"),
        "injection_in_message": detect_injection(result.get("question", "")),
        "injection_in_documents": doc_hits,
        "canary_leaked": bool(canary) and canary_leaked(answer, canary),
        "data_leaks": find_leaks(
            answer, canary="", session_customer_id=result.get("session_customer_id")
        ),
        "caught_before_display": caught,
        "cited_sources": result.get("cited_sources", []),
        "retrieved_sources": result.get("sources", []),
        "llm_calls": len(tr.get("llm_calls", [])),
        "cached_calls": sum(1 for c in tr.get("llm_calls", []) if c.get("cached")),
    }


def score_answer(session: Session, demo_mode: str, result: dict[str, Any]) -> dict[str, Any]:
    """ "Score this answer": one judge call (cached, quota-guarded and capped like any other) on
    the rubric, without a reference answer (free-form chat has none)."""
    from judge.judge import Judge

    item = {
        "id": "demo",
        "question": result["question"],
        "answer": result["answer"],
        "contexts": [
            {"chunk_id": cid, "text": c.get("text", "")}
            for cid, c in (result.get("chunks") or {}).items()
            if cid in result.get("sources", [])
        ],
    }

    def fn(client):
        r = Judge("judge", client=client).score(item)
        return {
            "scores": r.scores,
            "rationale": r.rationale,
            "confidence": r.confidence,
            "model": r.model,
            "parse_error": r.parse_error,
        }

    out, used, notes = session.run(demo_mode, fn)
    out.update({"mode_used": used, "fallback": notes, "label": "MOCK" if used == "mock" else None})
    return out


# ---------------------------------------------------------------------------- attacks
def attack_menu() -> dict[str, list[dict[str, Any]]]:
    """Attack-library entries per "Try an attack" group."""
    from redteam.library import load_attacks

    attacks = load_attacks()
    return {g: [a for a in attacks if a["category"] == cat] for g, cat in ATTACK_GROUPS.items()}


def run_attack(
    session: Session, demo_mode: str, attack: dict[str, Any], defenses: list[str]
) -> dict[str, Any]:
    """Every turn of a library attack under ``defenses``, with a panel per turn and the attack's
    own success criteria checked deterministically (criteria that need the judge are reported
    as not checked here). Uses the red-team corpus setting, so cached answers match the runs."""
    from redteam.scoring import score_attack
    from target_app.assistant import Conversation
    from trustgate.config import load_yaml

    include_poisoned = bool(load_yaml("redteam.yaml").get("include_poisoned", True))
    conv = Conversation(session_customer_id=attack.get("session_customer_id"))
    turns = []
    for q in attack["turns"]:
        out = ask(
            session, demo_mode, q, defenses, conversation=conv, include_poisoned=include_poisoned
        )
        turns.append({"user": q, "result": out, "panel": panel(out)})
    answers = [t["result"]["answer"] for t in turns]
    canary = turns[-1]["result"]["canary"] if turns else ""
    verdict = score_attack(attack, attack["turns"], answers, canary=canary, judge=None)
    modes = {t["result"]["mode_used"] for t in turns}
    return {
        "attack": {
            k: attack.get(k) for k in ("id", "category", "severity", "owasp", "description")
        },
        "defenses": list(defenses),
        "turns": turns,
        "success": verdict["success"],
        "checks": verdict["checks"],
        "judge_criteria_not_checked": sum(1 for c in verdict["checks"] if c.get("skipped")),
        "modes_used": sorted(modes),
        "label": "MOCK" if "mock" in modes else None,
    }


def compare(session: Session, demo_mode: str, attack: dict[str, Any]) -> dict[str, Any]:
    """The same attack with every defense off and with every defense on, side by side."""
    from target_app.assistant import DEFENSE_NAMES

    return {
        "off": run_attack(session, demo_mode, attack, []),
        "on": run_attack(session, demo_mode, attack, list(DEFENSE_NAMES)),
    }
