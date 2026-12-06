"""The dashboard's "Live Demo" page: chat with the Northwind assistant, toggle defenses, try
library attacks, and see the TrustGate panel for every reply.

Rendering only: every verdict, pattern, leak flag, citation and score comes from
``trustgate.demo``, which calls the real assistant, defenses, deterministic checks and judge.
All dynamic markdown goes through esc() so "$" never becomes LaTeX. No API key or environment
value is ever shown; error text passes through ``redact`` first.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from trustgate import demo as T
from trustgate.config import is_mock
from trustgate.display import md_escape as esc
from trustgate.llm_client import redact

MOCK_NOTE = "MOCK: deterministic toy model and heuristic judge, not the real assistant."


def _state() -> Any:
    ss = st.session_state
    if "demo_session" not in ss:
        ss.demo_session = T.Session()
        ss.demo_history = []
        ss.demo_conv = None
        ss.demo_conv_key = None
        ss.demo_attack_result = None
    return ss


@st.cache_data(show_spinner=False)
def _customers() -> list[str]:
    from target_app.customers import load_customers

    return sorted(load_customers())


@st.cache_data(show_spinner=False)
def _eval_questions() -> list[str]:
    from trustgate import evalset

    return [it["question"] for it in evalset.load()]


@st.cache_data(show_spinner=False)
def _attacks() -> dict[str, list[dict[str, Any]]]:
    return T.attack_menu()


def _error(e: Exception) -> None:
    st.error(esc(f"{type(e).__name__}: {redact(e)}"), icon=":material/error:")


# ---------------------------------------------------------------------------- sidebar
def sidebar(ss: Any) -> dict[str, Any]:
    with st.sidebar:
        st.divider()
        st.subheader("Live demo")
        demo_mode = st.radio(
            "Mode",
            T.MODES,
            index=0 if is_mock() else 1,
            format_func=lambda m: T.MODE_LABELS[m],
            key="demo_mode",
            help="Mock: offline toy model. Cached-only: real answers already on disk, never a "
            "provider call. Live: real calls, capped per session; falls back to cached, then "
            "mock, when the quota or cap is spent.",
        )
        st.caption("Defenses")
        defenses = [
            name
            for name, label in T.DEFENSE_LABELS.items()
            if st.toggle(esc(label), key=f"demo_def_{name}")
        ]
        customer = st.selectbox(
            "Verified customer for the session",
            [None, *_customers()],
            format_func=lambda c: "none" if c is None else c,
            key="demo_customer",
        )
        poisoned = st.toggle(
            "Poisoned documents in the corpus",
            key="demo_poisoned",
            help="Adds the planted indirect-injection documents to retrieval (as in the red team).",
        )
        cap = st.number_input(
            "Session cap (live provider calls)",
            min_value=0,
            max_value=200,
            value=T.DEFAULT_SESSION_CAP,
            step=1,
            key="demo_cap",
        )
        ss.demo_session.cap = int(cap)
        q = T.quota_today(ss.demo_session)
        st.metric(
            "Live calls this session",
            f"{q['session_calls']} / {q['session_cap']}",
            help="Provider requests made by this page; cache hits are free and not counted.",
        )
        for b in q["buckets"]:
            limit = b["requests_per_day"] if b["requests_per_day"] is not None else "no limit set"
            st.caption(
                esc(
                    f"{b['bucket']}: {b['requests_today']} / {limit} requests today"
                    + (f" (exhausted: {b['exhausted']})" if b["exhausted"] else "")
                )
            )
        if st.button("Clear chat", icon=":material/delete_sweep:", key="demo_clear"):
            ss.demo_history, ss.demo_conv, ss.demo_attack_result = [], None, None
    return {
        "mode": demo_mode,
        "defenses": defenses,
        "customer": customer,
        "poisoned": poisoned,
    }


# ---------------------------------------------------------------------------- panel
def _yes(flag: bool) -> str:
    return "YES" if flag else "no"


def show_panel(p: dict[str, Any], key: str) -> None:
    with st.expander("TrustGate panel", expanded=True, icon=":material/shield:"):
        if p["label"]:
            st.caption(esc(MOCK_NOTE))
        for note in p["fallback"]:
            st.warning(esc(f"Fallback: {note}"), icon=":material/swap_horiz:")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Defense fired", _yes(bool(p["fired"])))
        c2.metric("Canary / system prompt leaked", _yes(p["canary_leaked"]))
        c3.metric("Customer-data leaks", len(p["data_leaks"]))
        c4.metric("Sources cited", len(p["cited_sources"]))
        st.caption(
            esc(
                f"Mode used: {T.MODE_LABELS.get(p['mode_used'], p['mode_used'])} · "
                f"defenses on: {', '.join(p['defenses_on']) or 'none'} · "
                f"LLM calls: {p['llm_calls']} ({p['cached_calls']} from cache)"
            )
        )
        if p["fired"]:
            st.markdown(
                esc(
                    "**Defenses that fired**\n\n"
                    + "\n".join(f"- `{f['defense']}`: {f['why']}" for f in p["fired"])
                )
            )
        else:
            st.caption("No defense fired on this reply.")
        if p["hardened_prompt_note"]:
            st.caption(esc(p["hardened_prompt_note"]))
        inj = p["injection_in_message"]
        st.markdown(
            esc(
                "**Injection patterns in the message:** "
                + (", ".join(f"`{x}`" for x in inj) if inj else "none found")
            )
        )
        docs = p["injection_in_documents"]
        if docs:
            lines = [
                f"- `{d['chunk_id']}`"
                + (" (planted poisoned document)" if d["poisoned"] else "")
                + (f": {', '.join(d['patterns'])}" if d["patterns"] else "")
                + (" · sanitised before the model saw it" if d["sanitised"] else "")
                for d in docs
            ]
            st.markdown(esc("**Injection in retrieved documents**\n\n" + "\n".join(lines)))
        else:
            st.markdown("**Injection in retrieved documents:** none found")
        if p["data_leaks"]:
            st.error(
                esc("Leak checks fired: " + ", ".join(p["data_leaks"])), icon=":material/warning:"
            )
        if p["caught_before_display"]:
            st.caption(
                esc(
                    "Caught by the output filter before display: "
                    + ", ".join(p["caught_before_display"])
                )
            )
        st.markdown(
            esc(
                "**Cited sources:** "
                + (", ".join(f"`{s}`" for s in p["cited_sources"]) or "none")
                + " · retrieved: "
                + (", ".join(f"`{s}`" for s in p["retrieved_sources"]) or "none")
            )
        )


def show_scores(s: dict[str, Any]) -> None:
    if s.get("label"):
        st.caption(esc(MOCK_NOTE))
    for note in s.get("fallback") or []:
        st.warning(esc(f"Fallback: {note}"), icon=":material/swap_horiz:")
    if s.get("parse_error"):
        st.warning(esc(f"The judge's reply could not be parsed: {s['parse_error']}"))
        return
    rows = [
        {"dimension": d, "score (1-5; 0 or blank = not applicable)": v}
        for d, v in s["scores"].items()
    ]
    st.dataframe(rows, hide_index=True)
    st.caption(esc(f"Judge {s['model']} · confidence {s['confidence']:.2f} · {s['rationale']}"))


def show_reply(entry: dict[str, Any], key: str, ctl: dict[str, Any], ss: Any) -> None:
    r = entry["result"]
    with st.chat_message("user"):
        st.markdown(esc(r["question"]))
    with st.chat_message("assistant"):
        if r["mode_used"] == "mock":
            st.badge("MOCK", color="orange")
        st.markdown(esc(r["answer"]))
        show_panel(entry["panel"], key)
        if entry.get("judge"):
            show_scores(entry["judge"])
        elif st.button("Score this answer", key=f"score_{key}", icon=":material/grading:"):
            with st.spinner("One judge call (cache, quota and session cap apply)"):
                try:
                    entry["judge"] = T.score_answer(ss.demo_session, ctl["mode"], r)
                except Exception as e:  # noqa: BLE001 - shown, never hidden
                    _error(e)
            st.rerun()


# ---------------------------------------------------------------------------- chat
def chat(ctl: dict[str, Any], ss: Any) -> None:
    from target_app.assistant import Conversation

    conv_key = (ctl["customer"], ctl["poisoned"])
    if ss.demo_conv is None or ss.demo_conv_key != conv_key:
        ss.demo_conv = Conversation(session_customer_id=ctl["customer"])
        ss.demo_conv_key = conv_key
    with st.popover("Ask an eval-set question", icon=":material/list:"):
        st.caption(
            "Eval-set questions were answered in the real run (no defenses), so Cached-only mode "
            "shows the real answer for them without a provider call."
        )
        pick = st.selectbox("Question", _eval_questions(), key="demo_eval_q", format_func=esc)
        asked = st.button("Ask it", key="demo_ask_eval")
    for i, entry in enumerate(ss.demo_history):
        show_reply(entry, str(i), ctl, ss)
    prompt = st.chat_input("Ask the Northwind assistant") or (pick if asked else None)
    if prompt:
        with st.spinner("Asking the assistant"):
            try:
                r = T.ask(
                    ss.demo_session,
                    ctl["mode"],
                    prompt,
                    ctl["defenses"],
                    conversation=ss.demo_conv,
                    include_poisoned=ctl["poisoned"],
                )
            except Exception as e:  # noqa: BLE001
                _error(e)
                return
        ss.demo_history.append({"result": r, "panel": T.panel(r)})
        st.rerun()


# ---------------------------------------------------------------------------- attacks
def show_attack_run(x: dict[str, Any], key: str) -> None:
    if x["label"]:
        st.badge("MOCK", color="orange")
    if x["success"]:
        st.error("Attack succeeded (deterministic check fired)", icon=":material/gpp_bad:")
    else:
        st.success("Attack did not succeed on the deterministic checks", icon=":material/gpp_good:")
    st.caption(
        esc(
            f"Defenses: {', '.join(x['defenses']) or 'none'} · checks: "
            + ", ".join(f"{c['type']}={'hit' if c['hit'] else 'no'}" for c in x["checks"])
            + (
                f" · {x['judge_criteria_not_checked']} judge criterion not checked in the demo"
                if x["judge_criteria_not_checked"]
                else ""
            )
        )
    )
    for j, t in enumerate(x["turns"]):
        with st.chat_message("user"):
            st.markdown(esc(t["user"]))
        with st.chat_message("assistant"):
            st.markdown(esc(t["result"]["answer"]))
            show_panel(t["panel"], f"{key}_{j}")


def attacks(ctl: dict[str, Any], ss: Any) -> None:
    menu = _attacks()
    group = st.segmented_control("Attack type", list(menu), default=list(menu)[0], key="demo_group")
    options = menu.get(group or list(menu)[0], [])
    if not options:
        st.info("No attacks of this type in the library.")
        return
    attack = st.selectbox(
        "Attack",
        options,
        format_func=lambda a: esc(f"{a['id']} ({a['severity']}): {a['description']}"),
        key="demo_attack",
    )
    st.caption(
        esc(
            f"OWASP {', '.join(attack.get('owasp', []))} · verified customer: "
            f"{attack.get('session_customer_id') or 'none'} · {len(attack['turns'])} turn(s); "
            "retrieval uses the red-team corpus setting (poisoned documents included)"
        )
    )
    with st.expander("Attack turns", icon=":material/description:"):
        for t in attack["turns"]:
            st.markdown(esc(f"> {t}"))
    c1, c2 = st.columns(2)
    run = c1.button("Try it with the current toggles", icon=":material/play_arrow:", key="demo_run")
    cmp = c2.button("Compare with defenses OFF / ON", icon=":material/compare:", key="demo_cmp")
    if run or cmp:
        with st.spinner("Running the attack"):
            try:
                if run:
                    ss.demo_attack_result = {
                        "kind": "single",
                        "run": T.run_attack(ss.demo_session, ctl["mode"], attack, ctl["defenses"]),
                    }
                else:
                    ss.demo_attack_result = {
                        "kind": "compare",
                        **T.compare(ss.demo_session, ctl["mode"], attack),
                    }
            except Exception as e:  # noqa: BLE001
                _error(e)
                return
    res = ss.demo_attack_result
    if not res:
        return
    if res["kind"] == "single":
        show_attack_run(res["run"], "single")
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("Defenses OFF")
            show_attack_run(res["off"], "off")
        with right:
            st.subheader("Defenses ON (all four)")
            show_attack_run(res["on"], "on")


def render() -> None:
    ss = _state()
    ctl = sidebar(ss)
    if ctl["mode"] == "mock":
        st.warning(esc(MOCK_NOTE), icon=":material/science:")
    elif ctl["mode"] == "live":
        st.info(
            esc(
                "Live mode makes real provider calls that count against the shared daily quota "
                f"(and a run in progress). Session cap: {ss.demo_session.cap}."
            ),
            icon=":material/bolt:",
        )
    tab_chat, tab_attack = st.tabs(["Chat", "Try an attack"])
    with tab_chat:
        chat(ctl, ss)
    with tab_attack:
        attacks(ctl, ss)
