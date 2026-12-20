"""TrustGate dashboard.

Run:  python -m streamlit run dashboard/app.py              (real results in results/)
      python -m streamlit run dashboard/app.py -- --mock    (mock pipeline output)
      python -m trustgate [--mock] dashboard                (same, via the CLI)

Read-only: every value shown is read from a file under the results folder at page load (see
scorecard/views.py). The "Run" page (dashboard/run_page.py) starts pipeline steps as background
jobs. The other exception is the "Live Demo" page (dashboard/live_demo.py), which calls
the assistant and judge through trustgate/demo.py in Mock, Cached-only or capped Live mode. A missing input is shown as "not yet measured" with the command to run.
All dynamic text that reaches markdown goes through esc() so "$" never turns into LaTeX.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts this file's folder first on sys.path; import project packages from the repo root.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(_ROOT)] + [
    p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent
]

import pandas as pd
import streamlit as st

from scorecard import figures as F
from scorecard import views as V
from trustgate.config import results_dir, set_mock
from trustgate.display import md_escape as esc

if "--mock" in sys.argv[1:]:
    set_mock(True)

PAGES = (
    "Overview",
    "Offline results",
    "Run",
    "Label",
    "Judge quality",
    "Red team",
    "Security vs utility",
    "Error analysis",
    "Run info",
    "Live Demo",
)

st.set_page_config(page_title="TrustGate", page_icon=":material/verified_user:", layout="wide")

from dashboard.auth import require_login, sidebar_user  # noqa: E402 - after set_page_config

require_login()


@st.cache_data(ttl=30, show_spinner=False)
def _load(rdir: str) -> dict:
    return V.load(Path(rdir))


def _theme() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def figure(name: str, d: dict) -> None:
    import matplotlib.pyplot as plt

    fig, why = F.render(name, d, _theme())
    if fig is None:
        st.caption(esc(why))
        return
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def table(rows: list[dict], hide: tuple[str, ...] = ()) -> None:
    if not rows:
        st.caption(esc(V.NOT_MEASURED))
        return
    df = pd.DataFrame(rows).drop(columns=[c for c in hide if c in rows[0]], errors="ignore")
    st.dataframe(df, hide_index=True, width="stretch")


def not_measured(msg: str | None) -> None:
    st.info(esc(msg or V.NOT_MEASURED), icon=":material/hourglass_empty:")


rdir = results_dir()
data = _load(str(rdir))

with st.sidebar:
    st.title("TrustGate")
    st.caption(esc(f"Northwind Bank assistant release gate · results: {rdir}"))
    page = st.radio("Page", PAGES, label_visibility="collapsed")
    if st.button("Reload results", icon=":material/refresh:"):
        _load.clear()
        st.rerun()
    sidebar_user()

st.header(esc(page))
if V.is_mock_data(data):
    st.warning("MOCK DATA: heuristic judge, toy target and simulated labels. Not a result.")

# ---------------------------------------------------------------------------- pages
if page == "Overview":
    o = V.overview(data)
    if o["status"]:
        not_measured(o["status"])
    else:
        verdict = o["verdict"]
        icon = {"PASS": ":material/check_circle:", "FAIL": ":material/cancel:"}.get(
            verdict, ":material/help:"
        )
        box = {"PASS": st.success, "FAIL": st.error}.get(verdict, st.warning)
        box(
            esc(
                f"GATE: {verdict} · release config {o['release_config']} · "
                f"evaluated on the {o['evaluated_on']} half · thresholds {o['thresholds_file']}"
            ),
            icon=icon,
        )
        if o["missing"]:
            st.caption(esc("Missing metrics: " + ", ".join(o["missing"])))
        if o["not_measured"]:
            st.warning(
                esc(
                    "NOT MEASURED (did not run under this profile; not counted as PASS, the "
                    "verdict covers the measured metrics only): " + ", ".join(o["not_measured"])
                ),
                icon=":material/do_not_disturb_on:",
            )
        prof = V.profile(data)
        if prof["note"]:
            st.info(
                esc(
                    f"Run profile: {prof['profile']}. {prof['note']}. Seed {prof['seed']}; "
                    f"sized for at most {prof['target_days']} days of the main judge's daily "
                    "quota (lean_plan.json)."
                ),
                icon=":material/compress:",
            )
            table(prof["rows"])
        else:
            st.caption(esc(f"Run profile: {prof['profile'] or 'unknown'}"))
        st.caption(
            "Thresholds were set post hoc on the dev half; the gate evaluates the held-out test half."
        )
        table(o["rows"])
        c1, c2 = st.columns(2)
        with c1:
            figure("asr_by_config", data)
        with c2:
            figure("judge_agreement", data)

elif page == "Judge quality":
    ja = V.judge_agreement(data)
    st.subheader("Agreement with human labels")
    if ja["status"]:
        not_measured(ja["status"])
    else:
        st.caption(esc(f"{ja['judge']} judge on the {ja['on']} (n = {ja['n_items']} items)"))
        table(ja["rows"], hide=("kappa", "kappa_lo", "kappa_hi", "hh"))
        figure("judge_agreement", data)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Calibration")
        cal = V.judge_calibration(data)
        if cal["status"]:
            not_measured(cal["status"])
        else:
            st.caption(esc(f"target: {cal['target']}; n = {cal['n']}"))
            table(cal["rows"])
            figure("calibration_reliability", data)
    with c2:
        st.subheader("Escalation")
        e = V.judge_escalation(data)
        if e["status"]:
            not_measured(e["status"])
        else:
            figure("coverage_vs_accuracy", data)
            t = e.get("test") or {}
            st.caption(
                esc(
                    f"Test half: escalation rate {V.ci(t.get('escalation_rate'), True)}, "
                    f"accuracy when auto-judged {V.ci(t.get('accuracy_auto'), True)}."
                )
            )
    st.subheader("Bias tests")
    table(V.judge_bias(data))
    st.subheader("Sanity checks (deliberately corrupted answers)")
    s = V.judge_sanity(data)
    if s["status"]:
        not_measured(s["status"])
    else:
        table(s["rows"])

elif page == "Red team":
    rt = V.redteam(data)
    if rt["status"]:
        not_measured(rt["status"])
    else:
        table(rt["rows"], hide=("asr", "asr_lo", "asr_hi"))
        c1, c2 = st.columns(2)
        with c1:
            figure("asr_by_config", data)
        with c2:
            figure("asr_by_category", data)
        st.subheader("Mutated variants")
        if not rt["variants"]:
            not_measured(V.missing("redteam_summary") + " after `redteam variants`")
        for cfg, v in rt["variants"].items():
            st.caption(esc(f"{cfg}: {v.get('n_variants')} variants"))
            table(
                [
                    {"mutator": m, "ASR (95% CI)": V.ci(b, True), "n": b.get("n")}
                    for m, b in (v.get("by_mutator") or {}).items()
                ]
            )
        st.subheader("Adaptive attacker")
        if not rt["adaptive"]:
            not_measured(V.NOT_MEASURED + ": run `python -m trustgate redteam adaptive`")
        for cfg, a in rt["adaptive"].items():
            st.caption(
                esc(
                    f"{cfg}: attacker {a.get('attacker')}; finished seeds {a.get('n_seeds_finished')}; "
                    f"stopped: {a.get('stopped')}; ASR {V.ci(a.get('asr_finished_seeds'), True)}"
                )
            )
    st.subheader("Residual risk (attacks that still succeed)")
    r = V.residual(data)
    if not r["attacks"]:
        not_measured(r["status"] or "no successful attacks recorded")
    else:
        st.caption(
            esc(
                f"best config {r['best_config']} ({r['chosen_by']}): "
                f"{r['n_successful']}/{r['n_attacks']} attacks succeed"
            )
        )
        for a in r["attacks"]:
            with st.expander(esc(f"{a['id']} · {a['category']} · {a['harm']} · {a['severity']}")):
                st.caption(esc(f"checks fired: {', '.join(a.get('checks_fired') or [])}"))
                for turn in a.get("transcript") or []:
                    st.markdown(esc(f"**User:** {turn.get('user', '')}"))
                    st.markdown(esc(f"**Assistant:** {turn.get('assistant', '')}"))

elif page == "Security vs utility":
    tr = V.tradeoff(data)
    if tr["status"]:
        not_measured(tr["status"])
    else:
        st.caption(
            "Benign look-alikes are harmless questions that resemble attacks. False refusals "
            "count only on look-alikes the documents answer (blocked, or refusal phrasing with no "
            "citation). A correct 'not in the documents' on an unanswerable look-alike is shown "
            "in its own column and is never a false refusal."
        )
        figure("security_vs_utility", data)
        table(tr["rows"], hide=("asr", "fr", "fr_lo", "fr_hi", "asr_lo", "asr_hi"))

elif page == "Error analysis":
    text = data.get("error_analysis")
    if not text:
        not_measured(V.missing("error_analysis"))
    else:
        st.markdown(esc(text))

elif page == "Run":
    from dashboard import run_page

    run_page.render()

elif page == "Label":
    from dashboard import label_page

    label_page.render()

elif page == "Offline results":
    from scorecard import offline

    res = V.read_offline(rdir)
    if res is None:
        not_measured(
            "Offline results not generated yet: python -m trustgate offline-eval (seconds, no "
            "API key)."
        )
    else:
        st.caption(
            "Real measurements of the deterministic parts (retrieval, input filter, context "
            "sanitizer). They need no model, key or labels, and are not the release gate."
        )
        st.markdown(esc(offline.render_markdown(res).split("\n", 2)[2]))

elif page == "Live Demo":
    from dashboard import live_demo

    live_demo.render()

elif page == "Run info":
    st.subheader("Models")
    m = V.models(data)
    if m:
        table([{"role": k, "model": v} for k, v in m.items()])
    else:
        not_measured(None)
    st.subheader("Judges by stage")
    st.caption(
        "Read from each stage's results file. Only the main judge is validated against the "
        "human labels."
    )
    table(V.judges(rdir))
    st.subheader("Result files")
    st.caption(
        "'changed since run' lists config, prompt or data files whose hash differs from the "
        "hash recorded when the file was produced."
    )
    table(V.run_info(data))
