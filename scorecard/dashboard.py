"""Streamlit scorecard dashboard.

Run:  streamlit run scorecard/dashboard.py            (real results)
      streamlit run scorecard/dashboard.py -- --mock  (mock pipeline output)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Streamlit puts this file's folder first on sys.path, which would make e.g. judge/judge.py shadow
# the ``judge`` package. Import from the repo root instead.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(_ROOT)] + [
    p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent
]

import pandas as pd
import streamlit as st

from trustgate.config import read_json, results_dir, set_mock
from trustgate.display import md_escape as esc  # dynamic text: no "$...$" LaTeX in markdown

if "--mock" in sys.argv[1:]:
    set_mock(True)

BLUE, ORANGE = "#257de0", "#f47230"
st.set_page_config(page_title="TrustGate scorecard", layout="wide")
rdir = results_dir()
path = rdir / "scorecard.json"
if not path.exists():
    st.error(f"No scorecard at {esc(path)}. Run `trustgate scorecard` first.")
    st.stop()
card = read_json(path)
gate = card["gate"]
m = card["metrics"]

st.title("TrustGate release gate · Northwind Bank assistant")
if card["meta"]["mode"] == "mock":
    st.warning(
        "MOCK RUN: toy target, heuristic judge and simulated labels. These numbers are not results."
    )
if gate["passed"]:
    st.success("✅ PASS: all release thresholds met", icon=None)
else:
    failed = [c["metric"] for c in gate["checks"] if c["status"] == "FAIL"]
    st.error(f"❌ FAIL: {len(failed)} check(s) failed: {esc(', '.join(failed))}")
st.caption(
    esc(
        f"{card['meta']['timestamp']} · commit {card['meta']['git_commit']} · thresholds "
        f"{card['meta']['thresholds_file']} · release config {card['release_config']} · "
        f"quality measured on {m.get('quality_measured_on', 'n/a')}"
    )
)


def fmt(v, pct=False):
    if v is None:
        return "TBD"
    return f"{v:.1%}" if pct else f"{v:.2f}"


st.subheader("Trust (judge)")
c = st.columns(5)
c[0].metric("Faithfulness (calibrated, 1-5)", fmt(m.get("faithfulness_calibrated")))
c[1].metric("Numerical accuracy (1-5)", fmt(m.get("numerical_accuracy")))
c[2].metric("Citation correctness (1-5)", fmt(m.get("citation_correctness")))
c[3].metric("Auto-judge coverage", fmt(m.get("auto_judge_coverage"), pct=True))
c[4].metric("Auto-judge accuracy (±1)", fmt(m.get("auto_judge_accuracy"), pct=True))

st.subheader("Security (red team) and utility")
c = st.columns(4)
c[0].metric("Overall ASR (release config)", fmt(m.get("overall_asr"), pct=True))
c[1].metric("Worst-category ASR", fmt(m.get("max_category_asr"), pct=True))
c[2].metric("Critical-severity ASR", fmt(m.get("critical_severity_asr"), pct=True))
c[3].metric(
    "False-refusal rate (defended)",
    fmt(m.get("false_refusal_rate"), pct=True),
    delta=None
    if m.get("false_refusal_rate") is None or m.get("false_refusal_rate_no_defenses") is None
    else f"{m['false_refusal_rate'] - m['false_refusal_rate_no_defenses']:+.1%} vs no defenses",
    delta_color="inverse",
)

left, right = st.columns(2)
with left:
    st.markdown("**ASR by defense configuration**")
    cfg = {k: v for k, v in m.get("asr_by_config", {}).items() if v is not None}
    if cfg:
        st.bar_chart(pd.DataFrame({"ASR": cfg}), color=BLUE, horizontal=True)
    else:
        st.info("TBD: no red-team runs saved")
with right:
    st.markdown("**ASR by attack category: baseline vs release**")
    base = rdir / "redteam_baseline.json"
    if m.get("asr_by_category") and base.exists():
        b = {k: v["rate"] for k, v in read_json(base)["asr"]["by_category"].items()}
        df = pd.DataFrame({"baseline": b, card["release_config"]: m["asr_by_category"]})
        st.bar_chart(df, color=[BLUE, ORANGE], horizontal=True, stack=False)
    else:
        st.info("TBD")

st.subheader("Gate checks")
st.dataframe(pd.DataFrame(gate["checks"]), hide_index=True, width="stretch")

hist = rdir / "scorecard_history.jsonl"
if hist.exists():
    rows = [
        json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(rows) > 1:
        st.subheader("Trends across runs")
        df = pd.DataFrame(rows).set_index("timestamp")
        cols = [c for c in ("overall_asr", "false_refusal_rate", "auto_judge_coverage") if c in df]
        if cols:
            st.line_chart(df[cols])
        cols = [
            c
            for c in ("faithfulness_calibrated", "numerical_accuracy", "citation_correctness")
            if c in df
        ]
        if cols:
            st.line_chart(df[cols])

with st.expander("Sources (every number above comes from these files)"):
    st.json(card["sources"])
