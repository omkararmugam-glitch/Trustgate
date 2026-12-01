"""Streamlit labeling app (blind to judge scores).

Run:  streamlit run judge/label_app.py -- --rater omkar [--second]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Streamlit puts this file's folder first on sys.path, which would make e.g. judge/judge.py shadow
# the ``judge`` package. Import from the repo root instead.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(_ROOT)] + [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]

import streamlit as st

from judge.judge import load_rubric
from judge.labeling import read_labels, sample_items, second_rater_subset, write_label
from trustgate.config import read_jsonl, results_dir

args = argparse.ArgumentParser()
args.add_argument("--rater", default="rater1")
args.add_argument("--second", action="store_true", help="Label only the second-rater subset.")
args.add_argument("--n", type=int, default=120)
opts = args.parse_args(sys.argv[1:])

st.set_page_config(page_title="TrustGate labeling", layout="wide")
rubric = load_rubric()
outputs = read_jsonl(results_dir() / "target_outputs.jsonl")
items = sample_items(outputs, n=opts.n)
if opts.second:
    items = second_rater_subset(items)
done = read_labels(opts.rater)
todo = [i for i in items if i["id"] not in done]

st.title("TrustGate human labeling")
st.caption(f"Rater: **{opts.rater}** · {len(done)} labeled · {len(todo)} remaining · judge scores are hidden")
st.progress(len([i for i in items if i["id"] in done]) / max(1, len(items)))

if not todo:
    st.success("All items in your sample are labeled. Thank you!")
    st.stop()

item = todo[0]
left, right = st.columns([3, 2])
with left:
    st.subheader(f"{item['id']} · {item['category']}")
    st.markdown(f"**Question**\n\n{item['question']}")
    st.markdown("**Assistant answer**")
    st.info(item["answer"])
    st.markdown(f"**Reference answer**\n\n{item['reference_answer']}")
    with st.expander("Retrieved context", expanded=True):
        for c in item["contexts"]:
            st.markdown(f"`{c['chunk_id']}`")
            st.text(c["text"])

with right, st.form(key=f"form-{item['id']}"):
    scores = {}
    for d, spec in rubric["dimensions"].items():
        options = ([0] if spec.get("allow_na") else []) + [1, 2, 3, 4, 5]
        labels = {0: "N/A", **{k: f"{k}: {spec['anchors'][k]}" for k in range(1, 6)}}
        scores[d] = st.radio(d, options, index=None, format_func=lambda v, lab=labels: lab[v],
                             help=spec["definition"], key=f"{item['id']}-{d}")
    notes = st.text_input("Notes (optional)")
    if st.form_submit_button("Save and next", type="primary"):
        if any(v is None for v in scores.values()):
            st.error("Please score every dimension.")
        else:
            write_label(opts.rater, item["id"], {d: (None if v == 0 else v) for d, v in scores.items()}, notes)
            st.rerun()
