"""Streamlit labeling app. Blind to judge scores: it never reads judge outputs.

Run:  python -m trustgate label --rater me
      python -m trustgate label --rater second --overlap-only
 (or) python -m streamlit run judge/label_app.py -- --rater me [--overlap-only]

Labels are saved to data/labels/<rater>.jsonl after every item (atomic write + backup), so
closing the browser loses nothing; reopening resumes at the first unlabeled item.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Streamlit puts this file's folder first on sys.path, which would make e.g. judge/judge.py shadow
# the ``judge`` package. Import from the repo root instead.
_ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(_ROOT)] + [
    p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent
]

import streamlit as st

from judge.label_ui import render

parser = argparse.ArgumentParser()
parser.add_argument("--rater", default="me")
parser.add_argument(
    "--overlap-only",
    "--second",
    dest="overlap_only",
    action="store_true",
    help="Only the overlap items (for the second rater).",
)
parser.add_argument("--n", type=int, default=0, help="Sample size (default: judge.yaml).")
opts = parser.parse_args(sys.argv[1:])

st.set_page_config(page_title="TrustGate labeling", layout="wide")

from dashboard.auth import require_login  # noqa: E402 - after set_page_config

require_login()
render(opts.rater, overlap_only=opts.overlap_only, n=opts.n)
