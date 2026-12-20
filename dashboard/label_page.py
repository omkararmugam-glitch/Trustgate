"""The dashboard's "Label" page: blind human labeling inside the dashboard.

The standalone labeling app (``trustgate label``) runs on a second port, which a hosted
dashboard such as Streamlit Community Cloud cannot expose. This page draws the same screen
(judge/label_ui.py) in the dashboard itself, so labeling works wherever the dashboard runs.
Labels go to data/labels/<rater>.jsonl as with the standalone app; save them off a hosted
dashboard with the Run page's "Save progress" button.
"""

from __future__ import annotations

import streamlit as st

from judge import labels_store as store
from judge.label_ui import render as render_labels
from trustgate import config as C
from trustgate.display import md_escape as esc


def render() -> None:
    if C.is_mock():
        st.info("Mock mode simulates the labels; there is nothing to label here.")
        return
    if not (C.results_dir() / "target_outputs.jsonl").exists():
        st.info(
            "Nothing to label yet: the assistant's answers appear here after the pipeline "
            "(Run page, step 3) has answered the eval set."
        )
        return
    cfg = store.labeling_cfg()
    me, second = cfg.get("primary_rater", "me"), cfg.get("second_rater", "second")
    who = st.radio(
        "Who is labeling?",
        (f"Main rater ({me})", f"Second rater ({second}, overlap items only)"),
        horizontal=True,
    )
    st.caption(
        "Stay blind: do not open the Judge quality, Error analysis or Live Demo pages until you "
        "have finished labeling. Every label is saved as you go."
    )
    rater, overlap = (second, True) if who.startswith("Second") else (me, False)
    st.caption(esc(f"Saving to data/labels/{rater}.jsonl"))
    render_labels(rater, overlap_only=overlap, prefix=f"lab_{rater}_")
