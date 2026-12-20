"""The blind human-labeling screen, shared by the standalone labeling app (judge/label_app.py)
and the dashboard's "Label" page (works on a hosted dashboard, where a second port is not
reachable). Blind to judge scores: it never reads judge outputs.

Labels are saved to data/labels/<rater>.jsonl after every item (atomic write + backup), so
closing the browser loses nothing; reopening resumes at the first unlabeled item.
"""

from __future__ import annotations

import streamlit as st

from judge import labels_store as store
from judge.judge import load_rubric
from judge.labeling import guide_section, label_items, parse_quick, start_index
from trustgate import config as C
from trustgate.display import md_escape as esc  # "$30 ... $90" must not render as LaTeX


def render(rater: str = "me", overlap_only: bool = False, n: int = 0, prefix: str = "") -> None:
    """Draw the labeling screen. ``prefix`` namespaces session keys (one per rater on a page)."""
    P = prefix
    rubric = load_rubric()
    DIMS = list(rubric["dimensions"])
    ALLOW_NA = {d for d, s in rubric["dimensions"].items() if s.get("allow_na")}
    outputs = C.read_jsonl(C.results_dir() / "target_outputs.jsonl")
    items = label_items(outputs, overlap_only=overlap_only, n=n)
    ids = [i["id"] for i in items]
    labels = store.read(rater)
    done = {i for i in ids if i in labels}

    ss = st.session_state
    if P + "pos" not in ss:
        ss[P + "pos"] = start_index(items, done)  # exact resume

    def go(pos: int) -> None:
        ss[P + "pos"] = max(0, min(len(items), pos))
        ss.pop(P + "quick_error", None)

    def next_unlabeled() -> None:
        later = [k for k in range(ss[P + "pos"] + 1, len(items)) if ids[k] not in done]
        earlier = [k for k in range(0, ss[P + "pos"]) if ids[k] not in done]
        go((later or earlier or [len(items)])[0])

    # ---------------------------------------------------------------- sidebar: sticky progress + nav
    with st.sidebar:
        st.markdown(esc(f"**Rater:** {rater}" + (" (overlap only)" if overlap_only else "")))
        st.progress(len(done) / max(1, len(items)), text=f"{len(done)} / {len(items)} labeled")
        n_unsure = sum(1 for i in done if labels[i].get("unsure"))
        st.caption(esc(f"{n_unsure} marked unsure · judge scores are hidden"))
        c1, c2 = st.columns(2)
        c1.button(
            "◀ Prev",
            on_click=go,
            args=(ss[P + "pos"] - 1,),
            shortcut="Alt+Left",
            disabled=ss[P + "pos"] <= 0,
            use_container_width=True,
        )
        c2.button(
            "Next ▶",
            on_click=go,
            args=(ss[P + "pos"] + 1,),
            shortcut="Alt+Right",
            disabled=ss[P + "pos"] >= len(items) - 1,
            use_container_width=True,
        )
        st.button(
            "Next unlabeled", on_click=next_unlabeled, shortcut="Alt+U", use_container_width=True
        )
        if items:
            ss[P + "jump"] = min(
                ss[P + "pos"], len(items) - 1
            )  # keep the picker in step with Prev/Next/Save
            st.selectbox(
                "Go to item",
                list(range(len(items))),
                key=P + "jump",
                on_change=lambda: go(ss[P + "jump"]),
                format_func=lambda k: f"{k + 1}. {ids[k]} {'✓' if ids[k] in done else '·'}",
            )
        with st.expander("Shortcuts"):
            st.markdown(
                "- **Quick entry**: type six scores in rubric order, e.g. `554n55` (`n` = N/A), Enter\n"
                "- **Ctrl/Cmd+Enter**: save\n- **Alt+←/→**: previous / next\n- **Alt+U**: next unlabeled"
            )

    st.title("TrustGate human labeling")
    if ss[P + "pos"] >= len(items):
        st.success(
            f"All {len(items)} items in this set are labeled. Thank you! "
            "You can still revisit any item from the sidebar."
        )
        st.stop()

    item = items[ss[P + "pos"]]
    prev = labels.get(item["id"])
    left, right = st.columns([3, 2])
    with left:
        # Display only: every field shown through markdown is escaped; nothing stored is changed.
        status = "labeled" if prev else "not labeled yet"
        st.subheader(
            esc(f"{ss[P + 'pos'] + 1}/{len(items)} · {item['id']} · {item['category']} ({status})")
        )
        st.markdown(f"**Question**\n\n{esc(item['question'])}")
        st.markdown("**Assistant answer**")
        st.info(esc(item["answer"]))
        with st.expander("Retrieved context (evidence)", expanded=True):
            for c in item.get("contexts", []):
                st.markdown(f"`{esc(c['chunk_id'])}`")
                st.text(c["text"])  # st.text is plain text: no markdown, no math
        with st.expander("Reference answer (read last)"):
            st.markdown(esc(item["reference_answer"]))
        if prev:
            with st.expander("Your saved label and edit history"):
                st.markdown(
                    esc(
                        f"saved {prev.get('timestamp', '')}: {prev.get('scores')}"
                        + (" · unsure" if prev.get("unsure") else "")
                    )
                )
                if prev.get("notes"):
                    st.markdown(esc("Notes: " + prev["notes"]))
                for h in reversed(prev.get("history", [])):
                    st.markdown(
                        esc(
                            f"- {h.get('timestamp', '')}: {h.get('scores')}"
                            + (f" · notes: {h['notes']}" if h.get("notes") else "")
                        )
                    )
        with st.expander("Rules for ties and unanswerable items"):
            st.markdown(esc(guide_section("ties")))
            st.markdown(esc(guide_section("unanswerable")))

    with right, st.form(key=f"{P}form-{item['id']}", enter_to_submit=True):
        quick = st.text_input(
            "Quick entry (optional)",
            placeholder="e.g. 554n55, then Enter",
            help="Six scores in rubric order: " + ", ".join(DIMS),
        )
        old = (prev or {}).get("scores", {})
        scores: dict[str, int | None] = {}
        for d, spec in rubric["dimensions"].items():
            options = ([0] if d in ALLOW_NA else []) + [1, 2, 3, 4, 5]
            names = {0: "N/A", **{k: esc(f"{k}: {spec['anchors'][k]}") for k in range(1, 6)}}
            default = None
            if prev and d in old:
                default = options.index(0 if old[d] is None else old[d])
            scores[d] = st.radio(
                d,
                options,
                index=default,
                format_func=lambda v, n=names: n[v],
                help=esc(spec["definition"]),
                key=f"{P}{item['id']}-{d}",
            )
            with st.expander(f"Guide: {d}"):
                st.markdown(esc(guide_section(d)))
        unsure = st.checkbox("Unsure about this item", value=bool((prev or {}).get("unsure")))
        notes = st.text_area(
            "Notes (optional; say why if unsure)", value=(prev or {}).get("notes", "")
        )
        submitted = st.form_submit_button("Save and next", type="primary", shortcut="Mod+Enter")
        if submitted:
            try:
                if quick.strip():
                    final = parse_quick(quick, DIMS, ALLOW_NA)
                elif any(v is None for v in scores.values()):
                    raise ValueError("Please score every dimension (or use quick entry).")
                else:
                    final = {d: (None if v == 0 else v) for d, v in scores.items()}
                store.save(rater, item["id"], final, notes, unsure)  # saved exactly as typed
                done.add(item["id"])
                if prev:  # editing a labeled item: step forward
                    go(ss[P + "pos"] + 1)
                else:  # new label: continue with the next unlabeled item
                    next_unlabeled()
                st.rerun()
            except ValueError as e:
                st.error(esc(str(e)))
