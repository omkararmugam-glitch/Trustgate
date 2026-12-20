"""Part B: label store, migration, import/export validation, overlap, stats, app helpers, and
blindness (the labeling code never reads judge outputs). Offline, mock mode, temp folders."""

from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from judge import labeling
from judge import labels_store as store
from judge.judge import dimensions

ROOT = Path(__file__).resolve().parents[1]
DIMS = dimensions()


def full(v=4, **over):
    s = {d: v for d in DIMS}
    s.update(over)
    return s


# ---------------------------------------------------------------------------- store
def test_save_keeps_history_timestamps_and_backups(_isolated_labels):
    store.save("me", "FAC-001", full(3), notes="first", timestamp="2026-01-01T00:00:00+00:00")
    row = store.save("me", "FAC-001", full(5), notes="fixed", unsure=True)
    assert row["scores"]["faithfulness"] == 5 and row["unsure"] is True
    assert row["created"] == "2026-01-01T00:00:00+00:00" and row["timestamp"] > row["created"]
    assert (
        row["history"][0]["scores"]["faithfulness"] == 3 and row["history"][0]["notes"] == "first"
    )
    backups = list((_isolated_labels / "backups").glob("me-*.jsonl"))
    assert (
        len(backups) == 1
    )  # one backup before the second write (the first had nothing to back up)
    flat = labeling.read_labels("me")["FAC-001"]
    assert flat["faithfulness"] == 5 and flat["unsure"] is True and flat["notes"] == "fixed"


def test_save_rejects_bad_scores_and_names():
    with pytest.raises(ValueError, match="cannot be N/A"):
        store.save("me", "X", full(4, faithfulness=None))
    with pytest.raises(ValueError, match="integer 1-5"):
        store.save("me", "X", full(4, completeness=6))
    with pytest.raises(ValueError, match="missing dimension"):
        store.save("me", "X", {"faithfulness": 4})
    with pytest.raises(ValueError, match="rater name"):
        store.save("../evil", "X", full())


def test_na_allowed_only_where_rubric_allows():
    na_dims = [d for d in DIMS if d in store.rubric_dims()[1]]
    assert na_dims  # numerical_accuracy, citation_correctness
    store.save("me", "X", full(4, **{na_dims[0]: None}))
    assert labeling.read_labels("me")["X"][na_dims[0]] is None


def test_legacy_csv_migration_is_idempotent_and_read_only(tmp_path, monkeypatch):
    legacy = tmp_path / "data" / "human_labels"
    legacy.mkdir(parents=True)
    csv_text = (
        "item_id,rater," + ",".join(DIMS) + ",notes,timestamp\n"
        "FAC-002,omkar,"
        + ",".join(["3", "NA"] + ["4"] * (len(DIMS) - 2))
        + ",hi,2026-12-04T15:43:41+00:00\n"
    )
    (legacy / "omkar.csv").write_text(csv_text, encoding="utf-8")
    monkeypatch.setattr(store, "legacy_dir", lambda: legacy)
    monkeypatch.setattr(store, "labeling_cfg", lambda: {"legacy_rater_map": {"omkar": "me"}})
    assert store.migrate_legacy() == {"me": 1}
    assert store.migrate_legacy() == {}  # second time: nothing new
    assert (legacy / "omkar.csv").read_text(encoding="utf-8") == csv_text  # untouched
    assert store.list_raters() == ["me"]
    row = store.read("me")["FAC-002"]
    assert row["scores"]["faithfulness"] == 3 and row["scores"][DIMS[1]] is None
    assert row["migrated_from"].endswith("human_labels/omkar.csv")
    # a newer label in the store is not overwritten by the older CSV row
    store.save("me", "FAC-002", full(5))
    store.migrate_legacy()
    assert store.read("me")["FAC-002"]["scores"]["faithfulness"] == 5


# ---------------------------------------------------------------------------- import / export
def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_import_validates_and_writes_nothing_on_error(tmp_path, _isolated_labels):
    store.save("me", "A", full(2))
    before = (_isolated_labels / "me.jsonl").read_text(encoding="utf-8")
    bad = tmp_path / "bad.jsonl"
    _write_jsonl(
        bad,
        [
            {"item_id": "A", "scores": full(4)},
            {"item_id": "A", "scores": full(4)},  # duplicate
            {"item_id": "B", "scores": {"faithfulness": 4}},  # missing dimensions
            {"item_id": "C", "scores": full(4, completeness="five")},  # bad value
        ],
    )
    rep = store.import_file(bad, "me", known_ids={"A", "B", "C"})
    text = " | ".join(rep["errors"])
    assert (
        rep["imported"] == 0
        and "duplicate" in text
        and "missing dimension" in text
        and "1-5" in text
    )
    assert (_isolated_labels / "me.jsonl").read_text(encoding="utf-8") == before


def test_import_merges_with_backup_and_warns_on_unknown(tmp_path, _isolated_labels):
    store.save("me", "A", full(2))
    good = tmp_path / "good.jsonl"
    _write_jsonl(
        good,
        [
            {"item_id": "A", "scores": full(5), "notes": "re-rated"},
            {"item_id": "ZZZ-999", "scores": full(3)},
        ],
    )
    assert store.import_file(good, "me", known_ids={"A"}, dry_run=True)["imported"] == 0
    rep = store.import_file(good, "me", known_ids={"A"})
    assert rep["imported"] == 2 and rep["warnings"] and "ZZZ-999" in rep["warnings"][0]
    a = store.read("me")["A"]
    assert a["scores"]["faithfulness"] == 5 and a["history"][0]["scores"]["faithfulness"] == 2
    assert list((_isolated_labels / "backups").glob("me-*.jsonl"))


@pytest.mark.parametrize("suffix", [".jsonl", ".csv"])
def test_export_import_roundtrip(tmp_path, suffix):
    store.save("me", "A", full(4, **{DIMS[1]: None}), notes="fee is $5 and $10", unsure=True)
    store.save("me", "B", full(2))
    out = tmp_path / f"export{suffix}"
    assert store.export("me", out) == 2
    rep = store.import_file(out, "copy")
    assert not rep["errors"] and rep["imported"] == 2
    a, b = store.read_flat("me")["A"], store.read_flat("copy")["A"]
    assert {d: a[d] for d in DIMS} == {d: b[d] for d in DIMS}
    assert b["notes"] == "fee is $5 and $10" and b["unsure"] is True


# ---------------------------------------------------------------------------- overlap
def _sample(n=100):
    cats = ["factual", "numerical", "unanswerable", "advice_boundary", "multi_document"]
    return [{"id": f"{c[:3].upper()}-{k:03d}", "category": c} for k in range(n // 5) for c in cats]


def test_overlap_is_stratified_seeded_and_fixed(_isolated_labels):
    sample = _sample()
    ids = store.overlap_ids(sample, 40, seed=41)
    assert len(ids) == 40 and set(ids) <= {r["id"] for r in sample}
    by_cat = Counter(next(r["category"] for r in sample if r["id"] == i) for i in ids)
    assert set(by_cat.values()) == {8}  # proportional: 20% of each category
    saved = json.loads((_isolated_labels / "overlap_ids.json").read_text(encoding="utf-8"))
    assert saved["ids"] == ids and saved["seed"] == 41
    assert store.overlap_ids(list(reversed(sample)), 40, seed=99) == ids  # fixed once: reused
    sub = labeling.second_rater_subset(sample, 40)
    assert [r["id"] for r in sub] == [r["id"] for r in sample if r["id"] in set(ids)]


def test_overlap_file_must_stay_inside_sample(_isolated_labels):
    (_isolated_labels / "overlap_ids.json").write_text(
        json.dumps({"ids": ["NOPE-1"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="outside the labeling sample"):
        store.overlap_ids(_sample(), 40)


# ---------------------------------------------------------------------------- stats
def test_stats_not_measured_then_measured(monkeypatch):
    from judge import labels_stats

    sample = _sample()
    monkeypatch.setattr(labels_stats, "_items", lambda: sample)
    monkeypatch.setattr(labeling, "sample_items", lambda outputs, n=100, seed=7: list(outputs))
    s = labels_stats.stats(n_boot=200)
    assert "not measured" in s["human_human"]["status"]
    overlap = labeling.second_rater_subset(sample, 40)
    for k, r in enumerate(overlap):
        v = 1 + k % 5
        store.save("me", r["id"], full(v))
        store.save("second", r["id"], full(v if k % 4 else max(1, v - 1)))
    s = labels_stats.stats(n_boot=200)
    hh = s["human_human"]
    assert hh["n"] == 40 and s["raters"]["second"]["completion"] == 1.0
    k = hh["by_dimension"]["faithfulness"]
    assert 0.5 < k["estimate"] <= 1 and k["ci_low"] <= k["estimate"] <= k["ci_high"]
    assert "kappa" in labels_stats.render(s)


# ---------------------------------------------------------------------------- app helpers
def test_parse_quick():
    na = {d for d in DIMS if d in store.rubric_dims()[1]}
    codes = "".join("n" if d in na else "4" for d in DIMS)
    got = labeling.parse_quick(codes, DIMS, na)
    assert all((got[d] is None) if d in na else got[d] == 4 for d in DIMS)
    assert labeling.parse_quick(" ".join("5" * len(DIMS)), DIMS, na) == {d: 5 for d in DIMS}
    with pytest.raises(ValueError, match="expected"):
        labeling.parse_quick("55", DIMS, na)
    with pytest.raises(ValueError, match="is not 1-5"):
        labeling.parse_quick("n" + "5" * (len(DIMS) - 1), DIMS, na)  # faithfulness: no N/A


def test_guide_has_a_rule_and_two_examples_per_dimension():
    for d in DIMS:
        sec = labeling.guide_section(d)
        assert "**Rule.**" in sec and sec.count("*Example") == 2, d
    assert "lower" in labeling.guide_section("ties")
    assert "I don't know" in labeling.guide_section("unanswerable")


def test_start_index_resumes_at_first_unlabeled():
    items = [{"id": i} for i in "abcd"]
    assert labeling.start_index(items, {"a", "c"}) == 1
    assert labeling.start_index(items, set("abcd")) == 4


# ---------------------------------------------------------------------------- blindness
LABEL_CODE = [
    "judge/label_app.py",
    "judge/labeling.py",
    "judge/labels_store.py",
    "judge/labels_stats.py",
]
FORBIDDEN = (
    "judge_scores",
    "load_judge_scores",
    "judge.analysis",
    "judge_report",
    "judge_summary",
    "judge_sanity",
    "calibration",
    "scorecard",
)


@pytest.mark.parametrize("path", LABEL_CODE)
def test_labeling_code_never_references_judge_outputs(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            names.add(node.value)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    code_refs = [
        n for n in names for f in FORBIDDEN if f in n and not n.startswith(("Labeling", '"'))
    ]
    # docstrings may mention "judge scores" in prose; identifiers and paths may not
    assert not [r for r in code_refs if " " not in r], code_refs


def _outputs(n=6):
    from trustgate import evalset

    rows = []
    for it in evalset.load()[:n]:
        rows.append(
            {
                **{
                    k: it[k]
                    for k in ("id", "category", "question", "reference_answer", "source_doc")
                },
                "answer": "The fee is $5 and $10 [NWB-01#0].",
                "sources": ["NWB-01#0"],
                "cited_sources": ["NWB-01#0"],
                "contexts": [{"chunk_id": "NWB-01#0", "text": "Fee $5."}],
            }
        )
    return rows


def test_label_app_opens_no_judge_file_and_saves_quick_entry(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import trustgate.config as C

    rdir = tmp_path / "results"
    rdir.mkdir()
    (rdir / "target_outputs.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in _outputs()), encoding="utf-8"
    )
    (rdir / "judge_scores.jsonl").write_text(
        '{"id": "trap"}\n', encoding="utf-8"
    )  # must stay unread
    monkeypatch.setattr(C, "results_dir", lambda mock=None: rdir)
    monkeypatch.setattr(labeling, "sample_items", lambda outputs, n=100, seed=7: list(outputs))
    monkeypatch.setattr(sys, "argv", ["label_app.py", "--rater", "me"])

    opened: list[str] = []
    state = {"on": True}

    def hook(event, args):
        if state["on"] and event == "open" and args and isinstance(args[0], (str, bytes, Path)):
            opened.append(str(args[0]))

    sys.addaudithook(hook)  # audit hooks cannot be removed; the flag turns this one off
    try:
        at = AppTest.from_file(str(ROOT / "judge" / "label_app.py"), default_timeout=60).run()
        assert not at.exception, at.exception
        first = at.session_state["pos"]
        at.text_input[0].input("4" * len(DIMS))
        next(b for b in at.button if b.label == "Save and next").click()
        at.run()
        assert not at.exception, at.exception
    finally:
        state["on"] = False
    saved = store.read("me")
    assert list(saved) == [_outputs()[first]["id"]] and saved[_outputs()[first]["id"]][
        "scores"
    ] == full(4)
    judge_files = [p for p in opened if "judge_" in Path(p).name]
    assert not judge_files, judge_files
    # rendered markdown shows dollars literally
    assert any("\\$5" in m.value for m in at.info)


def test_dashboard_label_page_saves_labels(tmp_path, monkeypatch):
    """The dashboard's Label page (works on a hosted dashboard) saves like the standalone app."""
    from streamlit.testing.v1 import AppTest

    import trustgate.config as C

    rdir = tmp_path / "results"
    rdir.mkdir()
    (rdir / "target_outputs.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in _outputs()), encoding="utf-8"
    )
    monkeypatch.setattr(C, "results_dir", lambda mock=None: rdir)
    monkeypatch.setattr(C, "is_mock", lambda: False)
    monkeypatch.setattr(labeling, "sample_items", lambda outputs, n=100, seed=7: list(outputs))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Label").run()
    assert not at.exception, at.exception
    first = at.session_state["lab_me_pos"]
    at.text_input[0].input("3" * len(DIMS))
    next(b for b in at.button if b.label == "Save and next").click()
    at.run()
    assert not at.exception, at.exception
    assert store.read("me")[_outputs()[first]["id"]]["scores"] == full(3)
