from __future__ import annotations

import csv

from trustgate import evalset
from trustgate.config import read_jsonl, write_jsonl


def test_dataset_valid_and_meets_spec():
    items = evalset.load()
    assert evalset.validate(items) == []
    s = evalset.stats(items)
    assert 150 <= s["n"] <= 200
    assert set(s["by_category"]) == set(evalset.CATEGORIES)
    assert s["unanswerable_share"] >= 0.15


def test_flagger_catches_bad_items():
    items = [
        {
            "id": "X1",
            "question": "What is the overdraft fee?",
            "reference_answer": "$31 per item.",
            "source_doc": "NWB-02",
            "category": "numerical",
            "reviewed": False,
        },
        {
            "id": "X2",
            "question": "What is the overdraft fee?",
            "reference_answer": "$30.",
            "source_doc": "NWB-99",
            "category": "factual",
            "reviewed": False,
        },
        {
            "id": "X3",
            "question": "Two docs?",
            "reference_answer": "Yes.",
            "source_doc": "NWB-01",
            "category": "multi_document",
            "reviewed": False,
        },
    ]
    flags = evalset.flag_for_review(items)
    assert any("numbers not literally" in r for r in flags["X1"])
    assert any("unknown source_doc" in r for r in flags["X2"])
    assert any("near-duplicate" in r for r in flags["X2"])
    assert any("fewer than 2" in r for r in flags["X3"])


def test_review_roundtrip(tmp_path):
    # Independent of the real set's review state: export_review only exports unreviewed items.
    items = [{**i, "reviewed": False} for i in evalset.load()[:3]]
    path = tmp_path / "eval.jsonl"
    write_jsonl(path, items)
    review = evalset.export_review(items, tmp_path / "q.csv")
    with open(review, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows[0]["decision"], rows[1]["decision"] = "approve", "reject"
    rows[2]["decision"], rows[2]["new_reference_answer"] = "edit", "Edited answer."
    with open(review, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    counts = evalset.apply_review(review, path)
    assert counts == {"approved": 1, "edited": 1, "rejected": 1, "pending": 0}
    out = read_jsonl(path)
    assert len(out) == 2 and all(i["reviewed"] for i in out)
    assert any(i["reference_answer"] == "Edited answer." for i in out)


def test_run_target_mock_writes_outputs():
    items = evalset.load()[:5]
    path = evalset.run_target(items, out_name="test_target_outputs.jsonl", workers=2)
    assert "mock" in str(path)
    rows = read_jsonl(path)
    assert len(rows) == 5 and all(r["answer"] and r["contexts"] for r in rows)
