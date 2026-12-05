"""Second judge on the labeled subset only; main judge on every item (mock mode)."""

from __future__ import annotations

import pytest

from judge import analysis as A
from trustgate import evalset
from trustgate.config import load_yaml


def _cfg(scope="labeled_subset", use_secondary=True):
    cfg = load_yaml("judge.yaml")
    cfg["second_judge"] = {"scope": scope}
    cfg["use_secondary"] = use_secondary
    return cfg


@pytest.fixture
def scope(monkeypatch):
    def set_scope(value="labeled_subset", use_secondary=True):
        cfg = _cfg(value, use_secondary)
        monkeypatch.setattr(A, "judge_cfg", lambda: cfg)
        monkeypatch.setattr(A, "list_raters", lambda: [])  # labeled subset = the labeling sample
        return cfg

    return set_scope


def _outputs():
    return [
        {
            "id": i["id"],
            "category": i["category"],
            "question": i["question"],
            "reference_answer": i["reference_answer"],
            "source_doc": i["source_doc"],
            "answer": f"Answer about {i['question'][:40]} [NWB-01#1]",
            "contexts": [],
            "blocked_by": None,
        }
        for i in evalset.load()
    ]


def test_default_scope_is_labeled_subset():
    assert load_yaml("judge.yaml")["second_judge"]["scope"] == "labeled_subset"


def test_release_key_follows_scope(scope):
    assert A.release_key(scope("labeled_subset")) == "primary"
    assert A.release_key(scope("all")) == load_yaml("judge.yaml")["release_judge"]
    assert A.release_key(scope("all", use_secondary=False)) == "primary"
    with pytest.raises(ValueError, match="second_judge.scope"):
        A.second_judge_scope({"second_judge": {"scope": "everything"}})


def test_second_judge_runs_only_on_labeled_subset_and_bias_sample(scope):
    cfg = scope("labeled_subset")
    outputs = _outputs()
    path = A.run_judges(outputs, out_name="test_second_judge_scores.jsonl")
    try:
        rows = A.load_judge_scores("test_second_judge_scores.jsonl")
        assert len(rows) == len(outputs) and all(
            "primary" in r for r in rows
        )  # main judge: every item
        with_second = {r["id"] for r in rows if "secondary" in r}
        expected = A.labeled_subset_ids(outputs) | A.bias_sample_ids(outputs)
        assert with_second == expected
        assert cfg["labeling"]["sample_size"] <= len(with_second) < len(outputs)
        assert all("ensemble" in r and "disagreement" in r for r in rows if r["id"] in with_second)
    finally:
        path.unlink(missing_ok=True)


def test_scope_all_and_explicit_empty_set(scope):
    scope("all")
    outputs = _outputs()[:6]
    path = A.run_judges(outputs, out_name="test_second_judge_scores.jsonl")
    try:
        assert all("secondary" in r for r in A.load_judge_scores("test_second_judge_scores.jsonl"))
        A.run_judges(outputs, out_name="test_second_judge_scores.jsonl", secondary_ids=set())
        assert not any(
            "secondary" in r for r in A.load_judge_scores("test_second_judge_scores.jsonl")
        )
    finally:
        path.unlink(missing_ok=True)


def _row(i, conf, second=True, disagree=False, score=4):
    res = {
        "scores": {"faithfulness": score},
        "confidence": conf,
        "overall": float(score),
        "parse_error": None,
    }
    row = {"id": i, "primary": dict(res)}
    if second:
        row.update(secondary=dict(res), ensemble=dict(res), disagreement=disagree)
    return row


def test_escalation_subset_vs_main_judge_on_all_items(scope, monkeypatch):
    scope("labeled_subset")
    monkeypatch.setattr(A, "dimensions", lambda: ["faithfulness"])
    monkeypatch.setattr(A, "primary_rater", lambda: "r")
    human = {"a": {"faithfulness": 4}, "b": {"faithfulness": 1}}
    monkeypatch.setattr(A, "read_labels", lambda rater: human)
    scores = [
        _row("a", 0.9),
        _row("b", 0.9, disagree=True),
        _row("c", 0.95, second=False),
        _row("d", 0.2, second=False),
    ]
    rep = A.escalation_report(scores, subset_ids={"a", "b"})
    t07 = next(r for r in rep["table"] if r["threshold"] == 0.7)
    # subset: a auto-judged, b routed to a human (disagreement) -> 1 of 2
    assert rep["n_subset"] == 2 and t07["coverage"] == 0.5 and t07["n_auto"] == 1
    assert t07["accuracy_within1"] == 1.0
    # all items, main judge confidence alone (disagreement ignored): a, b, c of 4
    assert t07["coverage_all_items_main_judge"] == 0.75 and t07["n_auto_main_judge"] == 3
    assert t07["n_labeled_auto_main_judge"] == 2 and t07["accuracy_within1_main_judge"] == 0.5


def test_scorecard_coverage_uses_main_judge_on_all_items(monkeypatch):
    from scorecard import build as SB

    op = load_yaml("judge.yaml")["escalation"]["operating_threshold"]
    jr = {
        "meta": {"mode": "mock", "timestamp": "t"},
        "score_means": {"raw": {}, "calibrated": {}},
        "escalation": {
            "table": [
                {
                    "threshold": op,
                    "coverage": 0.1,
                    "accuracy_within1": 0.2,
                    "coverage_all_items_main_judge": 0.8,
                    "accuracy_within1_main_judge": 0.9,
                }
            ]
        },
    }
    monkeypatch.setattr(SB, "_read", lambda path: jr if path.name == "judge_report.json" else None)
    # no judge_quality.json escalation (no human labels yet): the main-judge fallback applies
    monkeypatch.setattr(
        "scorecard.metrics.compute",
        lambda rdir, half="all", release=None: {
            "metrics": {},
            "extra": {"asr_by_category": {}, "quality_measured_on": None, "half": half},
        },
    )
    monkeypatch.setattr("judge.analysis.load_judge_scores", lambda name="": [])
    m = SB.collect()["metrics"]
    assert m["auto_judge_coverage"] == 0.8 and m["auto_judge_accuracy"] == 0.9
    assert m["auto_judge_basis"] == "main judge confidence, all items"


def test_report_disagreement_rate_on_labeled_subset_only(scope):
    """Disagreement counts only labeled-subset rows that both judges scored."""
    from judge.report import judging_summary

    cfg = scope("labeled_subset")
    outputs = _outputs()
    subset = A.labeled_subset_ids(outputs)
    outside = next(o["id"] for o in outputs if o["id"] not in subset)  # e.g. a bias-only item
    inside = next(iter(sorted(subset)))
    scores = [
        _row(
            o["id"],
            0.9,
            second=o["id"] in subset or o["id"] == outside,
            disagree=o["id"] in (inside, outside),
        )
        for o in outputs
    ]
    got_subset, j = judging_summary(outputs, scores, cfg)
    assert got_subset == subset
    assert j["second_judge_scope"] == "labeled_subset" and j["release_judge"] == "primary"
    assert j["n_second_judge"] == len(subset) + 1 and j["disagreement_n"] == len(subset)
    assert j["disagreement_rate"] == pytest.approx(
        1 / len(subset)
    )  # the outside one is not counted

    _, j_all = judging_summary(outputs, scores, scope("all"))
    assert j_all["disagreement_n"] == len(subset) + 1
