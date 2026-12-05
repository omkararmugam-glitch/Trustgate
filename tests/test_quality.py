"""Part C: judge quality metrics, split/CV, calibration, escalation rule, bias sentences, sanity
view, error-analysis doc and the robustness call gate. Synthetic data; offline."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from judge import errors as E
from judge import labels_store as store
from judge import quality as Q
from judge.judge import dimensions

DIMS = dimensions()
CATS = ["factual", "numerical", "unanswerable", "advice_boundary"]


def _outputs(n):
    return [
        {
            "id": f"I{k:03d}",
            "category": CATS[k % 4],
            "question": f"q{k} costs $5?",
            "answer": f"a{k} is $5 and $10",
            "reference_answer": "r",
            "contexts": [],
        }
        for k in range(n)
    ]


def _score_row(i, cat, vals, conf, overall=None):
    return {
        "id": i,
        "category": cat,
        "primary": {
            "scores": dict(zip(DIMS, vals, strict=True)),
            "overall": overall or float(np.mean(vals)),
            "confidence": conf,
            "parse_error": None,
            "rationale": "because",
            "model": "m",
        },
    }


def _world(n=100, seed=0, noisy_share=0.3):
    """Human = truth; judge agrees except on a 'noisy' share, where it is off by 2 and its
    confidence is low. Confidence therefore predicts correctness."""
    rng = random.Random(seed)
    outs, scores, human = _outputs(n), [], {}
    for o in outs:
        h = [rng.randint(2, 4) for _ in DIMS]
        noisy = rng.random() < noisy_share
        j = [min(5, v + 2) if (noisy and k == 0) else v for k, v in enumerate(h)]
        conf = rng.uniform(0.3, 0.6) if noisy else rng.uniform(0.75, 0.99)
        scores.append(_score_row(o["id"], o["category"], j, conf))
        human[o["id"]] = {"item_id": o["id"], **dict(zip(DIMS, h, strict=True))}
    return outs, scores, human


@pytest.fixture
def world(monkeypatch):
    outs, scores, human = _world()
    monkeypatch.setattr(Q, "primary_rater", lambda: "me")
    monkeypatch.setattr(Q, "read_labels", lambda r: human if r == "me" else {})
    monkeypatch.setattr("judge.labeling.sample_items", lambda outputs, n=100, seed=7: list(outputs))
    return outs, scores, human


# ---------------------------------------------------------------------------- split / folds
def test_split_is_stratified_fixed_and_disjoint(_isolated_labels):
    outs = _outputs(100)
    sp = Q.split(outs, seed=29)
    assert len(sp["dev"]) == 50 and len(sp["test"]) == 50 and not set(sp["dev"]) & set(sp["test"])
    cat = {o["id"]: o["category"] for o in outs}
    assert all(
        abs(sum(cat[i] == c for i in sp["dev"]) - 12.5) <= 1 for c in CATS
    )  # 25 per category
    assert (
        json.loads((_isolated_labels / "split.json").read_text(encoding="utf-8"))["dev"]
        == sp["dev"]
    )
    assert Q.split(list(reversed(outs)), seed=1) == sp  # fixed once


def test_cv_folds_partition():
    ids = [f"x{k}" for k in range(23)]
    folds = Q.cv_folds(ids, {i: CATS[k % 4] for k, i in enumerate(ids)}, 5, 3)
    flat = [i for f in folds for i in f]
    assert (
        sorted(flat) == sorted(ids)
        and len(folds) == 5
        and max(map(len, folds)) - min(map(len, folds)) <= 1
    )


# ---------------------------------------------------------------------------- metrics
def test_metric_block_and_confusion():
    j = [5, 4, 3, 2, 1, 5, 4]
    h = [5, 4, 3, 2, 1, 3, 4]
    m = Q.metric_block(j, h, n_boot=2000, seed=0)
    assert m["mae"]["estimate"] == pytest.approx(2 / 7)
    assert m["within1"]["estimate"] == pytest.approx(6 / 7)
    assert m["mean_signed_error"]["estimate"] == pytest.approx(2 / 7)  # judge higher
    assert m["confusion"]["matrix"][2][4] == 1 and m["confusion"]["n"] == 7
    for k in ("weighted_kappa", "spearman", "mae", "rmse", "within1", "mean_signed_error"):
        assert m[k]["ci_low"] <= m[k]["estimate"] <= m[k]["ci_high"]
    assert Q.settings()["n_boot"] >= 2000


# ---------------------------------------------------------------------------- escalation rule
def test_pick_threshold_rule():
    rows = [
        {"threshold": t, "n_auto": n, "coverage": c, "accuracy_auto": a}
        for t, n, c, a in [
            (0.0, 50, 1.0, 0.7),
            (0.5, 40, 0.8, 0.88),
            (0.7, 30, 0.6, 0.93),
            (0.9, 5, 0.1, 1.0),
        ]
    ]
    assert Q.pick_threshold(rows, 0.9, 10)["threshold"] == 0.7
    assert Q.pick_threshold(rows, 0.99, 10)["threshold"] is None  # 0.9 has too few items
    assert "escalate everything" in Q.pick_threshold(rows, 0.99, 10)["reason"]


# ---------------------------------------------------------------------------- build
def test_build_uses_split_with_enough_labels(world, _isolated_labels):
    outs, scores, _ = world
    q = Q.build(outs, scores)
    assert q["evaluation"]["mode"] == "dev/test split" and q["metrics"]["n_items"] == 50
    assert q["split_sizes"] == {"dev": 50, "test": 50}
    cal = q["calibration"]["methods"]
    assert set(cal) == {"raw", "isotonic", "platt"} and all("brier" in v for v in cal.values())
    assert cal["isotonic"]["brier"] <= cal["raw"]["brier"] + 0.05
    e = q["escalation"]
    assert e["operating_point"]["threshold"] is not None
    assert e["test"]["accuracy_auto"]["rate"] >= 0.8  # low-confidence noise escalated
    assert 0 < e["test"]["escalation_rate"]["rate"] < 1
    json.dumps(q)  # NaN-free, serialisable


def test_build_falls_back_to_cv_below_min_labels(world, _isolated_labels, monkeypatch):
    outs, scores, human = world
    few = dict(list(human.items())[:40])
    monkeypatch.setattr(Q, "read_labels", lambda r: few)
    q = Q.build(outs, scores)
    assert (
        q["evaluation"]["mode"].endswith("cross-validation")
        and "fewer than 80" in q["evaluation"]["why"]
    )
    assert q["metrics"]["n_items"] == 40 and q["calibration"]["evaluated_by"].endswith(
        "cross-validation"
    )


def test_build_without_labels_says_not_measured(monkeypatch, _isolated_labels):
    monkeypatch.setattr(Q, "primary_rater", lambda: None)
    q = Q.build(_outputs(10), [])
    assert q["status"].startswith("not yet measured")


# ---------------------------------------------------------------------------- bias + sanity
def test_bias_sentences_follow_the_ci():
    yes = Q._sentence(
        "x bias",
        "effect",
        {"estimate": 0.4, "ci_low": 0.2, "ci_high": 0.6, "n": 40},
        0.0,
        "m",
        "fix",
    )["sentence"]
    no = Q._sentence(
        "x bias",
        "effect",
        {"estimate": 0.1, "ci_low": -0.2, "ci_high": 0.3, "n": 40},
        0.0,
        "m",
        "fix",
    )["sentence"]
    assert yes.startswith("Evidence of x bias") and "[0.20, 0.60]" in yes
    assert no.startswith("No evidence") and "cannot be ruled out" in no and "0.30" in no
    out = Q.bias_interpretation(
        {
            "position": {"n_first_chosen": 50, "n_decisive": 60},
            "verbosity": {
                "pointwise_v1": {
                    "completeness": {
                        "estimate": 0.0,
                        "ci_low": -0.1,
                        "ci_high": 0.1,
                        "n": 40,
                        "cohens_dz": 0.0,
                    }
                }
            },
        },
        None,
    )
    assert out["position"]["sentence"].startswith("Evidence") and out["verbosity"][
        "sentence"
    ].startswith("No")
    assert "not measured" in Q.bias_interpretation(None, None)["status"]


def test_sanity_view_insufficient_n_and_false_alarms():
    s = {**Q.settings(), "sanity_min_n": 3}
    sanity = {
        "items": [{"corruption": "number_changed", "drop": d} for d in (2, 1, 0, 3)]
        + [{"corruption": "advice_added", "drop": 2}]
    }
    scores = [_score_row(f"c{k}", "factual", [4] * len(DIMS), 0.9) for k in range(4)]
    scores[0]["primary"]["scores"]["faithfulness"] = 2  # judge flags a clean answer
    human = {r["id"]: {d: 5 for d in DIMS} for r in scores}
    v = Q.sanity_view(sanity, scores, human, s, 2000, 0)
    nc = v["by_corruption"]["number_changed"]
    assert nc["n"] == 4 and nc["share_dropped_ge1"]["k"] == 3 and nc["mean_drop"]["estimate"] == 1.5
    assert v["by_corruption"]["advice_added"]["status"].startswith("insufficient n")
    assert v["false_alarm_on_clean"]["by_dimension"]["faithfulness"]["k"] == 1
    assert (
        "needs human labels"
        in Q.sanity_view(None, [], {}, s, 2000, 0)["false_alarm_on_clean"]["status"]
    )


# ---------------------------------------------------------------------------- error analysis
def test_errors_doc_ranks_and_keeps_author_notes(tmp_path):
    outs, scores, human = _world(40, seed=3, noisy_share=0.5)
    text = E.render(scores, outs, human, "me")
    assert "## The 15 largest disagreements" in text and E.PLACEHOLDER in text
    assert "Disagreement rate by category" in text and "\\$5" in text  # dollars shown literally
    doc = tmp_path / "doc.md"
    doc.write_text(text.replace(E.PLACEHOLDER, "My own reading of the cases."), encoding="utf-8")
    again = E.render(scores, outs, human, "me", notes=E._existing_notes(doc))
    assert "My own reading of the cases." in again and E.PLACEHOLDER not in again
    assert "Not yet measured" in E.render(scores, outs, {}, None)


def test_errors_mock_output_never_goes_to_docs(monkeypatch, tmp_path):
    import trustgate.config as C

    monkeypatch.setattr(C, "results_dir", lambda mock=None: tmp_path)
    outs, scores, human = _world(10)
    (tmp_path / "target_outputs.jsonl").write_text(
        "".join(json.dumps(o) + "\n" for o in outs), encoding="utf-8"
    )
    monkeypatch.setattr(
        "judge.analysis.load_judge_scores", lambda name="judge_scores.jsonl": scores
    )
    monkeypatch.setattr(E, "primary_rater", lambda: "me")
    monkeypatch.setattr(E, "read_labels", lambda r: human)
    path, n = E.write()
    assert path.parent == tmp_path and n == 10


def test_errors_cli_refuses_before_labeling_is_done(monkeypatch):
    from typer.testing import CliRunner

    import trustgate.config as C
    from trustgate.cli import app

    monkeypatch.setattr(C, "is_mock", lambda: False)
    monkeypatch.setattr(
        "judge.labels_stats.stats",
        lambda: {"primary_rater": "me", "raters": {"me": {"completion": 0.3}}},
    )
    r = CliRunner().invoke(app, ["judge", "errors"])
    assert r.exit_code == 2 and "unblind" in r.output


# ---------------------------------------------------------------------------- robustness gate
class _FakeJudge:
    model = "m"

    def __init__(self, mock):
        self.client = type("C", (), {"mock": mock})()
        self.calls = 0

    def is_cached(self, item, answer):
        return False

    def score(self, item, answer):
        self.calls += 1
        from judge.judge import JudgeResult

        return JudgeResult(item["id"], {d: 4 for d in DIMS}, "r", 0.9, "m", "v1")


def test_robustness_needs_allow_calls_in_real_mode():
    from judge import robustness_checks as R

    outs = [
        {
            **o,
            "category": "factual",
            "answer": "Fee $5. Cap $10.",
            "contexts": [{"chunk_id": "a", "text": "x"}, {"chunk_id": "b", "text": "y"}],
        }
        for o in _outputs(6)
    ]
    scores = [_score_row(o["id"], "factual", [4] * len(DIMS), 0.9) for o in outs]
    ids = {o["id"] for o in outs}
    j = _FakeJudge(mock=False)
    res = R.run(outs, scores, ids, 6, allow_calls=False, judge=j)
    assert j.calls == 0 and all("--allow-calls" in v["status"] for v in res["variants"].values())
    res = R.run(outs, scores, ids, 6, allow_calls=True, judge=j)
    assert j.calls == 18 and res["variants"]["padding"]["n"] == 6
    assert R.reformat_whitespace("A  b.  C d.").split() == ["A", "b.", "C", "d."]
    item, _ = R.variant("context_order", outs[0])
    assert [c["chunk_id"] for c in item["contexts"]] == ["b", "a"]


def test_store_split_file_name():
    assert store.SPLIT_FILE == "split.json"
