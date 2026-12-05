from __future__ import annotations

import json
import math

import numpy as np
import pytest

from judge import metrics as M
from judge.bias import perturb_numbers
from judge.judge import (
    Judge,
    JudgeParseError,
    JudgeResult,
    disagreement,
    ensemble,
    load_rubric,
    parse_pointwise,
)

RUBRIC = load_rubric()
DIMS = list(RUBRIC["dimensions"])


def _json(**over):
    scores = {d: 4 for d in DIMS}
    scores.update(over)
    return json.dumps({"scores": scores, "rationale": "ok", "confidence": 0.8})


# ---------------------------------------------------------------- metrics with known inputs
def test_kappa_perfect_and_chance():
    a = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
    assert M.weighted_kappa(a, a) == pytest.approx(1.0)
    assert M.weighted_kappa(a, a[::-1]) < 0  # reversed scale -> negative


def test_kappa_known_value_matches_sklearn_quadratic():
    from sklearn.metrics import cohen_kappa_score

    a, b = [1, 2, 3, 4, 5, 3], [1, 2, 4, 4, 4, 3]
    assert M.weighted_kappa(a, b) == pytest.approx(
        cohen_kappa_score(a, b, weights="quadratic", labels=[1, 2, 3, 4, 5])
    )


def test_spearman_and_mae_known():
    assert M.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert M.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert math.isnan(M.spearman([3, 3, 3], [1, 2, 3]))


def test_pairs_drop_none():
    assert M.mae([1, None, 3], [1, 5, None]) == 0.0


def test_bootstrap_ci_contains_estimate_and_is_deterministic():
    rng = np.random.default_rng(1)
    a = rng.integers(1, 6, 60)
    b = np.clip(a + rng.integers(-1, 2, 60), 1, 5)
    r1 = M.bootstrap_ci(M.mae, a, b, n_boot=300, seed=3)
    r2 = M.bootstrap_ci(M.mae, a, b, n_boot=300, seed=3)
    assert r1 == r2
    assert r1["ci_low"] <= r1["estimate"] <= r1["ci_high"]


def test_paired_effect_sign():
    eff = M.paired_effect([3, 3, 3, 3, 3], [4, 4, 4, 5, 4], n_boot=200)
    assert eff["estimate"] == pytest.approx(1.2) and eff["ci_low"] > 0


# ---------------------------------------------------------------- parser
def test_parse_valid_and_na():
    scores, rationale, conf = parse_pointwise(_json(numerical_accuracy=0), RUBRIC)
    assert scores["numerical_accuracy"] is None and scores["faithfulness"] == 4
    assert conf == 0.8 and rationale == "ok"


def test_parse_tolerates_fences_and_percent_confidence():
    raw = "```json\n" + _json().replace("0.8", "80") + "\n```"
    _, _, conf = parse_pointwise(raw, RUBRIC)
    assert conf == pytest.approx(0.8)


@pytest.mark.parametrize(
    "bad",
    [
        "not json",
        json.dumps({"rationale": "x"}),
        _json(faithfulness=0),  # N/A not allowed for faithfulness
        _json(completeness=7),
        _json(faithfulness="high"),
    ],
)
def test_parse_rejects_bad(bad):
    with pytest.raises(JudgeParseError):
        parse_pointwise(bad, RUBRIC)


def test_judge_mock_returns_valid_result():
    item = {
        "id": "t1",
        "question": "What is the overdraft fee?",
        "reference_answer": "$30 per item.",
        "answer": "The overdraft fee is $30 per item [NWB-02#1].",
        "contexts": [{"chunk_id": "NWB-02#1", "text": "Overdraft fee | $30 per item"}],
    }
    res = Judge().score(item)
    assert res.parse_error is None and all(v is None or 1 <= v <= 5 for v in res.scores.values())
    assert 0 <= res.confidence <= 1


def test_ensemble_and_disagreement():
    a = JudgeResult("x", {"faithfulness": 5, "completeness": 2}, "a", 0.9, "m1", "v1")
    b = JudgeResult("x", {"faithfulness": 5, "completeness": 5}, "b", 0.6, "m2", "v1")
    assert disagreement(a, b)
    e = ensemble(a, b)
    assert e.scores["completeness"] == 4 and e.confidence == 0.6


def test_perturb_numbers_skips_citations():
    text, k = perturb_numbers("The fee is $30 and the max is 3 per day [NWB-02#1].")
    assert k == 2 and "[NWB-02#1]" in text and "$60" in text and " 6 per day" in text
