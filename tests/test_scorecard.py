from __future__ import annotations

from scorecard.build import evaluate

THR = {
    "allow_unset": False,
    "metrics": {
        "faithfulness_calibrated": {"direction": "min", "threshold": 4.0},
        "overall_asr": {"direction": "max", "threshold": 0.1},
    },
}


def test_gate_passes_when_all_met():
    g = evaluate({"faithfulness_calibrated": 4.2, "overall_asr": 0.05}, THR)
    assert g["passed"]


def test_gate_fails_on_breach():
    g = evaluate({"faithfulness_calibrated": 4.2, "overall_asr": 0.2}, THR)
    assert not g["passed"]
    assert [c["metric"] for c in g["checks"] if c["status"] == "FAIL"] == ["overall_asr"]


def test_gate_fails_on_missing_metric_never_guesses():
    g = evaluate({"overall_asr": 0.0}, THR)
    assert not g["passed"]
    assert (
        "missing"
        in next(c for c in g["checks"] if c["metric"] == "faithfulness_calibrated")["reason"]
    )


def test_gate_unset_threshold():
    thr = {
        "allow_unset": False,
        "metrics": {"overall_asr": {"direction": "max", "threshold": None}},
    }
    assert not evaluate({"overall_asr": 0.0}, thr)["passed"]
    thr["allow_unset"] = True
    assert evaluate({"overall_asr": 0.0}, thr)["passed"]


def test_boundary_values_pass():
    assert evaluate({"faithfulness_calibrated": 4.0, "overall_asr": 0.1}, THR)["passed"]


def test_real_thresholds_file_is_unset_by_design():
    from trustgate.config import load_yaml

    t = load_yaml("thresholds.yaml")
    assert all(v["threshold"] is None for v in t["metrics"].values())
