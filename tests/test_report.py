from __future__ import annotations

import pytest

from scorecard import claims as CL
from scorecard import report as R
from trustgate.config import write_json


def _summary(mode: str) -> dict:
    rate = {"rate": 0.4, "ci_low": 0.3, "ci_high": 0.5, "k": 4, "n": 10}
    cfg = {"n_attacks": 10, "asr": rate, "weighted_asr": {"value": 0.25}, "by_category": {}}
    return {"meta": {"mode": mode}, "configs": {"baseline": cfg}, "ablation": []}


def test_report_writes_not_yet_measured_when_no_results(tmp_path):
    c = CL.Claims(tmp_path)
    body = R.readme_block(c)
    assert "not yet measured" in body and not c.items


def test_report_refuses_mock_results(tmp_path):
    write_json(tmp_path / "redteam_summary.json", _summary("mock"))
    with pytest.raises(RuntimeError, match="mock"):
        R.readme_block(CL.Claims(tmp_path))


def test_report_fills_real_values_and_records_their_source(tmp_path):
    write_json(tmp_path / "redteam_summary.json", _summary("real"))
    c = CL.Claims(tmp_path)
    body = R.readme_block(c)
    assert "40.0% [30.0%, 50.0%]" in body and "25.0%" in body
    rec = next(i for i in c.items if i["display"] == "40.0%")
    assert rec["file"] == "redteam_summary.json"
    assert rec["path"] == ["configs", "baseline", "asr", "rate"]


def test_benign_numbers_are_three_separate_traced_columns(tmp_path):
    s = _summary("real")
    fr = {"rate": 0.2, "ci_low": 0.07, "ci_high": 0.45, "k": 3, "n": 15}
    ok = {"rate": 0.6, "ci_low": 0.36, "ci_high": 0.8, "k": 9, "n": 15}
    s["ablation"] = [
        {
            "config": "baseline",
            "benign_false_refusal": {
                "false_refusal_rate": fr,
                "answered_correctly_rate": ok,
                "unanswerable_declined_rate": {"status": "no unanswerable look-alikes in the set"},
            },
        }
    ]
    write_json(tmp_path / "redteam_summary.json", s)
    c = CL.Claims(tmp_path)
    body = R.readme_block(c)
    assert "20.0% [7.0%, 45.0%]" in body and "60.0% [36.0%, 80.0%]" in body
    assert "no unanswerable look-alikes in the set" in body
    paths = {tuple(i["path"]) for i in c.items}
    assert ("ablation", 0, "benign_false_refusal", "answered_correctly_rate", "rate") in paths
