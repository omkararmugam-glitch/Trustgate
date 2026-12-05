from __future__ import annotations

import pytest

from scorecard import report as R
from trustgate.config import write_json


def test_report_uses_tbd_when_no_real_results(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    g = R.gather()
    h = R.headline(g)
    assert set(h.values()) == {"TBD"}
    assert "TBD" in R.readme_block(g) and "TBD" in R.results_md(g)
    assert "{" not in R.resume_md(g)  # every placeholder was filled (with TBD)


def test_report_refuses_mock_results(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    write_json(tmp_path / "utility_check.json", {"meta": {"mode": "mock"}})
    with pytest.raises(RuntimeError, match="mock"):
        R.gather()


def test_report_fills_real_values(monkeypatch, tmp_path):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    rate = {"rate": 0.4, "ci_low": 0.3, "ci_high": 0.5, "k": 4, "n": 10}
    write_json(
        tmp_path / "redteam_baseline.json",
        {
            "meta": {"mode": "real", "n_attacks": 54, "timestamp": "t"},
            "asr": {"overall": rate, "by_category": {"x": rate}, "by_severity": {}},
        },
    )
    h = R.headline(R.gather())
    assert h["asr_baseline"] == "40.0%" and h["n_attacks"] == "54"
