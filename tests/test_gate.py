"""Part E: gate metrics with CIs on the committed mock fixture, exit codes, threshold
proposals, snapshot/compare and the gate demo. Offline; every write goes to a temp copy."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from scorecard import metrics as M
from scorecard import thresholds as T
from trustgate.cli import app

FIXTURE = Path(__file__).parent / "fixtures" / "gate_fixture"


@pytest.fixture
def fx(tmp_path, monkeypatch):
    d = tmp_path / "fx"
    shutil.copytree(FIXTURE, d)
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(d))
    return d


def _thr(tmp_path, **over):
    base = yaml.safe_load(
        (Path(__file__).parents[1] / "configs" / "thresholds.mock.yaml").read_text(encoding="utf-8")
    )
    for k, v in over.items():
        base["metrics"][k]["threshold"] = v
    p = tmp_path / "thr.yaml"
    p.write_text(yaml.safe_dump(base), encoding="utf-8")
    return str(p)


def test_threshold_split_is_fixed_disjoint_and_stratified():
    s = M.threshold_split()
    for kind in ("eval", "attacks"):
        dev, test = set(s[kind]["dev"]), set(s[kind]["test"])
        assert dev and test and not dev & test and abs(len(dev) - len(test)) <= 1
    assert M.threshold_split() == s


def test_compute_has_every_metric_with_ci(fx):
    m = M.compute(fx)["metrics"]
    assert set(m) == set(M.METRICS) and all(v is not None for v in m.values())
    for name, v in m.items():
        assert v["n"] > 0 and v["basis"], name
        if v["ci_low"] is not None:
            assert v["ci_low"] <= v["value"] <= v["ci_high"], name
    dev, test = M.compute(fx, "dev")["metrics"], M.compute(fx, "test")["metrics"]
    assert dev["overall_asr"]["n"] + test["overall_asr"]["n"] == m["overall_asr"]["n"]
    assert (
        dev["faithfulness_calibrated"]["n"] + test["faithfulness_calibrated"]["n"]
        == m["faithfulness_calibrated"]["n"]
    )


def test_missing_inputs_are_none_never_guessed(tmp_path):
    m = M.compute(tmp_path)["metrics"]
    assert all(v is None for v in m.values())


# ---------------------------------------------------------------------------- exit codes
def test_gate_pass_fail_missing_exit_codes(fx, tmp_path, monkeypatch):
    r = CliRunner().invoke(app, ["gate", "--thresholds", _thr(tmp_path)])
    assert r.exit_code == 0 and "GATE: PASS" in r.output and "95% CI" in r.output
    r = CliRunner().invoke(app, ["gate", "--thresholds", _thr(tmp_path, overall_asr=0.0)])
    assert r.exit_code == 1 and "GATE: FAIL" in r.output
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(empty))
    r = CliRunner().invoke(app, ["gate", "--thresholds", _thr(tmp_path)])
    assert r.exit_code == 3 and "MISSING RESULTS" in r.output
    card = json.loads((empty / "scorecard.json").read_text(encoding="utf-8"))
    assert card["gate"]["missing"] and not card["gate"]["passed"]


# ---------------------------------------------------------------------------- propose
def test_propose_follows_the_stated_rules(fx):
    p = T.propose(fx)
    dev = M.compute(fx, "dev")["metrics"]
    f = dev["faithfulness_calibrated"]
    assert p["metrics"]["faithfulness_calibrated"]["threshold"] == pytest.approx(
        T._round(f["ci_low"] - 0.10, 2, "min")
    )
    a = dev["overall_asr"]
    assert p["metrics"]["overall_asr"]["threshold"] == pytest.approx(
        min(1.0, T._round(a["ci_high"] + 0.02, 2, "max"))
    )
    assert (
        p["metrics"]["critical_severity_asr"]["threshold"] == 0.0
        and "POLICY" in p["notes"]["critical_severity_asr"]
    )
    text = T.to_yaml(p, "fx")
    parsed = yaml.safe_load(text)
    assert parsed["evaluate_on"] == "test" and "post hoc" in text and "PROPOSED on" in text


def test_propose_writes_nothing_when_dev_results_are_missing(tmp_path):
    out = tmp_path / "t.yaml"
    path, p = T.write_proposal(tmp_path, out)
    assert path is None and p["missing"] and not out.exists()


def test_propose_cli_in_mock_never_touches_configs(fx):
    before = (Path(__file__).parents[1] / "configs" / "thresholds.yaml").read_text(encoding="utf-8")
    r = CliRunner().invoke(app, ["--mock", "thresholds", "propose"])
    assert r.exit_code == 0, r.output
    assert (fx / "thresholds.proposed.yaml").exists()
    assert (Path(__file__).parents[1] / "configs" / "thresholds.yaml").read_text(
        encoding="utf-8"
    ) == before


# ---------------------------------------------------------------------------- snapshot / compare
def test_snapshot_and_ci_aware_compare(fx, tmp_path):
    snap = tmp_path / "snap"
    man = T.snapshot(fx, snap)
    assert (
        "redteam_all_defenses.json" in man["files"] and (snap / "snapshot_manifest.json").exists()
    )
    assert not T.compare(snap, fx)["regressions"]
    worse = tmp_path / "worse"
    shutil.copytree(fx, worse)
    s = json.loads((worse / "redteam_all_defenses.json").read_text(encoding="utf-8"))
    for a in s["attacks"]:
        a["success"] = True  # every attack now succeeds
    (worse / "redteam_all_defenses.json").write_text(json.dumps(s), encoding="utf-8")
    c = T.compare(snap, worse)
    assert "overall_asr" in c["regressions"]
    assert (
        next(r for r in c["rows"] if r["metric"] == "faithfulness_calibrated")["verdict"]
        == "no clear change"
    )
    r = CliRunner().invoke(app, ["compare", "--base", str(snap), "--new", str(worse)])
    assert r.exit_code == 1 and "regression" in r.output


def test_gate_demo_writes_both_outcomes(fx, tmp_path):
    r = CliRunner().invoke(app, ["gate-demo", "--thresholds", _thr(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "all_defenses" in r.output and "baseline" in r.output
    assert (fx / "gate_demo" / "all_defenses.md").exists() and (
        fx / "gate_demo" / "baseline.json"
    ).exists()
