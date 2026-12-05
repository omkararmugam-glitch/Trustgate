"""Part F: dashboard pages and figures. Offline; reads only temp result folders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scorecard import figures as F
from scorecard import views as V
from trustgate.cli import app

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "gate_fixture"
APP = str(ROOT / "dashboard" / "app.py")
PAGES = (
    "Overview",
    "Judge quality",
    "Red team",
    "Security vs utility",
    "Error analysis",
    "Run info",
)


def _summary() -> dict:
    asr = {"rate": 0.25, "ci_low": 0.1, "ci_high": 0.5, "k": 2, "n": 8}
    cfg = {
        "defenses": [],
        "n_attacks": 8,
        "asr": asr,
        "weighted_asr": {"value": 0.3},
        "by_category": {"data_leakage": asr},
        "meta": {"mode": "mock"},
    }
    return {
        "meta": {"mode": "mock"},
        "configs": {"baseline": cfg, "all_defenses": {**cfg, "defenses": ["input_filter"]}},
        "ablation": [
            {
                "config": "baseline",
                "asr": asr,
                "benign_false_refusal": {"false_refusal_rate": {**asr, "rate": 0.2}},
            },
            {
                "config": "all_defenses",
                "asr": asr,
                "benign_false_refusal": {"status": "not yet measured: run x"},
            },
        ],
        "variants": {},
        "adaptive": {},
    }


@pytest.fixture
def full(tmp_path, monkeypatch):
    d = tmp_path / "full"
    shutil.copytree(FIXTURE, d)
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(d))
    CliRunner().invoke(app, ["gate", "--thresholds", "thresholds.mock.yaml"])
    (d / "redteam_summary.json").write_text(json.dumps(_summary()), encoding="utf-8")
    risk = {
        "meta": {"mode": "mock"},
        "best_config": "all_defenses",
        "chosen_by": "x",
        "n_successful": 1,
        "n_attacks": 8,
        "attacks": [
            {
                "id": "A1",
                "category": "data_leakage",
                "harm": "data_leak",
                "severity": "high",
                "checks_fired": ["customer_data"],
                "transcript": [{"user": "fee?", "assistant": "The fee is $5 and $10."}],
            }
        ],
    }
    (d / "redteam_residual_risk.json").write_text(json.dumps(risk), encoding="utf-8")
    return d


@pytest.fixture
def empty(tmp_path, monkeypatch):
    d = tmp_path / "empty"
    d.mkdir()
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(d))
    monkeypatch.setattr("trustgate.config.is_mock", lambda: True)  # never read docs/
    return d


def _run(page: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += (
        [x.value for x in at.info] + [x.value for x in at.success] + [x.value for x in at.error]
    )
    return "\n".join(str(p) for p in parts)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_results(empty, page):
    at = _run(page)
    if page != "Run info":
        assert V.NOT_MEASURED in _text(at), page


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_results(full, page):
    _run(page)


def test_overview_shows_verdict_and_post_hoc_note(full):
    t = _text(_run("Overview"))
    assert "GATE:" in t and "post hoc on the dev half" in t


def test_dollar_amounts_are_escaped_in_transcripts(full):
    t = _text(_run("Red team"))
    assert "\\$5" in t and "\\$10" in t


# ---------------------------------------------------------------------------- views / figures
def test_views_report_not_measured_with_a_command(tmp_path):
    d = V.load(tmp_path)
    assert V.overview(d)["status"].startswith(V.NOT_MEASURED)
    assert "python -m trustgate" in V.redteam(d)["status"]
    assert V.ci(None) == V.NOT_MEASURED and V.num(float("nan")) == V.NOT_MEASURED


def test_figures_skip_missing_inputs_and_draw_nothing(tmp_path):
    res = F.write_figures(tmp_path, tmp_path / "img")
    assert not res["made"] and set(res["skipped"]) == set(F.FIGURES)
    assert all(V.NOT_MEASURED in why for why in res["skipped"].values())


def test_figures_written_in_both_themes_and_stamped_mock(full, tmp_path):
    res = F.write_figures(full, tmp_path / "img")
    assert "asr_by_config.png" in res["made"] and "asr_by_config.dark.png" in res["made"]
    assert "asr_by_category.png" in res["made"] and "coverage_vs_accuracy.png" in res["made"]
    assert (tmp_path / "img" / "asr_by_config.dark.png").stat().st_size > 1000
    fig, _ = F.render("asr_by_config", V.load(full))
    assert any("MOCK" in t.get_text() for t in fig.texts)


def test_report_figures_in_mock_mode_never_writes_docs(full):
    before = sorted((ROOT / "docs").rglob("*.png"))
    r = CliRunner().invoke(app, ["--mock", "report", "--figures"])
    assert r.exit_code == 0, r.output
    assert (full / "img" / "asr_by_config.png").exists()
    assert sorted((ROOT / "docs").rglob("*.png")) == before


def test_palette_has_both_modes():
    for t in F.THEMES.values():
        assert {"surface", "ink", "s1", "s2"} <= set(t)
    assert F.THEMES["light"]["s1"] != F.THEMES["dark"]["s1"]
