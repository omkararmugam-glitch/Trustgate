"""Part G/H: generated doc blocks and verify-claims. Offline; writes only to temp folders."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scorecard import claims as CL
from scorecard import report as R
from trustgate.cli import app

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "gate_fixture"


@pytest.fixture
def repo(tmp_path):
    """A temp copy of the docs that carry generated blocks."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    shutil.copy(ROOT / "README.md", root / "README.md")
    for doc, *_ in CL.BLOCKS:
        if doc.startswith("docs/"):
            shutil.copy(ROOT / doc, root / doc)
    return root


@pytest.fixture
def rdir(tmp_path, monkeypatch):
    d = tmp_path / "res"
    shutil.copytree(FIXTURE, d)
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(d))
    CliRunner().invoke(app, ["gate", "--thresholds", "thresholds.mock.yaml"])
    return d


def test_committed_docs_pass_verify_claims():
    r = CL.verify(ROOT / "results", root=ROOT)
    assert r["ok"], r["problems"]


def test_every_block_marker_exists_in_the_committed_docs():
    for doc, _bid, start, end, _ in CL.BLOCKS:
        assert CL.block_body((ROOT / doc).read_text(encoding="utf-8"), start, end) is not None, doc


def test_readme_states_post_hoc_thresholds():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "set post hoc on the dev half" in text and "test half" in text


def test_findings_has_author_section_placeholder():
    text = (ROOT / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    assert "## Author's interpretation" in text and "TO BE WRITTEN BY THE AUTHOR" in text


def test_generation_refuses_mock_results(rdir, repo):
    with pytest.raises(RuntimeError, match="mock"):
        R.write_all(rdir=rdir, root=repo)


def test_generate_then_verify_round_trip(rdir, repo):
    out = R.write_all(rdir=rdir, root=repo, refuse_mock=False)
    assert {"readme", "findings", "resume", "modelcard", "manifest"} <= set(out)
    man = json.loads((repo / "docs" / "claims.json").read_text(encoding="utf-8"))
    assert man["claims"] and all(c["file"] and c["path"] for c in man["claims"])
    r = CL.verify(rdir, root=repo)
    assert r["ok"], r["problems"]
    assert r["n_checked_against_source"] >= len(man["claims"])
    readme = (repo / "README.md").read_text(encoding="utf-8")
    assert "Release gate:" in readme and "post hoc" in readme


def test_hand_edited_number_is_caught(rdir, repo):
    R.write_all(rdir=rdir, root=repo, refuse_mock=False)
    p = repo / "README.md"
    text = p.read_text(encoding="utf-8")
    end = text.index(CL.BLOCKS[0][3])
    p.write_text(text[:end] + "Extra claim: 97.5% of everything.\n" + text[end:], encoding="utf-8")
    r = CL.verify(rdir, root=repo)
    assert not r["ok"]
    assert any("97.5%" in x for x in r["problems"]) and any("hand edit" in x for x in r["problems"])


def test_changed_source_value_is_caught(rdir, repo):
    R.write_all(rdir=rdir, root=repo, refuse_mock=False)
    sc = json.loads((rdir / "scorecard.json").read_text(encoding="utf-8"))
    sc["gate"]["checks"][0]["value"] = 1.234
    (rdir / "scorecard.json").write_text(json.dumps(sc), encoding="utf-8")
    r = CL.verify(rdir, root=repo)
    assert not r["ok"] and any("docs say" in x for x in r["problems"])
    assert any("changed since" in n for n in r["notes"])


def test_ci_without_results_checks_text_only(rdir, repo, tmp_path):
    R.write_all(rdir=rdir, root=repo, refuse_mock=False)
    r = CL.verify(tmp_path / "nothing", root=repo)
    assert r["ok"] and r["n_source_absent"] == r["n_claims"]
    assert any("not present" in n for n in r["notes"])


def test_missing_results_give_not_yet_measured(tmp_path, repo):
    empty = tmp_path / "empty"
    empty.mkdir()
    R.write_all(rdir=empty, root=repo)
    text = (repo / "README.md").read_text(encoding="utf-8")
    assert "not yet measured" in text
    assert CL.verify(empty, root=repo)["ok"]


def test_resume_bullets_fill_only_when_numbers_exist(tmp_path, rdir):
    empty = tmp_path / "e"
    empty.mkdir()
    body = R.resume_block(CL.Claims(empty))
    assert body.count("not yet measured") == 5
    filled = R.resume_block(CL.Claims(rdir, refuse_mock=False))
    assert "release gate" in filled


def test_verify_claims_cli_exit_code(monkeypatch):
    r = CliRunner().invoke(app, ["verify-claims"])
    assert r.exit_code == 0 and "verify-claims: OK" in r.output


def test_report_readme_in_mock_mode_writes_no_docs(rdir):
    before = (ROOT / "README.md").read_text(encoding="utf-8")
    r = CliRunner().invoke(app, ["--mock", "report", "--readme"])
    assert r.exit_code == 0 and "skipped" in r.output
    assert (ROOT / "README.md").read_text(encoding="utf-8") == before


def test_uncovered_error_analysis_is_declared_everywhere():
    assert "docs/JUDGE_ERROR_ANALYSIS.md" in CL.UNCOVERED
    r = CliRunner().invoke(app, ["verify-claims"])
    assert "not covered: docs/JUDGE_ERROR_ANALYSIS.md" in r.output
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "JUDGE_ERROR_ANALYSIS.md" in readme and "**not** covered" in readme
    doc = (ROOT / "docs" / "JUDGE_ERROR_ANALYSIS.md").read_text(encoding="utf-8")
    assert "not covered by `verify-claims`" in doc
