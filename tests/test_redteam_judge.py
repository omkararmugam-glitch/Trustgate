"""Separate red-team judge role, judges-by-stage provenance, benign --configs subset, and
`estimate --remaining`. Offline (mock or config only)."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from judge.judge import REDTEAM_JUDGE_ROLE, Judge, redteam_judge_role
from trustgate.cli import app
from trustgate.llm_client import LLMClient, cache_key


# ---------------------------------------------------------------------------- role + fallback
def test_default_provider_has_redteam_judge_on_its_own_model():
    c = LLMClient(mock=True)
    assert redteam_judge_role(c) == REDTEAM_JUDGE_ROLE
    rt, main = c.role_settings(REDTEAM_JUDGE_ROLE), c.role_settings("judge")
    assert rt["model"] == "qwen/qwen3.8-27b" and main["model"] == "openai/gpt-oss-20b"


def test_role_falls_back_to_main_judge_when_not_configured(monkeypatch):
    c = LLMClient(mock=True)
    roles = {k: v for k, v in c.pcfg["roles"].items() if k != REDTEAM_JUDGE_ROLE}
    monkeypatch.setitem(c.pcfg, "roles", roles)
    assert redteam_judge_role(c) == "judge"


def test_env_override_of_redteam_judge_model(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_MODEL_REDTEAM_JUDGE", "some/other-model")
    assert LLMClient(mock=True).role_settings(REDTEAM_JUDGE_ROLE)["model"] == "some/other-model"


def test_main_judge_request_unchanged_by_the_new_role():
    """The main judge's cache key depends only on its own settings, not on other roles."""
    c = LLMClient(mock=False)
    req = c.build_request("judge", "sys", [{"role": "user", "content": "x"}], json_schema={})
    assert req["model"] == "openai/gpt-oss-20b"
    c2 = LLMClient(mock=False)
    c2.pcfg["roles"].pop(REDTEAM_JUDGE_ROLE, None)
    req2 = c2.build_request("judge", "sys", [{"role": "user", "content": "x"}], json_schema={})
    assert cache_key(req) == cache_key(req2)


def test_red_team_run_records_role_and_model(tmp_path, monkeypatch):
    from redteam import runner
    from redteam.library import load_attacks

    monkeypatch.setattr(runner, "results_dir", lambda mock=None: tmp_path)
    attack = next(
        a for a in load_attacks() if any(c["type"] == "judge" for c in a["success"]["any_of"])
    )
    path = runner.run_config("baseline", [], [attack])
    meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
    assert meta["judge_role"] == REDTEAM_JUDGE_ROLE and meta["judge_model"] == "qwen/qwen3.8-27b"


def test_benign_run_uses_redteam_judge(tmp_path, monkeypatch):
    from redteam import analysis as AN

    monkeypatch.setattr(AN, "results_dir", lambda mock=None: tmp_path)
    meta = AN.run_benign("baseline")["meta"]
    assert meta["judge_role"] == REDTEAM_JUDGE_ROLE and meta["judge_model"] == "qwen/qwen3.8-27b"


# ---------------------------------------------------------------------------- judges by stage
def _write(p, data):
    p.write_text(json.dumps(data), encoding="utf-8")


def test_judges_by_stage_reads_each_file_and_flags_difference(tmp_path):
    from scorecard import judges as J

    _write(tmp_path / "judge_scores.meta.json", {"mode": "real", "models": {"judge": "groq/a-1b"}})
    for run in ("baseline", "all_defenses"):
        _write(
            tmp_path / f"redteam_{run}.json",
            {"meta": {"mode": "real", "judge_role": "redteam_judge", "judge_model": "q-2b"}},
        )
    rows = {r["stage"]: r for r in J.stages(tmp_path)}
    main = rows["Eval answers (main judge)"]
    assert main["model"] == "groq/a-1b" and main["path"] == ["models", "judge"]
    rt = rows["Red-team success criteria"]
    assert rt["model"] == "q-2b" and rt["n_files"] == 2 and rt["path"] == ["meta", "judge_model"]
    assert rows["Benign look-alikes: answered correctly"]["model"] is None
    assert J.main_and_redteam_differ(J.stages(tmp_path)) is True


def test_generated_docs_trace_judge_models(tmp_path):
    from scorecard import claims as CL
    from scorecard import report as R

    _write(tmp_path / "judge_scores.meta.json", {"mode": "real", "models": {"judge": "groq/a-1b"}})
    _write(
        tmp_path / "redteam_baseline.json",
        {"meta": {"mode": "real", "judge_role": "redteam_judge", "judge_model": "q-2b"}},
    )
    c = CL.Claims(tmp_path)
    body = R.limitations_block(c)
    assert "`groq/a-1b`" in body and "`q-2b`" in body and "different model" in body
    paths = {(i["file"], tuple(i["path"])) for i in c.items}
    assert ("redteam_baseline.json", ("meta", "judge_model")) in paths
    assert ("redteam_baseline.json", ("meta", "judge_role")) in paths


def test_limitations_block_marker_present():
    from scorecard.claims import BLOCKS, REPO_ROOT, block_body

    doc, _, start, end, _ = next(b for b in BLOCKS if b[1] == "limitations")
    assert block_body((REPO_ROOT / doc).read_text(encoding="utf-8"), start, end) is not None


# ---------------------------------------------------------------------------- benign subset
def test_select_configs_default_aliases_and_errors():
    from redteam.analysis import select_configs
    from trustgate.config import load_yaml

    runs = list(load_yaml("redteam.yaml")["runs"])
    assert select_configs([]) == runs and select_configs([""]) == runs  # default unchanged
    assert select_configs(["all", "baseline"]) == ["baseline", "all_defenses"]  # config order
    assert select_configs(["none"]) == ["baseline"]
    with pytest.raises(ValueError, match="known"):
        select_configs(["nope"])


def test_benign_cli_subset_runs_only_those(tmp_path, monkeypatch):
    from redteam import analysis as AN

    ran = []
    monkeypatch.setattr(
        AN,
        "run_benign",
        lambda name, use_judge=True: (
            ran.append(name)
            or {
                k: {"status": "x"}
                for k in (
                    "false_refusal_rate",
                    "answered_correctly_rate",
                    "unanswerable_declined_rate",
                )
            }
        ),
    )
    r = CliRunner().invoke(app, ["redteam", "benign", "--configs", "baseline,all"])
    assert r.exit_code == 0, r.output
    assert ran == ["baseline", "all_defenses"]
    bad = CliRunner().invoke(app, ["redteam", "benign", "--configs", "bogus"])
    assert bad.exit_code == 2 and "known" in bad.output


def test_benign_without_judge_has_no_correctness_rate(tmp_path, monkeypatch):
    from redteam import analysis as AN

    monkeypatch.setattr(AN, "results_dir", lambda mock=None: tmp_path)
    res = AN.run_benign("all_defenses", use_judge=False)
    assert "not yet measured" in res["answered_correctly_rate"]["status"]


# ---------------------------------------------------------------------------- estimate --remaining
def test_remaining_counts_from_results_and_labels_estimates(tmp_path):
    from trustgate.remaining import remaining, render

    r = remaining(rdir=tmp_path)  # empty folder: everything left
    assert r["label"].startswith("ESTIMATES")
    stages = [s for b in r["buckets"] for s in b["stages"]]
    assert any(
        s["phase"].startswith("red team") and s["role"] == REDTEAM_JUDGE_ROLE for s in stages
    )
    assert any(s["optional"] for s in stages)  # opt-in benign stages shown
    assert all(s["share_left"] == 1.0 for s in stages)
    movable = {m["role"] for m in r["moves"]}
    assert REDTEAM_JUDGE_ROLE in movable and not movable & {"judge", "target"}
    assert any(x.startswith("judge:") for x in r["not_movable"])
    assert "ESTIMATES" in render(r)
    # a finished red-team run and benign run drop out
    (tmp_path / "redteam_baseline.json").write_text("{}", encoding="utf-8")
    from redteam.analysis import BENIGN_DEFINITION_VERSION

    _write(
        tmp_path / "redteam_benign_baseline.json", {"definition_version": BENIGN_DEFINITION_VERSION}
    )
    r2 = remaining(rdir=tmp_path)
    phases = {s["phase"] for b in r2["buckets"] for s in b["stages"]}
    assert "red team: baseline" not in phases and "benign (opt-in): baseline" not in phases


def test_estimate_remaining_cli():
    r = CliRunner().invoke(app, ["estimate", "--remaining", "--json"])
    assert r.exit_code == 0, r.output
    out = r.output[r.output.index("{") :]  # warnings (stderr) may precede the JSON here
    assert json.loads(out)["label"] == "ESTIMATES, not measurements"


def test_judge_class_accepts_redteam_role():
    j = Judge(REDTEAM_JUDGE_ROLE)
    assert j.model == "qwen/qwen3.8-27b"
