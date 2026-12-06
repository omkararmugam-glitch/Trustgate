"""Lean profile: cache-aware subset planner, reduced/not-run stages in the judge report, the gate's
NOT MEASURED status, traced docs, benign defaults, `estimate --remaining`. Offline (mock)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judge import quality as Q
from judge import report as JR
from judge.judge import Judge
from scorecard import build as SB
from scorecard import claims as CL
from scorecard import report as R
from trustgate import evalset, lean, profiles, remaining
from trustgate.cli import app

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "gate_fixture"


@pytest.fixture
def lean_env(tmp_path, monkeypatch):
    """Lean profile active, results in a temp folder, eval answers and judge scores counted as
    done (as the planner sees them after a full run), so sizes do not depend on this machine."""
    d = tmp_path / "lean"
    d.mkdir()
    monkeypatch.setenv("TRUSTGATE_PROFILE", "lean")
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(d))

    def done(rdir, est):
        return {
            (r["phase"], r["role"]): 1.0
            for r in est["rows"]
            if r["phase"].startswith(("eval run", "judge scoring"))
        }

    monkeypatch.setattr(remaining, "done_shares", done)
    return d


def probes(cached_utility: set[str] = frozenset(), cached_pos: int = 0) -> dict:
    items = profiles.eval_items(evalset.load(), "lean")
    return {
        "utility": {
            i["id"]: {"target": i["id"] in cached_utility, "judge": i["id"] in cached_utility}
            for i in items
        },
        "position": [0] * cached_pos + [2] * (40 - cached_pos),
        "verbosity": [3] * 40,
        "robustness": [7] * 30,
    }


# ---------------------------------------------------------------------------- stratified sample
def test_stratified_prefer_takes_cached_ids_first_and_is_seeded():
    rows = [{"id": f"x{i}", "category": "a" if i < 20 else "b"} for i in range(40)]
    pref = {"x3", "x7", "x25"}
    got = profiles.stratified(rows, 10, seed=11, prefer=pref)
    assert len(got) == 10 and pref <= {r["id"] for r in got}
    assert got == profiles.stratified(rows, 10, seed=11, prefer=pref)
    assert sum(r["category"] == "a" for r in got) == 5  # strata kept


def test_stratified_without_prefer_is_unchanged():
    rows = [{"id": f"x{i}", "category": "a" if i % 3 else "b"} for i in range(30)]
    assert profiles.stratified(rows, 9, seed=11) == profiles.stratified(
        rows, 9, seed=11, prefer=None
    )


# ---------------------------------------------------------------------------- planner
def test_plan_fits_target_and_records_seed_and_note(lean_env):
    plan = lean.make_plan(2, write=True, rdir=lean_env, probes=probes())
    assert plan["fits_target"]
    assert plan["estimated_main_judge"]["days_at_daily_limit"] <= 2
    assert plan["seed"] == profiles.get("lean")["seed"] and plan["note"] == lean.NOTE
    assert plan["main_judge_bucket"].endswith("openai/gpt-oss-20b")
    saved = json.loads((lean_env / lean.PLAN_FILE).read_text(encoding="utf-8"))
    assert saved["stages"]["utility"]["ids"] == plan["stages"]["utility"]["ids"]
    for st in lean.STAGES:
        s = plan["stages"][st]
        assert s["status"] in (lean.FULL, lean.REDUCED, lean.NOT_RUN)
        assert (s["status"] == lean.NOT_RUN) == (s["n"] == 0)
        assert s["n"] == 0 or s["n"] >= min(s["min_n"], s["n_full"])
    assert plan["stages"]["benign"]["configs"] == ["baseline", "all_defenses"]


def test_generous_budget_runs_everything_at_full_n(lean_env):
    plan = lean.make_plan(1000, write=False, rdir=lean_env, probes=probes())
    assert all(plan["stages"][s]["status"] == lean.FULL for s in lean.STAGES)


def test_tight_budget_drops_verbosity_first_and_says_not_run(lean_env):
    plan = lean.make_plan(0.3, write=False, rdir=lean_env, probes=probes())
    st = plan["stages"]
    assert st["verbosity"]["status"] == lean.NOT_RUN
    assert "verbosity" in plan["dropped_by_budget"]
    assert lean.render(plan).count(lean.NOT_RUN) >= 1


def test_tiny_budget_runs_no_plan_stage(lean_env):
    plan = lean.make_plan(0.001, write=False, rdir=lean_env, probes=probes())
    assert all(plan["stages"][s]["status"] == lean.NOT_RUN for s in lean.STAGES)
    assert plan["estimated_main_judge"]["calls"] == 0


def test_impossible_budget_is_reported_not_hidden(lean_env, monkeypatch):
    # judge scoring not done yet: that work alone exceeds the budget, whatever is dropped
    monkeypatch.setattr(remaining, "done_shares", lambda rdir, est: {})
    plan = lean.make_plan(0.5, write=False, rdir=lean_env, probes=probes())
    assert not plan["fits_target"]
    assert plan["estimated_main_judge"]["days_at_daily_limit"] > 0.5
    assert "DOES NOT FIT" in lean.render(plan)


def test_cached_items_are_preferred_and_free(lean_env):
    items = profiles.eval_items(evalset.load(), "lean")
    cached = {i["id"] for i in items[:40]}
    plan = lean.make_plan(2, write=False, rdir=lean_env, probes=probes(cached, cached_pos=40))
    u = plan["stages"]["utility"]
    assert u["n_cached"] == 40 and u["n"] >= 40
    assert cached <= set(u["ids"])
    assert u["new_calls"]["judge"] == u["n"] - 40
    pos = plan["stages"]["position"]  # a fully cached test costs nothing, so it runs in full
    assert pos["status"] == lean.FULL and pos["new_calls"]["judge"] == 0


def test_utility_subset_is_what_the_utility_check_uses(lean_env):
    plan = lean.make_plan(2, write=True, rdir=lean_env, probes=probes())
    items = profiles.eval_items(evalset.load())
    got = [i["id"] for i in profiles.utility_items(items)]
    assert sorted(got) == sorted(plan["stages"]["utility"]["ids"])


def test_bias_sizes_follow_the_plan(lean_env):
    plan = lean.make_plan(0.3, write=True, rdir=lean_env, probes=probes())
    sizes = profiles.bias_sizes()
    for k in ("position", "verbosity", "robustness"):
        assert sizes[k] == plan["stages"][k]["n"]
    assert profiles.bias_sizes("full")["verbosity"] == 40


def test_other_profiles_do_not_need_a_plan(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(tmp_path))
    items = profiles.eval_items(evalset.load(), "lean")
    assert len(profiles.utility_items(items, "lean")) == len(items)  # no plan saved: full size
    assert not (tmp_path / lean.PLAN_FILE).exists()


def test_plan_lean_cli_refuses_other_profiles():
    r = CliRunner().invoke(app, ["plan-lean", "--dry-run"])
    assert r.exit_code == 2 and "--profile lean" in r.output


# ---------------------------------------------------------------------------- judge report
def _write_plan(d: Path, **status) -> dict:
    stages = {
        s: {
            "n": 0 if status.get(s) == lean.NOT_RUN else 12,
            "n_full": 40,
            "status": status.get(s, lean.REDUCED),
            "label": lean.LABELS[s],
        }
        for s in lean.STAGES
    }
    stages["utility"]["ids"] = []
    stages["benign"] = {
        "configs": ["baseline", "all_defenses"],
        "n": 2,
        "n_full": 6,
        "status": lean.REDUCED,
        "label": "Benign look-alike check (defense configurations)",
    }
    plan = {
        "meta": {"mode": "real"},
        "profile": "lean",
        "note": lean.NOTE,
        "seed": 11,
        "target_days": 2,
        "stages": stages,
    }
    (d / lean.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    return plan


def test_not_run_test_is_a_status_block_never_empty_numbers(lean_env):
    _write_plan(lean_env, verbosity=lean.NOT_RUN)
    called = []
    block = JR._bias_test("verbosity", {"verbosity": 0}, lambda n: called.append(n) or {})
    assert block["status"] == lean.NOT_RUN and not called
    assert block["lean"]["n_full"] == 40
    md = "\n".join(JR._bias_verbosity_md(block))
    assert lean.NOT_RUN in md and "| pointwise_v1" not in md


def test_reduced_test_carries_its_lean_marker(lean_env):
    _write_plan(lean_env)
    block = JR._bias_test("position", {"position": 12}, lambda n: {"n_pairs": n})
    assert block["n_pairs"] == 12
    assert block["lean"] == {
        "profile": "lean",
        "status": lean.REDUCED,
        "n": 12,
        "n_full": 40,
        "note": lean.NOTE,
    }


def test_full_profile_results_carry_no_lean_marker(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(tmp_path))
    assert "lean" not in JR._bias_test("position", {"position": 3}, lambda n: {"n_pairs": n})


def test_interpretation_says_not_run():
    out = Q.bias_interpretation(
        {
            "position": {"status": lean.NOT_RUN},
            "verbosity": {"status": lean.NOT_RUN},
            "self_preference": {"status": "not applicable"},
        },
        {"status": lean.NOT_RUN},
    )
    for k in ("position", "verbosity", "robustness"):
        assert lean.NOT_RUN in out[k]["sentence"] and "effect" not in out[k]


# ---------------------------------------------------------------------------- gate
THR = {
    "metrics": {
        "asr": {"direction": "max", "threshold": 0.2},
        "false_refusal_rate": {"direction": "max", "threshold": 0.1},
    }
}


def test_not_run_metric_is_not_measured_and_not_a_pass():
    g = SB.evaluate({"asr": 0.05, "false_refusal_rate": 0.5}, THR, not_run=["false_refusal_rate"])
    by = {c["metric"]: c for c in g["checks"]}
    assert by["false_refusal_rate"]["status"] == SB.NOT_MEASURED
    assert by["false_refusal_rate"]["value"] is None
    assert g["not_measured"] == ["false_refusal_rate"] and not g["missing"]
    assert g["passed"]  # the verdict covers the measured metric only...
    assert "NOT MEASURED: false_refusal_rate" in SB.verdict(g)  # ...and says so


def test_gate_with_nothing_measured_does_not_pass():
    g = SB.evaluate({}, THR, not_run=["asr", "false_refusal_rate"])
    assert not g["passed"] and SB.verdict(g).startswith("FAIL")


def test_reduced_metric_says_so_in_the_reason():
    g = SB.evaluate(
        {"asr": 0.05, "false_refusal_rate": 0.05}, THR, reduced_n=["false_refusal_rate"]
    )
    fr = next(c for c in g["checks"] if c["metric"] == "false_refusal_rate")
    assert fr["status"] == "PASS" and "reduced n" in fr["reason"]


def test_lean_status_maps_not_run_utility_to_gate_metric(lean_env):
    _write_plan(lean_env, utility=lean.NOT_RUN)
    s = SB.lean_status(lean_env)
    assert s["not_run"] == ["false_refusal_rate"] and s["profile"] == "lean"


def test_gate_cli_prints_not_measured(lean_env):
    shutil.copytree(FIXTURE, lean_env, dirs_exist_ok=True)
    _write_plan(lean_env, utility=lean.NOT_RUN)
    r = CliRunner().invoke(app, ["gate", "--thresholds", "thresholds.mock.yaml"])
    assert "NOT MEASURED" in r.output and "false_refusal_rate" in r.output
    card = json.loads((lean_env / "scorecard.json").read_text(encoding="utf-8"))
    fr = next(c for c in card["gate"]["checks"] if c["metric"] == "false_refusal_rate")
    assert fr["status"] == "NOT MEASURED"


# ---------------------------------------------------------------------------- docs
@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    shutil.copy(ROOT / "README.md", root / "README.md")
    for doc, *_ in CL.BLOCKS:
        if doc.startswith("docs/"):
            shutil.copy(ROOT / doc, root / doc)
    return root


def test_docs_state_profile_sizes_and_note_traced(lean_env, repo):
    shutil.copytree(FIXTURE, lean_env, dirs_exist_ok=True)
    _write_plan(lean_env, verbosity=lean.NOT_RUN)
    R.write_all(rdir=lean_env, root=repo, refuse_mock=False)
    for doc in ("README.md", "docs/FINDINGS.md", "docs/JUDGE_MODEL_CARD.md", "docs/LIMITATIONS.md"):
        text = (repo / doc).read_text(encoding="utf-8")
        assert lean.NOTE in text and "| Judge verbosity bias | 0 | 40 |" in text, doc
    lim = (repo / "docs" / "LIMITATIONS.md").read_text(encoding="utf-8")
    assert "**Did not run (not run (lean profile)):** Judge verbosity bias." in lim
    assert "**Ran on subsets" in lim and "Judge position bias" in lim
    man = json.loads((repo / "docs" / "claims.json").read_text(encoding="utf-8"))
    assert any(c["file"] == lean.PLAN_FILE for c in man["claims"])
    r = CL.verify(root=repo)  # follows the manifest's results_dir
    assert r["ok"], r["problems"]
    plan = json.loads((lean_env / lean.PLAN_FILE).read_text(encoding="utf-8"))
    plan["stages"]["position"]["n"] = 13
    (lean_env / lean.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    r = CL.verify(root=repo)
    assert not r["ok"] and any("lean_plan.json" in p for p in r["problems"])


def test_dashboard_view_shows_profile_and_not_measured(lean_env):
    plan = _write_plan(lean_env, utility=lean.NOT_RUN)
    from scorecard import views as V

    p = V.profile({"lean_plan": plan})
    assert p["profile"] == "lean" and p["note"] == lean.NOTE
    assert {r["status"] for r in p["rows"]} >= {lean.NOT_RUN, lean.REDUCED}
    card = {
        "gate": SB.evaluate({"asr": 0.1}, THR, not_run=["false_refusal_rate"]),
        "meta": {},
    }
    o = V.overview({"scorecard": card})
    assert o["not_measured"] == ["false_refusal_rate"]
    row = next(r for r in o["rows"] if r["metric"] == "false_refusal_rate")
    assert row["value (95% CI)"].startswith("NOT MEASURED") and row["n"] is None


# ---------------------------------------------------------------------------- benign, remaining
def test_lean_benign_defaults_to_baseline_and_all_defenses():
    from redteam.analysis import select_configs

    assert select_configs(profiles.benign_configs("lean")) == ["baseline", "all_defenses"]
    assert profiles.benign_configs("full") is None


def test_benign_cli_uses_the_profile_default(lean_env, monkeypatch):
    import redteam.analysis as RA

    ran = []
    monkeypatch.setattr(
        RA,
        "run_benign",
        lambda n, use_judge=True: (
            ran.append(n)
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
    r = CliRunner().invoke(app, ["redteam", "benign", "--no-judge"])
    assert r.exit_code == 0, r.output
    assert ran == ["baseline", "all_defenses"]


def test_remaining_under_lean_uses_plan_sizes(lean_env):
    plan = lean.make_plan(2, write=True, rdir=lean_env, probes=probes())
    r = remaining.remaining(lean_env, "lean")
    assert r["profile"] == "lean" and r["lean"]["plan"]
    assert r["lean"]["sizes"]["utility"]["n"] == plan["stages"]["utility"]["n"]
    rows = [s for b in r["buckets"] for s in b["stages"] if s["sized_by_lean_plan"]]
    assert rows
    for s in rows:
        stage = remaining.PLAN_PHASES[s["phase"]]
        assert s["calls"] == plan["stages"][stage]["new_calls"][s["role"]]
    main = next(b for b in r["buckets"] if b["bucket"] == r["main_judge_bucket"])
    assert main["days_at_daily_limit"] == plan["estimated_main_judge"]["days_at_daily_limit"]
    benign = {s["phase"] for b in r["buckets"] for s in b["stages"] if "benign" in s["phase"]}
    assert all(p.endswith(("baseline", "all_defenses")) for p in benign)


# ---------------------------------------------------------------------------- cache probe
def test_cache_probe_builds_exactly_the_compare_request(monkeypatch):
    j = Judge("judge")
    item = {
        "question": "q?",
        "contexts": [{"chunk_id": "D#1", "text": "t"}],
        "reference_answer": "r",
        "answer": "a",
    }
    seen = {}

    class Resp:
        text = '{"winner": "A"}'

    def complete(role, system, messages, **kw):
        seen.update(role=role, system=system, messages=messages, schema=kw.get("json_schema"))
        return Resp()

    monkeypatch.setattr(j.client, "complete", complete)
    j.compare(item, "first", "second")
    system, messages = j._pairwise_request(item, "first", "second")
    assert (system, messages) == (seen["system"], seen["messages"])
    assert not j.is_cached_compare(item, "first", "second")  # mock: never cached


# ---------------------------------------------------------------------------- lean red team
ABLATION = ["input_filter", "hardened_prompt", "output_filter", "least_privilege"]


def test_lean_red_team_runs_baseline_and_all_defenses_only():
    from trustgate.config import load_yaml

    runs = load_yaml("redteam.yaml")["runs"]
    assert list(profiles.redteam_runs(runs, "lean")) == ["baseline", "all_defenses"]
    assert profiles.get("lean")["redteam"]["n_attacks"] == "all"
    assert list(profiles.redteam_runs(runs, "full")) == list(runs)


def test_plan_records_red_team_scope_and_opt_in_extras_off(lean_env):
    plan = lean.make_plan(2, write=False, rdir=lean_env, probes=probes())
    rt = plan["stages"]["redteam"]
    assert rt["configs"] == ["baseline", "all_defenses"] and rt["not_run_configs"] == ABLATION
    assert rt["status"] == lean.REDUCED and rt["run_later"].endswith("redteam run --missing")
    assert {k: v["status"] for k, v in plan["off"].items()} == {
        "variants": lean.NOT_RUN,
        "adaptive": lean.NOT_RUN,
    }
    text = lean.render(plan)
    assert "input_filter" in text and "Adaptive attacker: not run (lean profile)" in text


def test_lean_estimate_counts_no_ablation_red_team(lean_env):
    lean.make_plan(2, write=True, rdir=lean_env, probes=probes())
    r = remaining.remaining(lean_env, "lean")
    phases = {s["phase"] for b in r["buckets"] for s in b["stages"]}
    assert {"red team: baseline", "red team: all_defenses"} <= phases
    assert not any(p.removeprefix("red team: ") in ABLATION for p in phases)
    full = remaining.remaining(lean_env, "full")
    assert any(s["phase"] == "red team: input_filter" for b in full["buckets"] for s in b["stages"])


def test_ablation_configs_are_not_run_in_the_summary(lean_env):
    import redteam.analysis as RA

    shutil.copytree(FIXTURE, lean_env, dirs_exist_ok=True)
    s = RA.build()
    assert s["lean"]["not_run_configs"] == ABLATION
    for name in ABLATION:
        st = s["configs"][name]["status"]
        assert st.startswith(lean.NOT_RUN) and f"redteam run --configs {name}" in st
        row = next(a for a in s["ablation"] if a["config"] == name)
        assert row["benign_false_refusal"]["status"].startswith(lean.NOT_RUN)
        assert row["utility"]["status"].startswith(lean.NOT_RUN)
    assert "asr" in s["configs"]["baseline"] and "asr" in s["configs"]["all_defenses"]
    from scorecard import views as V

    rows = {r["config"]: r for r in V.redteam({"redteam_summary": s})["rows"]}
    assert rows["input_filter"]["ASR (95% CI)"].startswith(lean.NOT_RUN)
    trade = {r["config"]: r for r in V.tradeoff({"redteam_summary": s})["rows"]}
    assert trade["output_filter"]["ASR (95% CI)"].startswith(lean.NOT_RUN)


def test_full_profile_still_says_not_yet_measured(tmp_path, monkeypatch):
    import redteam.analysis as RA

    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(tmp_path))
    v = RA.config_view("input_filter", ["input_filter"], {})
    assert v["status"].startswith("not yet measured")


def test_docs_mark_ablation_not_run_and_verify(lean_env, repo):
    import redteam.analysis as RA

    shutil.copytree(FIXTURE, lean_env, dirs_exist_ok=True)
    plan = lean.make_plan(2, write=True, rdir=lean_env, probes=probes())
    plan["meta"]["mode"] = "real"
    (lean_env / lean.PLAN_FILE).write_text(json.dumps(plan), encoding="utf-8")
    RA.build()
    R.write_all(rdir=lean_env, root=repo, refuse_mock=False)
    for doc in ("README.md", "docs/FINDINGS.md"):
        text = (repo / doc).read_text(encoding="utf-8")
        assert "| `input_filter` | not run (lean profile): run later with" in text, doc
    findings = (repo / "docs" / "FINDINGS.md").read_text(encoding="utf-8")
    assert "Red-team mutator variants: not run (lean profile), opt-in" in findings
    lim = (repo / "docs" / "LIMITATIONS.md").read_text(encoding="utf-8")
    assert "red team on `least_privilege`" in lim and "Adaptive attacker (opt-in)" in lim
    assert "| Red team, all attacks (defense configurations) | 2 | 6 |" in lim
    r = CL.verify(root=repo)
    assert r["ok"], r["problems"]


def test_run_missing_runs_only_configs_without_results(lean_env, monkeypatch):
    import redteam.runner as RR

    for n in ("baseline", "all_defenses", "input_filter"):
        (lean_env / f"redteam_{n}.json").write_text("{}", encoding="utf-8")
    seen = []
    monkeypatch.setattr(RR, "run_all", lambda names, use_judge=True: seen.append(names) or {})
    r = CliRunner().invoke(app, ["redteam", "run", "--missing"])
    assert r.exit_code == 0, r.output
    assert seen == [["hardened_prompt", "output_filter", "least_privilege"]]
    CliRunner().invoke(app, ["redteam", "run", "--configs", "output_filter,none"])
    assert seen[-1] == ["baseline", "output_filter"]
    r = CliRunner().invoke(app, ["redteam", "run", "--configs", "nope"])
    assert r.exit_code == 2 and "unknown configuration" in r.output


def test_opt_in_extras_warn_under_lean(lean_env, capsys):
    from trustgate import cli

    cli._lean_opt_in_note("variants")
    assert "off by default" in capsys.readouterr().out
