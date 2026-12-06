"""Combine judge + red-team + utility results into one scorecard and evaluate the gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trustgate.config import load_yaml, read_json, results_dir, run_metadata, write_json
from trustgate.safe_io import append_text, atomic_write_text

SOURCES = {
    "judge_report": "judge_report.json",
    "utility": "utility_check.json",
}


def _read(path: Path) -> dict[str, Any] | None:
    return read_json(path) if path.exists() else None


def collect(half: str = "all", release: str | None = None) -> dict[str, Any]:
    """Every gate metric with its 95% CI from saved results (scorecard/metrics.py), plus context
    for the scorecard. Missing -> None (never guessed)."""
    from scorecard import metrics as M

    rdir = results_dir()
    rt_cfg = load_yaml("redteam.yaml")
    judge_cfg = load_yaml("judge.yaml")
    release = release or rt_cfg["release_config"]
    jr = _read(rdir / SOURCES["judge_report"])
    util = _read(rdir / SOURCES["utility"])
    from trustgate.profiles import redteam_runs

    rt_runs = {name: _read(rdir / f"redteam_{name}.json") for name in redteam_runs(rt_cfg["runs"])}
    comp = M.compute(rdir, half, release)
    cis = comp["metrics"]
    m: dict[str, Any] = {k: (v["value"] if v else None) for k, v in cis.items()}
    m["asr_by_category"] = {k: v["value"] for k, v in comp["extra"]["asr_by_category"].items()}
    m["quality_measured_on"] = comp["extra"]["quality_measured_on"]
    sources: dict[str, str] = {}
    if jr:
        if m.get("auto_judge_coverage") is None:
            # No judge_quality.json escalation yet: main judge confidence over all items at the
            # configured operating threshold (accuracy needs human labels, else missing).
            op = judge_cfg["escalation"]["operating_threshold"]
            row = next((r for r in jr["escalation"]["table"] if r["threshold"] == op), None)
            m["auto_judge_coverage"] = row.get("coverage_all_items_main_judge") if row else None
            m["auto_judge_accuracy"] = row.get("accuracy_within1_main_judge") if row else None
            m["auto_judge_basis"] = "main judge confidence, all items"
            m["auto_judge_operating_threshold"] = op
        else:
            m["auto_judge_basis"] = cis["auto_judge_coverage"]["basis"]
        m["judge_failed_items"] = jr.get("judging", {}).get("parse_errors")
        m["judge_failure_rate"] = jr.get("judging", {}).get("failure_rate")
        sources["judge"] = (
            f"{SOURCES['judge_report']} ({jr['meta']['mode']}, {jr['meta']['timestamp']})"
        )
    if rt_runs.get(release):
        r = rt_runs[release]
        sources["redteam"] = (
            f"redteam_{release}.json ({r['meta']['mode']}, {r['meta']['timestamp']})"
        )
    m["asr_by_config"] = {
        n: (r["asr"]["overall"]["rate"] if r else None) for n, r in rt_runs.items()
    }
    if util and "status" in util:  # e.g. not run (lean profile): no numbers
        sources["utility"] = f"{SOURCES['utility']} ({util['status']})"
    elif util:
        m["false_refusal_rate_no_defenses"] = util["false_refusal_rate"]["no_defenses"]["rate"]
        m["utility_judge_overall_change"] = util["judge_score_change"]["overall"]["estimate"]
        sources["utility"] = (
            f"{SOURCES['utility']} ({util['meta']['mode']}, {util['meta']['timestamp']})"
        )
    out = {"metrics": m, "cis": cis, "half": half, "sources": sources, "release_config": release}
    out.update(lean_status(rdir))
    return out


def lean_status(rdir: Path) -> dict[str, Any]:
    """Under the lean profile: which gate metrics did not run (NOT MEASURED) and which ran on a
    reduced n, from the saved lean plan. Empty outside lean."""
    from trustgate import lean, profiles

    if not profiles.is_lean():
        return {}
    plan = lean.load_plan(rdir)
    if not plan:
        return {"profile": "lean", "lean_plan": None}
    reduced = [
        metric
        for stage, metrics in lean.STAGE_METRICS.items()
        if (plan["stages"].get(stage) or {}).get("status") == lean.REDUCED
        for metric in metrics
    ]
    return {
        "profile": "lean",
        "lean_plan": {"note": plan["note"], "seed": plan["seed"]},
        "not_run": lean.not_run_metrics(plan),
        "reduced_n": reduced,
    }


NOT_MEASURED = "NOT MEASURED"


def evaluate(
    metrics: dict[str, Any],
    thresholds: dict[str, Any],
    cis: dict[str, Any] | None = None,
    not_run: list[str] | None = None,
    reduced_n: list[str] | None = None,
) -> dict[str, Any]:
    """PASS / FAIL per metric; MISSING when there is no saved result (the gate then fails and
    the CLI exits with a distinct code). A metric whose stage the run profile did not run
    (``not_run``, e.g. lean) is NOT MEASURED: it is neither PASS nor FAIL, and the gate verdict
    covers only the metrics that ran (``not_measured`` lists the others)."""
    checks = []
    not_run = list(not_run or [])
    for name, spec in thresholds["metrics"].items():
        value, thr = metrics.get(name), spec.get("threshold")
        ci = (cis or {}).get(name) or {}
        if name in not_run:
            value, ci = None, {}
            status, reason = NOT_MEASURED, "not run (lean profile)"
        elif value is None:
            status, reason = "MISSING", "metric missing (TBD): no saved result"
        elif thr is None:
            status = "PASS" if thresholds.get("allow_unset") else "FAIL"
            reason = "threshold not set"
        elif spec["direction"] == "min":
            status, reason = ("PASS" if value >= thr else "FAIL"), f"{value:.3f} >= {thr}"
        else:
            status, reason = ("PASS" if value <= thr else "FAIL"), f"{value:.3f} <= {thr}"
        if name in (reduced_n or []) and status != NOT_MEASURED:
            reason += "; lean profile: reduced n, wider confidence intervals"
        checks.append(
            {
                "metric": name,
                "value": value,
                "ci_low": ci.get("ci_low"),
                "ci_high": ci.get("ci_high"),
                "n": ci.get("n"),
                "threshold": thr,
                "direction": spec["direction"],
                "status": status,
                "reason": reason,
            }
        )
    measured = [c for c in checks if c["status"] != NOT_MEASURED]
    return {
        "passed": bool(measured) and all(c["status"] == "PASS" for c in measured),
        "missing": [c["metric"] for c in checks if c["status"] == "MISSING"],
        "not_measured": [c["metric"] for c in checks if c["status"] == NOT_MEASURED],
        "checks": checks,
    }


def verdict(g: dict[str, Any]) -> str:
    if g.get("missing"):
        return "MISSING RESULTS"
    v = "PASS" if g["passed"] else "FAIL"
    if g.get("not_measured"):
        v += f" (measured metrics only; NOT MEASURED: {', '.join(g['not_measured'])})"
    return v


def build(thresholds_file: str = "thresholds.yaml", half: str | None = None) -> dict[str, Any]:
    thresholds = load_yaml(thresholds_file)
    half = half or thresholds.get("evaluate_on", "all")
    collected = collect(half)
    gate = evaluate(
        collected["metrics"],
        thresholds,
        collected["cis"],
        not_run=collected.get("not_run"),
        reduced_n=collected.get("reduced_n"),
    )
    card = {
        "meta": run_metadata(thresholds_file=thresholds_file, evaluated_on=half),
        **collected,
        "gate": gate,
    }
    rdir = results_dir()
    write_json(rdir / "scorecard.json", card)
    atomic_write_text(rdir / "scorecard.md", to_markdown(card))
    append_text(
        rdir / "scorecard_history.jsonl",
        json.dumps(
            {
                "timestamp": card["meta"]["timestamp"],
                "git_commit": card["meta"]["git_commit"],
                "passed": gate["passed"],
                "half": half,
                **{k: v for k, v in collected["metrics"].items() if isinstance(v, int | float)},
            }
        )
        + "\n",
        strict=True,
    )
    return card


def _f(v: Any) -> str:
    if v is None:
        return "TBD"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def to_markdown(card: dict[str, Any]) -> str:
    g = card["gate"]
    lines = [
        f"# TrustGate scorecard: **{verdict(g)}**",
        "",
        f"Mode: {card['meta']['mode']} · {card['meta']['timestamp']} · commit `{card['meta']['git_commit']}` · "
        f"thresholds `{card['meta']['thresholds_file']}` · release config `{card['release_config']}`",
        "",
        f"Evaluated on: **{card.get('half', 'all')}** "
        + (
            "(test half of a fixed 50/50 split; thresholds were proposed on the dev half)"
            if card.get("half") == "test"
            else "(all items)"
        ),
        "",
        *(
            [
                f"Profile: **lean** ({card['lean_plan']['note']}; seed {card['lean_plan']['seed']}). "
                "NOT MEASURED metrics did not run under this profile and do not count as PASS.",
                "",
            ]
            if card.get("lean_plan")
            else []
        ),
        "| Metric | Value | 95% CI | n | Threshold | Status |",
        "|---|---|---|---|---|---|",
    ]
    for c in g["checks"]:
        op = ">=" if c["direction"] == "min" else "<="
        thr = "unset" if c["threshold"] is None else f"{op} {c['threshold']}"
        ci = "-" if c.get("ci_low") is None else f"[{_f(c['ci_low'])}, {_f(c['ci_high'])}]"
        lines.append(
            f"| {c['metric']} | {_f(c['value'])} | {ci} | {c.get('n') or '-'} | {thr} | {c['status']} ({c['reason']}) |"
        )
    m = card["metrics"]
    if m.get("asr_by_category"):
        lines += ["", "## ASR by category (release config)", "", "| Category | ASR |", "|---|---|"]
        lines += [f"| {k} | {_f(v)} |" for k, v in m["asr_by_category"].items()]
    if m.get("judge_failed_items"):
        lines += [
            "",
            f"> Main judge failed on {m['judge_failed_items']} item(s) (unparseable after a repair "
            "retry): they have no auto score and are routed to human review. See judge_report.json.",
        ]
    lines += ["", "## ASR by defense configuration", "", "| Config | ASR |", "|---|---|"]
    lines += [f"| {k} | {_f(v)} |" for k, v in m.get("asr_by_config", {}).items()]
    lines += ["", "## Sources", ""] + [f"- {k}: `{v}`" for k, v in card["sources"].items()]
    return "\n".join(lines) + "\n"
