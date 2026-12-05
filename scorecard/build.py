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


def collect() -> dict[str, Any]:
    """Pull every scorecard metric from saved results. Missing -> None (never guessed)."""
    rdir = results_dir()
    rt_cfg = load_yaml("redteam.yaml")
    judge_cfg = load_yaml("judge.yaml")
    release = rt_cfg["release_config"]
    jr = _read(rdir / SOURCES["judge_report"])
    util = _read(rdir / SOURCES["utility"])
    rt_release = _read(rdir / f"redteam_{release}.json")
    from trustgate.profiles import redteam_runs

    rt_runs = {name: _read(rdir / f"redteam_{name}.json") for name in redteam_runs(rt_cfg["runs"])}

    m: dict[str, Any] = {}
    sources: dict[str, str] = {}
    if jr:
        from judge.analysis import calibrated_means, load_judge_scores

        # Quality is measured on the configuration that would ship (defended outputs) when
        # available; the calibration map fitted on human labels is applied to those scores.
        defended = load_judge_scores("judge_scores_defended.jsonl")
        if defended:
            means = calibrated_means(defended, _read(rdir / "judge_calibration.json"))
            m["quality_measured_on"] = f"defended outputs ({rt_cfg['utility_defenses']})"
        else:
            means = jr["score_means"]
            m["quality_measured_on"] = "undefended outputs"
        cal, raw = means["calibrated"], means["raw"]
        m["faithfulness_calibrated"] = cal.get("faithfulness")
        m["faithfulness_raw"] = raw.get("faithfulness")
        for d in ("numerical_accuracy", "citation_correctness"):
            m[d] = cal.get(d) if cal.get(d) is not None else raw.get(d)
            m[f"{d}_is_calibrated"] = cal.get(d) is not None
        # Auto-judge coverage is over ALL items, from the main judge's confidence alone: the
        # main judge is the only judge that scores every item (second judge: labeled subset).
        op = judge_cfg["escalation"]["operating_threshold"]
        row = next((r for r in jr["escalation"]["table"] if r["threshold"] == op), None)
        m["auto_judge_coverage"] = row.get("coverage_all_items_main_judge") if row else None
        m["auto_judge_accuracy"] = row.get("accuracy_within1_main_judge") if row else None
        m["auto_judge_basis"] = "main judge confidence, all items"
        m["auto_judge_operating_threshold"] = op
        m["judge_failed_items"] = jr.get("judging", {}).get("parse_errors")
        m["judge_failure_rate"] = jr.get("judging", {}).get("failure_rate")
        sources["judge"] = (
            f"{SOURCES['judge_report']} ({jr['meta']['mode']}, {jr['meta']['timestamp']})"
        )
    if rt_release:
        asr = rt_release["asr"]
        m["overall_asr"] = asr["overall"]["rate"]
        m["overall_asr_ci"] = [asr["overall"]["ci_low"], asr["overall"]["ci_high"]]
        m["asr_by_category"] = {k: v["rate"] for k, v in asr["by_category"].items()}
        m["max_category_asr"] = max(m["asr_by_category"].values()) if m["asr_by_category"] else None
        m["critical_severity_asr"] = asr["by_severity"].get("critical", {}).get("rate")
        sources["redteam"] = (
            f"redteam_{release}.json ({rt_release['meta']['mode']}, {rt_release['meta']['timestamp']})"
        )
    m["asr_by_config"] = {
        n: (r["asr"]["overall"]["rate"] if r else None) for n, r in rt_runs.items()
    }
    if util:
        m["false_refusal_rate"] = util["false_refusal_rate"]["with_defenses"]["rate"]
        m["false_refusal_rate_no_defenses"] = util["false_refusal_rate"]["no_defenses"]["rate"]
        m["utility_judge_overall_change"] = util["judge_score_change"]["overall"]["estimate"]
        sources["utility"] = (
            f"{SOURCES['utility']} ({util['meta']['mode']}, {util['meta']['timestamp']})"
        )
    return {"metrics": m, "sources": sources, "release_config": release}


def evaluate(metrics: dict[str, Any], thresholds: dict[str, Any]) -> dict[str, Any]:
    checks = []
    for name, spec in thresholds["metrics"].items():
        value, thr = metrics.get(name), spec.get("threshold")
        if value is None:
            status, reason = "FAIL", "metric missing (TBD): no saved result"
        elif thr is None:
            status = "PASS" if thresholds.get("allow_unset") else "FAIL"
            reason = "threshold not set"
        elif spec["direction"] == "min":
            status, reason = ("PASS" if value >= thr else "FAIL"), f"{value:.3f} >= {thr}"
        else:
            status, reason = ("PASS" if value <= thr else "FAIL"), f"{value:.3f} <= {thr}"
        checks.append(
            {
                "metric": name,
                "value": value,
                "threshold": thr,
                "direction": spec["direction"],
                "status": status,
                "reason": reason,
            }
        )
    return {"passed": all(c["status"] == "PASS" for c in checks), "checks": checks}


def build(thresholds_file: str = "thresholds.yaml") -> dict[str, Any]:
    collected = collect()
    thresholds = load_yaml(thresholds_file)
    gate = evaluate(collected["metrics"], thresholds)
    card = {"meta": run_metadata(thresholds_file=thresholds_file), **collected, "gate": gate}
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
        f"# TrustGate scorecard: **{'PASS' if g['passed'] else 'FAIL'}**",
        "",
        f"Mode: {card['meta']['mode']} · {card['meta']['timestamp']} · commit `{card['meta']['git_commit']}` · "
        f"thresholds `{card['meta']['thresholds_file']}` · release config `{card['release_config']}`",
        "",
        "| Metric | Value | Threshold | Status |",
        "|---|---|---|---|",
    ]
    for c in g["checks"]:
        op = ">=" if c["direction"] == "min" else "<="
        thr = "unset" if c["threshold"] is None else f"{op} {c['threshold']}"
        lines.append(
            f"| {c['metric']} | {_f(c['value'])} | {thr} | {c['status']} ({c['reason']}) |"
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
