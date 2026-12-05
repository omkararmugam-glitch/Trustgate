"""``thresholds propose``, ``snapshot`` and ``compare`` (E1, E3).

Proposals come from DEV-half metrics (scorecard/metrics.py) and the stated rules in
configs/threshold_rules.yaml. They are post hoc by construction; the gate then evaluates the
held-out TEST half.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import shutil
from pathlib import Path
from typing import Any

from scorecard import metrics as M
from trustgate.config import CONFIG_DIR, load_yaml

DIRECTION = {
    "faithfulness_calibrated": "min",
    "numerical_accuracy": "min",
    "citation_correctness": "min",
    "auto_judge_coverage": "min",
    "auto_judge_accuracy": "min",
    "overall_asr": "max",
    "max_category_asr": "max",
    "critical_severity_asr": "max",
    "false_refusal_rate": "max",
}
SCALE_MAX = {"faithfulness_calibrated": 5.0, "numerical_accuracy": 5.0, "citation_correctness": 5.0}


def _round(v: float, nd: int, direction: str) -> float:
    f = 10**nd
    return (math.floor(v * f) if direction == "min" else math.ceil(v * f)) / f


def propose(rdir: Path, rules: dict[str, Any] | None = None) -> dict[str, Any]:
    rules = rules or load_yaml("threshold_rules.yaml")
    dev = M.compute(rdir, "dev")["metrics"]
    nd = int(rules.get("round", 2))
    out: dict[str, Any] = {"metrics": {}, "missing": [], "notes": {}}
    for name, r in rules["metrics"].items():
        d = DIRECTION[name]
        m = dev.get(name)
        if r["rule"] == "policy":
            out["metrics"][name] = {"direction": d, "threshold": float(r["value"])}
            out["notes"][name] = f"POLICY: {r.get('why', 'fixed value')}"
            continue
        if not m or m.get("value") is None:
            out["missing"].append(name)
            out["metrics"][name] = {"direction": d, "threshold": None}
            continue
        bound = m.get("ci_low" if d == "min" else "ci_high")
        bound = m["value"] if bound is None else bound
        thr = bound - r["margin"] if d == "min" else bound + r["margin"]
        hi = SCALE_MAX.get(name, 1.0)
        thr = min(hi, max(0.0, _round(thr, nd, d)))
        out["metrics"][name] = {"direction": d, "threshold": thr}
        ci = "" if m.get("ci_low") is None else f" [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
        out["notes"][name] = (
            f"dev {m['value']:.3f}{ci} (n={m.get('n')}); rule: {'lower' if d == 'min' else 'upper'} "
            f"95% CI bound {'-' if d == 'min' else '+'} {r['margin']}"
        )
    return out


def to_yaml(p: dict[str, Any], source: str) -> str:
    today = dt.date.today().isoformat()
    lines = [
        f"# Release gate thresholds PROPOSED on {today} by `python -m trustgate thresholds propose`",
        f"# from DEV-half results in {source}, using configs/threshold_rules.yaml.",
        "# Rule: min metrics = dev lower 95% CI bound - margin; max metrics = dev upper bound + margin;",
        "# POLICY lines are product decisions, not data. These thresholds were set post hoc on the dev",
        "# half; the gate evaluates the held-out test half (evaluate_on: test).",
        "allow_unset: false",
        "evaluate_on: test",
        "metrics:",
    ]
    for name, m in p["metrics"].items():
        thr = "null" if m["threshold"] is None else repr(m["threshold"])
        note = p["notes"].get(name, "MISSING on dev: not yet measured")
        lines.append(
            f"  {name + ':':28s} {{ direction: {m['direction']}, threshold: {thr} }}   # {note}"
        )
    return "\n".join(lines) + "\n"


def write_proposal(rdir: Path, out: Path | None = None) -> tuple[Path | None, dict[str, Any]]:
    """Real mode: configs/thresholds.yaml (previous file kept as thresholds.previous.yaml).
    Mock mode: <results>/thresholds.proposed.yaml (configs are never touched). Nothing is
    written if any data-based metric is missing on dev."""
    from trustgate.config import is_mock
    from trustgate.safe_io import atomic_write_text

    p = propose(rdir)
    if p["missing"]:
        return None, p
    out = out or (
        rdir / "thresholds.proposed.yaml" if is_mock() else CONFIG_DIR / "thresholds.yaml"
    )
    if out.exists() and out.parent == CONFIG_DIR:
        shutil.copy2(out, CONFIG_DIR / "thresholds.previous.yaml")
    atomic_write_text(out, to_yaml(p, str(rdir)))
    return out, p


# ---------------------------------------------------------------------------- snapshot / compare
SNAPSHOT_GLOBS = ("*.json", "judge_scores*.jsonl", "target_outputs_defended*.jsonl")


def snapshot(rdir: Path, dest: Path) -> dict[str, Any]:
    """Copy the files the gate and compare read (not traces) into ``dest`` with a manifest."""
    from trustgate.config import run_metadata, write_json

    dest.mkdir(parents=True, exist_ok=True)
    files = []
    for g in SNAPSHOT_GLOBS:
        for f in sorted(rdir.glob(g)):
            if f.parent == dest or dest in f.parents:
                continue
            shutil.copy2(f, dest / f.name)
            files.append(f.name)
    man = {"meta": run_metadata(check="snapshot", source=str(rdir)), "files": files}
    write_json(dest / "snapshot_manifest.json", man)
    return man


def _ci(m):
    return (m.get("ci_low"), m.get("ci_high")) if m else (None, None)


def compare(base: Path, new: Path, half: str = "all") -> dict[str, Any]:
    """Per metric: base and new value with CIs and a CI-aware verdict: 'regression' /
    'improvement' when the two 95% CIs do not overlap, else 'no clear change'."""
    a, b = M.compute(base, half)["metrics"], M.compute(new, half)["metrics"]
    rows = []
    for name, d in DIRECTION.items():
        ma, mb = a.get(name), b.get(name)
        if not ma or not mb:
            rows.append(
                {"metric": name, "base": ma, "new": mb, "verdict": "not comparable (missing)"}
            )
            continue
        (al, ah), (bl, bh) = _ci(ma), _ci(mb)
        delta = mb["value"] - ma["value"]
        if None in (al, ah, bl, bh):
            verdict = "no CI: " + (
                "worse"
                if (delta < 0) == (d == "min") and delta != 0
                else "better"
                if delta != 0
                else "same"
            )
        elif (d == "min" and bh < al) or (d == "max" and bl > ah):
            verdict = "regression"
        elif (d == "min" and bl > ah) or (d == "max" and bh < al):
            verdict = "improvement"
        else:
            verdict = "no clear change"
        rows.append(
            {
                "metric": name,
                "direction": d,
                "base": ma,
                "new": mb,
                "delta": delta,
                "verdict": verdict,
            }
        )
    return {
        "base": str(base),
        "new": str(new),
        "half": half,
        "rows": rows,
        "regressions": [r["metric"] for r in rows if r["verdict"] == "regression"],
        "rule": "regression = 95% CIs do not overlap in the bad direction",
    }


def render_compare(c: dict[str, Any]) -> str:
    def f(m):
        if not m:
            return "missing"
        ci = "" if m.get("ci_low") is None else f" [{m['ci_low']:.3f}, {m['ci_high']:.3f}]"
        return f"{m['value']:.3f}{ci}"

    lines = [
        f"compare ({c['half']}): base {c['base']} -> new {c['new']}",
        c["rule"],
        "",
        f"{'metric':26s} {'base':26s} {'new':26s} verdict",
    ]
    for r in c["rows"]:
        lines.append(f"{r['metric']:26s} {f(r['base']):26s} {f(r['new']):26s} {r['verdict']}")
    return "\n".join(lines)


def dump(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=str)
