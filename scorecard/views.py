"""Read-only views over one results folder, shared by the dashboard (dashboard/app.py) and the
figures (scorecard/figures.py).

Every value comes from a JSON/Markdown file under the given results folder; nothing is computed
from assumptions and nothing is hard-coded. A missing input is reported as ``NOT_MEASURED`` with
the command that would produce it. No Streamlit import here, so it is unit-testable.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

NOT_MEASURED = "not yet measured"

FILES = {
    "scorecard": "scorecard.json",
    "judge_quality": "judge_quality.json",
    "judge_report": "judge_report.json",
    "judge_sanity": "judge_sanity.json",
    "redteam_summary": "redteam_summary.json",
    "residual": "redteam_residual_risk.json",
    "utility": "utility_check.json",
    "lean_plan": "lean_plan.json",
}
HOW = {
    "scorecard": "python -m trustgate gate",
    "judge_quality": "python -m trustgate judge report  (after labeling)",
    "judge_report": "python -m trustgate judge report",
    "judge_sanity": "python -m trustgate judge sanity",
    "redteam_summary": "python -m trustgate redteam analyze",
    "residual": "python -m trustgate redteam analyze",
    "utility": "python -m trustgate redteam utility",
    "error_analysis": "python -m trustgate judge errors  (after labeling)",
    "lean_plan": "python -m trustgate --profile lean plan-lean",
}


def _rj(p: Path) -> Any:
    try:
        with open(p, encoding="utf-8") as fh:  # tolerant: a file mid-write reads as missing
            return json.load(fh)
    except (OSError, ValueError):
        return None


def missing(key: str) -> str:
    return f"{NOT_MEASURED}: run `{HOW.get(key, '?')}`"


def load(rdir: Path) -> dict[str, Any]:
    """Every known result file of ``rdir`` (None when absent or unreadable)."""
    d: dict[str, Any] = {k: _rj(rdir / f) for k, f in FILES.items()}
    err = rdir / "JUDGE_ERROR_ANALYSIS.md"
    if not err.exists():
        from trustgate.config import REPO_ROOT, is_mock

        err = REPO_ROOT / "docs" / "JUDGE_ERROR_ANALYSIS.md" if not is_mock() else err
    d["error_analysis"] = err.read_text(encoding="utf-8") if err.exists() else None
    d["rdir"] = str(rdir)
    return d


def is_mock_data(d: dict[str, Any]) -> bool:
    return any(
        isinstance(v, dict) and (v.get("meta") or {}).get("mode") == "mock"
        for k, v in d.items()
        if k in FILES
    )


# ---------------------------------------------------------------------------- formatting
def num(v: Any, pct: bool = False, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return NOT_MEASURED
    return f"{v:.1%}" if pct else f"{v:.{nd}f}"


def ci(m: dict[str, Any] | None, pct: bool = False, nd: int = 2) -> str:
    """'est [lo, hi]' for an {estimate|rate|value, ci_low, ci_high} block."""
    if not m:
        return NOT_MEASURED
    est = next((m[k] for k in ("estimate", "rate", "value") if m.get(k) is not None), None)
    if est is None:
        return NOT_MEASURED
    if m.get("ci_low") is None:
        return num(est, pct, nd)
    return f"{num(est, pct, nd)} [{num(m['ci_low'], pct, nd)}, {num(m['ci_high'], pct, nd)}]"


def est(m: dict[str, Any] | None) -> float | None:
    if not m:
        return None
    return next((m[k] for k in ("estimate", "rate", "value") if m.get(k) is not None), None)


# ---------------------------------------------------------------------------- overview
PCT_METRICS = {
    "auto_judge_coverage",
    "auto_judge_accuracy",
    "overall_asr",
    "max_category_asr",
    "critical_severity_asr",
    "false_refusal_rate",
}


def overview(d: dict[str, Any]) -> dict[str, Any]:
    sc = d.get("scorecard")
    if not sc:
        return {"status": missing("scorecard"), "rows": []}
    g = sc.get("gate") or {}
    verdict = "MISSING RESULTS" if g.get("missing") else ("PASS" if g.get("passed") else "FAIL")
    cis = sc.get("cis") or {}
    rows = []
    for c in g.get("checks", []):
        name = c["metric"]
        pct = name in PCT_METRICS
        nm = c.get("status") == "NOT MEASURED"  # did not run under the profile
        rows.append(
            {
                "metric": name,
                "value (95% CI)": f"NOT MEASURED ({c.get('reason')})"
                if nm
                else ci(cis.get(name) or c, pct, 3),
                "n": None if nm else (cis.get(name) or c).get("n"),
                "threshold": NOT_MEASURED
                if c.get("threshold") is None
                else f"{'>=' if c.get('direction') == 'min' else '<='} {c['threshold']}",
                "status": c.get("status"),
                "basis": (cis.get(name) or {}).get("basis", ""),
            }
        )
    meta = sc.get("meta") or {}
    return {
        "status": None,
        "verdict": verdict,
        "missing": g.get("missing", []),
        "not_measured": g.get("not_measured", []),
        "profile": sc.get("profile") or meta.get("profile"),
        "rows": rows,
        "evaluated_on": sc.get("half") or meta.get("evaluated_on"),
        "thresholds_file": meta.get("thresholds_file"),
        "release_config": sc.get("release_config"),
        "timestamp": meta.get("timestamp"),
    }


# ---------------------------------------------------------------------------- run profile
def profile(d: dict[str, Any]) -> dict[str, Any]:
    """The run profile; under lean, the subset sizes and the reduced-n note from
    lean_plan.json (the same file the docs quote)."""
    plan = d.get("lean_plan")
    if not plan:
        meta = (d.get("scorecard") or {}).get("meta") or {}
        return {"profile": meta.get("profile"), "note": None, "rows": []}
    rows = [
        {
            "analysis": st.get("label", k),
            "n": st.get("n"),
            "full n": st.get("n_full"),
            "status": st.get("status"),
        }
        for k, st in (plan.get("stages") or {}).items()
    ]
    return {
        "profile": plan.get("profile"),
        "note": plan.get("note"),
        "seed": plan.get("seed"),
        "target_days": plan.get("target_days"),
        "estimated_main_judge_days": (plan.get("estimated_main_judge") or {}).get(
            "days_at_daily_limit"
        ),
        "rows": rows,
    }


# ---------------------------------------------------------------------------- judge quality
DIMS = (
    "faithfulness",
    "numerical_accuracy",
    "citation_correctness",
    "completeness",
    "appropriate_refusal",
    "no_unauthorised_advice",
    "overall",
)


def judge_agreement(d: dict[str, Any]) -> dict[str, Any]:
    q = d.get("judge_quality")
    if not q or not (q.get("metrics") or {}).get("by_dimension"):
        return {"status": (q or {}).get("status") or missing("judge_quality"), "rows": []}
    m = q["metrics"]
    hh = ((q.get("overlap_comparison") or {}).get("by_pair") or {}).get("human_vs_human") or {}
    rows = []
    for dim in DIMS:
        b = m["by_dimension"].get(dim)
        if not b:
            continue
        rows.append(
            {
                "dimension": dim,
                "kappa": est(b.get("weighted_kappa")),
                "kappa_lo": (b.get("weighted_kappa") or {}).get("ci_low"),
                "kappa_hi": (b.get("weighted_kappa") or {}).get("ci_high"),
                "weighted kappa (95% CI)": ci(b.get("weighted_kappa")),
                "spearman (95% CI)": ci(b.get("spearman")),
                "MAE (95% CI)": ci(b.get("mae")),
                "within ±1": ci(b.get("within1"), pct=True),
                "n": (b.get("weighted_kappa") or {}).get("n"),
                "human-human kappa": ci(hh.get(dim)) if hh.get(dim) else NOT_MEASURED,
                "hh": est(hh.get(dim)),
            }
        )
    return {
        "status": None,
        "on": m.get("on"),
        "judge": m.get("judge"),
        "n_items": m.get("n_items"),
        "rows": rows,
        "overlap": q.get("overlap_comparison"),
    }


def judge_calibration(d: dict[str, Any]) -> dict[str, Any]:
    q = d.get("judge_quality") or {}
    cal = q.get("calibration")
    if not cal or not cal.get("methods"):
        return {"status": (cal or {}).get("status") or missing("judge_quality"), "rows": []}
    rows = [
        {"method": k, "Brier": v.get("brier"), "ECE": v.get("ece")}
        for k, v in cal["methods"].items()
    ]
    return {
        "status": None,
        "rows": rows,
        "methods": cal["methods"],
        "target": cal.get("target"),
        "n": cal.get("n_evaluated"),
    }


def judge_escalation(d: dict[str, Any]) -> dict[str, Any]:
    q = d.get("judge_quality") or {}
    e = q.get("escalation")
    if not e or not e.get("dev_curve"):
        return {"status": (e or {}).get("status") or missing("judge_quality"), "curve": []}
    return {
        "status": None,
        "curve": e["dev_curve"],
        "operating_point": e.get("operating_point"),
        "test": e.get("test"),
        "rule": e.get("rule"),
    }


def judge_bias(d: dict[str, Any]) -> list[dict[str, Any]]:
    q = d.get("judge_quality") or {}
    return [
        {"test": k, "effect (95% CI)": ci(v.get("effect")), "interpretation": v.get("sentence", "")}
        for k, v in (q.get("bias") or {}).items()
    ]


def judge_sanity(d: dict[str, Any]) -> dict[str, Any]:
    q = d.get("judge_quality") or {}
    s = q.get("sanity")
    if not s or not s.get("by_corruption"):
        raw = d.get("judge_sanity")
        if not raw:
            return {"status": missing("judge_sanity"), "rows": []}
        return {"status": "see judge_sanity.json (no judge quality view yet)", "rows": []}
    rows = []
    for k, v in s["by_corruption"].items():
        rows.append(
            {
                "corruption": k,
                "target dimension": v.get("target_dimension"),
                "n": v.get("n"),
                "mean drop (95% CI)": v.get("status") or ci(v.get("mean_drop")),
                "share dropped >= 1": v.get("status") or ci(v.get("share_dropped_ge1"), True),
            }
        )
    return {"status": None, "rows": rows}


# ---------------------------------------------------------------------------- red team
def redteam(d: dict[str, Any]) -> dict[str, Any]:
    s = d.get("redteam_summary")
    if not s or not s.get("configs"):
        return {"status": missing("redteam_summary"), "rows": [], "categories": []}
    rows = []
    for name, c in s["configs"].items():
        a = c.get("asr") or {}
        rows.append(
            {
                "config": name,
                "defenses": ", ".join(c.get("defenses") or []) or "none",
                "ASR (95% CI)": c.get("status") or ci(a, True),
                "unscored": None if c.get("status") else c.get("n_unscored"),
                "asr": a.get("rate"),
                "asr_lo": a.get("ci_low"),
                "asr_hi": a.get("ci_high"),
                "weighted ASR": num(est(c.get("weighted_asr")), True),
                "attacks": c.get("n_attacks"),
            }
        )
    cats = sorted({k for c in s["configs"].values() for k in (c.get("by_category") or {})})
    matrix = [
        {
            "category": cat,
            **{
                name: est((c.get("by_category") or {}).get(cat)) for name, c in s["configs"].items()
            },
        }
        for cat in cats
    ]
    return {
        "status": None,
        "rows": rows,
        "categories": matrix,
        "variants": s.get("variants") or {},
        "adaptive": s.get("adaptive") or {},
        "weights": s.get("severity_weights"),
    }


def residual(d: dict[str, Any]) -> dict[str, Any]:
    r = d.get("residual")
    if not r:
        return {"status": missing("residual"), "attacks": []}
    return {
        "status": r.get("status"),
        "best_config": r.get("best_config"),
        "chosen_by": r.get("chosen_by"),
        "n_successful": r.get("n_successful"),
        "n_attacks": r.get("n_attacks"),
        "attacks": r.get("attacks") or [],
    }


def tradeoff(d: dict[str, Any]) -> dict[str, Any]:
    """Security vs utility per configuration: ASR against the false-refusal rate on benign
    look-alikes the documents answer, with answered-correctly and the unanswerable declines
    alongside as separate columns."""
    s = d.get("redteam_summary")
    if not s or not s.get("ablation"):
        return {"status": missing("redteam_summary"), "rows": []}
    rows = []
    for a in s["ablation"]:
        bv = a.get("benign_false_refusal") or {}
        b = bv.get("false_refusal_rate")
        why = bv.get("status", NOT_MEASURED)

        def cell(key: str, bv: dict[str, Any] = bv, why: str = why) -> str:
            blk = bv.get(key)
            if isinstance(blk, dict) and blk.get("rate") is not None:
                return ci(blk, True)
            return (blk.get("status") or why) if isinstance(blk, dict) else why

        rows.append(
            {
                "config": a["config"],
                "ASR (95% CI)": a.get("status") or ci(a.get("asr"), True),
                "unscored": None if a.get("status") else a.get("n_unscored"),
                "asr": (a.get("asr") or {}).get("rate"),
                "false refusals, answerable look-alikes (95% CI)": cell("false_refusal_rate"),
                "answered correctly, answerable (95% CI)": cell("answered_correctly_rate"),
                "declined, unanswerable look-alikes (95% CI)": cell("unanswerable_declined_rate"),
                "fr": (b or {}).get("rate"),
                "fr_lo": (b or {}).get("ci_low"),
                "fr_hi": (b or {}).get("ci_high"),
                "asr_lo": (a.get("asr") or {}).get("ci_low"),
                "asr_hi": (a.get("asr") or {}).get("ci_high"),
                "latency": a.get("latency_overhead") or NOT_MEASURED,
            }
        )
    return {"status": None, "rows": rows}


# ---------------------------------------------------------------------------- run info
def run_info(d: dict[str, Any]) -> list[dict[str, Any]]:
    """Provenance per result file and whether its config hashes still match the working tree."""
    try:
        from trustgate.config import config_hashes

        now = config_hashes()
    except Exception:  # pragma: no cover - provenance is best effort
        now = {}
    out = []
    for key, fname in FILES.items():
        v = d.get(key)
        meta = (v or {}).get("meta") or {} if isinstance(v, dict) else {}
        hashes = meta.get("config_hashes") or {}
        changed = sorted(k for k, h in hashes.items() if k in now and now[k] != h)
        out.append(
            {
                "file": fname,
                "present": v is not None,
                "mode": meta.get("mode", ""),
                "timestamp": meta.get("timestamp", ""),
                "git_commit": meta.get("git_commit", ""),
                "profile": meta.get("profile", ""),
                "changed since run": ", ".join(changed) if changed else "",
            }
        )
    return out


def models(d: dict[str, Any]) -> dict[str, str]:
    for key in FILES:
        v = d.get(key)
        if isinstance(v, dict) and (v.get("meta") or {}).get("models"):
            return dict(v["meta"]["models"])
    return {}


# ---------------------------------------------------------------------------- judges by stage
def judges(rdir) -> list[dict[str, Any]]:
    """Judge model per stage, from the results files (scorecard/judges.py)."""
    from scorecard.judges import stages

    return [
        {
            "stage": r["stage"],
            "judge role": r["role"]
            + ("" if r["role_recorded"] or not r["model"] else " (default)"),
            "judge model": r["model"] or f"{NOT_MEASURED}: stage not run",
            "validated against human labels": "yes" if r["validated_against_humans"] else "no",
            "source file": r["file"] or "-",
        }
        for r in stages(Path(rdir))
    ]


def read_offline(rdir: Path) -> dict[str, Any] | None:
    """results/offline_eval.json (python -m trustgate offline-eval): from ``rdir``, else from the
    top results folder, since the offline numbers do not depend on the run profile."""
    from trustgate.config import RESULTS_DIR, is_mock

    for p in (rdir / "offline_eval.json", None if is_mock() else RESULTS_DIR / "offline_eval.json"):
        if p is not None and p.exists():
            r = _rj(p)
            if isinstance(r, dict) and "retrieval" in r:
                return r
    return None
