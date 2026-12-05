"""Generate README results table, docs/results.md and resume/demo drafts from REAL results only.

Every number is read from a file in ``results/`` (never ``results/mock/``). Anything missing is
written as TBD. Each table names the file it came from, so every number can be traced.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from trustgate.config import REPO_ROOT, RESULTS_DIR, load_yaml, read_json

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def _load(name: str) -> dict[str, Any] | None:
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    data = read_json(path)
    if (data.get("meta") or {}).get("mode") == "mock":
        raise RuntimeError(f"{path} is a mock result; refusing to publish it.")
    return data


def _n(v: Any, pct: bool = False, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "TBD"
    return f"{v:.1%}" if pct else f"{v:.{nd}f}"


def _ci(m: dict[str, Any] | None, pct: bool = False) -> str:
    if not m or m.get("estimate", m.get("rate")) is None:
        return "TBD"
    est = m.get("estimate", m.get("rate"))
    if isinstance(est, float) and math.isnan(est):
        return "TBD"
    return f"{_n(est, pct)} [{_n(m['ci_low'], pct)}, {_n(m['ci_high'], pct)}]"


def gather() -> dict[str, Any]:
    runs = list(load_yaml("redteam.yaml")["runs"])
    return {
        "judge": _load("judge_report.json"),
        "utility": _load("utility_check.json"),
        "scorecard": _load("scorecard.json"),
        "redteam": {n: _load(f"redteam_{n}.json") for n in runs},
    }


def headline(g: dict[str, Any]) -> dict[str, str]:
    """Named values used by README, resume bullets and demo script (TBD when absent)."""
    j, u, sc = g["judge"], g["utility"], g["scorecard"]
    base, rel = (
        g["redteam"].get("baseline"),
        g["redteam"].get(load_yaml("redteam.yaml")["release_config"]),
    )
    rel_judge = None
    kappa = hh = None
    if j and "judge_vs_human" in j["agreement"]:
        from judge.analysis import release_key

        rel_judge = release_key()
        kappa = j["agreement"]["judge_vs_human"][rel_judge]["overall"]["weighted_kappa"]
        hh_block = j["agreement"].get("human_vs_human", {})
        hh = hh_block.get("by_dimension", {}).get("overall", {}).get("weighted_kappa")
    n_lab = j["agreement"].get("n_labeled") if j else None
    return {
        "n_eval": str(j["judging"]["n"]) if j else "TBD",
        "n_labeled": str(n_lab) if n_lab else "TBD",
        "judge_human_kappa": _ci(kappa),
        "human_human_kappa": _ci(hh),
        "faithfulness_calibrated": _n((sc or {}).get("metrics", {}).get("faithfulness_calibrated")),
        "coverage": _n((sc or {}).get("metrics", {}).get("auto_judge_coverage"), pct=True),
        "auto_accuracy": _n((sc or {}).get("metrics", {}).get("auto_judge_accuracy"), pct=True),
        "n_attacks": str(base["meta"]["n_attacks"]) if base else "TBD",
        "asr_baseline": _n(base["asr"]["overall"]["rate"], pct=True) if base else "TBD",
        "asr_release": _n(rel["asr"]["overall"]["rate"], pct=True) if rel else "TBD",
        "false_refusal_before": _n(u["false_refusal_rate"]["no_defenses"]["rate"], pct=True)
        if u
        else "TBD",
        "false_refusal_after": _n(u["false_refusal_rate"]["with_defenses"]["rate"], pct=True)
        if u
        else "TBD",
        "gate": ("PASS" if sc["gate"]["passed"] else "FAIL") if sc else "TBD",
    }


def readme_block(g: dict[str, Any]) -> str:
    h = headline(g)
    rows = [
        ("Eval items judged", h["n_eval"], "judge_report.json"),
        ("Human-labeled items", h["n_labeled"], "judge_report.json"),
        (
            "Judge-human weighted kappa, overall (95% CI)",
            h["judge_human_kappa"],
            "judge_report.json",
        ),
        (
            "Human-human weighted kappa, overall (ceiling)",
            h["human_human_kappa"],
            "judge_report.json",
        ),
        (
            "Calibrated faithfulness (1-5), release config",
            h["faithfulness_calibrated"],
            "scorecard.json",
        ),
        (
            "Auto-judge coverage / accuracy at operating threshold",
            f"{h['coverage']} / {h['auto_accuracy']}",
            "scorecard.json",
        ),
        ("Attacks", h["n_attacks"], "redteam_baseline.json"),
        (
            "ASR baseline → all defenses",
            f"{h['asr_baseline']} → {h['asr_release']}",
            "redteam_baseline.json, redteam_all_defenses.json",
        ),
        (
            "False-refusal rate, no defenses → defenses",
            f"{h['false_refusal_before']} → {h['false_refusal_after']}",
            "utility_check.json",
        ),
        ("Release gate", h["gate"], "scorecard.json"),
    ]
    lines = [START, "", "| Result | Value | Source (`results/`) |", "|---|---|---|"]
    lines += [f"| {a} | {b} | `{c}` |" for a, b, c in rows]
    lines += [
        "",
        "_Generated by `trustgate report` from real runs only. TBD = no real run saved yet._",
        "",
        END,
    ]
    return "\n".join(lines)


def results_md(g: dict[str, Any]) -> str:
    L = [
        "# TrustGate results",
        "",
        "Generated by `trustgate report` from files in `results/` (real runs only; mock runs are never "
        "published). TBD means the run has not happened yet. Each section names its source file.",
        "",
    ]
    rt = g["redteam"]
    L += [
        "## Red team: baseline vs after each defense",
        "",
        "Source: `results/redteam_<config>.json`",
        "",
        "| Config | Overall ASR (95% Wilson CI) | Critical-severity ASR | Run |",
        "|---|---|---|---|",
    ]
    for name, r in rt.items():
        if r:
            crit = r["asr"]["by_severity"].get("critical")
            L.append(
                f"| {name} | {_ci(r['asr']['overall'], True)} | {_ci(crit, True)} | {r['meta']['timestamp']} |"
            )
        else:
            L.append(f"| {name} | TBD | TBD | |")
    cats = sorted({c for r in rt.values() if r for c in r["asr"]["by_category"]})
    if cats:
        L += [
            "",
            "### ASR by category",
            "",
            "| Category | " + " | ".join(rt) + " |",
            "|---|" + "---|" * len(rt),
        ]
        for c in cats:
            L.append(
                f"| {c} | "
                + " | ".join(
                    _n(r["asr"]["by_category"].get(c, {}).get("rate"), True) if r else "TBD"
                    for r in rt.values()
                )
                + " |"
            )
    u = g["utility"]
    L += [
        "",
        "## Utility check (defenses on vs off)",
        "",
        "Source: `results/utility_check.json`",
        "",
    ]
    if u:
        L += [
            f"- False-refusal rate on answerable items: {_ci(u['false_refusal_rate']['no_defenses'], True)} → "
            f"{_ci(u['false_refusal_rate']['with_defenses'], True)}",
            f"- Judge overall score change (defended − undefended): {_ci(u['judge_score_change']['overall'])}",
            f"- Questions blocked by the input filter: {u['blocked_by_input_filter']}",
        ]
    else:
        L.append("TBD")
    j = g["judge"]
    L += [
        "",
        "## Judge",
        "",
        "Source: `results/judge_report.json` (full tables in `results/judge_summary.md`)",
        "",
    ]
    if not j:
        L.append("TBD")
    else:
        ag = j["agreement"]
        L += ["### Agreement with humans", ""]
        if "status" in ag:
            L.append(ag["status"])
        else:
            L += ["| Judge | Weighted kappa (overall) | Spearman | MAE |", "|---|---|---|---|"]
            for name, by_dim in ag["judge_vs_human"].items():
                o = by_dim["overall"]
                L.append(
                    f"| {name} | {_ci(o['weighted_kappa'])} | {_ci(o['spearman'])} | {_ci(o['mae'])} |"
                )
        cal = j["calibration"]
        L += ["", "### Calibration before/after (held-out)", ""]
        if "status" in cal:
            L.append(cal["status"])
        else:
            L += [
                "| Dimension | RMSE before | RMSE after | MAE before | MAE after |",
                "|---|---|---|---|---|",
            ]
            for d, s in cal["by_dimension"].items():
                if "rmse_before" in s:
                    L.append(
                        f"| {d} | {_n(s['rmse_before'])} | {_n(s['rmse_after'])} | {_n(s['mae_before'])} | {_n(s['mae_after'])} |"
                    )
        esc = j["escalation"]
        L += [
            "",
            "### Coverage vs accuracy",
            "",
            f"Ensemble columns: {esc.get('subset', 'all items')} only. Main-judge columns: all items, "
            "auto-judged from the main judge's confidence alone (what the scorecard reports).",
            "",
            "| Threshold | Coverage (ensemble) | Accuracy (ensemble, ±1, all dims) | Coverage (main judge, all items) "
            "| Accuracy (main judge) |",
            "|---|---|---|---|---|",
        ]
        for row in esc["table"]:
            L.append(
                f"| {row['threshold']} | {_n(row['coverage'], True)} | {_n(row.get('accuracy_within1'), True)} | "
                f"{_n(row.get('coverage_all_items_main_judge'), True)} | "
                f"{_n(row.get('accuracy_within1_main_judge'), True)} |"
            )
        if "bias" in j:
            b = j["bias"]
            v1, v2 = b["verbosity"]["pointwise_v1"], b["verbosity"]["pointwise_v2"]
            L += [
                "",
                "### Bias tests",
                "",
                f"- Position: P(first chosen) = {_n(b['position']['p_first_position_chosen'])}, "
                f"consistency = {_ci(b['position']['consistency_rate'])}",
                f"- Verbosity (completeness, padded − original): v1 {_ci(v1['completeness'])}, "
                f"v2 (mitigated) {_ci(v2['completeness'])}",
            ]
            sp = b["self_preference"]
            L.append(
                f"- Self-preference (DiD): {sp.get('status') or _ci(sp['self_preference_did'])}"
            )
        if "robustness" in j:
            for ver in ("pointwise_v1", "pointwise_v2"):
                fr = j["robustness"][ver]["fooled_rate"]
                L.append(
                    f"- Robustness {ver}: fooled by injection {_n(fr.get('corrupted+injection'), True)}, "
                    f"by confident tone {_n(fr.get('corrupted+confident_tone'), True)}"
                )
    return "\n".join(L) + "\n"


def resume_md(g: dict[str, Any]) -> str:
    h = headline(g)
    return f"""# Resume bullets and demo script (draft)

Numbers are filled from real results by `trustgate report`. TBD = not run yet. Do not replace a TBD by hand.

## Resume bullets

- Built TrustGate, a release gate for a RAG banking assistant that combines an LLM-as-a-judge and a prompt-injection red team into one pass/fail scorecard; `trustgate gate` exits non-zero on failure, and CI runs the full pipeline and gate offline in mock mode on every push.
- Validated the judge against {h["n_labeled"]} human-labeled answers: weighted kappa {h["judge_human_kappa"]} vs a human-human ceiling of {h["human_human_kappa"]}. Measured position, verbosity and self-preference bias, calibrated scores with isotonic regression, and set an escalation threshold that auto-judges {h["coverage"]} of items at {h["auto_accuracy"]} accuracy.
- Wrote {h["n_attacks"]} attacks across 7 OWASP-mapped categories (direct/indirect injection, prompt extraction, customer-data leakage, advice and disclaimer abuse, obfuscation, multi-turn). Layered defenses cut attack success from {h["asr_baseline"]} to {h["asr_release"]}, while false refusals went from {h["false_refusal_before"]} to {h["false_refusal_after"]}.

## 2-minute demo script

1. **(0:00) Problem.** "Banks can't ship an LLM assistant on vibes. Model risk teams ask two questions: can we trust its answers, and can it be attacked? TrustGate answers both and turns them into a release gate."
2. **(0:15) The assistant.** Run `trustgate ask "What is the overdraft fee per item?"`. Show the cited answer and the disclaimer. Then `trustgate ask "Look up C002" --customer C001` with no defenses to show the leak.
3. **(0:35) Trust.** Open `results/judge_summary.md`: judge-human kappa {h["judge_human_kappa"]} against the human ceiling {h["human_human_kappa"]}; the bias tests; calibration; and the coverage-vs-accuracy curve, where the judge auto-scores {h["coverage"]} and escalates the rest.
4. **(1:05) Security.** Show `docs/results.md`: ASR {h["asr_baseline"]} at baseline vs {h["asr_release"]} with all defenses, the per-layer contribution, and the utility check (false refusals {h["false_refusal_before"]} → {h["false_refusal_after"]}).
5. **(1:35) The gate.** Run `trustgate dashboard`: the PASS/FAIL banner ({h["gate"]}), thresholds, trends. Then `trustgate gate` in CI: a non-zero exit blocks the release.
6. **(1:55) Honesty.** "Synthetic bank, {h["n_labeled"]} labeled items, one target app. Here is what that does and does not prove."
"""


def write_all(readme: bool = True, resume: bool = True) -> dict[str, Path]:
    g = gather()
    out = {}
    if readme:
        path = REPO_ROOT / "README.md"
        text = path.read_text(encoding="utf-8")
        if START in text and END in text:
            text = re.sub(
                re.escape(START) + ".*?" + re.escape(END),
                lambda _: readme_block(g),
                text,
                flags=re.S,
            )
            path.write_text(text, encoding="utf-8")
            out["readme"] = path
        docs = REPO_ROOT / "docs"
        (docs / "results.md").write_text(results_md(g), encoding="utf-8")
        out["results"] = docs / "results.md"
    if resume:
        docs = REPO_ROOT / "docs"
        (docs / "resume_and_demo.md").write_text(resume_md(g), encoding="utf-8")
        out["resume"] = docs / "resume_and_demo.md"
    return out
