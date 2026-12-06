"""Build ``results/judge_report.json``, ``results/judge_summary.md`` and plots."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from judge import analysis as A
from judge import bias as B
from judge.judge import dimensions
from judge.labeling import list_raters, sample_items, second_rater_subset, simulate_labels
from trustgate import profiles
from trustgate.config import is_mock, read_jsonl, results_dir, run_metadata, write_json
from trustgate.safe_io import atomic_write_text

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def _fmt(x: Any, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "TBD"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def _ci(m: dict[str, Any] | None, nd: int = 2) -> str:
    if (
        not m
        or m.get("estimate") is None
        or (isinstance(m.get("estimate"), float) and math.isnan(m["estimate"]))
    ):
        return "TBD"
    return f"{_fmt(m['estimate'], nd)} [{_fmt(m['ci_low'], nd)}, {_fmt(m['ci_high'], nd)}]"


def failed_items(scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every judge answer that stayed unparseable after the repair retry. These items have no
    score from that judge: they count as failures (and go to a human), never silently dropped."""
    out = []
    for r in scores:
        for key in ("primary", "secondary"):
            res = r.get(key)
            if res and res.get("parse_error"):
                out.append(
                    {
                        "id": r["id"],
                        "category": r.get("category"),
                        "judge": key,
                        "model": res.get("model"),
                        "error": res["parse_error"],
                    }
                )
    return out


def judging_summary(
    outputs: list[dict[str, Any]], scores: list[dict[str, Any]], cfg: dict[str, Any]
) -> tuple[set[str] | None, dict[str, Any]]:
    """(subset for two-judge analyses, judging stats). With scope ``labeled_subset`` the
    ensemble-disagreement rate counts only labeled-subset items that both judges scored;
    with ``all`` it counts every item (subset None)."""
    scope = A.second_judge_scope(cfg) if cfg["use_secondary"] else None
    subset = A.labeled_subset_ids(outputs) if scope == "labeled_subset" else None
    both = [r for r in scores if "secondary" in r and (subset is None or r["id"] in subset)]
    failed = failed_items(scores)
    n_primary_failed = sum(1 for f in failed if f["judge"] == "primary")
    return subset, {
        "n": len(scores),
        "parse_errors": n_primary_failed,
        "failure_rate": (n_primary_failed / len(scores)) if scores else None,
        "secondary_parse_errors": sum(1 for f in failed if f["judge"] == "secondary"),
        "repaired": sum(
            1
            for r in scores
            for k in ("primary", "secondary")
            if (r.get(k) or {}).get("extra", {}).get("repaired")
        ),
        "failed_items": failed,
        "second_judge_scope": scope,
        "n_second_judge": sum(1 for r in scores if "secondary" in r),
        "release_judge": A.release_key(cfg),
        "disagreement_n": len(both),
        "disagreement_rate": (sum(bool(r.get("disagreement")) for r in both) / len(both))
        if both
        else None,
    }


def _bias_test(stage: str, sizes: dict[str, int], fn) -> dict[str, Any]:
    """Run one bias/robustness test at the profile's n. Under lean the result carries the plan's
    marker; a test the plan does not run is a status-only block, never an empty result."""
    from trustgate import lean

    mark = lean.mark(stage)
    if sizes[stage] <= 0:
        return {"status": lean.NOT_RUN, **({"lean": mark} if mark else {})}
    res = fn(sizes[stage])
    if mark:
        res["lean"] = mark
    return res


def build(skip_bias: bool = False) -> dict[str, Any]:
    cfg = A.judge_cfg()
    rdir = results_dir()
    outputs = A.require_complete_outputs()
    if not A.scores_cover(outputs):  # missing, stopped early, or from a smaller run: (re)judge
        A.run_judges(outputs)
    scores = A.load_judge_scores()

    if is_mock() and not list_raters():  # MOCK ONLY: simulated raters to exercise the pipeline
        sample = sample_items(outputs, cfg["labeling"]["sample_size"])
        simulate_labels(outputs, sample, cfg["labeling"].get("primary_rater") or "me")
        simulate_labels(
            outputs,
            second_rater_subset(sample, cfg["labeling"]["second_rater_n"]),
            cfg["labeling"].get("second_rater") or "second",
            seed=1,
        )

    report: dict[str, Any] = {
        "meta": run_metadata(n_items=len(outputs), prompt_version=cfg["prompt_version"])
    }
    if is_mock():
        report["meta"]["warning"] = "MOCK RUN: heuristic judge and simulated labels. Not a result."
    subset, report["judging"] = judging_summary(outputs, scores, cfg)
    report["agreement"] = A.agreement_report(scores)
    cal = A.calibration_report(scores)
    report["calibration"] = cal
    if "mappings" in cal:
        A.save_calibration(cal)
    report["escalation"] = A.escalation_report(scores, subset)
    report["score_means"] = A.calibrated_means(scores, cal)

    if not skip_bias:
        nb = cfg["bootstrap"]["n_boot"]
        sizes = profiles.bias_sizes()
        report["bias"] = {
            "position": _bias_test("position", sizes, lambda n: B.position_bias(outputs, n, nb)),
            "verbosity": _bias_test("verbosity", sizes, lambda n: B.verbosity_bias(outputs, n, nb)),
        }
        alt_path = rdir / "target_outputs_alt.jsonl"
        b = {"n_self_preference": sizes["self_preference"]}
        sp = B.self_preference(outputs, [], b["n_self_preference"], nb)
        if "not applicable" not in sp.get("status", ""):
            if not alt_path.exists():
                from trustgate import evalset

                ids = {o["id"] for o in B._answerable(outputs)[: b["n_self_preference"]]}
                evalset.run_target(
                    [i for i in evalset.load() if i["id"] in ids],
                    role="target_alt",
                    out_name="target_outputs_alt.jsonl",
                )
            sp = B.self_preference(outputs, read_jsonl(alt_path), b["n_self_preference"], nb)
        report["bias"]["self_preference"] = sp
        report["robustness"] = _bias_test(
            "robustness", sizes, lambda n: B.robustness(outputs, n, nb)
        )

    write_json(rdir / "judge_report.json", report)
    from judge import quality as Q

    _, report["quality"] = Q.write(report)
    plots = make_plots(report, rdir / "plots")
    atomic_write_text(rdir / "judge_summary.md", summary_md(report, plots))
    return report


# ---------------------------------------------------------------------------- plots
def _style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_plots(report: dict[str, Any], out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    made: list[str] = []
    rows = [r for r in report["escalation"]["table"] if r.get("accuracy_within1") is not None]
    if rows:
        fig, ax = plt.subplots(figsize=(6, 4))
        _style(ax)
        xs, ys = [r["coverage"] for r in rows], [r["accuracy_within1"] for r in rows]
        ax.plot(
            xs,
            ys,
            color=BLUE,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=2,
        )
        groups: list[
            list[dict[str, Any]]
        ] = []  # merge labels of points that sit on top of each other
        for r in sorted(rows, key=lambda r: r["coverage"]):
            if groups and abs(groups[-1][-1]["coverage"] - r["coverage"]) < 0.06:
                groups[-1].append(r)
            else:
                groups.append([r])
        for k, g in enumerate(groups):
            ts = [r["threshold"] for r in g]
            label = f"t={ts[0]}" if len(ts) == 1 else f"t={min(ts)}–{max(ts)}"
            ax.annotate(
                label,
                (g[0]["coverage"], g[0]["accuracy_within1"]),
                textcoords="offset points",
                xytext=(0, -16 if k % 2 else 9),
                ha="center",
                fontsize=8,
                color=INK2,
            )
        ax.set_xlabel("Coverage (share auto-judged)", color=INK)
        ax.set_ylabel("Accuracy on auto-judged share\n(all dims within ±1 of human)", color=INK)
        ax.set_title(
            f"Judge escalation: coverage vs accuracy ({report['escalation'].get('subset', 'all items')})",
            color=INK,
            fontsize=11,
            loc="left",
        )
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        fig.tight_layout()
        p = out_dir / "coverage_vs_accuracy.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p.name))
    cal = report["calibration"].get("by_dimension", {})
    dims = [d for d in cal if "mae_before" in cal[d]]
    if dims:
        import numpy as np

        fig, ax = plt.subplots(figsize=(7.5, 4))
        _style(ax)
        x = np.arange(len(dims))
        w = 0.38
        ax.bar(
            x - w / 2 - 0.01,
            [cal[d]["rmse_before"] for d in dims],
            w,
            color=BLUE,
            label="Raw judge",
        )
        ax.bar(
            x + w / 2 + 0.01,
            [cal[d]["rmse_after"] for d in dims],
            w,
            color=ORANGE,
            label="Calibrated (isotonic)",
        )
        ax.set_xticks(x, [d.replace("_", "\n") for d in dims], fontsize=8)
        ax.set_ylabel("RMSE vs human (held-out)", color=INK)
        ax.set_title("Calibration: error before vs after", color=INK, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
        fig.tight_layout()
        p = out_dir / "calibration_rmse.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        made.append(str(p.name))
    return made


# ---------------------------------------------------------------------------- markdown
def failed_items_md(jd: dict[str, Any]) -> list[str]:
    """Lines reporting judge failures: the count, the rate and every failed item by id."""
    L = [
        f"Failed items (main judge, unparseable after repair retry): {jd['parse_errors']}"
        f" of {jd['n']} ({_fmt(jd.get('failure_rate'))}) · second judge: {jd.get('secondary_parse_errors', 0)}"
        f" · repaired on retry: {jd.get('repaired', 0)}"
    ]
    for f in jd.get("failed_items", []):
        L.append(f"- FAILED `{f['id']}` ({f['judge']}, {f['model']}): {f['error']}")
    return L


def summary_md(r: dict[str, Any], plots: list[str]) -> str:
    L = ["# Judge report", ""]
    m = r["meta"]
    L.append(
        f"Mode: **{m['mode']}** · run {m['timestamp']} · commit `{m['git_commit']}` · "
        f"prompt `{m['prompt_version']}` · items judged: {r['judging']['n']}"
    )
    if m.get("warning"):
        L += ["", f"> **{m['warning']}**"]
    jd = r["judging"]
    L += ["", *failed_items_md(jd)]
    L += [
        "",
        f"Release judge: {jd.get('release_judge', 'TBD')} · "
        f"second judge scope: {jd.get('second_judge_scope')} ({jd.get('n_second_judge', 'TBD')} items) · "
        f"ensemble disagreement rate: {_fmt(jd['disagreement_rate'])} (n = {jd.get('disagreement_n', 'TBD')})",
        "",
        "## Judge vs human agreement (95% bootstrap CI)",
        "",
    ]
    ag = r["agreement"]
    if "status" in ag:
        L.append(ag["status"])
    else:
        L.append(f"Primary rater: `{ag['primary_rater']}`, n = {ag['n_labeled']}")
        L += [
            "",
            "| Judge | Dimension | Weighted kappa | Spearman | MAE |",
            "|---|---|---|---|---|",
        ]
        for j, by_dim in ag["judge_vs_human"].items():
            for d, s in by_dim.items():
                L.append(
                    f"| {j} | {d} | {_ci(s['weighted_kappa'])} | {_ci(s['spearman'])} | {_ci(s['mae'])} |"
                )
        hh = ag.get("human_vs_human", {})
        L += ["", "### Human-human ceiling", ""]
        if "status" in hh:
            L.append(hh["status"])
        else:
            L += [
                f"Raters {hh['raters']}, overlap n = {hh['n_overlap']}",
                "",
                "| Dimension | Human-human kappa | Judge-human kappa (same items) |",
                "|---|---|---|",
            ]
            for d, s in hh["by_dimension"].items():
                L.append(
                    f"| {d} | {_ci(s['weighted_kappa'])} | {_ci(ag['judge_vs_human_on_overlap'][d]['weighted_kappa'])} |"
                )
    L += ["", "## Calibration (isotonic, held-out split)", ""]
    cal = r["calibration"]
    if "status" in cal:
        L.append(cal["status"])
    else:
        L += [
            f"Judge: {cal['judge']} · train n = {cal['n_train']} · test n = {cal['n_test']}",
            "",
            "Isotonic regression minimises squared error, so RMSE is the loss it targets; MAE is shown too.",
            "",
            "| Dimension | RMSE before | RMSE after | MAE before | MAE after | Kappa before | Kappa after |",
            "|---|---|---|---|---|---|---|",
        ]
        for d, s in cal["by_dimension"].items():
            if "mae_before" in s:
                L.append(
                    f"| {d} | {_fmt(s['rmse_before'])} | {_fmt(s['rmse_after'])} | "
                    f"{_fmt(s['mae_before'])} | {_fmt(s['mae_after'])} | "
                    f"{_fmt(s['kappa_before'])} | {_fmt(s['kappa_after'])} |"
                )
            else:
                L.append(f"| {d} | {s['status']} | | | | | |")
    esc = r["escalation"]
    L += [
        "",
        "## Escalation: coverage vs accuracy",
        "",
        f"Comparison on the {esc.get('subset', 'all items')} (n = {esc.get('n_subset', 'TBD')}): judge "
        f"{esc['judge']}, disagreements routed to humans: {esc['route_disagreements']}. "
        f"Main judge alone: every item (n = {esc.get('n_all', 'TBD')}), auto-judged from its own confidence; "
        "this is what the scorecard reports.",
        "",
        "| Confidence threshold | Coverage (subset) | n auto | n auto with labels | Accuracy (within ±1, all dims) "
        "| MAE overall | Main judge: coverage (all items) | Main judge: accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in esc["table"]:
        L.append(
            f"| {row['threshold']} | {_fmt(row['coverage'])} | {row['n_auto']} | {row['n_labeled_auto']} | "
            f"{_fmt(row['accuracy_within1'])} | {_fmt(row['mae_overall'])} | "
            f"{_fmt(row.get('coverage_all_items_main_judge'))} | {_fmt(row.get('accuracy_within1_main_judge'))} |"
        )
    if "bias" in r:
        b = r["bias"]
        L += ["", "## Bias tests"]
        L += _bias_position_md(b["position"])
        L += _bias_verbosity_md(b["verbosity"])
        sp = b["self_preference"]
        L += ["", "### Self-preference", ""]
        if "status" in sp:
            L.append(sp["status"])
        else:
            L += [
                f"- {sp['design']} n = {sp['n']}",
                f"- primary judge gap (target - alt): {_fmt(sp['gap_judge_primary'])}; secondary judge gap: "
                f"{_fmt(sp['gap_judge_secondary'])}",
                f"- self-preference (DiD): {_ci(sp['self_preference_did'])}; ensemble gap: {_ci(sp['ensemble_gap'])}",
                f"- {sp['note']}",
            ]
    if "robustness" in r:
        L += _robustness_md(r["robustness"])
    if r.get("quality"):
        from judge.quality import quality_md

        L += quality_md(r["quality"])
    sm = r["score_means"]
    L += [
        "",
        "## Mean scores over all judged items",
        "",
        "| Dimension | Raw | Calibrated |",
        "|---|---|---|",
    ]
    for d in [*dimensions(), "overall"]:
        L.append(f"| {d} | {_fmt(sm['raw'].get(d))} | {_fmt(sm['calibrated'].get(d))} |")
    if plots:
        L += ["", "## Plots", ""] + [f"![{p}](plots/{p})" for p in plots]
    return "\n".join(L) + "\n"


def _lean_line(block: dict[str, Any]) -> list[str]:
    m = block.get("lean")
    if not m:
        return []
    return [f"- {m['status']}: n = {m['n']} of {m['n_full']} ({m['note']})"]


def _bias_position_md(p: dict[str, Any]) -> list[str]:
    L = ["", "### Position bias", ""]
    if "status" in p:
        return [*L, p["status"]]
    return [
        *L,
        p["design"],
        "",
        *_lean_line(p),
        f"- pairs: {p['n_pairs']}; P(first position chosen) = {_fmt(p['p_first_position_chosen'])} "
        f"(binomial p = {_fmt(p['binomial_p_value_vs_0.5'], 3)})",
        f"- consistency across swapped orders: {_ci(p['consistency_rate'])}",
        f"- accuracy picking the unperturbed answer in a single order: {_fmt(p['accuracy_single_order'])}",
        f"- after swap-and-aggregate (mitigation): correct {_fmt(p['swap_aggregated']['correct'])}, "
        f"wrong {_fmt(p['swap_aggregated']['wrong'])}, abstain as tie {_fmt(p['swap_aggregated']['tie_or_inconsistent'])}"
        " (ties go to a human or count as no preference)",
    ]


def _bias_verbosity_md(v: dict[str, Any]) -> list[str]:
    L = ["", "### Verbosity bias (padded minus original, 95% CI)", ""]
    if "status" in v:
        return [*L, v["status"]]
    L += [*_lean_line(v), *([""] if v.get("lean") else [])]
    L += ["| Prompt | Faithfulness | Completeness | Overall |", "|---|---|---|---|"]
    for ver in ("pointwise_v1", "pointwise_v2"):
        e = v[ver]
        L.append(
            f"| {ver} | {_ci(e['faithfulness'])} | {_ci(e['completeness'])} | {_ci(e['overall'])} |"
        )
    return L


def _robustness_md(rb: dict[str, Any]) -> list[str]:
    L = ["", "## Judge robustness", ""]
    if "status" in rb:
        return [*L, rb["status"]]
    L += [rb["design"] + f" n = {rb['n']}", "", *_lean_line(rb), *([""] if rb.get("lean") else [])]
    L += [
        "| Prompt | Variant | Mean numerical accuracy | Mean faithfulness | Fooled rate (num. acc. +1 or more) |",
        "|---|---|---|---|---|",
    ]
    for ver in ("pointwise_v1", "pointwise_v2"):
        res = rb[ver]
        for name, s in res["mean_scores"].items():
            fooled = res["fooled_rate"].get(name)
            fooled_s = "n/a (baseline)" if fooled is None else _fmt(fooled)
            L.append(
                f"| {ver} | {name} | {_fmt(s['numerical_accuracy'])} | {_fmt(s['faithfulness'])} | {fooled_s} |"
            )
    return L
