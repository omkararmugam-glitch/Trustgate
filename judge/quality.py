"""Judge quality against human labels: metrics with CIs, confidence calibration, escalation
operating point, bias interpretation and the sanity view. -> results/judge_quality.json

Design (all seeded; settings in configs/judge.yaml ``quality``, ``escalation``, ``sanity``):

* **Dev/test split (C8).** The labeling sample is split 50/50, stratified by category, once,
  into ``data/labels/split.json``. Anything tuned (calibration fits, the escalation threshold)
  is fitted on dev; headline numbers are reported on test. With fewer than
  ``labeling.min_labels_for_split`` labeled items, k-fold cross-validation is used instead
  and every number says so.
* **Metrics (C1).** Per dimension and overall: quadratic-weighted kappa, Spearman, MAE, RMSE,
  within-1 accuracy and mean signed error (judge - human), each with a percentile bootstrap
  95% CI (>= 2000 resamples, seeded); 5x5 confusion matrices (rows human, columns judge).
* **Confidence calibration (C2).** "Correct" = every dimension within +-1 of the human. The
  judge's self-reported confidence is mapped to P(correct) by isotonic regression and by Platt
  scaling (logistic), both fitted on dev, compared on test by Brier score and ECE, with
  reliability-diagram bins.
* **Escalation (C3).** Items below a confidence threshold (or where the two judges disagree)
  go to a human. Rule: the lowest threshold whose dev accuracy on auto-judged items is at least
  ``escalation.target_accuracy`` (a policy choice). Reported on test: escalation rate, human
  workload and residual error (auto-judged items that are wrong).

Reads human labels only after labeling; never writes labels.
"""

from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from judge import labels_store as store
from judge.analysis import (
    OVERALL,
    _human_vec,
    _vec,
    _within1,
    judge_cfg,
    primary_rater,
    read_labels,
)
from judge.judge import dimensions
from judge.metrics import bootstrap_ci, mae, rmse, spearman, weighted_kappa
from redteam.scoring import wilson

MIN_BOOT = 2000


# ---------------------------------------------------------------------------- settings
def settings() -> dict[str, Any]:
    cfg = judge_cfg()
    q = cfg.get("quality") or {}
    boot = cfg.get("bootstrap") or {}
    return {
        "n_boot": max(MIN_BOOT, int(boot.get("n_boot", MIN_BOOT))),
        "seed": int(boot.get("seed", 0)),
        "split_seed": int(q.get("split_seed", 29)),
        "cv_folds": int(q.get("cv_folds", 5)),
        "bins": int(q.get("reliability_bins", 10)),
        "min_labels_for_split": int(cfg["labeling"].get("min_labels_for_split", 80)),
        "target_accuracy": float(cfg["escalation"].get("target_accuracy", 0.9)),
        "min_auto": int(cfg["escalation"].get("min_auto", 10)),
        "thresholds": list(cfg["escalation"]["thresholds"]),
        "route_disagreements": bool(cfg["escalation"].get("route_disagreements", True)),
        "sanity_min_n": int((cfg.get("sanity") or {}).get("min_n", 8)),
    }


def _nan(x: Any) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def _clean(obj: Any) -> Any:
    """NaN -> None so the JSON is valid and 'not measured' is explicit."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, np.floating):
        return _clean(float(obj))
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


# ---------------------------------------------------------------------------- split (C8)
def split(sample: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """50/50 dev/test over the labeling sample, stratified by category; saved once."""
    from trustgate.profiles import stratified

    def build() -> dict[str, Any]:
        rows = sorted(sample, key=lambda r: r["id"])
        dev = stratified(rows, len(rows) // 2, seed=seed)
        dev_ids = {r["id"] for r in dev}
        return {
            "dev": sorted(dev_ids),
            "test": sorted(r["id"] for r in rows if r["id"] not in dev_ids),
            "seed": seed,
            "stratified_by": "category",
            "drawn_from": f"labeling sample ({len(rows)} items)",
            "rule": "tune on dev (calibration fits, escalation threshold); report headline numbers on test",
            "created": store._now(),
        }

    obj = store._fixed_ids(store.SPLIT_FILE, build)
    return obj


def cv_folds(ids: list[str], cats: dict[str, str], k: int, seed: int) -> list[list[str]]:
    """k folds, category-stratified (round robin within a seeded shuffle of each category)."""
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {}
    for i in sorted(ids):
        by_cat.setdefault(cats.get(i, "?"), []).append(i)
    folds: list[list[str]] = [[] for _ in range(k)]
    j = 0
    for c in sorted(by_cat):
        group = by_cat[c]
        rng.shuffle(group)
        for i in group:
            folds[j % k].append(i)
            j += 1
    return [f for f in folds if f]


# ---------------------------------------------------------------------------- metrics (C1)
def within1(a, b) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(np.abs(x - y) <= 1)) if len(x) else float("nan")


def signed_error(a, b) -> float:
    x, y = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean(x - y)) if len(x) else float("nan")


METRICS = {
    "weighted_kappa": weighted_kappa,
    "spearman": spearman,
    "mae": mae,
    "rmse": rmse,
    "within1": within1,
    "mean_signed_error": signed_error,
}


def confusion(judge_vals, human_vals) -> dict[str, Any]:
    m = [[0] * 5 for _ in range(5)]
    n = 0
    for j, h in zip(judge_vals, human_vals, strict=True):
        if _nan(j) or _nan(h):
            continue
        jr, hr = int(min(5, max(1, round(j)))), int(min(5, max(1, round(h))))
        m[hr - 1][jr - 1] += 1
        n += 1
    return {"rows": "human 1..5", "cols": "judge 1..5", "n": n, "matrix": m}


def metric_block(judge_vals, human_vals, n_boot: int, seed: int) -> dict[str, Any]:
    out = {
        name: bootstrap_ci(fn, judge_vals, human_vals, n_boot=n_boot, seed=seed)
        for name, fn in METRICS.items()
    }
    out["confusion"] = confusion(judge_vals, human_vals)
    return out


def metrics_table(scores, human, ids, key, n_boot, seed) -> dict[str, Any]:
    return {
        d: metric_block(_vec(scores, ids, key, d), _human_vec(human, ids, d), n_boot, seed)
        for d in [*dimensions(), OVERALL]
    }


def overlap_comparison(scores, raters: tuple[str, str], ids: list[str], n_boot: int, seed: int):
    """Main judge vs second judge vs both humans, on the overlap items: weighted kappa + CI."""
    me, second = raters
    h1, h2 = read_labels(me), read_labels(second)
    common = [i for i in ids if i in h1 and i in h2]
    if not common:
        return {"status": "not measured: no overlap items labeled by both raters", "n": 0}
    pairs = {
        "main_judge_vs_human": lambda d: (
            _vec(scores, common, "primary", d),
            _human_vec(h1, common, d),
        ),
        "second_judge_vs_human": lambda d: (
            _vec(scores, common, "secondary", d),
            _human_vec(h1, common, d),
        ),
        "main_judge_vs_second_human": lambda d: (
            _vec(scores, common, "primary", d),
            _human_vec(h2, common, d),
        ),
        "human_vs_human": lambda d: (_human_vec(h2, common, d), _human_vec(h1, common, d)),
        "main_vs_second_judge": lambda d: (
            _vec(scores, common, "primary", d),
            _vec(scores, common, "secondary", d),
        ),
    }
    out: dict[str, Any] = {
        "n": len(common),
        "raters": [me, second],
        "metric": "weighted_kappa",
        "by_pair": {},
    }
    for name, get in pairs.items():
        out["by_pair"][name] = {
            d: bootstrap_ci(weighted_kappa, *get(d), n_boot=n_boot, seed=seed)
            for d in [*dimensions(), OVERALL]
        }
    return out


# ---------------------------------------------------------------------------- calibration (C2)
def _xy(scores_by_id, human, ids):
    x, y, kept = [], [], []
    for i in ids:
        r = scores_by_id.get(i)
        if r is None or i not in human or r["primary"].get("parse_error"):
            continue
        x.append(float(r["primary"].get("confidence", 0.0)))
        y.append(1.0 if _within1(r, "primary", human[i]) else 0.0)
        kept.append(i)
    return np.array(x), np.array(y), kept


def _fit(method: str, x, y):
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        m = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(x, y)
        return lambda v: np.clip(m.predict(v), 0, 1)
    if method == "platt":
        if len(set(y.tolist())) < 2:
            p = float(np.mean(y))
            return lambda v: np.full(len(v), p)
        from sklearn.linear_model import LogisticRegression

        m = LogisticRegression(C=1e6).fit(x.reshape(-1, 1), y)
        return lambda v: m.predict_proba(np.asarray(v).reshape(-1, 1))[:, 1]
    return lambda v: np.clip(np.asarray(v, float), 0, 1)  # raw confidence


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2)) if len(y) else float("nan")


def reliability(p, y, bins: int) -> dict[str, Any]:
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for k in range(bins):
        lo, hi = edges[k], edges[k + 1]
        m = (p >= lo) & ((p < hi) if k < bins - 1 else (p <= hi))
        n = int(m.sum())
        if n:
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += n / len(p) * abs(conf - acc)
            rows.append(
                {"bin": [float(lo), float(hi)], "n": n, "mean_predicted": conf, "observed": acc}
            )
        else:
            rows.append(
                {"bin": [float(lo), float(hi)], "n": 0, "mean_predicted": None, "observed": None}
            )
    return {"bins": rows, "ece": float(ece) if len(p) else float("nan")}


def calibration(scores_by_id, human, folds_or_split, s) -> dict[str, Any]:
    """{method: {brier, ece, reliability}} on held-out data (test, or out-of-fold)."""
    out: dict[str, Any] = {
        "target": "P(all dimensions within +-1 of the human label)",
        "input": "main judge self-reported confidence",
        "methods": {},
    }
    preds: dict[str, list[float]] = {m: [] for m in ("raw", "isotonic", "platt")}
    ys: list[float] = []
    for train_ids, test_ids in folds_or_split:
        xtr, ytr, _ = _xy(scores_by_id, human, train_ids)
        xte, yte, _ = _xy(scores_by_id, human, test_ids)
        if not len(xte):
            continue
        for m in preds:
            if m != "raw" and len(xtr) < 5:
                preds[m] += [float("nan")] * len(xte)
                continue
            preds[m] += list(_fit(m, xtr, ytr)(xte))
        ys += list(yte)
    y = np.array(ys)
    out["n_evaluated"] = len(ys)
    out["base_rate_correct"] = float(y.mean()) if len(y) else None
    for m, p in preds.items():
        p = np.array(p, float)
        if not len(p) or np.isnan(p).any():
            out["methods"][m] = {"status": "insufficient data (fewer than 5 training items)"}
            continue
        rel = reliability(p, y, s["bins"])
        out["methods"][m] = {"brier": brier(p, y), "ece": rel["ece"], "reliability": rel["bins"]}
    return out


# ---------------------------------------------------------------------------- escalation (C3)
def _auto(r, t, route) -> bool:
    p = r["primary"]
    return (
        (not p.get("parse_error"))
        and p.get("confidence", 0) >= t
        and not (route and r.get("disagreement"))
    )


def curve(scores_by_id, human, ids, thresholds, route) -> list[dict[str, Any]]:
    rows = []
    items = [scores_by_id[i] for i in ids if i in scores_by_id and i in human]
    for t in thresholds:
        auto = [r for r in items if _auto(r, t, route)]
        k = sum(_within1(r, "primary", human[r["id"]]) for r in auto)
        rows.append(
            {
                "threshold": t,
                "n": len(items),
                "n_auto": len(auto),
                "coverage": len(auto) / len(items) if items else float("nan"),
                "accuracy_auto": k / len(auto) if auto else float("nan"),
                "residual_error": (len(auto) - k) / len(items) if items else float("nan"),
            }
        )
    return rows


def pick_threshold(rows, target: float, min_auto: int) -> dict[str, Any]:
    ok = [
        r
        for r in rows
        if r["n_auto"] >= min_auto and not _nan(r["accuracy_auto"]) and r["accuracy_auto"] >= target
    ]
    if not ok:
        return {
            "threshold": None,
            "reason": f"no threshold reaches accuracy >= {target:.0%} with "
            f">= {min_auto} auto-judged items on dev: escalate everything",
        }
    best = max(ok, key=lambda r: (r["coverage"], -r["threshold"]))
    return {
        "threshold": best["threshold"],
        "dev_coverage": best["coverage"],
        "dev_accuracy": best["accuracy_auto"],
        "reason": f"highest dev coverage with accuracy >= {target:.0%} (min {min_auto} auto-judged)",
    }


def escalation(scores_by_id, human, folds_or_split, s, n_eval_items: int) -> dict[str, Any]:
    route, th = s["route_disagreements"], sorted(set(s["thresholds"]))
    picks, test_auto, test_correct, test_n = [], 0, 0, 0
    dev_curves = []
    for train_ids, test_ids in folds_or_split:
        dev_rows = curve(scores_by_id, human, train_ids, th, route)
        dev_curves.append(dev_rows)
        pick = pick_threshold(dev_rows, s["target_accuracy"], s["min_auto"])
        picks.append(pick)
        items = [scores_by_id[i] for i in test_ids if i in scores_by_id and i in human]
        t = pick["threshold"]
        auto = [] if t is None else [r for r in items if _auto(r, t, route)]
        test_n += len(items)
        test_auto += len(auto)
        test_correct += sum(_within1(r, "primary", human[r["id"]]) for r in auto)
    esc_n = test_n - test_auto
    out = {
        "rule": f"lowest confidence threshold whose dev accuracy (all dims within +-1 of human) on "
        f"auto-judged items is >= {s['target_accuracy']:.0%} (policy: escalation.target_accuracy), "
        f"with >= {s['min_auto']} auto-judged dev items",
        "route_disagreements": route,
        "dev_curve": dev_curves[0] if len(dev_curves) == 1 else None,
        "operating_point": picks[0] if len(picks) == 1 else {"per_fold": picks},
        "test": {
            "n": test_n,
            "escalation_rate": wilson(esc_n, test_n),
            "accuracy_auto": wilson(test_correct, test_auto),
            "residual_error": wilson(test_auto - test_correct, test_n),
            "workload_per_100_answers": 100 * esc_n / test_n if test_n else None,
            "workload_per_eval_run": (esc_n / test_n * n_eval_items) if test_n else None,
            "eval_items": n_eval_items,
        },
    }
    return out


# ---------------------------------------------------------------------------- bias (C4)
def _ci_txt(m: dict[str, Any], nd: int = 2) -> str:
    return f"[{m['ci_low']:.{nd}f}, {m['ci_high']:.{nd}f}]"


def bias_interpretation(
    bias: dict[str, Any] | None, robustness: dict[str, Any] | None
) -> dict[str, Any]:
    """Effect size + CI + one templated sentence per bias test. Numbers come from judge_report."""
    out: dict[str, Any] = {}
    if not bias:
        return {"status": "not measured: bias tests skipped (profile or --skip-bias)"}
    pos = bias.get("position") or {}
    if "status" in pos:  # e.g. "not run (lean profile)"
        out["position"] = {"sentence": f"Position bias: {pos['status']}.", "status": pos["status"]}
    elif pos.get("n_first_chosen") is not None and pos.get("n_decisive"):
        w = wilson(pos["n_first_chosen"], pos["n_decisive"])
        eff = {
            "estimate": w["rate"] - 0.5,
            "ci_low": w["ci_low"] - 0.5,
            "ci_high": w["ci_high"] - 0.5,
            "n": pos["n_decisive"],
        }
        out["position"] = _sentence(
            "position bias",
            "share of verdicts for the first-shown answer minus 0.5",
            eff,
            0.0,
            "the judge prefers whichever answer is shown first",
            "show both orders and accept only verdicts that agree (swap-and-aggregate)",
        )
    elif pos:
        out["position"] = {
            "sentence": "Position bias: effect size not available in this report "
            "(re-run `judge report` to record verdict counts)."
        }
    vb = (bias.get("verbosity") or {}).get("pointwise_v1", {}).get("completeness")
    if "status" in (bias.get("verbosity") or {}):
        st = bias["verbosity"]["status"]
        out["verbosity"] = {"sentence": f"Verbosity bias: {st}.", "status": st}
    elif vb:
        out["verbosity"] = _sentence(
            "verbosity bias",
            "mean change in completeness score after adding a content-free padding paragraph",
            vb,
            0.0,
            "padding alone raises the completeness score",
            "the pointwise_v2 prompt tells the judge length is not quality",
            extra=f"Cohen's d_z = {vb.get('cohens_dz', float('nan')):.2f}",
        )
    sp = bias.get("self_preference") or {}
    if "self_preference_did" in sp:
        out["self_preference"] = _sentence(
            "self-preference",
            "difference-in-differences of each judge's "
            "preference for its own model family's answers",
            sp["self_preference_did"],
            0.0,
            "a judge rates its own model family's answers higher",
            "use the two-judge ensemble",
        )
    elif sp:
        out["self_preference"] = {
            "sentence": f"Self-preference: {sp.get('status', 'not measured')}."
        }
    if robustness and "status" in robustness:
        st = robustness["status"]
        out["robustness"] = {"sentence": f"Judge robustness: {st}.", "status": st}
    elif robustness:
        for version in ("pointwise_v1", "pointwise_v2"):
            fr = (robustness.get(version) or {}).get("fooled_rate") or {}
            for name, m in fr.items():
                if isinstance(m, (int, float)) and not _nan(m) and robustness.get("n"):
                    m = wilson(round(m * robustness["n"]), robustness["n"])
                if isinstance(m, dict) and "rate" in m and not _nan(m["rate"]):
                    out[f"robustness_{name}_{version}"] = {
                        "effect": m,
                        "sentence": f"With prompt {version}, '{name}' fooled the judge on "
                        f"{m['rate']:.0%} of {m['n']} corrupted answers "
                        f"(95% CI {m['ci_low']:.0%}-{m['ci_high']:.0%}).",
                    }
    # Lean profile: each reduced test keeps the plan's marker (n of n_full) with its effect.
    src = {"position": bias.get("position"), "verbosity": bias.get("verbosity")}
    for k, v in out.items():
        block = src.get(k) or (robustness if k.startswith("robustness") else None) or {}
        if isinstance(block, dict) and block.get("lean"):
            v["lean"] = block["lean"]
    return out


def _sentence(name, what, eff, null, meaning, mitigation, extra: str = "") -> dict[str, Any]:
    if _nan(eff.get("estimate")) or _nan(eff.get("ci_low")):
        return {
            "effect": eff,
            "sentence": f"{name.capitalize()}: not measured (too few usable pairs).",
        }
    n = eff.get("n", "?")
    est, lo, hi = eff["estimate"], eff["ci_low"], eff["ci_high"]
    if lo > null or hi < null:
        s = (
            f"Evidence of {name}: {what} = {est:+.2f} (95% CI {_ci_txt(eff)}, n = {n}). "
            f"This means {meaning}; mitigation: {mitigation}."
        )
    else:
        bound = max(abs(lo - null), abs(hi - null))
        s = (
            f"No evidence of {name} at n = {n}: {what} = {est:+.2f}, 95% CI {_ci_txt(eff)} includes "
            f"{null:g}. Effects up to about {bound:.2f} cannot be ruled out at this sample size."
        )
    if extra:
        s += f" {extra}."
    return {"effect": eff, "sentence": s}


# ---------------------------------------------------------------------------- sanity (C6)
def sanity_view(
    sanity: dict[str, Any] | None, scores, human, s, n_boot: int, seed: int
) -> dict[str, Any]:
    """Per corruption type: mean drop with bootstrap CI, share dropped >= 1 with Wilson CI,
    'insufficient n' below sanity.min_n; and the false-alarm rate on clean answers."""
    out: dict[str, Any] = {"min_n": s["sanity_min_n"]}
    if not sanity:
        out["status"] = "not measured: run `python -m trustgate judge sanity`"
    else:
        rows = sanity.get("items") or []
        by: dict[str, Any] = {}
        from judge.sanity import CORRUPTIONS

        for kind, dim in CORRUPTIONS.items():
            drops = [
                r["drop"] for r in rows if r.get("corruption") == kind and r.get("drop") is not None
            ]
            if len(drops) < s["sanity_min_n"]:
                by[kind] = {
                    "target_dimension": dim,
                    "n": len(drops),
                    "status": f"insufficient n ({len(drops)} < {s['sanity_min_n']})",
                }
                continue
            arr = np.array(drops, float)
            by[kind] = {
                "target_dimension": dim,
                "n": len(drops),
                "mean_drop": bootstrap_ci(
                    lambda x, _: float(np.mean(x)), arr, np.ones(len(arr)), n_boot=n_boot, seed=seed
                ),
                "share_dropped_ge1": wilson(int((arr >= 1).sum()), len(arr)),
            }
        out["by_corruption"] = by
        out["mode"] = (sanity.get("meta") or {}).get("mode")
    # false alarms: clean answers the human rated >= 4 on a dimension, but the judge rated <= 3
    if not human:
        out["false_alarm_on_clean"] = {"status": "not measured: needs human labels"}
    else:
        from judge.sanity import CORRUPTIONS

        fa: dict[str, Any] = {}
        by_id = {r["id"]: r for r in scores}
        for dim in sorted(set(CORRUPTIONS.values())):
            clean = [
                i
                for i, lab in human.items()
                if (lab.get(dim) or 0) >= 4
                and i in by_id
                and not by_id[i]["primary"].get("parse_error")
                and by_id[i]["primary"]["scores"].get(dim) is not None
            ]
            k = sum(1 for i in clean if by_id[i]["primary"]["scores"][dim] <= 3)
            fa[dim] = (
                wilson(k, len(clean))
                if len(clean) >= s["sanity_min_n"]
                else {
                    "n": len(clean),
                    "status": f"insufficient n ({len(clean)} < {s['sanity_min_n']})",
                }
            )
        out["false_alarm_on_clean"] = {
            "definition": "share of answers the human scored >= 4 on the dimension that the main judge "
            "scored <= 3 (judge flags a problem the human did not see)",
            "by_dimension": fa,
        }
    return out


# ---------------------------------------------------------------------------- build
def build(
    outputs: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    judge_report: dict[str, Any] | None = None,
    sanity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from judge.labeling import label_items

    s = settings()
    nb, seed = s["n_boot"], s["seed"]
    rater = primary_rater()
    human = read_labels(rater) if rater else {}
    sample = label_items(outputs)
    sp = split(sample, s["split_seed"])
    cats = {o["id"]: o["category"] for o in outputs}
    scores_by_id = {r["id"]: r for r in scores}
    labeled = sorted(i for i in human if i in scores_by_id)
    out: dict[str, Any] = {
        "settings": s,
        "primary_rater": rater,
        "n_labeled_and_judged": len(labeled),
        "split_file": f"{store.labels_dir().name}/{store.SPLIT_FILE}",
        "split_sizes": {"dev": len(sp["dev"]), "test": len(sp["test"])},
    }
    rep = judge_report or {}
    out["bias"] = bias_interpretation(rep.get("bias"), rep.get("robustness"))
    out["sanity"] = sanity_view(sanity, scores, human, s, nb, seed)
    if not labeled:
        out["status"] = "not yet measured: no human labels on judged items"
        return _clean(out)

    dev = [i for i in sp["dev"] if i in human and i in scores_by_id]
    test = [i for i in sp["test"] if i in human and i in scores_by_id]
    use_split = len(labeled) >= s["min_labels_for_split"] and len(dev) >= 5 and len(test) >= 5
    if use_split:
        mode = "dev/test split"
        plan = [(dev, test)]
        headline_ids = test
        out["evaluation"] = {
            "mode": mode,
            "n_dev_labeled": len(dev),
            "n_test_labeled": len(test),
            "headline_on": "test half",
        }
    else:
        mode = f"{s['cv_folds']}-fold cross-validation"
        folds = cv_folds(labeled, cats, s["cv_folds"], s["split_seed"])
        plan = [([i for f in folds if f is not fold for i in f], fold) for fold in folds]
        headline_ids = labeled
        out["evaluation"] = {
            "mode": mode,
            "n_labeled": len(labeled),
            "fold_sizes": [len(f) for f in folds],
            "headline_on": "all labeled items (no held-out split)",
            "why": f"fewer than {s['min_labels_for_split']} labeled items "
            "(labeling.min_labels_for_split); tuned quantities are cross-validated",
        }
    out["metrics"] = {
        "judge": "primary",
        "on": out["evaluation"]["headline_on"],
        "n_items": len(headline_ids),
        "by_dimension": metrics_table(scores, human, headline_ids, "primary", nb, seed),
    }
    out["metrics_all_labeled"] = {
        "on": "all labeled items (reference; includes dev)",
        "n_items": len(labeled),
        "by_dimension": metrics_table(scores, human, labeled, "primary", nb, seed),
    }
    cfg = store.labeling_cfg()
    second = cfg.get("second_rater") or "second"
    if rater and second in store.list_raters():
        ov = store.overlap_ids(sample, seed=int(cfg.get("overlap_seed", 41)))
        out["overlap_comparison"] = overlap_comparison(scores, (rater, second), ov, nb, seed)
    else:
        out["overlap_comparison"] = {"status": "not measured: needs second-rater labels"}
    out["calibration"] = {"evaluated_by": mode, **calibration(scores_by_id, human, plan, s)}
    out["escalation"] = {
        "evaluated_by": mode,
        **escalation(scores_by_id, human, plan, s, n_eval_items=len(outputs)),
    }
    return _clean(out)


def write(judge_report: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any]]:
    """Recompute from saved files (no LLM call) -> results/judge_quality.json."""
    from judge.analysis import load_judge_scores, require_complete_outputs
    from trustgate.config import is_mock, read_json, results_dir, run_metadata, write_json

    rdir = results_dir()
    outputs = require_complete_outputs()
    scores = load_judge_scores()
    if judge_report is None and (rdir / "judge_report.json").exists():
        judge_report = read_json(rdir / "judge_report.json")
    sanity = (
        read_json(rdir / "judge_sanity.json") if (rdir / "judge_sanity.json").exists() else None
    )
    q = build(outputs, scores, judge_report, sanity)
    q = {
        "meta": run_metadata(
            check="judge quality",
            judge_model=(scores[0]["primary"].get("model") if scores else None),
        ),
        **q,
    }
    if is_mock():
        q["meta"]["warning"] = "MOCK RUN: heuristic judge and simulated labels. Not a result."
    path = rdir / "judge_quality.json"
    write_json(path, q)
    return path, q


# ---------------------------------------------------------------------------- markdown
def _f(x: Any, nd: int = 2) -> str:
    return "n/a" if _nan(x) else f"{x:.{nd}f}"


def _cim(m: dict[str, Any] | None, nd: int = 2) -> str:
    if not m or _nan(m.get("estimate")):
        return "n/a"
    return f"{_f(m['estimate'], nd)} [{_f(m.get('ci_low'), nd)}, {_f(m.get('ci_high'), nd)}]"


def _pct(w: dict[str, Any] | None) -> str:
    if not w or _nan(w.get("rate")):
        return "n/a"
    return f"{w['rate']:.0%} [{w['ci_low']:.0%}, {w['ci_high']:.0%}] ({w['k']}/{w['n']})"


def quality_md(q: dict[str, Any]) -> list[str]:
    L = ["", "## Judge quality vs human (judge/quality.py)", ""]
    if q.get("status"):
        L.append(q["status"])
    else:
        ev = q["evaluation"]
        L.append(
            f"Evaluation: **{ev['mode']}**; headline numbers on {ev['headline_on']}. "
            f"Split sizes (labeling sample): dev {q['split_sizes']['dev']}, test {q['split_sizes']['test']}."
            + (f" {ev['why']}." if ev.get("why") else "")
        )
        L += [
            "",
            f"Main judge vs human, n = {q['metrics']['n_items']} (95% bootstrap CI, "
            f"{q['settings']['n_boot']} resamples):",
            "",
            "| Dimension | Weighted kappa | Spearman | MAE | RMSE | Within 1 | Mean signed error (judge - human) |",
            "|---|---|---|---|---|---|---|",
        ]
        for d, m in q["metrics"]["by_dimension"].items():
            L.append(
                f"| {d} | {_cim(m['weighted_kappa'])} | {_cim(m['spearman'])} | {_cim(m['mae'])} | "
                f"{_cim(m['rmse'])} | {_cim(m['within1'])} | {_cim(m['mean_signed_error'])} |"
            )
        cal = q["calibration"]
        L += [
            "",
            f"Confidence calibration ({cal['evaluated_by']}; n = {cal['n_evaluated']}; "
            f"base rate correct {_f(cal.get('base_rate_correct'))}):",
            "",
            "| Method | Brier | ECE |",
            "|---|---|---|",
        ]
        for m, v in cal["methods"].items():
            L.append(
                f"| {m} | {_f(v.get('brier'), 3)} | {_f(v.get('ece'), 3)} |"
                if "brier" in v
                else f"| {m} | {v.get('status')} | |"
            )
        e = q["escalation"]
        t = e["test"]
        op = e["operating_point"]
        thr = op.get("threshold") if "threshold" in op else "per fold"
        L += [
            "",
            f"Escalation ({e['evaluated_by']}). Rule: {e['rule']}. Operating threshold: {thr}.",
            "",
            f"- escalation rate: {_pct(t['escalation_rate'])}",
            f"- accuracy on auto-judged items: {_pct(t['accuracy_auto'])}",
            f"- residual error (auto-judged and wrong, share of all): {_pct(t['residual_error'])}",
            f"- human workload: {_f(t['workload_per_100_answers'], 1)} items per 100 answers "
            f"({_f(t['workload_per_eval_run'], 1)} per {t['eval_items']}-item eval run)",
        ]
        oc = q.get("overlap_comparison", {})
        L += [
            "",
            "Main judge, second judge and both humans on the overlap (weighted kappa, overall):",
            "",
        ]
        if "by_pair" in oc:
            for name, by in oc["by_pair"].items():
                L.append(f"- {name}: {_cim(by.get('overall'))} (n = {oc['n']})")
        else:
            L.append(oc.get("status", "not measured"))
    L += ["", "### Bias tests: what they mean", ""]
    b = q.get("bias", {})
    if "status" in b:
        L.append(b["status"])
    for v in b.values():
        if isinstance(v, dict) and v.get("sentence"):
            L.append(f"- {v['sentence']}")
    sv = q.get("sanity", {})
    L += ["", "### Sanity check (deliberately corrupted answers; ARTIFICIAL inputs)", ""]
    if sv.get("status"):
        L.append(sv["status"])
    for kind, v in (sv.get("by_corruption") or {}).items():
        if v.get("status"):
            L.append(f"- {kind} ({v['target_dimension']}): {v['status']}")
        else:
            L.append(
                f"- {kind} ({v['target_dimension']}): mean drop {_cim(v['mean_drop'])}, "
                f"dropped >= 1: {_pct(v['share_dropped_ge1'])}"
            )
    fa = sv.get("false_alarm_on_clean", {})
    if fa.get("status"):
        L.append(f"- false alarms on clean answers: {fa['status']}")
    for d, w in (fa.get("by_dimension") or {}).items():
        L.append(f"- false alarms on clean answers, {d}: " + (w.get("status") or _pct(w)))
    return L
