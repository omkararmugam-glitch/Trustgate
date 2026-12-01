"""Judge runs, judge-human agreement, calibration and escalation analysis."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from judge.judge import Judge, JudgeResult, dimensions, disagreement, ensemble
from judge.labeling import list_raters, read_labels
from judge.metrics import agreement, mae, rmse, weighted_kappa
from trustgate.config import load_yaml, read_jsonl, results_dir, write_jsonl

OVERALL = "overall"


def judge_cfg() -> dict[str, Any]:
    return load_yaml("judge.yaml")


# ---------------------------------------------------------------------------- judging
def run_judges(outputs: list[dict[str, Any]], prompt_version: str | None = None,
               out_name: str = "judge_scores.jsonl") -> Path:
    cfg = judge_cfg()
    pv = prompt_version or cfg["prompt_version"]
    primary = Judge("judge", pv)
    secondary = Judge("judge_secondary", pv) if cfg["use_secondary"] else None

    def one(item: dict[str, Any]) -> dict[str, Any]:
        a = primary.score(item)
        row: dict[str, Any] = {"id": item["id"], "category": item["category"], "primary": a.to_dict()}
        if secondary:
            b = secondary.score(item)
            e = ensemble(a, b)
            e.extra["disagreement"] = disagreement(a, b, cfg["disagreement_threshold"])
            row.update(secondary=b.to_dict(), ensemble=e.to_dict(), disagreement=e.extra["disagreement"])
        return row

    with ThreadPoolExecutor(max_workers=cfg.get("workers", 4)) as pool:
        rows = list(pool.map(one, outputs))
    path = results_dir() / out_name
    write_jsonl(path, rows)
    return path


def load_judge_scores(name: str = "judge_scores.jsonl") -> list[dict[str, Any]]:
    path = results_dir() / name
    return read_jsonl(path) if path.exists() else []


def _vec(rows: list[dict[str, Any]], ids: list[str], key: str, dim: str) -> list[float | None]:
    by_id = {r["id"]: r for r in rows}
    out: list[float | None] = []
    for i in ids:
        res = by_id.get(i, {}).get(key)
        if res is None or res.get("parse_error"):
            out.append(None)
        else:
            out.append(res["overall"] if dim == OVERALL else res["scores"].get(dim))
    return out


def _human_vec(labels: dict[str, dict[str, Any]], ids: list[str], dim: str) -> list[float | None]:
    out: list[float | None] = []
    for i in ids:
        lab = labels.get(i)
        if lab is None:
            out.append(None)
        elif dim == OVERALL:
            vals = [lab[d] for d in dimensions() if lab.get(d) is not None]
            out.append(float(np.mean(vals)) if vals else None)
        else:
            out.append(lab.get(dim))
    return out


def primary_rater() -> str | None:
    cfg = judge_cfg()["labeling"]
    raters = list_raters()
    if cfg.get("primary_rater") in raters:
        return cfg["primary_rater"]
    return raters[0] if raters else None


# ---------------------------------------------------------------------------- agreement
def agreement_report(scores: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = judge_cfg()
    nb, seed = cfg["bootstrap"]["n_boot"], cfg["bootstrap"]["seed"]
    rater = primary_rater()
    if rater is None:
        return {"status": "TBD: no human labels yet"}
    human = read_labels(rater)
    ids = [i for i in human if any(r["id"] == i for r in scores)]
    dims = [*dimensions(), OVERALL]
    out: dict[str, Any] = {"primary_rater": rater, "n_labeled": len(ids), "judge_vs_human": {}}
    judges = ["primary"] + (["secondary", "ensemble"] if cfg["use_secondary"] else [])
    for j in judges:
        out["judge_vs_human"][j] = {d: agreement(_vec(scores, ids, j, d), _human_vec(human, ids, d), nb, seed)
                                    for d in dims}
    others = [r for r in list_raters() if r != rater]
    if others:
        second = read_labels(others[0])
        overlap = [i for i in second if i in human]
        out["human_vs_human"] = {"raters": [rater, others[0]], "n_overlap": len(overlap),
                                 "by_dimension": {d: agreement(_human_vec(human, overlap, d),
                                                               _human_vec(second, overlap, d), nb, seed)
                                                  for d in dims}}
        # judge on the same overlap, for an apples-to-apples ceiling comparison
        rel = cfg["release_judge"] if cfg["use_secondary"] else "primary"
        out["judge_vs_human_on_overlap"] = {d: agreement(_vec(scores, overlap, rel, d),
                                                         _human_vec(human, overlap, d), nb, seed)
                                            for d in dims}
    else:
        out["human_vs_human"] = {"status": "TBD: needs a second rater"}
    return out


# ---------------------------------------------------------------------------- calibration
def _iso_fit(x: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=1.0, y_max=5.0, increasing=True, out_of_bounds="clip")
    iso.fit(x, y)
    return iso


def calibration_report(scores: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = judge_cfg()
    rater = primary_rater()
    if rater is None:
        return {"status": "TBD: no human labels yet"}
    human = read_labels(rater)
    rel = cfg["release_judge"] if cfg["use_secondary"] else "primary"
    ids = sorted(i for i in human if any(r["id"] == i for r in scores))
    rng = random.Random(cfg["calibration"]["seed"])
    rng.shuffle(ids)
    cut = int(len(ids) * cfg["calibration"]["train_frac"])
    train, test = ids[:cut], ids[cut:]
    out: dict[str, Any] = {"judge": rel, "method": "isotonic", "n_train": len(train),
                           "n_test": len(test), "by_dimension": {}, "mappings": {}}
    for d in [*dimensions(), OVERALL]:
        def xy(split, d=d):
            j, h = _vec(scores, split, rel, d), _human_vec(human, split, d)
            pairs = [(a, b) for a, b in zip(j, h, strict=True) if a is not None and b is not None]
            return (np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float))
        xtr, ytr = xy(train)
        xte, yte = xy(test)
        if len(xtr) < 5 or len(xte) < 3:
            out["by_dimension"][d] = {"status": "insufficient data", "n_train": len(xtr), "n_test": len(xte)}
            continue
        iso = _iso_fit(xtr, ytr)
        cal = iso.predict(xte)
        out["by_dimension"][d] = {
            "n_train": len(xtr), "n_test": len(xte),
            "mae_before": mae(xte, yte), "mae_after": mae(cal, yte),
            "rmse_before": rmse(xte, yte), "rmse_after": rmse(cal, yte),
            "kappa_before": weighted_kappa(xte, yte), "kappa_after": weighted_kappa(cal, yte),
            "mean_judge": float(xte.mean()), "mean_calibrated": float(cal.mean()), "mean_human": float(yte.mean()),
        }
        xall, yall = xy(ids)
        full = _iso_fit(xall, yall)
        out["mappings"][d] = {"x": [float(v) for v in full.X_thresholds_],
                              "y": [float(v) for v in full.y_thresholds_]}
    return out


def apply_mapping(value: float | None, mapping: dict[str, list[float]] | None) -> float | None:
    if value is None or not mapping or not mapping.get("x"):
        return value
    return float(np.interp(value, mapping["x"], mapping["y"]))


# ---------------------------------------------------------------------------- escalation
def escalation_report(scores: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = judge_cfg()
    esc = cfg["escalation"]
    rel = cfg["release_judge"] if cfg["use_secondary"] else "primary"
    rater = primary_rater()
    human = read_labels(rater) if rater else {}
    rows = []
    for t in esc["thresholds"]:
        auto = [r for r in scores if r["primary"]["confidence"] >= t and not r["primary"].get("parse_error")
                and not (esc["route_disagreements"] and r.get("disagreement"))]
        coverage = len(auto) / len(scores) if scores else float("nan")
        row: dict[str, Any] = {"threshold": t, "coverage": coverage, "n_auto": len(auto)}
        labeled = [r for r in auto if r["id"] in human]
        if labeled:
            ids = [r["id"] for r in labeled]
            j, h = _vec(scores, ids, rel, OVERALL), _human_vec(human, ids, OVERALL)
            within1 = []
            for r in labeled:
                lab = human[r["id"]]
                diffs = [abs(r[rel]["scores"][d] - lab[d]) for d in dimensions()
                         if r[rel]["scores"].get(d) is not None and lab.get(d) is not None]
                within1.append(all(x <= 1 for x in diffs))
            row.update(n_labeled_auto=len(labeled), mae_overall=mae(j, h),
                       accuracy_within1=float(np.mean(within1)))
        else:
            row.update(n_labeled_auto=0, mae_overall=None, accuracy_within1=None)
        rows.append(row)
    return {"judge": rel, "route_disagreements": esc["route_disagreements"],
            "operating_threshold": esc["operating_threshold"], "table": rows,
            "human_labels": "present" if human else "TBD: no human labels yet"}


def save_calibration(cal: dict[str, Any]) -> Path:
    path = results_dir() / "judge_calibration.json"
    path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    return path


def calibrated_means(scores: list[dict[str, Any]], cal: dict[str, Any] | None) -> dict[str, Any]:
    """Mean judge score per dimension over ALL judged items, raw and calibrated."""
    cfg = judge_cfg()
    rel = cfg["release_judge"] if cfg["use_secondary"] else "primary"
    out: dict[str, Any] = {"judge": rel, "n": len(scores), "raw": {}, "calibrated": {}}
    maps = (cal or {}).get("mappings", {})
    for d in [*dimensions(), OVERALL]:
        vals = _vec(scores, [r["id"] for r in scores], rel, d)
        raw = [v for v in vals if v is not None]
        out["raw"][d] = float(np.mean(raw)) if raw else None
        if d in maps:
            calv = [apply_mapping(v, maps[d]) for v in raw]
            out["calibrated"][d] = float(np.mean(calv)) if calv else None
        else:
            out["calibrated"][d] = None
    return out


def results_by(scores: list[dict[str, Any]], key: str = "primary") -> dict[str, JudgeResult]:
    return {r["id"]: JudgeResult(r["id"], r[key]["scores"], r[key]["rationale"], r[key]["confidence"],
                                 r[key]["model"], r[key]["prompt_version"]) for r in scores if key in r}
