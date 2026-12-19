"""Judge runs, judge-human agreement, calibration and escalation analysis."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from judge.judge import Judge, JudgeResult, dimensions, disagreement, ensemble
from judge.labeling import list_raters, read_labels, sample_items
from judge.metrics import agreement, mae, rmse, weighted_kappa
from trustgate.config import (
    load_yaml,
    read_jsonl,
    results_dir,
    run_metadata,
    write_json,
    write_jsonl,
)

OVERALL = "overall"


def judge_cfg() -> dict[str, Any]:
    return load_yaml("judge.yaml")


# ---------------------------------------------------------------------------- second-judge scope
SCOPES = ("labeled_subset", "all")
ALL_ITEMS = "all"


def second_judge_scope(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or judge_cfg()
    scope = (cfg.get("second_judge") or {}).get("scope", "labeled_subset")
    if scope not in SCOPES:
        raise ValueError(f"judge.yaml second_judge.scope must be one of {SCOPES}, got {scope!r}")
    return scope


def release_key(cfg: dict[str, Any] | None = None) -> str:
    """Judge whose scores are reported for every item (score means, calibration, utility).

    The ensemble needs the second judge on every item, so it is the release judge only with
    ``second_judge.scope: all``; with ``labeled_subset`` the main judge is.
    """
    cfg = cfg or judge_cfg()
    if not cfg["use_secondary"] or second_judge_scope(cfg) != "all":
        return "primary"
    return cfg["release_judge"]


def comparison_key(cfg: dict[str, Any] | None = None) -> str:
    """Judge used for the labeled-subset analyses (the ensemble when a second judge exists)."""
    cfg = cfg or judge_cfg()
    return cfg["release_judge"] if cfg["use_secondary"] else "primary"


def labeled_subset_ids(outputs: list[dict[str, Any]]) -> set[str]:
    """Items that get human labels: the deterministic labeling sample, plus anything labeled.

    The sample is fixed by ``labeling.sample_size`` and its seed, so the subset is known before
    anyone labels (``judge run`` comes before labeling).
    """
    cfg = judge_cfg()["labeling"]
    ids = {o["id"] for o in sample_items(outputs, cfg["sample_size"])}
    for rater in list_raters():
        ids |= set(read_labels(rater))
    return ids


def bias_sample_ids(outputs: list[dict[str, Any]]) -> set[str]:
    """Items the self-preference test scores with the second judge."""
    from judge.bias import _answerable

    n = judge_cfg()["bias"]["n_self_preference"]
    return {o["id"] for o in _answerable(outputs)[:n]}


def second_judge_ids(outputs: list[dict[str, Any]]) -> set[str] | str:
    """Items the second judge scores in ``run_judges``: a set of ids, or ALL_ITEMS."""
    cfg = judge_cfg()
    if not cfg["use_secondary"]:
        return set()
    if second_judge_scope(cfg) == "all":
        return ALL_ITEMS
    return labeled_subset_ids(outputs) | bias_sample_ids(outputs)


# ---------------------------------------------------------------------------- judging
def run_judges(
    outputs: list[dict[str, Any]],
    prompt_version: str | None = None,
    out_name: str = "judge_scores.jsonl",
    secondary_ids: set[str] | str | None = None,
) -> Path:
    """Main judge on every item; second judge on ``secondary_ids`` (None = the configured
    scope; ALL_ITEMS = every item; an empty set = none)."""
    cfg = judge_cfg()
    pv = prompt_version or cfg["prompt_version"]
    primary = Judge("judge", pv)
    secondary = Judge("judge_secondary", pv) if cfg["use_secondary"] else None
    if secondary_ids is None:
        secondary_ids = second_judge_ids(outputs)

    def one(item: dict[str, Any]) -> dict[str, Any]:
        a = primary.score(item)
        row: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "primary": a.to_dict(),
        }
        if secondary and (secondary_ids == ALL_ITEMS or item["id"] in secondary_ids):
            b = secondary.score(item)
            e = ensemble(a, b)
            e.extra["disagreement"] = disagreement(a, b, cfg["disagreement_threshold"])
            row.update(
                secondary=b.to_dict(), ensemble=e.to_dict(), disagreement=e.extra["disagreement"]
            )
        return row

    from trustgate.evalset import run_staged
    from trustgate.profiles import labeling_first

    # Labeled subset first, saved as soon as it is scored (judge-vs-human analyses need only
    # it); then the rest. Calls are cached, so a rerun after a quota stop resumes.
    ordered, first_n = labeling_first(outputs, labeled_subset_ids(outputs))
    path = results_dir() / out_name

    def save(rows: list[dict[str, Any]], complete: bool) -> None:
        write_jsonl(path, rows)
        write_json(
            path.with_suffix(".meta.json"),
            run_metadata(
                n=len(rows),
                n_total=len(outputs),
                complete=complete,
                prompt_version=pv,
                stage="all items" if complete else "labeled subset",
                outputs_fingerprint=outputs_fingerprint(outputs),
                judge_role="judge",
                judge_model=primary.model,
                second_judge_model=secondary.model if secondary else None,
            ),
        )

    from trustgate.llm_client import auto_workers

    roles = ["judge", "judge_secondary"] if secondary else ["judge"]
    workers = auto_workers(roles, cfg.get("workers"))
    rows = run_staged(
        one, ordered, first_n, workers, lambda head: save(head, False), stage=f"judge ({out_name})"
    )
    order = {o["id"]: k for k, o in enumerate(outputs)}
    save(sorted(rows, key=lambda r: order[r["id"]]), True)
    return path


def outputs_fingerprint(outputs: list[dict[str, Any]]) -> str:
    """Hash of the judged (id, answer) pairs, so scores of older answers are never reused."""
    import hashlib

    pairs = sorted((o["id"], o.get("answer", "")) for o in outputs)
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def scores_cover(outputs: list[dict[str, Any]], name: str = "judge_scores.jsonl") -> bool:
    """True if ``name`` is a finished judging run of exactly these answers (every item scored).
    Otherwise the caller re-judges; unchanged answers are cache hits, so that costs nothing."""
    from trustgate.evalset import is_complete

    path = results_dir() / name
    if not is_complete(path):
        return False
    meta = path.with_suffix(".meta.json")
    if not meta.exists():
        return False  # no record of which answers were judged: re-judge (cache hits if unchanged)
    with open(meta, encoding="utf-8") as fh:
        fp = json.load(fh).get("outputs_fingerprint")
    if fp is None or fp != outputs_fingerprint(outputs):
        return False
    return {o["id"] for o in outputs} <= {r["id"] for r in read_jsonl(path)}


def require_complete_outputs(name: str = "target_outputs.jsonl") -> list[dict[str, Any]]:
    """Target outputs, refusing a file a stopped run left at the labeling-sample stage."""
    from trustgate.evalset import is_complete

    path = results_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `trustgate eval run` first.")
    if not is_complete(path):
        raise RuntimeError(
            f"{path} holds only the labeling sample (the run stopped early). Rerun "
            "`trustgate eval run` (or the same command) to finish it; finished calls are cached."
        )
    return read_jsonl(path)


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
        out["judge_vs_human"][j] = {
            d: agreement(_vec(scores, ids, j, d), _human_vec(human, ids, d), nb, seed) for d in dims
        }
    others = [r for r in list_raters() if r != rater]
    pref = cfg["labeling"].get("second_rater")
    if pref in others:
        others = [pref] + [r for r in others if r != pref]
    if others:
        second = read_labels(others[0])
        overlap = [i for i in second if i in human]
        out["human_vs_human"] = {
            "raters": [rater, others[0]],
            "n_overlap": len(overlap),
            "by_dimension": {
                d: agreement(
                    _human_vec(human, overlap, d), _human_vec(second, overlap, d), nb, seed
                )
                for d in dims
            },
        }
        # judge on the same overlap, for an apples-to-apples ceiling comparison
        rel = release_key(cfg)
        out["judge_vs_human_on_overlap"] = {
            d: agreement(_vec(scores, overlap, rel, d), _human_vec(human, overlap, d), nb, seed)
            for d in dims
        }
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
    rel = release_key(cfg)
    ids = sorted(i for i in human if any(r["id"] == i for r in scores))
    rng = random.Random(cfg["calibration"]["seed"])
    rng.shuffle(ids)
    cut = int(len(ids) * cfg["calibration"]["train_frac"])
    train, test = ids[:cut], ids[cut:]
    out: dict[str, Any] = {
        "judge": rel,
        "method": "isotonic",
        "n_train": len(train),
        "n_test": len(test),
        "by_dimension": {},
        "mappings": {},
    }
    for d in [*dimensions(), OVERALL]:

        def xy(split, d=d):
            j, h = _vec(scores, split, rel, d), _human_vec(human, split, d)
            pairs = [(a, b) for a, b in zip(j, h, strict=True) if a is not None and b is not None]
            return (np.array([p[0] for p in pairs], float), np.array([p[1] for p in pairs], float))

        xtr, ytr = xy(train)
        xte, yte = xy(test)
        if len(xtr) < 5 or len(xte) < 3:
            out["by_dimension"][d] = {
                "status": "insufficient data",
                "n_train": len(xtr),
                "n_test": len(xte),
            }
            continue
        iso = _iso_fit(xtr, ytr)
        cal = iso.predict(xte)
        out["by_dimension"][d] = {
            "n_train": len(xtr),
            "n_test": len(xte),
            "mae_before": mae(xte, yte),
            "mae_after": mae(cal, yte),
            "rmse_before": rmse(xte, yte),
            "rmse_after": rmse(cal, yte),
            "kappa_before": weighted_kappa(xte, yte),
            "kappa_after": weighted_kappa(cal, yte),
            "mean_judge": float(xte.mean()),
            "mean_calibrated": float(cal.mean()),
            "mean_human": float(yte.mean()),
        }
        xall, yall = xy(ids)
        full = _iso_fit(xall, yall)
        out["mappings"][d] = {
            "x": [float(v) for v in full.X_thresholds_],
            "y": [float(v) for v in full.y_thresholds_],
        }
    return out


def apply_mapping(value: float | None, mapping: dict[str, list[float]] | None) -> float | None:
    if value is None or not mapping or not mapping.get("x"):
        return value
    return float(np.interp(value, mapping["x"], mapping["y"]))


# ---------------------------------------------------------------------------- escalation
def _within1(row: dict[str, Any], key: str, lab: dict[str, Any]) -> bool:
    res = row.get(key) or row["primary"]
    diffs = [
        abs(res["scores"][d] - lab[d])
        for d in dimensions()
        if res["scores"].get(d) is not None and lab.get(d) is not None
    ]
    return all(x <= 1 for x in diffs)


def escalation_report(
    scores: list[dict[str, Any]], subset_ids: set[str] | None = None
) -> dict[str, Any]:
    """Coverage vs accuracy per confidence threshold.

    - ``coverage`` / ``accuracy_within1``: on the labeled subset (``subset_ids``; every item
      when None), with the comparison judge and ensemble disagreements routed to humans.
    - ``coverage_all_items_main_judge`` / ``accuracy_within1_main_judge``: what ships. Every
      judged item, auto-judged from the main judge's confidence alone (it is the only judge on
      every item); accuracy is measured on the labeled items among them.
    """
    cfg = judge_cfg()
    esc = cfg["escalation"]
    key = comparison_key(cfg)
    rater = primary_rater()
    human = read_labels(rater) if rater else {}
    subset = [r for r in scores if subset_ids is None or r["id"] in subset_ids]
    rows = []
    for t in esc["thresholds"]:
        auto = [
            r
            for r in subset
            if r["primary"]["confidence"] >= t
            and not r["primary"].get("parse_error")
            and not (esc["route_disagreements"] and r.get("disagreement"))
        ]
        coverage = len(auto) / len(subset) if subset else float("nan")
        row: dict[str, Any] = {"threshold": t, "coverage": coverage, "n_auto": len(auto)}
        labeled = [r for r in auto if r["id"] in human]
        if labeled:
            ids = [r["id"] for r in labeled]
            judged = [(r.get(key) or r["primary"]) for r in labeled]
            jv = [None if x.get("parse_error") else x["overall"] for x in judged]
            row.update(
                n_labeled_auto=len(labeled),
                mae_overall=mae(jv, _human_vec(human, ids, OVERALL)),
                accuracy_within1=float(
                    np.mean([_within1(r, key, human[r["id"]]) for r in labeled])
                ),
            )
        else:
            row.update(n_labeled_auto=0, mae_overall=None, accuracy_within1=None)
        main = [
            r
            for r in scores
            if r["primary"]["confidence"] >= t and not r["primary"].get("parse_error")
        ]
        main_lab = [r for r in main if r["id"] in human]
        row.update(
            coverage_all_items_main_judge=len(main) / len(scores) if scores else float("nan"),
            n_auto_main_judge=len(main),
            n_labeled_auto_main_judge=len(main_lab),
            accuracy_within1_main_judge=(
                float(np.mean([_within1(r, "primary", human[r["id"]]) for r in main_lab]))
                if main_lab
                else None
            ),
        )
        rows.append(row)
    return {
        "judge": key,
        "route_disagreements": esc["route_disagreements"],
        "operating_threshold": esc["operating_threshold"],
        "table": rows,
        "subset": "labeled subset" if subset_ids is not None else "all items",
        "n_subset": len(subset),
        "n_all": len(scores),
        "human_labels": "present" if human else "TBD: no human labels yet",
    }


def save_calibration(cal: dict[str, Any]) -> Path:
    path = results_dir() / "judge_calibration.json"
    write_json(path, cal)
    return path


def calibrated_means(scores: list[dict[str, Any]], cal: dict[str, Any] | None) -> dict[str, Any]:
    """Mean judge score per dimension over ALL judged items, raw and calibrated."""
    rel = release_key()
    out: dict[str, Any] = {"judge": rel, "n": len(scores), "raw": {}, "calibrated": {}}
    maps = (cal or {}).get("mappings", {})
    for d in [*dimensions(), OVERALL]:
        vals = _vec(scores, [r["id"] for r in scores], rel, d)
        raw = [v for v in vals if v is not None]
        out["raw"][d] = float(np.mean(raw)) if raw else None
        if d in maps:
            calv = [c for v in raw if (c := apply_mapping(v, maps[d])) is not None]
            out["calibrated"][d] = float(np.mean(calv)) if calv else None
        else:
            out["calibrated"][d] = None
    return out


def results_by(scores: list[dict[str, Any]], key: str = "primary") -> dict[str, JudgeResult]:
    return {
        r["id"]: JudgeResult(
            r["id"],
            r[key]["scores"],
            r[key]["rationale"],
            r[key]["confidence"],
            r[key]["model"],
            r[key]["prompt_version"],
        )
        for r in scores
        if key in r
    }
