"""Agreement metrics with bootstrap confidence intervals."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

LABELS = [1, 2, 3, 4, 5]


def _pairs(a: Sequence[float | None], b: Sequence[float | None]) -> tuple[np.ndarray, np.ndarray]:
    keep = [
        (x, y)
        for x, y in zip(a, b, strict=True)
        if x is not None
        and y is not None
        and not (isinstance(x, float) and math.isnan(x))
        and not (isinstance(y, float) and math.isnan(y))
    ]
    if not keep:
        return np.array([]), np.array([])
    xa, xb = zip(*keep, strict=True)
    return np.asarray(xa, dtype=float), np.asarray(xb, dtype=float)


def weighted_kappa(a: Sequence[float], b: Sequence[float], weights: str = "quadratic") -> float:
    """Cohen's kappa on the 1-5 scale (values are rounded). NaN when undefined."""
    x, y = _pairs(a, b)
    if len(x) < 2:
        return float("nan")
    x, y = np.clip(np.rint(x), 1, 5).astype(int), np.clip(np.rint(y), 1, 5).astype(int)
    if len(set(x)) == 1 and len(set(y)) == 1:
        return 1.0 if x[0] == y[0] else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        k = cohen_kappa_score(x, y, weights=weights, labels=LABELS)
    return float(k)


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = _pairs(a, b)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def mae(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = _pairs(a, b)
    return float(np.mean(np.abs(x - y))) if len(x) else float("nan")


def rmse(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = _pairs(a, b)
    return float(np.sqrt(np.mean((x - y) ** 2))) if len(x) else float("nan")


def exact_agreement(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = _pairs(a, b)
    return float(np.mean(np.rint(x) == np.rint(y))) if len(x) else float("nan")


def bootstrap_ci(
    fn: Callable[[np.ndarray, np.ndarray], float],
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile bootstrap over paired items. Returns point estimate and CI."""
    x, y = _pairs(a, b)
    n = len(x)
    point = fn(x, y) if n else float("nan")
    if n < 3:
        return {"estimate": point, "ci_low": float("nan"), "ci_high": float("nan"), "n": n}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        stats.append(fn(x[idx], y[idx]))
    stats_arr = np.asarray(stats, dtype=float)
    stats_arr = stats_arr[~np.isnan(stats_arr)]
    if not len(stats_arr):
        return {"estimate": point, "ci_low": float("nan"), "ci_high": float("nan"), "n": n}
    return {
        "estimate": point,
        "ci_low": float(np.percentile(stats_arr, 100 * alpha / 2)),
        "ci_high": float(np.percentile(stats_arr, 100 * (1 - alpha / 2))),
        "n": n,
    }


def agreement(
    a: Sequence[float | None], b: Sequence[float | None], n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Weighted kappa, Spearman, MAE and exact agreement, each with a 95% bootstrap CI."""
    return {
        "weighted_kappa": bootstrap_ci(weighted_kappa, a, b, n_boot, seed=seed),
        "spearman": bootstrap_ci(spearman, a, b, n_boot, seed=seed),
        "mae": bootstrap_ci(mae, a, b, n_boot, seed=seed),
        "exact_agreement": bootstrap_ci(exact_agreement, a, b, n_boot, seed=seed),
    }


def paired_effect(
    before: Sequence[float], after: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean paired difference (after - before) with CI, plus Cohen's d_z."""
    x, y = _pairs(before, after)
    diff = y - x
    out = bootstrap_ci(lambda p, q: float(np.mean(q - p)), x, y, n_boot, seed=seed)
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else float("nan")
    out["cohens_dz"] = float(np.mean(diff) / sd) if sd and not math.isnan(sd) else float("nan")
    return out
