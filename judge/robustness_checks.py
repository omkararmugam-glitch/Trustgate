"""Does the main judge's score survive harmless changes to its input? (C5)

Variants, each applied to the same answerable labeling-sample items:

* ``whitespace``: the answer's whitespace and line breaks reformatted (words unchanged)
* ``padding``: a content-free padding paragraph appended (same text as the verbosity test)
* ``context_order``: the retrieved context chunks shown to the judge in reverse order

For each: Spearman correlation between original and variant overall scores (stability), mean
absolute change, and share of items whose overall score moved by >= 0.5 (all with 95%
bootstrap/Wilson CIs). Variants make NEW judge calls (the inputs differ), so a real run needs
``--allow-calls``; without it only cached results are used and missing ones are reported as
"not measured". Original scores come from results/judge_scores.jsonl (no call).

-> results/judge_robustness_checks.json
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from judge.bias import FLUFF, _answerable
from judge.judge import Judge
from judge.metrics import bootstrap_ci, spearman
from redteam.scoring import wilson

VARIANTS = ("whitespace", "padding", "context_order")


def reformat_whitespace(text: str) -> str:
    """Same words, different layout: collapse runs of spaces, put each sentence on its own line."""
    flat = re.sub(r"[ \t]+", " ", text.strip())
    return re.sub(r"(?<=[.!?])\s+(?=[A-Z\[])", "\n\n", flat) + "\n"


def variant(name: str, item: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if name == "whitespace":
        return item, reformat_whitespace(item["answer"])
    if name == "padding":
        return item, item["answer"] + FLUFF
    if name == "context_order":
        return {**item, "contexts": list(reversed(item.get("contexts", [])))}, item["answer"]
    raise ValueError(name)


def select(outputs: list[dict[str, Any]], labeled_ids: set[str], n: int) -> list[dict[str, Any]]:
    pool = [o for o in _answerable(outputs) if o["id"] in labeled_ids]
    return sorted(pool, key=lambda o: o["id"])[:n]


def plan(outputs, labeled_ids, n, judge: Judge) -> dict[str, Any]:
    items = select(outputs, labeled_ids, n)
    todo = {v: [o for o in items if not judge.is_cached(*variant(v, o))] for v in VARIANTS}
    return {
        "n_items": len(items),
        "new_calls": {v: len(t) for v, t in todo.items()},
        "mock": judge.client.mock,
        "items": items,
    }


def run(
    outputs,
    scores,
    labeled_ids,
    n: int,
    allow_calls: bool,
    n_boot: int = 2000,
    seed: int = 0,
    judge: Judge | None = None,
) -> dict[str, Any]:
    from judge.analysis import judge_cfg

    judge = judge or Judge("judge", judge_cfg()["prompt_version"])
    p = plan(outputs, labeled_ids, n, judge)
    by_id = {r["id"]: r for r in scores}
    out: dict[str, Any] = {
        "design": __doc__.split("\n\n")[1].strip(),
        "judge_model": judge.model,
        "n_items": p["n_items"],
        "variants": {},
    }
    for v in VARIANTS:
        missing = p["new_calls"][v]
        if missing and not (allow_calls or p["mock"]):
            out["variants"][v] = {
                "status": f"not measured: needs {missing} new judge calls; rerun with --allow-calls"
            }
            continue
        base, var = [], []
        for o in p["items"]:
            orig = (by_id.get(o["id"]) or {}).get("primary")
            if not orig or orig.get("parse_error"):
                continue
            item, answer = variant(v, o)
            res = judge.score(item, answer)
            if res.parse_error or res.overall is None or orig.get("overall") is None:
                continue
            base.append(float(orig["overall"]))
            var.append(float(res.overall))
        if len(base) < 3:
            out["variants"][v] = {"status": f"insufficient n ({len(base)})", "n": len(base)}
            continue
        b, w = np.array(base), np.array(var)
        moved = int((np.abs(w - b) >= 0.5).sum())
        out["variants"][v] = {
            "n": len(base),
            "spearman": bootstrap_ci(spearman, b, w, n_boot=n_boot, seed=seed),
            "mean_abs_change": bootstrap_ci(
                lambda x, y: float(np.mean(np.abs(y - x))), b, w, n_boot=n_boot, seed=seed
            ),
            "mean_change": bootstrap_ci(
                lambda x, y: float(np.mean(y - x)), b, w, n_boot=n_boot, seed=seed
            ),
            "share_moved_ge_0_5": wilson(moved, len(base)),
        }
    return out
