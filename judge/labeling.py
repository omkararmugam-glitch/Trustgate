"""Human labeling: sample selection, the overlap subset, a terminal labeler, mock simulation.

Storage is ``judge/labels_store.py`` (``data/labels/<rater>.jsonl``; earlier
``data/human_labels/*.csv`` files are merged in automatically). Raters are blind to judge
scores: nothing in this module or the labeling app reads judge outputs.
``simulate_labels`` exists only for mock mode and writes to ``results/mock/labels/``.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from judge import labels_store as store
from judge.judge import format_case, load_rubric
from judge.mock_judge import heuristic_scores
from trustgate.config import is_mock


def labels_dir() -> Path:
    return store.labels_dir()


def sample_items(
    outputs: list[dict[str, Any]], n: int = 120, seed: int = 7
) -> list[dict[str, Any]]:
    """Stratified sample by category (proportional, at least 5 per category).

    If ``outputs`` is no larger than ``n`` (the mvp profile runs only the sample), it is the
    sample already: returned whole, in its order, so rater order matches the full run."""
    if len(outputs) <= n:
        return list(outputs)
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    # Sorted by id within each category, so the sample does not depend on the order the rows
    # come in (outputs are written labeling-sample first).
    for o in sorted(outputs, key=lambda r: r["id"]):
        by_cat.setdefault(o["category"], []).append(o)
    total = len(outputs)
    picked: list[dict[str, Any]] = []
    for _cat, rows in sorted(by_cat.items()):
        k = min(len(rows), max(5, round(n * len(rows) / total)))
        picked.extend(rng.sample(rows, k))
    rng.shuffle(picked)
    return picked[:n] if len(picked) > n else picked


def second_rater_subset(sample: list[dict[str, Any]], n: int | None = None) -> list[dict[str, Any]]:
    """The overlap items (both raters label them), in sample order. Fixed once in
    ``overlap_ids.json``: seeded and stratified by category."""
    cfg = store.labeling_cfg()
    ids = set(store.overlap_ids(sample, n, seed=int(cfg.get("overlap_seed", 41))))
    return [r for r in sample if r["id"] in ids]


def read_labels(rater: str) -> dict[str, dict[str, Any]]:
    """{item_id: {item_id, rater, notes, timestamp, unsure, <dim>: 1-5 | None}}."""
    return store.read_flat(rater)


def write_label(
    rater: str,
    item_id: str,
    scores: dict[str, int | None],
    notes: str = "",
    unsure: bool = False,
) -> None:
    store.save(rater, item_id, scores, notes, unsure)


def list_raters() -> list[str]:
    return store.list_raters()


def cli_label(outputs: list[dict[str, Any]], rater: str, items: list[dict[str, Any]]) -> int:
    """Interactive terminal labeler. Resumable; 'q' quits, 's' skips, 'n' = not applicable."""
    rubric = load_rubric()
    done = read_labels(rater)
    todo = [i for i in items if i["id"] not in done]
    print(f"{len(done)} already labeled by {rater}; {len(todo)} to go. Judge scores are hidden.\n")
    count = 0
    for k, item in enumerate(todo, 1):
        print("=" * 100)
        print(f"[{k}/{len(todo)}] {item['id']} ({item['category']})\n")
        print(format_case(item))
        scores: dict[str, int | None] = {}
        for d, spec in rubric["dimensions"].items():
            anchors = " | ".join(
                f"{s}={t[:40]}" for s, t in sorted(spec["anchors"].items(), reverse=True)
            )
            while True:
                raw = (
                    input(
                        f"\n{d} (1-5{', n=N/A' if spec.get('allow_na') else ''}, s=skip, q=quit)\n  {anchors}\n> "
                    )
                    .strip()
                    .lower()
                )
                if raw == "q":
                    return count
                if raw == "s":
                    break
                if raw == "n" and spec.get("allow_na"):
                    scores[d] = None
                    break
                if raw in {"1", "2", "3", "4", "5"}:
                    scores[d] = int(raw)
                    break
                print("  invalid input")
            if raw == "s":
                break
        if len(scores) != len(rubric["dimensions"]):
            continue
        unsure = input("unsure about this item? (y/N)> ").strip().lower() in ("y", "yes")
        notes = input("notes (optional)> ").strip()
        write_label(rater, item["id"], scores, notes, unsure)
        count += 1
    return count


def simulate_labels(
    outputs: list[dict[str, Any]],
    items: list[dict[str, Any]],
    rater: str,
    noise: float = 0.25,
    seed: int = 0,
) -> Path:
    """MOCK ONLY: fake human labels = heuristic + random noise, to exercise the pipeline."""
    if not is_mock():
        raise RuntimeError(
            "simulate_labels is only allowed in mock mode; real labels come from humans."
        )
    rng = random.Random(f"{rater}-{seed}")
    for item in items:
        ctx = "\n".join(f"[{c['chunk_id']}] {c['text']}" for c in item.get("contexts", []))
        scores, _ = heuristic_scores(
            item["question"], ctx, item["reference_answer"], item["answer"]
        )
        noisy: dict[str, int | None] = {}
        for d, v in scores.items():
            if v == 0:
                noisy[d] = None
                continue
            if rng.random() < noise:
                v = max(1, min(5, v + rng.choice([-1, 1])))
            noisy[d] = v
        write_label(rater, item["id"], noisy, notes="SIMULATED (mock mode)")
    return labels_dir() / f"{rater}.jsonl"


# ---------------------------------------------------------------------------- app helpers
GUIDE = Path(__file__).resolve().parents[1] / "docs" / "LABELING_GUIDE.md"


def parse_quick(text: str, dims: list[str], allow_na: set[str]) -> dict[str, int | None]:
    """'554n55' or '5 5 4 n 5 5' -> {dim: score} in rubric order. ``n`` = N/A. Raises ValueError."""
    tokens = [t for t in text.replace(",", " ").split() if t]
    if len(tokens) == 1 and len(tokens[0]) == len(dims):
        tokens = list(tokens[0])
    if len(tokens) != len(dims):
        raise ValueError(f"expected {len(dims)} scores (one per dimension), got {len(tokens)}")
    out: dict[str, int | None] = {}
    for d, t in zip(dims, tokens, strict=True):
        t = t.lower()
        if t in ("n", "na", "0") and d in allow_na:
            out[d] = None
        elif t in {"1", "2", "3", "4", "5"}:
            out[d] = int(t)
        else:
            allowed = "1-5" + (" or n" if d in allow_na else "")
            raise ValueError(f"{d}: '{t}' is not {allowed}")
    return out


def guide_section(name: str, path: Path | None = None) -> str:
    """Text under ``### <name>`` in docs/LABELING_GUIDE.md ('' if missing)."""
    try:
        text = (path or GUIDE).read_text(encoding="utf-8")
    except OSError:
        return ""
    out, on = [], False
    for line in text.splitlines():
        if line.startswith("### ") or line.startswith("## "):
            if on:
                break
            on = line.strip() == f"### {name}"
            continue
        if on:
            out.append(line)
    return "\n".join(out).strip()


def start_index(items: list[dict[str, Any]], done: set[str]) -> int:
    """Exact resume: the first item in the fixed order without a label (len(items) if none)."""
    return next((k for k, it in enumerate(items) if it["id"] not in done), len(items))


def label_items(
    outputs: list[dict[str, Any]], overlap_only: bool = False, n: int = 0
) -> list[dict[str, Any]]:
    """The fixed, ordered list a rater labels: the labeling sample, or only the overlap."""
    cfg = store.labeling_cfg()
    sample = sample_items(outputs, n or int(cfg.get("sample_size", 100)))
    return (
        second_rater_subset(sample, int(cfg.get("second_rater_n", 40))) if overlap_only else sample
    )
