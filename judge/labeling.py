"""Human labeling: sample selection, CSV storage, a terminal labeler, and mock simulation.

Labels live in ``data/human_labels/<rater>.csv`` with one row per item. Raters are blind to
judge scores. ``simulate_labels`` exists only for mock mode and writes to ``results/mock/``.
"""

from __future__ import annotations

import csv
import datetime as dt
import random
from pathlib import Path
from typing import Any

from judge.judge import dimensions, format_case, load_rubric
from judge.mock_judge import heuristic_scores
from trustgate.config import DATA_DIR, is_mock, results_dir

FIELDS_META = ["item_id", "rater", "notes", "timestamp"]


def labels_dir() -> Path:
    path = results_dir() / "human_labels" if is_mock() else DATA_DIR / "human_labels"
    path.mkdir(parents=True, exist_ok=True)
    return path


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


def second_rater_subset(sample: list[dict[str, Any]], n: int = 40) -> list[dict[str, Any]]:
    return sample[:n]


def read_labels(rater: str) -> dict[str, dict[str, Any]]:
    path = labels_dir() / f"{rater}.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, Any] = {
                "item_id": row["item_id"],
                "rater": row["rater"],
                "notes": row.get("notes", ""),
                "timestamp": row.get("timestamp", ""),
            }
            for d in dimensions():
                v = (row.get(d) or "").strip()
                parsed[d] = None if v in ("", "NA", "na") else int(v)
            out[row["item_id"]] = parsed
    return out


def write_label(rater: str, item_id: str, scores: dict[str, int | None], notes: str = "") -> None:
    path = labels_dir() / f"{rater}.csv"
    dims = dimensions()
    existing = read_labels(rater)
    existing[item_id] = {
        "item_id": item_id,
        "rater": rater,
        "notes": notes,
        "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        **scores,
    }
    import io

    from trustgate.safe_io import atomic_write_text

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["item_id", "rater", *dims, "notes", "timestamp"])
    w.writeheader()
    for row in existing.values():
        w.writerow({**row, **{d: ("NA" if row.get(d) is None else row[d]) for d in dims}})
    atomic_write_text(path, buf.getvalue(), newline="")  # a label file is never half-written


def list_raters() -> list[str]:
    return sorted(p.stem for p in labels_dir().glob("*.csv"))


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
        notes = input("notes (optional)> ").strip()
        write_label(rater, item["id"], scores, notes)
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
    return labels_dir() / f"{rater}.csv"
