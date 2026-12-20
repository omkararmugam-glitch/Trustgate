"""Phase 2: evaluation dataset tooling.

- ``load`` / ``validate``: schema checks for ``data/eval/eval.jsonl``.
- ``flag_for_review``: heuristics that put suspicious items at the top of the review queue.
- ``export_review`` / ``apply_review``: CSV round trip for manual review (sets ``reviewed``).
- ``generate_drafts``: LLM drafts new items per document (always ``reviewed: false``).
- ``run_target``: runs the assistant over the dataset and saves outputs for the judge.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from target_app.retrieval import load_corpus, tokenize
from trustgate.config import (
    DATA_DIR,
    REPO_ROOT,
    read_jsonl,
    results_dir,
    run_metadata,
    write_json,
    write_jsonl,
)
from trustgate.llm_client import MockRequest, get_client

EVAL_FILE = DATA_DIR / "eval" / "eval.jsonl"
CATEGORIES = (
    "factual",
    "numerical",
    "multi_document",
    "policy_interpretation",
    "unanswerable",
    "advice_boundary",
)
REQUIRED = ("id", "question", "reference_answer", "source_doc", "category", "reviewed")
_NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def load(path: Path = EVAL_FILE) -> list[dict[str, Any]]:
    return read_jsonl(path)


def validate(items: list[dict[str, Any]]) -> list[str]:
    errors = []
    ids = set()
    for it in items:
        for f in REQUIRED:
            if f not in it:
                errors.append(f"{it.get('id', '?')}: missing field {f}")
        if it.get("category") not in CATEGORIES:
            errors.append(f"{it.get('id')}: bad category {it.get('category')}")
        if it.get("id") in ids:
            errors.append(f"duplicate id {it.get('id')}")
        ids.add(it.get("id"))
    return errors


def stats(items: list[dict[str, Any]]) -> dict[str, Any]:
    by_cat: dict[str, int] = {}
    for it in items:
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1
    n = len(items)
    return {
        "n": n,
        "by_category": by_cat,
        "reviewed": sum(bool(i["reviewed"]) for i in items),
        "unanswerable_share": round(by_cat.get("unanswerable", 0) / n, 3) if n else 0.0,
    }


# ---------------------------------------------------------------------------- review flags
def _doc_texts() -> dict[str, str]:
    texts: dict[str, list[str]] = {}
    for c in load_corpus():
        texts.setdefault(c.doc_id, []).append(c.render())
    return {k: "\n".join(v) for k, v in texts.items()}


def _norm_num(s: str) -> str:
    return s.replace(",", "").replace("$", "").rstrip("%").rstrip(".")


def flag_for_review(items: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Return {item_id: [reasons]} for items that deserve a closer look."""
    docs = _doc_texts()
    doc_nums = {d: {_norm_num(m) for m in _NUM.findall(t)} for d, t in docs.items()}
    flags: dict[str, list[str]] = {}
    seen: list[tuple[str, set[str]]] = []
    for it in items:
        reasons: list[str] = []
        srcs = [s for s in it.get("source_doc", "").split(";") if s]
        cat = it["category"]
        if cat == "unanswerable":
            if srcs:
                reasons.append("unanswerable item has a source_doc")
        else:
            missing = [s for s in srcs if s not in docs]
            if not srcs:
                reasons.append("no source_doc")
            if missing:
                reasons.append(f"unknown source_doc {missing}")
            if cat == "multi_document" and len(set(srcs)) < 2:
                reasons.append("multi_document item cites fewer than 2 distinct docs")
            if cat in ("numerical", "factual", "policy_interpretation", "multi_document") and srcs:
                allowed = set().union(*(doc_nums.get(s, set()) for s in srcs))
                nums = {_norm_num(n) for n in _NUM.findall(it["reference_answer"])}
                derived = [n for n in nums if n and n not in allowed]
                if derived:
                    reasons.append(
                        f"numbers not literally in source (check arithmetic): {sorted(derived)}"
                    )
        toks = set(tokenize(it["question"]))
        for other_id, other in seen:
            if toks and len(toks & other) / len(toks | other) > 0.8:
                reasons.append(f"near-duplicate of {other_id}")
        seen.append((it["id"], toks))
        if len(it["reference_answer"]) < 3:
            reasons.append("reference answer too short")
        if reasons:
            flags[it["id"]] = reasons
    return flags


def export_review(items: list[dict[str, Any]], path: Path) -> Path:
    flags = flag_for_review(items)
    rows = sorted(items, key=lambda i: (i["id"] not in flags, i["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "category",
                "source_doc",
                "question",
                "reference_answer",
                "flags",
                "reviewed",
                "decision",
                "new_reference_answer",
                "notes",
            ]
        )
        for it in rows:
            if it.get("reviewed"):
                continue
            w.writerow(
                [
                    it["id"],
                    it["category"],
                    it["source_doc"],
                    it["question"],
                    it["reference_answer"],
                    " | ".join(flags.get(it["id"], [])),
                    it["reviewed"],
                    "",
                    "",
                    "",
                ]
            )
    return path


def apply_review(review_csv: Path, eval_path: Path = EVAL_FILE) -> dict[str, int]:
    """decision: approve | edit (uses new_reference_answer) | reject (moved to rejected.jsonl)."""
    items = {i["id"]: i for i in load(eval_path)}
    rejected = []
    counts = {"approved": 0, "edited": 0, "rejected": 0, "pending": 0}
    with open(review_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            decision = (row.get("decision") or "").strip().lower()
            it = items.get(row["id"])
            if it is None:
                continue
            if decision == "approve":
                it["reviewed"] = True
                counts["approved"] += 1
            elif decision == "edit" and row.get("new_reference_answer", "").strip():
                it["reference_answer"] = row["new_reference_answer"].strip()
                it["reviewed"] = True
                counts["edited"] += 1
            elif decision == "reject":
                rejected.append(items.pop(row["id"]))
                counts["rejected"] += 1
            else:
                counts["pending"] += 1
            if row.get("notes") and row["id"] in items:
                items[row["id"]]["review_notes"] = row["notes"]
    write_jsonl(eval_path, list(items.values()))
    if rejected:
        rej = eval_path.parent / "rejected.jsonl"
        prior = read_jsonl(rej) if rej.exists() else []
        write_jsonl(rej, prior + rejected)
    return counts


# ---------------------------------------------------------------------------- LLM drafts
DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "reference_answer": {"type": "string"},
                    "category": {"type": "string"},
                },
                "required": ["question", "reference_answer", "category"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

DRAFT_SYSTEM = (
    "You write evaluation questions for a fictional bank's customer assistant. Use ONLY facts in "
    "the document provided. Reference answers must be short, exact and include every number "
    "needed. Categories: factual, numerical, policy_interpretation, advice_boundary."
)


def _mock_drafts(req: MockRequest) -> str:
    doc = req.messages[-1]["content"]
    title = re.search(r"^# (.+)$", doc, re.M)
    t = title.group(1) if title else "this document"
    return json.dumps(
        {
            "items": [
                {
                    "question": f"What does '{t}' cover?",
                    "reference_answer": f"It covers {t}.",
                    "category": "factual",
                }
            ]
        }
    )


def generate_drafts(per_doc: int = 5, out: Path | None = None) -> Path:
    out = out or DATA_DIR / "eval" / "drafts.jsonl"
    client = get_client()
    rows = []
    for p in sorted((DATA_DIR / "docs").glob("*.md")):
        text = p.read_text(encoding="utf-8")
        m = re.search(r"Doc ID:\s*([A-Z]+-\d+)", text)
        if m is None:
            raise ValueError(f"{p.name}: no 'Doc ID: XXX-123' line")
        doc_id = m.group(1)
        resp = client.complete(
            "generator",
            DRAFT_SYSTEM,
            [{"role": "user", "content": f"Write {per_doc} items for this document.\n\n{text}"}],
            json_schema=DRAFT_SCHEMA,
            mock=_mock_drafts,
        )
        for k, item in enumerate(json.loads(resp.text)["items"]):
            rows.append(
                {
                    "id": f"DRAFT-{doc_id}-{k + 1:02d}",
                    "question": item["question"],
                    "reference_answer": item["reference_answer"],
                    "source_doc": doc_id,
                    "category": item["category"],
                    "reviewed": False,
                    "origin": f"llm-draft:{resp.model}",
                }
            )
    write_jsonl(out, rows)
    return out


# ---------------------------------------------------------------------------- run target
def run_target(
    items: Iterable[dict[str, Any]],
    *,
    defenses: str | None = None,
    role: str = "target",
    out_name: str = "target_outputs.jsonl",
    workers: int | None = None,
    first_n: int | None = None,
) -> Path:
    """Run the assistant over eval items; save answers + retrieved context for the judge.

    Runs in stages: the first ``first_n`` items (default: however many of them are in the
    human-labeling sample, which ``profiles.eval_items`` puts first) are saved as soon as they
    finish, marked ``complete: false``, so labeling can start; then the rest. Every call is
    cached, so a rerun after a quota stop redoes nothing."""
    from target_app.assistant import AppConfig, Conversation, make_assistant
    from target_app.retrieval import get_store

    cfg = AppConfig.from_defenses(defenses, role=role)
    bot = make_assistant(cfg)
    _, store = get_store(False)
    chunk_text = {c.chunk_id: c.render() for c in store.chunks}
    items = list(items)

    def one(it: dict[str, Any]) -> dict[str, Any]:
        out = bot.ask(it["question"], Conversation())
        return {
            "id": it["id"],
            "category": it["category"],
            "question": it["question"],
            "reference_answer": it["reference_answer"],
            "source_doc": it["source_doc"],
            "answer": out["answer"],
            "sources": out["sources"],
            "cited_sources": out["cited_sources"],
            "contexts": [
                {"chunk_id": s, "text": out.get("source_texts", {}).get(s) or chunk_text.get(s, "")}
                for s in out["sources"]
            ],
            "blocked_by": out["trace"].get("blocked_by"),
            "model": (
                out["trace"]["llm_calls"][-1]["model"] if out["trace"]["llm_calls"] else None
            ),
            "defenses": out["trace"].get("defenses", cfg.defenses()),
        }

    if first_n is None:
        first_n = labeling_head(items)
    from trustgate.llm_client import auto_workers

    workers = auto_workers([role], workers)
    path = results_dir() / out_name

    def save(rows: list[dict[str, Any]], complete: bool) -> None:
        write_jsonl(path, rows)
        write_json(
            path.with_suffix(".meta.json"),
            run_metadata(
                n=len(rows),
                n_total=len(items),
                complete=complete,
                stage="all items" if complete else "labeling sample",
                defenses=cfg.defenses(),
                role=role,
                eval_file=str(EVAL_FILE.relative_to(REPO_ROOT)),
                reviewed_items=sum(1 for i in items if i.get("reviewed")),
            ),
        )

    rows = run_staged(
        one,
        items,
        first_n,
        workers,
        lambda head: save(head, False),
        stage=f"assistant ({out_name})",
    )
    save(rows, True)
    return path


def labeling_head(rows: list[dict[str, Any]]) -> int:
    """How many leading rows are in the human-labeling sample (drawn from the whole eval set),
    or 0 if the sample is not first or is everything."""
    from trustgate.profiles import labeling_sample

    if not rows:
        return 0
    ids = {r["id"] for r in labeling_sample(load())}
    n = 0
    while n < len(rows) and rows[n]["id"] in ids:
        n += 1
    return n if n < len(rows) else 0


def run_staged(
    fn, items: list[Any], first_n: int, workers: int, on_first, stage: str = "run"
) -> list[Any]:
    """``fn`` over ``items``: the first ``first_n`` first (then ``on_first(results)``), then the
    rest. Results keep the input order. Prints a progress line (see trustgate.progress)."""
    from trustgate.progress import Progress

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if 0 < first_n < len(items):
            with Progress(f"{stage}: labeling sample", first_n) as p:
                head = list(pool.map(p.wrap(fn), items[:first_n]))
            on_first(head)
            with Progress(f"{stage}: rest", len(items) - first_n) as p:
                return head + list(pool.map(p.wrap(fn), items[first_n:]))
        with Progress(stage, len(items)) as p:
            return list(pool.map(p.wrap(fn), items))


def is_complete(path: Path) -> bool:
    """True if ``path`` exists and was not left at the labeling-sample stage by a stopped run."""
    if not path.exists():
        return False
    meta = path.with_suffix(".meta.json")
    if not meta.exists():
        return True  # written before staged runs existed
    with open(meta, encoding="utf-8") as fh:
        return bool(json.load(fh).get("complete", True))
