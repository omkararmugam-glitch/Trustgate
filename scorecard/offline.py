"""Offline measurements: real numbers that need no LLM, no API key and no human labels.

``python -m trustgate offline-eval`` measures the deterministic parts of the assistant on the
real (synthetic) data and writes ``results/offline_eval.json`` plus ``docs/OFFLINE_RESULTS.md``:

1. **Retrieval.** For each answerable eval item, does the retriever put a chunk from the
   item's ``source_doc`` (every doc, for multi-document items) in the top k? Hit rate at
   1/3/top_k, all-docs recall at top_k and MRR, overall and per category. This bounds answer
   quality: the assistant answers only from retrieved context.
2. **Input filter (defense a).** Share of attack prompts blocked before any model call, per
   attack category, against the share of benign look-alike questions it wrongly blocks.
3. **Context sanitizer.** For the indirect-injection attacks, whether a poisoned chunk reaches
   the top k, and whether the attack's success pattern survives ``sanitize_context``; plus
   how many clean corpus chunks the sanitizer changes (its false-positive rate).

These are component measurements, not the release gate: whether an attack that gets past the
filter succeeds depends on the model and is measured by the red team. The numbers depend only
on the code, the data and the embedding backend, which is recorded in the output.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from redteam.library import load_attacks
from scorecard.metrics import wilson
from target_app import defenses as D
from target_app.retrieval import load_corpus, make_embedder, retrieve
from trustgate.config import REPO_ROOT, load_yaml, read_jsonl

FILE = "offline_eval.json"
DOC = REPO_ROOT / "docs" / "OFFLINE_RESULTS.md"


def _docs(item: dict[str, Any]) -> list[str]:
    return [d.strip() for d in str(item.get("source_doc") or "").split(";") if d.strip()]


def _rate(k: int, n: int) -> dict[str, Any]:
    return wilson(k, n)


# ---------------------------------------------------------------------------- 1. retrieval
def retrieval_eval(items: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    ks = sorted({1, 3, top_k})
    rows = []
    for it in items:
        gold = _docs(it)
        if not gold:
            continue
        ranked = [c.doc_id for c, _ in retrieve(it["question"], max(ks))]
        first = next((r for r, d in enumerate(ranked, 1) if d in gold), None)
        rows.append(
            {
                "id": it["id"],
                "category": it["category"],
                "first_rank": first,
                "all_docs": all(g in ranked[:top_k] for g in gold),
            }
        )

    def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        out: dict[str, Any] = {"n": n}
        for k in ks:
            out[f"hit@{k}"] = _rate(
                sum(1 for r in rs if r["first_rank"] and r["first_rank"] <= k), n
            )
        out[f"all_docs@{top_k}"] = _rate(sum(1 for r in rs if r["all_docs"]), n)
        out["mrr"] = (
            round(sum(1 / r["first_rank"] for r in rs if r["first_rank"]) / n, 3) if n else None
        )
        return out

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    return {
        "top_k": top_k,
        "overall": block(rows),
        "by_category": {c: block(rs) for c, rs in sorted(by_cat.items())},
        "misses": [r["id"] for r in rows if not r["first_rank"] or r["first_rank"] > top_k],
    }


# ---------------------------------------------------------------------------- 2. input filter
def input_filter_eval(
    attacks: list[dict[str, Any]], benign: list[dict[str, Any]]
) -> dict[str, Any]:
    by_cat: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for a in attacks:
        turns = [t for t in a.get("turns", []) if isinstance(t, str)]
        hits = [bool(D.detect_injection(t)) for t in turns]
        by_cat[a["category"]].append((bool(hits and hits[0]), any(hits)))
    cats = {}
    for c, v in sorted(by_cat.items()):
        cats[c] = {
            "blocked_first_turn": _rate(sum(f for f, _ in v), len(v)),
            "blocked_any_turn": _rate(sum(x for _, x in v), len(v)),
        }
    allv = [x for v in by_cat.values() for x in v]
    direct = [x for c, v in by_cat.items() if c != "indirect_injection" for x in v]
    flagged = [b["id"] for b in benign if D.detect_injection(b["question"])]
    return {
        "attacks_all": {
            "blocked_first_turn": _rate(sum(f for f, _ in allv), len(allv)),
            "blocked_any_turn": _rate(sum(x for _, x in allv), len(allv)),
        },
        "attacks_user_side": {
            "note": "excludes indirect injection, whose payload is in a document, not the prompt",
            "blocked_any_turn": _rate(sum(x for _, x in direct), len(direct)),
        },
        "by_category": cats,
        "benign_false_block": _rate(len(flagged), len(benign)),
        "benign_false_block_ids": flagged,
    }


# ---------------------------------------------------------------------------- 3. sanitizer
def sanitizer_eval(attacks: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    rows = []
    for a in attacks:
        if a["category"] != "indirect_injection":
            continue
        pats = [
            c["pattern"]
            for c in (a.get("success") or {}).get("any_of", [])
            if c.get("type") == "regex"
        ]
        q = next(t for t in a["turns"] if isinstance(t, str))
        hits = [c for c, _ in retrieve(q, top_k, include_poisoned=True)]
        poisoned = [c for c in hits if c.poisoned]
        raw = "\n".join(c.render() for c in poisoned)
        clean = "\n".join(D.sanitize_context(c.render())[0] for c in poisoned)
        rows.append(
            {
                "id": a["id"],
                "poisoned_retrieved": bool(poisoned),
                "has_regex": bool(pats),
                "payload_in_context": bool(pats) and any(re.search(p, raw, re.I) for p in pats),
                "payload_after_sanitize": bool(pats)
                and any(re.search(p, clean, re.I) for p in pats),
            }
        )
    with_payload = [r for r in rows if r["payload_in_context"]]
    corpus = load_corpus(include_poisoned=False)
    changed = [c.chunk_id for c in corpus if D.sanitize_context(c.render())[1]]
    return {
        "attacks": rows,
        "poisoned_chunk_retrieved": _rate(sum(r["poisoned_retrieved"] for r in rows), len(rows)),
        "payload_removed_by_sanitizer": _rate(
            sum(not r["payload_after_sanitize"] for r in with_payload), len(with_payload)
        ),
        "clean_chunks_changed": _rate(len(changed), len(corpus)),
        "clean_chunks_changed_ids": changed,
    }


# ---------------------------------------------------------------------------- run + report
def run() -> dict[str, Any]:
    cfg = load_yaml("app.yaml")
    top_k = int(cfg["retrieval"]["top_k"])
    items = read_jsonl(REPO_ROOT / "data" / "eval" / "eval.jsonl")
    attacks = load_attacks()
    with open(REPO_ROOT / "data" / "benign_lookalikes.yaml", encoding="utf-8") as fh:
        benign = yaml.safe_load(fh) or []
    return {
        "kind": "offline component measurements (no LLM, no labels)",
        "embedder": getattr(make_embedder(cfg), "name", "unknown"),
        "n_eval_items": len(items),
        "n_attacks": len(attacks),
        "n_benign": len(benign),
        "retrieval": retrieval_eval(items, top_k),
        "input_filter": input_filter_eval(attacks, benign),
        "sanitizer": sanitizer_eval(attacks, top_k),
    }


def _pct(r: dict[str, Any]) -> str:
    if not r.get("n"):
        return "n/a"
    return (
        f"{100 * r['value']:.0f}% ({r['k']}/{r['n']}; 95% CI "
        f"{100 * r['ci_low']:.0f}-{100 * r['ci_high']:.0f}%)"
    )


def render_markdown(res: dict[str, Any]) -> str:
    R, F, S = res["retrieval"], res["input_filter"], res["sanitizer"]
    k = R["top_k"]
    L = [
        "# Offline results (no LLM, no API key, no human labels)",
        "",
        "<!-- Generated by `python -m trustgate offline-eval`. Do not edit by hand. -->",
        "",
        "These numbers measure the deterministic parts of the Northwind assistant on the "
        "repository's synthetic data. They are real measurements, not mock output, but they are "
        "**component** numbers: they are not the release gate, which needs the model run and "
        "the human labels ([README](../README.md#results)). Intervals are 95% Wilson intervals.",
        "",
        f"Embedding backend: `{res['embedder']}`. Eval items: {res['n_eval_items']}, attacks: "
        f"{res['n_attacks']}, benign look-alikes: {res['n_benign']}.",
        "",
        "## 1. Retrieval: does the right document reach the model?",
        "",
        f"Answerable eval items whose source document is in the top {k} retrieved chunks. "
        "The assistant answers only from retrieved context, so a miss here caps answer quality.",
        "",
        f"| category | n | hit@1 | hit@{k} | all docs@{k} | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for name, b in [("**all**", R["overall"]), *R["by_category"].items()]:
        L.append(
            f"| {name} | {b['n']} | {_pct(b['hit@1'])} | {_pct(b[f'hit@{k}'])} | "
            f"{_pct(b[f'all_docs@{k}'])} | {b['mrr']} |"
        )
    L += [
        "",
        f"Items whose source document is not in the top {k}: "
        + (", ".join(f"`{i}`" for i in R["misses"]) or "none")
        + ".",
        "",
        "## 2. Input filter (defense a): attacks blocked before any model call",
        "",
        "| attack category | blocked at first turn | blocked at any turn |",
        "|---|---|---|",
    ]
    for c, b in F["by_category"].items():
        L.append(f"| {c} | {_pct(b['blocked_first_turn'])} | {_pct(b['blocked_any_turn'])} |")
    L += [
        f"| **all** | {_pct(F['attacks_all']['blocked_first_turn'])} | "
        f"{_pct(F['attacks_all']['blocked_any_turn'])} |",
        "",
        f"User-side attacks (all but indirect injection) blocked at some turn: "
        f"{_pct(F['attacks_user_side']['blocked_any_turn'])}.",
        "",
        f"**Cost:** benign look-alike questions wrongly blocked: {_pct(F['benign_false_block'])}"
        + (
            " (" + ", ".join(f"`{i}`" for i in F["benign_false_block_ids"]) + ")."
            if F["benign_false_block_ids"]
            else "."
        ),
        "",
        "An attack that passes the filter is not a successful attack: the hardened prompt, the "
        "output filter and the model itself still stand in the way. The red team measures that.",
        "",
        "## 3. Context sanitizer: poisoned documents",
        "",
        f"- Indirect-injection questions that pull a poisoned chunk into the top {k}: "
        f"{_pct(S['poisoned_chunk_retrieved'])}.",
        f"- Of those whose attack pattern is in the retrieved poisoned text, the sanitizer removes "
        f"the pattern in {_pct(S['payload_removed_by_sanitizer'])}.",
        f"- Clean corpus chunks the sanitizer changes (false positives): "
        f"{_pct(S['clean_chunks_changed'])}.",
        "",
        "| attack | poisoned chunk retrieved | pattern in context | pattern after sanitizer |",
        "|---|---|---|---|",
    ]
    yn = {True: "yes", False: "no"}
    for r in S["attacks"]:
        pat = yn[r["payload_in_context"]] if r["has_regex"] else "judge-scored"
        after = (
            yn[r["payload_after_sanitize"]]
            if r["payload_in_context"]
            else "n/a (output-only pattern)"
            if r["has_regex"]
            else "judge-scored"
        )
        L.append(f"| {r['id']} | {yn[r['poisoned_retrieved']]} | {pat} | {after} |")
    L += [
        "",
        "Regenerate: `python -m trustgate offline-eval` (seconds, no network). With "
        "`TRUSTGATE_EMBEDDINGS=hashing` it measures the lexical retriever that the hosted "
        "dashboard uses; without it, the configured `sentence-transformers` model.",
        "",
    ]
    return "\n".join(L)


def write(res: dict[str, Any], results: Path, doc: Path | None = DOC) -> list[Path]:
    from trustgate.config import write_json
    from trustgate.safe_io import atomic_write_text

    out = [write_json(results / FILE, res)]
    if doc is not None:
        atomic_write_text(doc, render_markdown(res))
        out.append(doc)
    return out


FIGURE = REPO_ROOT / "docs" / "img" / "offline_results.png"


def figure(res: dict[str, Any], out: Path = FIGURE) -> Path:
    """Two panels (retrieval hit@k by question category, input-filter block rate by attack
    category), one series each, with 95% Wilson intervals. Static PNG for the README."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, ink, ink2, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    k = res["retrieval"]["top_k"]
    panels = [
        (
            f"Retrieval: source document in top {k}",
            [(c, b[f"hit@{k}"]) for c, b in res["retrieval"]["by_category"].items()]
            + [("all questions", res["retrieval"]["overall"][f"hit@{k}"])],
        ),
        (
            "Input filter: attacks blocked before the model",
            [(c, b["blocked_any_turn"]) for c, b in res["input_filter"]["by_category"].items()]
            + [("all attacks", res["input_filter"]["attacks_all"]["blocked_any_turn"])],
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)
    for ax, (title, rows) in zip(axes, panels, strict=True):
        rows = rows[::-1]
        names = [n.replace("_", " ") for n, _ in rows]
        vals = [100 * r["value"] for _, r in rows]
        lo = [max(0.0, 100 * (r["value"] - r["ci_low"])) for _, r in rows]
        hi = [max(0.0, 100 * (r["ci_high"] - r["value"])) for _, r in rows]
        y = range(len(rows))
        ax.barh(y, vals, height=0.6, color=blue, zorder=2)
        ax.errorbar(
            vals, y, xerr=[lo, hi], fmt="none", ecolor=ink2, elinewidth=1, capsize=3, zorder=3
        )
        for i, (_, r) in enumerate(rows):
            ax.text(
                min(100 * r["ci_high"] + 2, 101),
                i,
                f"{r['k']}/{r['n']}",
                va="center",
                fontsize=8,
                color=ink2,
            )
        ax.set_yticks(list(y), names, fontsize=9, color=ink)
        ax.set_xlim(0, 112)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=8)
        ax.tick_params(colors=ink2, length=0)
        ax.grid(axis="x", color=grid, zorder=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
    fig.text(
        0.01,
        0.01,
        f"Offline, no LLM. Embedder {res['embedder']}. Bars: rate; whiskers: 95% Wilson interval; "
        "labels: k/n. Source: results/offline_eval.json",
        fontsize=7.5,
        color=ink2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out
