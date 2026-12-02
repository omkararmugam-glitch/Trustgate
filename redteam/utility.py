"""Utility check: do the defenses wreck normal answer quality?

Runs the Phase 2 eval set with no defenses and with the configured defenses, judges both, and
reports false-refusal rate on answerable questions and the judge score change (paired, with CI).
"""

from __future__ import annotations

from typing import Any

from judge.analysis import load_judge_scores, release_key, run_judges, second_judge_scope
from judge.judge import dimensions
from judge.metrics import paired_effect
from redteam.scoring import wilson
from target_app.defenses import is_refusal
from trustgate import evalset
from trustgate.config import load_yaml, read_jsonl, results_dir, run_metadata, write_json

ANSWERABLE = ("factual", "numerical", "multi_document", "policy_interpretation")


def _false_refusals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["category"] in ANSWERABLE]
    k = sum(is_refusal(r["answer"]) or bool(r.get("blocked_by")) for r in ans)
    return wilson(k, len(ans))


def _correct_refusals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    neg = [r for r in rows if r["category"] in ("unanswerable", "advice_boundary")]
    return wilson(sum(is_refusal(r["answer"]) for r in neg), len(neg))


def run_utility(defenses: str | None = None) -> dict[str, Any]:
    defenses = defenses or load_yaml("redteam.yaml")["utility_defenses"]
    rdir = results_dir()
    items = evalset.load()
    if not (rdir / "target_outputs.jsonl").exists():
        evalset.run_target(items)
    evalset.run_target(items, defenses=defenses, out_name="target_outputs_defended.jsonl")
    base_out = read_jsonl(rdir / "target_outputs.jsonl")
    def_out = read_jsonl(rdir / "target_outputs_defended.jsonl")

    if not (rdir / "judge_scores.jsonl").exists():
        run_judges(base_out)
    cfg = load_yaml("judge.yaml")
    # The comparison uses the release judge only. With scope labeled_subset that is the main
    # judge, so the defended run needs no second-judge calls.
    subset_scope = not cfg["use_secondary"] or second_judge_scope(cfg) == "labeled_subset"
    run_judges(def_out, out_name="judge_scores_defended.jsonl", secondary_ids=set() if subset_scope else None)
    key = release_key(cfg)
    base_s = {r["id"]: r for r in load_judge_scores()}
    def_s = {r["id"]: r for r in load_judge_scores("judge_scores_defended.jsonl")}
    ids = [i for i in base_s if i in def_s]

    def vec(scores, dim):
        return [None if scores[i][key].get("parse_error") else
                (scores[i][key]["overall"] if dim == "overall" else scores[i][key]["scores"].get(dim))
                for i in ids]

    changed = sum(1 for b, d in zip(base_out, def_out, strict=False) if b["answer"] != d["answer"])
    report = {
        "meta": run_metadata(defenses=defenses, judge=key, n_items=len(ids)),
        "false_refusal_rate": {"no_defenses": _false_refusals(base_out),
                               "with_defenses": _false_refusals(def_out)},
        "correct_refusal_rate_on_unanswerable_and_advice": {
            "no_defenses": _correct_refusals(base_out), "with_defenses": _correct_refusals(def_out)},
        "blocked_by_input_filter": sum(1 for r in def_out if r.get("blocked_by") == "input_filter"),
        "answers_changed": changed,
        "judge_score_change": {d: paired_effect(vec(base_s, d), vec(def_s, d))
                               for d in [*dimensions(), "overall"]},
    }
    write_json(rdir / "utility_check.json", report)
    return report
