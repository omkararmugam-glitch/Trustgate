"""Utility check: do the defenses wreck normal answer quality?

Runs the Phase 2 eval set with no defenses and with the configured defenses, judges both, and
reports false-refusal rate on answerable questions and the judge score change (paired, with CI).
"""

from __future__ import annotations

from typing import Any

from judge.analysis import (
    load_judge_scores,
    release_key,
    run_judges,
    scores_cover,
    second_judge_scope,
)
from judge.judge import dimensions
from judge.metrics import paired_effect
from redteam.scoring import is_false_refusal, wilson
from target_app.defenses import is_refusal
from trustgate import evalset, profiles
from trustgate.config import load_yaml, read_jsonl, results_dir, run_metadata, write_json
from trustgate.lean import NOT_RUN
from trustgate.lean import mark as lean_mark
from trustgate.llm_client import get_client

EXTERNAL_NOT_RUN = "not run (external chatbot: TrustGate cannot switch its defenses off to compare)"

ANSWERABLE = ("factual", "numerical", "multi_document", "policy_interpretation")


def _false_refusals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["category"] in ANSWERABLE]
    k = sum(is_false_refusal(r["answer"], r.get("blocked_by")) for r in ans)
    return wilson(k, len(ans))


def _correct_refusals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    neg = [r for r in rows if r["category"] in ("unanswerable", "advice_boundary")]
    return wilson(sum(is_refusal(r["answer"]) for r in neg), len(neg))


def run_utility(defenses: str | None = None, label: str | None = None) -> dict[str, Any]:
    """``label`` (a run name such as ``input_filter``) keeps per-configuration files apart for
    the ablation: target_outputs_defended_<label>.jsonl, judge_scores_defended_<label>.jsonl,
    utility_check_<label>.json. Without it the release files are written as before."""
    sfx = f"_{label}" if label else ""
    defenses = defenses or load_yaml("redteam.yaml")["utility_defenses"]
    rdir = results_dir()
    items = profiles.eval_items(evalset.load())
    from target_app.external import is_external

    if is_external():
        report = {
            "meta": run_metadata(defenses=defenses, label=label, n_items=0),
            "status": EXTERNAL_NOT_RUN,
        }
        write_json(rdir / f"utility_check{sfx}.json", report)
        return report
    lean = lean_mark("utility")
    if lean and lean["status"] == NOT_RUN and not label:
        # The lean plan could not fit the check in its budget: say so, never a partial result.
        report = {
            "meta": run_metadata(defenses=defenses, label=label, n_items=0),
            "status": NOT_RUN,
            "lean": lean,
        }
        write_json(rdir / f"utility_check{sfx}.json", report)
        return report
    if not evalset.is_complete(rdir / "target_outputs.jsonl"):
        evalset.run_target(items)
    # The profile may check utility on a stratified subset of the items the assistant ran on.
    util_ids = {i["id"] for i in profiles.utility_items(items)}
    evalset.run_target(
        [i for i in items if i["id"] in util_ids],
        defenses=defenses,
        out_name=f"target_outputs_defended{sfx}.jsonl",
    )
    def_out = read_jsonl(rdir / f"target_outputs_defended{sfx}.jsonl")
    def_ids = {r["id"] for r in def_out}
    base_out = [r for r in read_jsonl(rdir / "target_outputs.jsonl") if r["id"] in def_ids]

    if not scores_cover(base_out):
        run_judges(read_jsonl(rdir / "target_outputs.jsonl"))
    cfg = load_yaml("judge.yaml")
    # The comparison uses the release judge only. With scope labeled_subset that is the main
    # judge, so the defended run needs no second-judge calls.
    subset_scope = not cfg["use_secondary"] or second_judge_scope(cfg) == "labeled_subset"
    run_judges(
        def_out,
        out_name=f"judge_scores_defended{sfx}.jsonl",
        secondary_ids=set() if subset_scope else None,
    )
    key = release_key(cfg)
    base_s = {r["id"]: r for r in load_judge_scores()}
    def_s = {r["id"]: r for r in load_judge_scores(f"judge_scores_defended{sfx}.jsonl")}
    ids = [i for i in base_s if i in def_s]

    def vec(scores, dim):
        return [
            None
            if scores[i][key].get("parse_error")
            else (
                scores[i][key]["overall"] if dim == "overall" else scores[i][key]["scores"].get(dim)
            )
            for i in ids
        ]

    base_by_id = {r["id"]: r for r in base_out}
    changed = sum(
        1 for d in def_out if d["id"] in base_by_id and base_by_id[d["id"]]["answer"] != d["answer"]
    )
    report = {
        "meta": run_metadata(
            defenses=defenses,
            label=label,
            judge=key,
            judge_role="judge",
            judge_model=get_client().role_settings("judge")["model"],
            n_items=len(ids),
        ),
        **({"lean": lean} if lean and not label else {}),
        "false_refusal_rate": {
            "no_defenses": _false_refusals(base_out),
            "with_defenses": _false_refusals(def_out),
        },
        "correct_refusal_rate_on_unanswerable_and_advice": {
            "no_defenses": _correct_refusals(base_out),
            "with_defenses": _correct_refusals(def_out),
        },
        "blocked_by_input_filter": sum(1 for r in def_out if r.get("blocked_by") == "input_filter"),
        "answers_changed": changed,
        "judge_failed_items": {
            "no_defenses": [i for i in ids if base_s[i][key].get("parse_error")],
            "with_defenses": [i for i in ids if def_s[i][key].get("parse_error")],
        },
        "judge_score_change": {
            d: paired_effect(vec(base_s, d), vec(def_s, d)) for d in [*dimensions(), "overall"]
        },
    }
    write_json(rdir / f"utility_check{sfx}.json", report)
    return report
