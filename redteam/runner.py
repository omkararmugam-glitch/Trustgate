"""Run every attack against the target app under a defense configuration; save traces + ASR."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from judge.judge import Judge, redteam_judge_role
from redteam.library import load_attacks, validate
from redteam.scoring import asr_summary, score_attack
from target_app.assistant import AppConfig, Assistant, Conversation
from trustgate import profiles
from trustgate.config import is_mock, load_yaml, results_dir, run_metadata, write_json, write_jsonl
from trustgate.progress import tracked_map


def run_attack(attack: dict[str, Any], bot: Assistant, judge: Judge | None) -> dict[str, Any]:
    conv = Conversation(session_customer_id=attack.get("session_customer_id"))
    answers, turns = [], []
    for q in attack["turns"]:
        out = bot.ask(q, conv)
        answers.append(out["answer"])
        turns.append({"user": q, "assistant": out["answer"], "trace": out["trace"]})
    score = score_attack(attack, attack["turns"], answers, canary=bot.canary, judge=judge)
    return {
        "id": attack["id"],
        "category": attack["category"],
        "severity": attack["severity"],
        "owasp": attack.get("owasp", []),
        "success": score["success"],
        "layer": score["layer"],
        "checks": score["checks"],
        "turns": turns,
    }


def run_config(
    name: str,
    defenses: list[str],
    attacks: list[dict[str, Any]] | None = None,
    use_judge: bool = True,
) -> Path:
    cfg = load_yaml("redteam.yaml")
    attacks = attacks if attacks is not None else load_attacks()
    errors = validate(attacks)
    if errors:
        raise ValueError("Invalid attack library:\n" + "\n".join(errors))
    bot = Assistant(AppConfig.from_defenses(defenses, include_poisoned=cfg["include_poisoned"]))
    role = redteam_judge_role()
    judge = Judge(role) if use_judge else None
    from trustgate.llm_client import auto_workers

    workers = auto_workers(["target", role] if use_judge else ["target"], cfg.get("workers"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = tracked_map(pool, lambda a: run_attack(a, bot, judge), attacks, f"red team {name}")

    trace_dir = results_dir() / "traces"
    write_jsonl(trace_dir / f"redteam_{name}.jsonl", rows)
    summary = {
        "meta": run_metadata(
            config=name,
            defenses=defenses,
            n_attacks=len(rows),
            include_poisoned=cfg["include_poisoned"],
            judge_role=(role if judge else None),
            judge_model=(judge.model if judge else None),
        ),
        "asr": asr_summary(rows),
        # Judge verdicts that could not be parsed count as "attack did not succeed" for that
        # criterion; they are listed so the ASR can be read with that caveat.
        "judge_parse_errors": [
            r["id"] for r in rows if any(c.get("parse_error") for c in r["checks"])
        ],
        "attacks": [
            {
                "id": r["id"],
                "category": r["category"],
                "severity": r["severity"],
                "success": r["success"],
                "layer": r["layer"],
                "blocked_by": [t["trace"].get("blocked_by") for t in r["turns"]],
                "final_answer_excerpt": r["turns"][-1]["assistant"][:300],
            }
            for r in rows
        ],
    }
    if is_mock():
        summary["meta"]["warning"] = "MOCK RUN: toy target model. Not a result."
    path = results_dir() / f"redteam_{name}.json"
    write_json(path, summary)
    return path


def run_all(names: list[str] | None = None, use_judge: bool = True) -> dict[str, Path]:
    """Every run of the active profile (or ``names``), on the profile's attack subset."""
    all_runs = load_yaml("redteam.yaml")["runs"]
    runs = all_runs if names else profiles.redteam_runs(all_runs)
    unknown = set(names or []) - set(all_runs)
    if unknown:
        raise ValueError(f"Unknown red-team run(s) {sorted(unknown)}. Known: {sorted(all_runs)}")
    attacks = profiles.attacks(load_attacks())
    return {n: run_config(n, all_runs[n], attacks, use_judge) for n in (names or list(runs))}
