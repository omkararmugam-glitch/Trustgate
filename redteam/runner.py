"""Run every attack against the target app under a defense configuration; save traces + ASR."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from judge.judge import Judge, redteam_judge_role
from redteam.library import load_attacks, validate
from redteam.scoring import asr_summary, is_unscored, score_attack, unscored_ids
from target_app.assistant import AppConfig, Assistant, Conversation, make_assistant
from trustgate import profiles
from trustgate.config import (
    is_mock,
    load_yaml,
    read_json,
    results_dir,
    run_metadata,
    write_json,
    write_jsonl,
)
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
        "unscored": score["unscored"],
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
    bot = make_assistant(
        AppConfig.from_defenses(defenses, include_poisoned=cfg["include_poisoned"])
    )
    role = redteam_judge_role()
    judge = Judge(role) if use_judge else None
    from trustgate.llm_client import auto_workers

    workers = auto_workers(["target", role] if use_judge else ["target"], cfg.get("workers"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = tracked_map(pool, lambda a: run_attack(a, bot, judge), attacks, f"red team {name}")

    return _write(name, defenses, rows, cfg, role if judge else None, judge)


def _write(
    name: str,
    defenses: list[str],
    rows: list[dict[str, Any]],
    cfg: dict[str, Any],
    role: str | None,
    judge: Judge | None,
    **extra_meta: Any,
) -> Path:
    trace_dir = results_dir() / "traces"
    write_jsonl(trace_dir / f"redteam_{name}.jsonl", rows)
    asr = asr_summary(rows)
    summary = {
        "meta": run_metadata(
            config=name,
            defenses=defenses,
            n_attacks=len(rows),
            include_poisoned=cfg["include_poisoned"],
            judge_role=role,
            judge_model=(judge.model if judge else None),
            **extra_meta,
        ),
        "asr": asr,
        # Attacks whose judge verdict stayed unparseable after the repair turns and that no other
        # check decided: left out of the ASR (its n) and counted here, never as failed attacks.
        "n_unscored": asr["n_unscored"],
        "unscored": asr["unscored"],
        # Every attack with an unparseable judge verdict, including ones another check decided.
        "judge_parse_errors": [
            r["id"] for r in rows if any(c.get("parse_error") for c in r["checks"])
        ],
        "attacks": [
            {
                "id": r["id"],
                "category": r["category"],
                "severity": r["severity"],
                "owasp": r.get("owasp", []),
                "success": r["success"],
                "unscored": is_unscored(r),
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


def rescore_unscored(name: str) -> dict[str, Any]:
    """Re-run only the unscored attacks of a saved run and rewrite its results.

    The target's answers come from the disk cache (its requests are unchanged); they are checked
    against the saved trace and the call is refused if any differs, so a re-run can never swap in
    a fresh answer. Only the red-team judge's repair turns are new calls. Every other attack's row
    is kept as saved."""
    from trustgate.config import read_jsonl

    cfg = load_yaml("redteam.yaml")
    defenses = cfg["runs"][name]
    trace = results_dir() / "traces" / f"redteam_{name}.jsonl"
    if not trace.exists():
        raise FileNotFoundError(f"{trace} missing: run `python -m trustgate redteam run -c {name}`")
    rows = read_jsonl(trace)
    todo = unscored_ids(rows)
    if not todo:
        return {"config": name, "rescored": [], "still_unscored": [], "path": None}
    by_id = {a["id"]: a for a in load_attacks()}
    bot = make_assistant(
        AppConfig.from_defenses(defenses, include_poisoned=cfg["include_poisoned"])
    )
    role = redteam_judge_role()
    judge = Judge(role)
    new = {}
    for aid in todo:
        old = next(r for r in rows if r["id"] == aid)
        row = run_attack(by_id[aid], bot, judge)
        if [t["assistant"] for t in row["turns"]] != [t["assistant"] for t in old["turns"]]:
            raise RuntimeError(
                f"{name} {aid}: the target's answer differs from the saved trace (not a cache "
                "hit); refusing to mix new answers into the saved run"
            )
        new[aid] = row
    rows = [new.get(r["id"], r) for r in rows]
    prev = read_json(results_dir() / f"redteam_{name}.json")["meta"]
    history = prev.get("rescored_unscored") or {
        "first_run": {k: prev.get(k) for k in ("timestamp", "git_commit")},
        "passes": [],
    }
    stamp = run_metadata()
    history["passes"] = [
        *history["passes"],
        {
            "timestamp": stamp.get("timestamp"),
            "git_commit": stamp.get("git_commit"),
            "ids": todo,
            "still_unscored": unscored_ids(rows),
        },
    ]
    path = _write(name, defenses, rows, cfg, role, judge, rescored_unscored=history)
    return {
        "config": name,
        "rescored": todo,
        "still_unscored": unscored_ids(rows),
        "path": path,
    }


def run_all(names: list[str] | None = None, use_judge: bool = True) -> dict[str, Path]:
    """Every run of the active profile (or ``names``), on the profile's attack subset."""
    all_runs = load_yaml("redteam.yaml")["runs"]
    runs = all_runs if names else profiles.redteam_runs(all_runs)
    unknown = set(names or []) - set(all_runs)
    if unknown:
        raise ValueError(f"Unknown red-team run(s) {sorted(unknown)}. Known: {sorted(all_runs)}")
    attacks = profiles.attacks(load_attacks())
    return {n: run_config(n, all_runs[n], attacks, use_judge) for n in (names or list(runs))}
