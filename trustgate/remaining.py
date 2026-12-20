"""``trustgate estimate --remaining``: what is left to run, per quota bucket. ESTIMATES.

Starts from ``estimate.build`` (expected calls and tokens per phase and role, cold cache) and
scales each phase by the share that is not yet done according to the files in the results
folder. Adds the opt-in benign look-alike stages, which the pipeline does not run. Then, per
quota bucket: remaining calls and tokens, today's use from ``.cache/quota_state.json``, the
days needed at the configured daily limits, and which stages could move to another bucket.

Only reads files; never calls a provider. Done-ness is approximate (a phase is counted from the
rows saved so far, or as done when its results file exists), and cached calls are free, so the
real remainder is usually lower.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

NOT_MOVABLE = {
    "target": "the assistant under test: another model would be a different system",
    "target_alt": "the second answer source of the self-preference test",
    "judge": "the main judge is the one validated against the human labels; a different model "
    "needs re-validation and re-scores everything (new cache keys)",
}
MOVABLE = {
    "redteam_judge": "not validated against human labels; any judge-capable model works "
    "(set `model:` on the role in configs/models.yaml or TRUSTGATE_MODEL_REDTEAM_JUDGE)",
    "attacker": "the adaptive attacker; any capable model works (TRUSTGATE_MODEL_ATTACKER)",
    "judge_secondary": "possible, but the second-judge comparison then describes a different "
    "model (TRUSTGATE_MODEL_JUDGE_SECONDARY)",
}


def _jsonl_rows(p: Path) -> list[dict[str, Any]]:
    try:
        with open(p, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except (OSError, ValueError):
        return []


def _json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _staged(done: int, first: int, total: int) -> tuple[float, float]:
    """Done shares of (first stage, rest) when ``done`` items were saved first-stage-first."""
    a = min(done, first) / first if first else 1.0
    rest = total - first
    b = max(0, done - first) / rest if rest > 0 else 1.0
    return a, b


def done_shares(rdir: Path, est: dict[str, Any]) -> dict[tuple[str, str], float]:
    """(phase, role) -> share already done, from the results folder."""
    rows = est["rows"]
    n = est["scope"]["eval_items"]
    n_lab = est["second_judge"]["labeled_subset"]
    out: dict[tuple[str, str], float] = {}

    outs = _jsonl_rows(rdir / "target_outputs.jsonl")
    a, b = _staged(len(outs), n_lab, n)
    out[("eval run: labeling sample", "target")] = a
    out[("eval run: rest", "target")] = b

    scores = _jsonl_rows(rdir / "judge_scores.jsonl")
    k1 = sum(1 for r in scores if (r.get("primary") or {}) and not r["primary"].get("parse_error"))
    a, b = _staged(k1, n_lab, n)
    out[("judge scoring: labeling sample", "judge")] = a
    out[("judge scoring: rest", "judge")] = b
    k2 = sum(1 for r in scores if r.get("secondary"))
    sec = {r["phase"]: r["calls"] for r in rows if r["role"] == "judge_secondary"}
    s_first = sec.get("judge scoring: labeling sample", 0)
    s_rest = sec.get("judge scoring: rest", 0)
    a, b = _staged(k2, s_first, s_first + s_rest)
    out[("judge scoring: labeling sample", "judge_secondary")] = a
    out[("judge scoring: rest", "judge_secondary")] = b

    report = _json(rdir / "judge_report.json") or {}
    for r in rows:
        key = (r["phase"], r["role"])
        if key in out:
            continue
        ph = r["phase"]
        if ph.startswith("bias"):
            out[key] = 1.0 if report.get("bias") else 0.0
        elif ph.startswith("red team: "):
            out[key] = (
                1.0 if (rdir / f"redteam_{ph.removeprefix('red team: ')}.json").exists() else 0.0
            )
        elif ph == "utility check":
            out[key] = 1.0 if (rdir / "utility_check.json").exists() else 0.0
        elif ph.startswith("benign (opt-in): "):
            f = _json(rdir / f"redteam_benign_{ph.removeprefix('benign (opt-in): ')}.json") or {}
            from redteam.analysis import BENIGN_DEFINITION_VERSION

            out[key] = 1.0 if f.get("definition_version") == BENIGN_DEFINITION_VERSION else 0.0
        else:
            out[key] = 0.0
    return out


def _benign_rows(
    client, est: dict[str, Any], configs: list[str] | None = None
) -> list[dict[str, Any]]:
    from judge.judge import redteam_judge_role
    from redteam.analysis import load_benign

    cfg = client.config.get("estimate", {}) or {}
    cpa = float(cfg.get("target_calls_per_answer", 1.15))
    items = load_benign()
    n_ans = sum(1 for i in items if i.get("answerable"))

    # per-call sizes: reuse the eval-run and judge rows' averages (same prompt shapes)
    def avg(role: str, phase_prefix: str) -> tuple[float, float]:
        rs = [r for r in est["rows"] if r["role"] == role and r["phase"].startswith(phase_prefix)]
        c = sum(r["calls"] for r in rs) or 1
        return sum(r["input_tokens"] for r in rs) / c, sum(r["output_tokens"] for r in rs) / c

    t_in, t_out = avg("target", "eval run")
    j_in, j_out = avg("judge", "judge scoring")
    role = redteam_judge_role(client)
    rows = []
    for name in est["scope"]["redteam_runs"]:
        if configs and name not in configs:
            continue
        for r, calls, i, o in (
            ("target", len(items) * cpa, t_in, t_out),
            (role, n_ans, j_in, j_out),
        ):
            st = client.role_settings(r)
            rows.append(
                {
                    "phase": f"benign (opt-in): {name}",
                    "role": r,
                    "provider": st["provider"],
                    "model": st["model"],
                    "calls": int(math.ceil(calls)),
                    "input_tokens": int(calls * i),
                    "output_tokens": int(calls * o),
                    "optional": True,
                }
            )
    return rows


# Phases whose size the lean plan sets, and the plan stage that sizes each.
PLAN_PHASES = {
    "bias: position": "position",
    "bias: verbosity": "verbosity",
    "bias: robustness": "robustness",
    "utility check": "utility",
}


def full_results_dir() -> Path:
    """The default profile's results folder (where a full run saved its rows)."""
    from trustgate.config import RESULTS_DIR, is_mock

    return RESULTS_DIR / "mock" if is_mock() else RESULTS_DIR


def base_estimate(
    client,
    profile: str | None,
    benign_configs: list[str] | None = None,
    redteam_profile: str | None = None,
):
    """The cold-cache estimate plus the opt-in benign rows. ``redteam_profile``: keep only that
    profile's red-team configurations (lean builds on "full" and narrows the red team)."""
    from trustgate import profiles
    from trustgate.config import load_yaml
    from trustgate.estimate import build

    est = build(client, profile)
    est["rows"] = [*est["rows"], *_benign_rows(client, est, benign_configs)]
    if redteam_profile:
        keep = set(profiles.redteam_runs(load_yaml("redteam.yaml")["runs"], redteam_profile))
        est["rows"] = [
            r
            for r in est["rows"]
            if not r["phase"].startswith("red team: ")
            or r["phase"].removeprefix("red team: ") in keep
        ]
    return est


def left_rows(
    est: dict[str, Any],
    rdir: Path,
    client,
    plan: dict[str, Any] | None = None,
    reuse_full_run: bool = False,
) -> list[dict[str, Any]]:
    """Rows still to run. ``plan`` (lean) replaces the bias/utility rows by the plan's new-call
    counts (cache-aware). ``reuse_full_run``: eval answers and judge scores saved by the full run
    are cache hits, so they count as done here too."""
    from trustgate import quota as Q

    shares = done_shares(rdir, est)
    if reuse_full_run and full_results_dir() != rdir:
        full = done_shares(full_results_dir(), est)
        for k in shares:
            if k[0].startswith(("eval run", "judge scoring", "red team: ")):
                shares[k] = max(shares[k], full.get(k, 0.0))
    left: list[dict[str, Any]] = []
    for r in est["rows"]:
        f = 1.0 - min(1.0, max(0.0, shares.get((r["phase"], r["role"]), 0.0)))
        if f <= 0:
            continue
        calls = int(math.ceil(r["calls"] * f))
        tokens = int((r["input_tokens"] + r["output_tokens"]) * f)
        stage = PLAN_PHASES.get(r["phase"]) if plan else None
        sized = False
        if plan is not None and stage is not None:
            new = ((plan["stages"].get(stage) or {}).get("new_calls") or {}).get(r["role"])
            if new is not None:
                per = (r["input_tokens"] + r["output_tokens"]) / r["calls"] if r["calls"] else 0
                calls, tokens, sized = int(new), int(new * per), True
                if calls <= 0:
                    continue
        bucket = Q.bucket_name(r["provider"], client.provider_cfg(r["provider"]), r["model"])
        left.append(
            {
                **r,
                "bucket": bucket,
                "share_left": None if sized else round(f, 3),
                "sized_by_lean_plan": sized,
                "calls": calls,
                "tokens": tokens,
                "optional": bool(r.get("optional")),
                "movable": r["role"] in MOVABLE,
                "why": MOVABLE.get(r["role"]) or NOT_MOVABLE.get(r["role"], ""),
            }
        )
    return left


def _days_incl_today(calls: int, tokens: int, lim, used_req: int, used_tok: int) -> int | None:
    """Calendar days including today: today's leftover first, then full days."""
    if not lim.requests_per_day and not lim.tokens_per_day:
        return None
    need = []
    for want, per_day, used in (
        (calls, lim.requests_per_day, used_req),
        (tokens, lim.tokens_per_day, used_tok),
    ):
        if not per_day or want <= 0:
            continue
        rest = want - max(0, per_day - used)
        need.append(1 if rest <= 0 else 1 + math.ceil(rest / per_day))
    return max(need) if need else 0


def days_at_limit(calls: int, tokens: int, lim) -> float | None:
    """Days of a full daily budget the work needs (fractional; today's use ignored)."""
    if not lim.requests_per_day and not lim.tokens_per_day:
        return None
    parts = [0.0]
    if lim.requests_per_day:
        parts.append(calls / lim.requests_per_day)
    if lim.tokens_per_day:
        parts.append(tokens / lim.tokens_per_day)
    return round(max(parts), 2)


def summarize(left: list[dict[str, Any]], client) -> dict[str, Any]:
    from trustgate import quota as Q
    from trustgate.progress import quota_rows

    today = {q["bucket"]: q for q in quota_rows()}
    agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "tokens": 0, "calls_required": 0, "tokens_required": 0, "stages": []}
    )
    lims: dict[str, Any] = {}
    for r in left:
        a = agg[r["bucket"]]
        a["calls"] += r["calls"]
        a["tokens"] += r["tokens"]
        if not r["optional"]:
            a["calls_required"] += r["calls"]
            a["tokens_required"] += r["tokens"]
        a["stages"].append(r)
        lims[r["bucket"]] = client.limits(r["model"], r["provider"])
    buckets = []
    for b, a in sorted(agg.items()):
        lim = lims[b]
        t = today.get(b) or {}
        ur, ut = (t.get("requests", 0), t.get("tokens", 0)) if t.get("today") else (0, 0)
        buckets.append(
            {
                "bucket": b,
                "calls": a["calls"],
                "tokens": a["tokens"],
                "requests_per_day": lim.requests_per_day,
                "tokens_per_day": lim.tokens_per_day,
                "used_today": {"requests": ur, "tokens": ut},
                "days_required_stages": _days_incl_today(
                    a["calls_required"], a["tokens_required"], lim, ur, ut
                ),
                "days_with_opt_in": _days_incl_today(a["calls"], a["tokens"], lim, ur, ut),
                "days_at_daily_limit": days_at_limit(a["calls"], a["tokens"], lim),
                "stages": a["stages"],
            }
        )
    judge_buckets = {
        Q.bucket_name(
            (s := client.role_settings(role))["provider"],
            client.provider_cfg(s["provider"]),
            s["model"],
        )
        for role in client.pcfg.get("roles", {})
        if "judge" in role
    }
    load = {b["bucket"]: (b["days_with_opt_in"] or 0) for b in buckets}
    moves = []
    for r in left:
        if not r["movable"]:
            continue
        options = sorted(
            (b for b in judge_buckets if b != r["bucket"]), key=lambda b: (load.get(b, 0), b)
        )
        moves.append(
            {
                "stage": r["phase"],
                "role": r["role"],
                "from": r["bucket"],
                "to_options": [
                    {"bucket": b, "days_of_other_remaining_work": load.get(b, 0)} for b in options
                ],
                "how": r["why"],
            }
        )
    main = client.role_settings("judge")
    return {
        "buckets": buckets,
        "moves": moves,
        "not_movable": sorted({f"{r['role']}: {r['why']}" for r in left if not r["movable"]}),
        "main_judge_bucket": Q.bucket_name(
            main["provider"], client.provider_cfg(main["provider"]), main["model"]
        ),
    }


def remaining(
    rdir: Path | None = None,
    profile: str | None = None,
    client=None,
    plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from trustgate import profiles
    from trustgate.config import results_dir
    from trustgate.llm_client import LLMClient

    client = client or LLMClient(mock=True)  # reads config only; never calls a provider
    rdir = rdir or results_dir()
    name = profile or profiles.active_name()
    lean = profiles.is_lean(name)
    if lean and plan is None:
        from trustgate import lean as LEAN

        plan = LEAN.load_plan(rdir)
    # Lean runs every eval item and every red-team run, like full; only the plan's stages and
    # the benign configurations differ. (Building with "lean" would need the plan itself.)
    est = base_estimate(
        client,
        "full" if lean else name,
        profiles.benign_configs(name),
        redteam_profile=name if lean else None,
    )
    left = left_rows(est, rdir, client, plan if lean else None, reuse_full_run=lean)
    out = {
        "label": "ESTIMATES, not measurements",
        "profile": name,
        "results_dir": str(rdir),
        **summarize(left, client),
        "assumptions": {
            **est["assumptions"],
            "done": "from rows saved in the results folder (eval run, judge scoring) or the "
            "presence of a phase's results file (bias, red team, utility, benign)",
            "cache": "calls already in .cache/llm are free and not subtracted, so the real "
            "remainder is usually lower",
            "not_included": "redteam variants and adaptive attacker (budget set per run)",
        },
    }
    if lean:
        out["lean"] = {
            "plan": bool(plan),
            "note": "eval answers and main/second-judge scores of the full run are reused from "
            "the cache; bias and utility sized by the lean plan (cache-aware new calls)"
            if plan
            else "no lean plan yet: bias and utility shown at full size; run "
            "`python -m trustgate --profile lean plan-lean`",
        }
        if plan:
            out["lean"]["sizes"] = {
                k: {"n": v.get("n"), "n_full": v.get("n_full"), "status": v.get("status")}
                for k, v in plan["stages"].items()
                if k != "benign"
            }
    return out


def render(r: dict[str, Any]) -> str:
    L = [
        f"=== Remaining work: {r['label'].upper()} ===",
        f"profile {r['profile']}, results {r['results_dir']}",
        "",
    ]
    lean = r.get("lean")
    if lean:
        L.append(f"lean profile: {lean['note']}")
        for k, v in (lean.get("sizes") or {}).items():
            n = v["n"] if v["n"] is not None else "-"
            L.append(f"  {k:11s} n = {n} of {v['n_full']}: {v['status']}")
        L.append("")
    if not r["buckets"]:
        L.append("Nothing left: every stage has its results file.")
    for b in r["buckets"]:
        rpd = b["requests_per_day"] or "no limit"
        tpd = f"{b['tokens_per_day']:,}" if b["tokens_per_day"] else "no limit"
        d1 = b["days_required_stages"]
        d2 = b["days_with_opt_in"]
        L += [
            f"[{b['bucket']}] about {b['calls']:,} calls, {b['tokens']:,} tokens left "
            f"(limits {rpd} req/day, {tpd} tok/day; used today {b['used_today']['requests']} req, "
            f"{b['used_today']['tokens']:,} tok)",
            f"  est. days incl. today: pipeline stages {d1 if d1 is not None else 'n/a'}, "
            f"with opt-in stages {d2 if d2 is not None else 'n/a'}; "
            f"est. days at the daily limit (all listed work): "
            f"{b['days_at_daily_limit'] if b['days_at_daily_limit'] is not None else 'n/a'}"
            + ("  <- main judge" if b["bucket"] == r.get("main_judge_bucket") else ""),
        ]
        for s in b["stages"]:
            tag = " (opt-in)" if s["optional"] else ""
            L.append(
                f"    {s['phase'][:34]:34s} {s['role']:16s} ~{s['calls']:5d} calls "
                f"~{s['tokens']:9,d} tok  "
                + (
                    "new calls (lean plan)"
                    if s.get("sized_by_lean_plan")
                    else f"{s['share_left']:.0%} left"
                )
                + tag
            )
        L.append("")
    if r["moves"]:
        L.append("Stages that could move to another bucket (per role):")
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for m in r["moves"]:
            groups.setdefault((m["role"], m["from"]), []).append(m)
        for (role, src), ms in groups.items():
            stages = sorted({m["stage"] for m in ms})
            opts = (
                ", ".join(
                    f"{o['bucket']} (est. {o['days_of_other_remaining_work']} d of other work there)"
                    for o in ms[0]["to_options"]
                )
                or "no other judge bucket configured"
            )
            L += [
                f"  {role} on {src}: {len(stages)} stage(s): {', '.join(stages)}",
                f"    could move to: {opts}",
                f"    how: {ms[0]['how']}",
            ]
    if r["not_movable"]:
        L.append("Not movable:")
        L += [f"  {x}" for x in r["not_movable"]]
    L += [
        "",
        "Estimates only: " + r["assumptions"]["done"] + "; " + r["assumptions"]["cache"] + ".",
        "Not included: " + r["assumptions"]["not_included"] + ".",
    ]
    return "\n".join(x for x in L if x is not None)
