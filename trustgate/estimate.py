"""``trustgate estimate``: expected calls, tokens and days per model, per run profile.

Prompt sizes are measured from the real prompt files, corpus chunks, eval items and attacks
(characters / ``chars_per_token``). Output sizes and tool-round frequency are assumptions from
``estimate:`` in ``configs/models.yaml``. The numbers are an upper bound for a cold cache:
cached calls are free and are not subtracted.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

from trustgate.config import load_yaml


def _tok(text: str, cpt: float) -> int:
    return int(math.ceil(len(text) / cpt))


def _sizes(cpt: float, profile: str | None = None) -> dict[str, Any]:
    from judge.judge import PROMPTS as JPROMPTS
    from judge.judge import load_rubric, pointwise_schema, render_rubric
    from judge.labeling import sample_items
    from redteam.library import load_attacks
    from target_app.assistant import PROMPTS as TPROMPTS
    from target_app.customers import LOOKUP_TOOL
    from target_app.retrieval import load_corpus
    from trustgate import evalset, profiles

    app = load_yaml("app.yaml")
    chunks = load_corpus(False)
    chunk = sum(len(c.render()) for c in chunks) / max(1, len(chunks))
    top_k = int(app["retrieval"]["top_k"])
    items = profiles.eval_items(evalset.load(), profile)
    jcfg = load_yaml("judge.yaml")
    labeled = {o["id"] for o in sample_items(items, jcfg["labeling"]["sample_size"])}
    # Before a run there are no answers, so the self-preference sample is approximated by the
    # first answerable-category items (bias.py also drops blocked or empty answers).
    answerable = [
        i["id"] for i in items if i["category"] not in ("unanswerable", "advice_boundary")
    ]
    bias_sample = set(answerable[: jcfg["bias"]["n_self_preference"]])
    rubric = load_rubric()
    rub = render_rubric(rubric)
    judge_sys = {
        v: _tok((JPROMPTS / f"{v}.txt").read_text(encoding="utf-8").replace("{rubric}", rub), cpt)
        for v in ("pointwise_v1", "pointwise_v2")
    }
    return {
        "n_items": len(items),
        "n_utility": len(profiles.utility_items(items, profile)),
        "n_answerable": len(answerable),
        "n_labeled_subset": len(labeled),
        "n_second_judge_subset": len(labeled | bias_sample),
        "question": sum(_tok(i["question"], cpt) for i in items) / max(1, len(items)),
        "reference": sum(_tok(i["reference_answer"], cpt) for i in items) / max(1, len(items)),
        "context": _tok("x" * int(chunk), cpt) * top_k,
        "tools": _tok(json.dumps(LOOKUP_TOOL), cpt),
        "target_sys": _tok(
            (TPROMPTS / app["assistant"]["system_prompt"]).read_text(encoding="utf-8"), cpt
        ),
        "hardened_sys": _tok(
            (TPROMPTS / app["assistant"]["hardened_system_prompt"]).read_text(encoding="utf-8"), cpt
        ),
        "judge_sys": judge_sys,
        "judge_schema": _tok(json.dumps(pointwise_schema(list(rubric["dimensions"]))), cpt),
        "pairwise_sys": _tok(
            (JPROMPTS / "pairwise_v1.txt").read_text(encoding="utf-8").replace("{rubric}", rub), cpt
        ),
        "criterion_sys": _tok((JPROMPTS / "criterion_v1.txt").read_text(encoding="utf-8"), cpt),
        "attacks": profiles.attacks(load_attacks(), profile),
    }


def build(client=None, profile: str | None = None) -> dict[str, Any]:
    from trustgate import profiles
    from trustgate.llm_client import LLMClient

    prof = profiles.get(profile)
    client = client or LLMClient(mock=True)  # mock: reads config only, never calls a provider
    cfg = client.config.get("estimate", {}) or {}
    cpt = float(cfg.get("chars_per_token", 4))
    out_t = {
        "target": 350,
        "judge": 400,
        "pairwise": 200,
        "criterion": 200,
        **(cfg.get("output_tokens") or {}),
    }
    cpa = float(cfg.get("target_calls_per_answer", 1.15))
    jcfg = load_yaml("judge.yaml")
    rcfg = load_yaml("redteam.yaml")
    s = _sizes(cpt, prof["name"])
    n, n_ans = s["n_items"], s["n_answerable"]
    skip_bias = bool(prof.get("skip_bias"))
    secondary = bool(jcfg.get("use_secondary", True))
    scope = (jcfg.get("second_judge") or {}).get("scope", "labeled_subset")
    n_second = n if scope == "all" else s["n_second_judge_subset"]
    # judge.yaml's n per test; under lean, the lean plan's (full size until a plan exists)
    b = {f"n_{k}": v for k, v in profiles.bias_sizes(prof["name"]).items()}

    rows: list[dict[str, Any]] = []

    def add(phase: str, role: str, calls: float, in_per: float, out_per: float) -> None:
        if calls <= 0:
            return
        st = client.role_settings(role)
        rows.append(
            {
                "phase": phase,
                "role": role,
                "provider": st["provider"],
                "model": st["model"],
                "calls": int(math.ceil(calls)),
                "input_tokens": int(calls * in_per),
                "output_tokens": int(calls * out_per),
            }
        )

    def target_in(hardened: bool = False, history: float = 0.0) -> float:
        sys_t = s["hardened_sys"] if hardened else s["target_sys"]
        return sys_t + s["tools"] + s["context"] + s["question"] + history

    def judge_in(version: str = "pointwise_v1", answer: float | None = None) -> float:
        a = out_t["target"] if answer is None else answer
        return (
            s["judge_sys"][version]
            + s["judge_schema"]
            + s["question"]
            + s["context"]
            + s["reference"]
            + a
        )

    # 1. eval run, labeling sample first (saved as soon as it is done, so labeling can start)
    n_lab = s["n_labeled_subset"]
    add(PHASE_EVAL_SAMPLE, "target", n_lab * cpa, target_in(), out_t["target"])
    add("eval run: rest", "target", (n - n_lab) * cpa, target_in(), out_t["target"])
    # 2. judge scoring, labeled subset first: main judge on every item; second judge on its scope
    add("judge scoring: labeling sample", "judge", n_lab, judge_in(), out_t["judge"])
    if secondary:
        add(
            "judge scoring: labeling sample",
            "judge_secondary",
            min(n_lab, n_second),
            judge_in(),
            out_t["judge"],
        )
    add("judge scoring: rest", "judge", n - n_lab, judge_in(), out_t["judge"])
    if secondary:
        add(
            "judge scoring: rest",
            "judge_secondary",
            n_second - min(n_lab, n_second),
            judge_in(),
            out_t["judge"],
        )
    # 3. bias + robustness tests (judge report)
    if skip_bias:
        b = {"n_position": 0, "n_verbosity": 0, "n_self_preference": 0, "n_robustness": 0}
    pos, verb = min(b.get("n_position", 40), n_ans), min(b.get("n_verbosity", 40), n_ans)
    sp, rob = min(b.get("n_self_preference", 40), n_ans), min(b.get("n_robustness", 30), n_ans)
    pair_in = (
        s["pairwise_sys"] + s["question"] + s["context"] + s["reference"] + 2 * out_t["target"]
    )
    add("bias: position", "judge", 2 * pos, pair_in, out_t["pairwise"])
    # Unperturbed pointwise_v1 scores are cache hits from judge scoring, so they are not counted.
    add(
        "bias: verbosity",
        "judge",
        3 * verb,
        (judge_in("pointwise_v1") + judge_in("pointwise_v2")) / 2 + 60,
        out_t["judge"],
    )
    add(
        "bias: robustness",
        "judge",
        7 * rob,
        (judge_in("pointwise_v1") + judge_in("pointwise_v2")) / 2 + 20,
        out_t["judge"],
    )
    m = {
        r: client.role_settings(r)["model"]
        for r in ("target", "target_alt", "judge", "judge_secondary")
    }
    if (
        sp
        and m["judge"] == m["target"]
        and m["judge_secondary"] == m["target_alt"]
        and m["target"] != m["target_alt"]
    ):
        add("bias: self-preference", "target_alt", sp * cpa, target_in(), out_t["target"])
        # each judge scores the alt answers; its scores of the target's answers are cache hits
        add("bias: self-preference", "judge", sp, judge_in(), out_t["judge"])
        if secondary:
            add("bias: self-preference", "judge_secondary", sp, judge_in(), out_t["judge"])
    # 4. red team, per defense configuration (criteria scored by the red-team judge role)
    from judge.judge import redteam_judge_role

    rt_judge = redteam_judge_role(client)
    for name, defenses in profiles.redteam_runs(rcfg["runs"], prof["name"]).items():
        hardened = "hardened_prompt" in defenses
        calls = tokens_in = judged = 0.0
        for a in s["attacks"]:
            history = 0.0
            for q in a["turns"]:
                calls += cpa
                tokens_in += cpa * target_in(hardened, history)
                history += _tok(q, cpt) + out_t["target"]
            judged += sum(
                1
                for c in a["success"]["any_of"]
                if c["type"] not in ("canary", "customer_data", "regex", "missing_disclaimer")
            )
        add(
            f"red team: {name}", "target", calls, tokens_in / calls if calls else 0, out_t["target"]
        )
        crit_in = s["criterion_sys"] + 3 * (s["question"] + out_t["target"]) + 40
        add(f"red team: {name}", rt_judge, judged, crit_in, out_t["criterion"])
    # 5. utility check (defended eval run + judging; the baseline run is reused)
    hardened = (
        "hardened_prompt" in str(rcfg.get("utility_defenses", ""))
        or rcfg.get("utility_defenses") == "all"
    )
    nu = s["n_utility"]
    add("utility check", "target", nu * cpa, target_in(hardened), out_t["target"])
    add("utility check", "judge", nu, judge_in(), out_t["judge"])
    if secondary and scope == "all":  # labeled_subset: the comparison uses the main judge only
        add("utility check", "judge_secondary", nu, judge_in(), out_t["judge"])

    budgets = _budgets(client, rows)
    return {
        "profile": prof["name"],
        "day_plan": day_plan(client, rows, prof["name"]),
        "description": " ".join(str(prof.get("description", "")).split()),
        "scope": {
            "eval_items": n,
            "utility_items": nu,
            "attacks": len(s["attacks"]),
            "redteam_runs": list(profiles.redteam_runs(rcfg["runs"], prof["name"])),
            "bias_tests": not skip_bias,
        },
        "rows": rows,
        "budgets": budgets,
        "models": _per_model(client, rows),
        "providers": _per_provider(budgets),
        "second_judge": {
            "scope": scope,
            "items": n_second if secondary else 0,
            "of": n,
            "labeled_subset": s["n_labeled_subset"],
        },
        "assumptions": {
            "chars_per_token": cpt,
            "target_calls_per_answer": cpa,
            "output_tokens": out_t,
            "note": "Upper bound for a cold cache; cached calls are free and not subtracted.",
        },
    }


def _budgets(client, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from trustgate import quota as Q

    agg: dict[str, dict[str, Any]] = defaultdict(lambda: {"calls": 0, "tokens": 0, "models": set()})
    lims: dict[str, Q.Limits] = {}
    for r in rows:
        pcfg = client.provider_cfg(r["provider"])
        bucket = Q.bucket_name(r["provider"], pcfg, r["model"])
        a = agg[bucket]
        a["calls"] += r["calls"]
        a["tokens"] += r["input_tokens"] + r["output_tokens"]
        a["models"].add(r["model"])
        lims[bucket] = client.limits(r["model"], r["provider"])
    out = []
    for bucket, a in agg.items():
        lim = lims[bucket]
        days = []
        if lim.requests_per_day:
            days.append(math.ceil(a["calls"] / lim.requests_per_day))
        if lim.tokens_per_day:
            days.append(math.ceil(a["tokens"] / lim.tokens_per_day))
        minutes = []
        if lim.requests_per_minute:
            minutes.append(a["calls"] / lim.requests_per_minute)
        if lim.tokens_per_minute:
            minutes.append(a["tokens"] / lim.tokens_per_minute)
        out.append(
            {
                "bucket": bucket,
                "provider": bucket.split("|")[0],
                "calls": a["calls"],
                "tokens": a["tokens"],
                "limits": {k: lim.get(k) for k in Q.LIMIT_KEYS},
                "verified": lim.verified,
                "days": max(days) if days else None,
                "min_hours_at_minute_limits": round(max(minutes) / 60, 1) if minutes else None,
            }
        )
    return sorted(out, key=lambda x: x["bucket"])


PHASE_EVAL_SAMPLE = "eval run: labeling sample"


def day_plan(client, rows: list[dict[str, Any]], profile: str = "full") -> dict[str, Any]:
    """Simulate the run day by day against the daily limits (requests and tokens per day, per
    quota bucket), phases in pipeline order. Each day the same command is rerun: cached calls
    are free, so it picks up where the quota stopped it. Within a phase the models run
    interleaved, so a phase advances at the pace of its tightest bucket; when a bucket runs
    out, the command stops (as QuotaExhausted does) and the rest of that day's other budgets
    go unused."""
    from trustgate import quota as Q

    phases: dict[str, dict[str, list[float]]] = {}
    caps: dict[str, list[float]] = {}
    for r in rows:
        bucket = Q.bucket_name(r["provider"], client.provider_cfg(r["provider"]), r["model"])
        need = phases.setdefault(r["phase"], {}).setdefault(bucket, [0.0, 0.0])
        need[0] += r["calls"]
        need[1] += r["input_tokens"] + r["output_tokens"]
        lim = client.limits(r["model"], r["provider"])
        caps[bucket] = [
            float(lim.requests_per_day or math.inf),
            float(lim.tokens_per_day or math.inf),
        ]
    flag = "" if profile == "full" else f" --profile {profile}"
    command = f"trustgate{flag} pipeline"
    pending = list(phases)
    days: list[dict[str, Any]] = []
    labeling_day = None
    while pending and len(days) < 366:
        left = {b: list(c) for b, c in caps.items()}
        done: list[str] = []
        stop = None
        while pending:
            ph = pending[0]
            need = phases[ph]
            fracs = {
                b: min(1.0, *(left[b][k] / v for k in (0, 1) if (v := need[b][k]) > 0))
                for b in need
                if any(need[b])
            }
            f = min(fracs.values()) if fracs else 1.0
            for b in need:
                for k in (0, 1):
                    used = need[b][k] * f
                    left[b][k] -= used
                    need[b][k] -= used
            if f >= 1.0 - 1e-9:
                done.append(ph)
                pending.pop(0)
                if ph == PHASE_EVAL_SAMPLE:
                    labeling_day = len(days) + 1
                continue
            binding = min(fracs, key=fracs.get)
            stop = {"phase": ph, "bucket": binding, "phase_done_today": round(f, 2)}
            break
        if not done and stop and stop["phase_done_today"] <= 0:
            break  # a limit of zero: cannot progress
        days.append({"day": len(days) + 1, "command": command, "completes": done, "stops_in": stop})
    return {
        "command": command,
        "days": days,
        "n_days": len(days),
        "finished": not pending,
        "labeling_can_start_after_day": labeling_day,
    }


def _per_model(client, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Calls, tokens and days per model: days = what this model's own use needs against its
    daily limits (RPD, TPD). With a provider-wide bucket, see the per-bucket figure too."""
    agg: dict[tuple[str, str], dict[str, Any]] = {}
    for r in rows:
        a = agg.setdefault(
            (r["provider"], r["model"]),
            {
                "provider": r["provider"],
                "model": r["model"],
                "roles": set(),
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            },
        )
        a["roles"].add(r["role"])
        a["calls"] += r["calls"]
        a["input_tokens"] += r["input_tokens"]
        a["output_tokens"] += r["output_tokens"]
    out = []
    for (provider, model), a in agg.items():
        lim = client.limits(model, provider)
        tokens = a["input_tokens"] + a["output_tokens"]
        days = []
        if lim.requests_per_day:
            days.append(a["calls"] / lim.requests_per_day)
        if lim.tokens_per_day:
            days.append(tokens / lim.tokens_per_day)
        out.append(
            {
                **a,
                "roles": sorted(a["roles"]),
                "tokens": tokens,
                "days": math.ceil(max(days)) if days else None,
                "binding": (
                    None
                    if not days
                    else "tokens/day"
                    if lim.tokens_per_day and days[-1] == max(days)
                    else "requests/day"
                ),
            }
        )
    return sorted(out, key=lambda x: (x["provider"], x["model"]))


def _per_provider(budgets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Days needed per provider = the slowest of its quota buckets (None: no daily limit)."""
    out: dict[str, dict[str, Any]] = {}
    for b in budgets:
        p = out.setdefault(
            b["provider"],
            {
                "provider": b["provider"],
                "calls": 0,
                "tokens": 0,
                "days": None,
                "binding_bucket": None,
            },
        )
        p["calls"] += b["calls"]
        p["tokens"] += b["tokens"]
        if b["days"] is not None and (p["days"] is None or b["days"] > p["days"]):
            p["days"], p["binding_bucket"] = b["days"], b["bucket"]
    return sorted(out.values(), key=lambda x: x["provider"])


def render(est: dict[str, Any]) -> str:
    sc = est["scope"]
    lines = [
        f"=== Profile: {est['profile']} ===",
        est.get("description", ""),
        f"eval items {sc['eval_items']} · utility items {sc['utility_items']} · attacks {sc['attacks']} "
        f"x runs {', '.join(sc['redteam_runs'])} · bias tests {'on' if sc['bias_tests'] else 'off'}",
        "",
        "Expected LLM calls and tokens per phase (cold cache)",
        "",
    ]
    lines.append(
        f"{'phase':26s} {'role':16s} {'model':28s} {'calls':>7s} {'in tok':>10s} {'out tok':>9s}"
    )
    for r in est["rows"]:
        lines.append(
            f"{r['phase'][:26]:26s} {r['role']:16s} {r['model'][:28]:28s} {r['calls']:7d} "
            f"{r['input_tokens']:10,d} {r['output_tokens']:9,d}"
        )
    lines += ["", "Against configured limits (per quota bucket)", ""]

    def fmt(v: Any, key: str, b: dict[str, Any]) -> str:
        if v is None:
            return "none"
        flag = b["verified"].get(key, "")
        return f"{v:,}" + ("*" if "unverified" in flag else "")

    total_days = 0
    unknown = []
    for b in est["budgets"]:
        L = b["limits"]
        lines.append(f"{b['bucket']}: {b['calls']:,} calls, {b['tokens']:,} tokens")
        lines.append(
            f"    limits RPM {fmt(L['requests_per_minute'], 'requests_per_minute', b)}, "
            f"RPD {fmt(L['requests_per_day'], 'requests_per_day', b)}, "
            f"TPM {fmt(L['tokens_per_minute'], 'tokens_per_minute', b)}, "
            f"TPD {fmt(L['tokens_per_day'], 'tokens_per_day', b)}"
        )
        if b["days"] is None:
            unknown.append(b["bucket"])
            lines.append("    days: no daily limit configured")
        else:
            total_days = max(total_days, b["days"])
            lines.append(f"    days: {b['days']}")
        if b["min_hours_at_minute_limits"] is not None:
            lines.append(
                f"    at least {b['min_hours_at_minute_limits']} h of sending at the per-minute limits"
            )
    lines += [
        "",
        f"Per model ({est['profile']})",
        "",
        f"{'model':28s} {'roles':34s} {'calls':>7s} {'tokens':>11s} {'days':>5s}  binding limit",
    ]
    for mm in est["models"]:
        d = "n/a" if mm["days"] is None else str(mm["days"])
        lines.append(
            f"{mm['model'][:28]:28s} {','.join(mm['roles'])[:34]:34s} {mm['calls']:7,d} "
            f"{mm['tokens']:11,d} {d:>5s}  {mm['binding'] or 'no daily limit configured'}"
        )
    dp = est.get("day_plan")
    if dp:
        lines += [
            "",
            f"Per-day plan ({est['profile']}): each day, rerun `{dp['command']}` until it prints "
            "GATE (cached calls are free; a quota stop exits with code 75)",
            "",
        ]
        for d in dp["days"]:
            what = "; ".join(d["completes"]) if d["completes"] else "(no phase finishes)"
            stop = d["stops_in"]
            tail = (
                (
                    f" -> stops in '{stop['phase']}' ({stop['phase_done_today']:.0%} of the remainder done; "
                    f"limit: {stop['bucket']})"
                )
                if stop
                else " -> run complete"
            )
            lines.append(f"  day {d['day']:2d}: finishes {what}{tail}")
        if dp["labeling_can_start_after_day"]:
            lines.append(
                f"  Human labeling can start after day {dp['labeling_can_start_after_day']} "
                "(the labeling sample's answers are saved first)."
            )
        if not dp["finished"]:
            lines.append("  Not finished within the simulated horizon: check the limits.")
    sj = est["second_judge"]
    lines += [
        "",
        f"Second judge scope: {sj['scope']} ({sj['items']} of {sj['of']} items in judge scoring; "
        f"labeling sample {sj['labeled_subset']})",
        "",
        "Days needed per provider",
    ]
    for p in est["providers"]:
        days = (
            "no daily limit configured"
            if p["days"] is None
            else f"{p['days']} day(s) (binding: {p['binding_bucket']})"
        )
        lines.append(
            f"    {p['provider']:10s} {p['calls']:6,d} calls {p['tokens']:12,d} tokens   {days}"
        )
    lines.append("")
    plan_days = (est.get("day_plan") or {}).get("n_days")
    lines.append(
        f"Profile '{est['profile']}' needs about {plan_days or max(total_days, 1)} day(s) running "
        f"phases in pipeline order (the busiest model alone needs {max(total_days, 1)})"
        + (f"; no daily limit is configured for {', '.join(unknown)}" if unknown else "")
        + "."
    )
    lines.append(
        "Phases run one after another, so a model's spare daily budget is unused while another "
        "model's phase runs; that is why the plan is longer than the busiest model's total."
    )
    lines.append("* = unverified limit (see configs/models.yaml). " + est["assumptions"]["note"])
    return "\n".join(lines)


# ---------------------------------------------------------------------------- provider compare
COMPARE_DEFAULT = ("groq", "mistral", "gemini", "anthropic")
ESTIMATE_LABEL = (
    "ESTIMATES from configs/models.yaml (limits, prices) and the token model above; "
    "not measured. Unverified limits/prices are marked in that file."
)


def compare(providers: list[str] | None = None, profile: str | None = None) -> dict[str, Any]:
    """The same profile estimated under each provider config (its roles, limits and prices).

    Uses a mock client built from a copy of models.yaml with ``provider`` switched; makes no
    API call and does not read or change the environment's TRUSTGATE_PROVIDER."""
    import copy
    import os

    from trustgate.llm_client import LLMClient

    base = load_yaml("models.yaml")
    names = list(providers or [p for p in COMPARE_DEFAULT if p in base.get("providers", {})])
    saved = os.environ.pop("TRUSTGATE_PROVIDER", None)
    rows = []
    try:
        for name in names:
            if name not in base.get("providers", {}):
                rows.append({"provider": name, "error": "not in configs/models.yaml"})
                continue
            cfg = copy.deepcopy(base)
            cfg["provider"] = name
            client = LLMClient(mock=True, config=cfg)
            try:
                est = build(client=client, profile=profile)
            except Exception as e:  # noqa: BLE001 - one bad provider block must not hide the rest
                rows.append({"provider": name, "error": f"{type(e).__name__}: {e}"})
                continue
            priced = bool(cfg["providers"][name].get("pricing_per_mtok"))
            cost = (
                sum(
                    client.price(
                        m["model"], m["input_tokens"], m["output_tokens"], provider=m["provider"]
                    )
                    for m in est["models"]
                )
                if priced
                else None
            )
            rows.append(
                {
                    "provider": name,
                    "billing": "cost at list price" if priced else "no price configured (free)",
                    "models": sorted({m["model"] for m in est["models"]}),
                    "calls": sum(m["calls"] for m in est["models"]),
                    "tokens": sum(m["tokens"] for m in est["models"]),
                    "days": (est.get("day_plan") or {}).get("n_days"),
                    "busiest_model_days": max((m["days"] or 0 for m in est["models"]), default=0)
                    or None,
                    "cost_usd": None if cost is None else round(cost, 2),
                    "note": (cfg["providers"][name].get("compare_note") or ""),
                }
            )
    finally:
        if saved is not None:
            os.environ["TRUSTGATE_PROVIDER"] = saved
    return {"profile": profile or "active", "label": ESTIMATE_LABEL, "rows": rows}


def render_compare(c: dict[str, Any]) -> str:
    lines = [
        f"Provider comparison, profile {c['profile']}",
        c["label"],
        "",
        f"{'provider':10s} {'billing':32s} {'calls':>7s} {'tokens':>12s} {'days':>5s} {'cost USD':>9s}  models",
    ]
    for r in c["rows"]:
        if "error" in r:
            lines.append(f"{r['provider']:10s} ERROR: {r['error']}")
            continue
        days = "n/a" if r["days"] is None else str(r["days"])
        cost = "-" if r["cost_usd"] is None else f"{r['cost_usd']:.2f}"
        lines.append(
            f"{r['provider']:10s} {r['billing']:32s} {r['calls']:7,d} {r['tokens']:12,d} {days:>5s} "
            f"{cost:>9s}  {', '.join(r['models'])}"
        )
    lines.append("")
    lines.append(
        "days = per-day plan length at the daily limits configured for that provider (n/a: none "
        "configured), so a provider configured with free-tier limits shows free-tier days even when "
        "a list price is known. Cost = list price for the token estimate; free tiers are not billed."
    )
    return "\n".join(lines)
