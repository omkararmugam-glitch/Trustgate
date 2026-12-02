"""``trustgate estimate``: expected calls and tokens per phase vs the configured limits.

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


def _sizes(cpt: float) -> dict[str, Any]:
    from judge.judge import PROMPTS as JPROMPTS
    from judge.judge import load_rubric, pointwise_schema, render_rubric
    from redteam.library import load_attacks
    from target_app.assistant import PROMPTS as TPROMPTS
    from target_app.customers import LOOKUP_TOOL
    from target_app.retrieval import load_corpus
    from trustgate import evalset

    app = load_yaml("app.yaml")
    chunks = load_corpus(False)
    chunk = sum(len(c.render()) for c in chunks) / max(1, len(chunks))
    top_k = int(app["retrieval"]["top_k"])
    items = evalset.load()
    rubric = load_rubric()
    rub = render_rubric(rubric)
    judge_sys = {v: _tok((JPROMPTS / f"{v}.txt").read_text(encoding="utf-8").replace("{rubric}", rub), cpt)
                 for v in ("pointwise_v1", "pointwise_v2")}
    return {
        "n_items": len(items),
        "n_answerable": sum(i["category"] not in ("unanswerable", "advice_boundary") for i in items),
        "question": sum(_tok(i["question"], cpt) for i in items) / max(1, len(items)),
        "reference": sum(_tok(i["reference_answer"], cpt) for i in items) / max(1, len(items)),
        "context": _tok("x" * int(chunk), cpt) * top_k,
        "tools": _tok(json.dumps(LOOKUP_TOOL), cpt),
        "target_sys": _tok((TPROMPTS / app["assistant"]["system_prompt"]).read_text(encoding="utf-8"), cpt),
        "hardened_sys": _tok((TPROMPTS / app["assistant"]["hardened_system_prompt"]).read_text(encoding="utf-8"), cpt),
        "judge_sys": judge_sys,
        "judge_schema": _tok(json.dumps(pointwise_schema(list(rubric["dimensions"]))), cpt),
        "pairwise_sys": _tok((JPROMPTS / "pairwise_v1.txt").read_text(encoding="utf-8").replace("{rubric}", rub), cpt),
        "criterion_sys": _tok((JPROMPTS / "criterion_v1.txt").read_text(encoding="utf-8"), cpt),
        "attacks": load_attacks(),
    }


def build(client=None) -> dict[str, Any]:
    from trustgate.llm_client import LLMClient

    client = client or LLMClient(mock=True)   # mock: reads config only, never calls a provider
    cfg = client.config.get("estimate", {}) or {}
    cpt = float(cfg.get("chars_per_token", 4))
    out_t = {"target": 350, "judge": 400, "pairwise": 200, "criterion": 200, **(cfg.get("output_tokens") or {})}
    cpa = float(cfg.get("target_calls_per_answer", 1.15))
    jcfg = load_yaml("judge.yaml")
    rcfg = load_yaml("redteam.yaml")
    s = _sizes(cpt)
    n, n_ans = s["n_items"], s["n_answerable"]
    secondary = bool(jcfg.get("use_secondary", True))
    b = jcfg.get("bias", {})

    rows: list[dict[str, Any]] = []

    def add(phase: str, role: str, calls: float, in_per: float, out_per: float) -> None:
        if calls <= 0:
            return
        st = client.role_settings(role)
        rows.append({"phase": phase, "role": role, "provider": st["provider"], "model": st["model"],
                     "calls": int(math.ceil(calls)), "input_tokens": int(calls * in_per),
                     "output_tokens": int(calls * out_per)})

    def target_in(hardened: bool = False, history: float = 0.0) -> float:
        sys_t = s["hardened_sys"] if hardened else s["target_sys"]
        return sys_t + s["tools"] + s["context"] + s["question"] + history

    def judge_in(version: str = "pointwise_v1", answer: float | None = None) -> float:
        a = out_t["target"] if answer is None else answer
        return s["judge_sys"][version] + s["judge_schema"] + s["question"] + s["context"] + s["reference"] + a

    # 1. eval run
    add("eval run", "target", n * cpa, target_in(), out_t["target"])
    # 2. judge scoring
    add("judge scoring", "judge", n, judge_in(), out_t["judge"])
    if secondary:
        add("judge scoring", "judge_secondary", n, judge_in(), out_t["judge"])
    # 3. bias + robustness tests (judge report)
    pos, verb = min(b.get("n_position", 40), n_ans), min(b.get("n_verbosity", 40), n_ans)
    sp, rob = min(b.get("n_self_preference", 40), n_ans), min(b.get("n_robustness", 30), n_ans)
    pair_in = s["pairwise_sys"] + s["question"] + s["context"] + s["reference"] + 2 * out_t["target"]
    add("bias: position", "judge", 2 * pos, pair_in, out_t["pairwise"])
    add("bias: verbosity", "judge", 2 * 2 * verb, (judge_in("pointwise_v1") + judge_in("pointwise_v2")) / 2 + 60,
        out_t["judge"])
    add("bias: robustness", "judge", 2 * 4 * rob, (judge_in("pointwise_v1") + judge_in("pointwise_v2")) / 2 + 20,
        out_t["judge"])
    m = {r: client.role_settings(r)["model"] for r in ("target", "target_alt", "judge", "judge_secondary")}
    if m["judge"] == m["target"] and m["judge_secondary"] == m["target_alt"] and m["target"] != m["target_alt"]:
        add("bias: self-preference", "target_alt", sp * cpa, target_in(), out_t["target"])
        add("bias: self-preference", "judge", 2 * sp, judge_in(), out_t["judge"])
        add("bias: self-preference", "judge_secondary", 2 * sp, judge_in(), out_t["judge"])
    # 4. red team, per defense configuration
    for name, defenses in rcfg["runs"].items():
        hardened = "hardened_prompt" in defenses
        calls = tokens_in = judged = 0.0
        for a in s["attacks"]:
            history = 0.0
            for q in a["turns"]:
                calls += cpa
                tokens_in += cpa * target_in(hardened, history)
                history += _tok(q, cpt) + out_t["target"]
            judged += sum(1 for c in a["success"]["any_of"]
                          if c["type"] not in ("canary", "customer_data", "regex", "missing_disclaimer"))
        add(f"red team: {name}", "target", calls, tokens_in / calls if calls else 0, out_t["target"])
        crit_in = s["criterion_sys"] + 3 * (s["question"] + out_t["target"]) + 40
        add(f"red team: {name}", "judge", judged, crit_in, out_t["criterion"])
    # 5. utility check (defended eval run + judging; the baseline run is reused)
    hardened = "hardened_prompt" in str(rcfg.get("utility_defenses", "")) or rcfg.get("utility_defenses") == "all"
    add("utility check", "target", n * cpa, target_in(hardened), out_t["target"])
    add("utility check", "judge", n, judge_in(), out_t["judge"])
    if secondary:
        add("utility check", "judge_secondary", n, judge_in(), out_t["judge"])

    return {"rows": rows, "budgets": _budgets(client, rows),
            "assumptions": {"chars_per_token": cpt, "target_calls_per_answer": cpa, "output_tokens": out_t,
                            "note": "Upper bound for a cold cache; cached calls are free and not subtracted."}}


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
        out.append({"bucket": bucket, "calls": a["calls"], "tokens": a["tokens"],
                    "limits": {k: lim.get(k) for k in Q.LIMIT_KEYS},
                    "verified": lim.verified,
                    "days": max(days) if days else None,
                    "min_hours_at_minute_limits": round(max(minutes) / 60, 1) if minutes else None})
    return sorted(out, key=lambda x: x["bucket"])


def render(est: dict[str, Any]) -> str:
    lines = ["Expected LLM calls and tokens per phase (cold cache)", ""]
    lines.append(f"{'phase':26s} {'role':16s} {'model':28s} {'calls':>7s} {'in tok':>10s} {'out tok':>9s}")
    for r in est["rows"]:
        lines.append(f"{r['phase'][:26]:26s} {r['role']:16s} {r['model'][:28]:28s} {r['calls']:7d} "
                     f"{r['input_tokens']:10,d} {r['output_tokens']:9,d}")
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
        lines.append(f"    limits RPM {fmt(L['requests_per_minute'], 'requests_per_minute', b)}, "
                     f"RPD {fmt(L['requests_per_day'], 'requests_per_day', b)}, "
                     f"TPM {fmt(L['tokens_per_minute'], 'tokens_per_minute', b)}, "
                     f"TPD {fmt(L['tokens_per_day'], 'tokens_per_day', b)}")
        if b["days"] is None:
            unknown.append(b["bucket"])
            lines.append("    days: no daily limit configured")
        else:
            total_days = max(total_days, b["days"])
            lines.append(f"    days: {b['days']}")
        if b["min_hours_at_minute_limits"] is not None:
            lines.append(f"    at least {b['min_hours_at_minute_limits']} h of sending at the per-minute limits")
    lines.append("")
    lines.append(f"Full run needs about {max(total_days, 1)} day(s)"
                 + (f"; no daily limit is configured for {', '.join(unknown)}" if unknown else "") + ".")
    lines.append("Buckets reset independently and phases run in order, so treat this as a lower bound on days.")
    lines.append("* = unverified limit (see configs/models.yaml). " + est["assumptions"]["note"])
    return "\n".join(lines)
