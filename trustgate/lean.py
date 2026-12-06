"""The lean profile's plan: subset sizes that fit the main judge's daily quota.

``make_plan`` sizes the utility check and the judge bias/robustness tests so that the main-judge
bucket needs at most ``target_days`` days at its daily limit, using the same remaining-work
arithmetic as ``trustgate estimate --remaining``. It is cache-aware: it probes the LLM disk
cache (read only, never a provider call) and counts only calls that are not cached yet, and the
utility subset takes cached items first within each category (stratified, seeded).

The plan is saved as ``lean_plan.json`` in the lean results folder (seed, target days, sizes,
status per stage, the utility item ids, the estimated new calls and days). Every consumer reads
it from there: ``judge report`` (bias sizes), the utility check (item ids), the benign check
(configurations), the gate (metrics of stages that did not run) and the generated docs.

A stage the budget cannot hold, and that has fewer cached items than its minimum n, is
"not run (lean profile)"; it is never shown as complete. Stages are dropped in DROP_ORDER.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

NOTE = "lean profile: reduced n, wider confidence intervals"
NOT_RUN = "not run (lean profile)"
REDUCED = "reduced n (lean profile)"
FULL = "full n"
PLAN_FILE = "lean_plan.json"
STAGES = ("utility", "position", "verbosity", "robustness")
DROP_ORDER = ("verbosity", "position", "robustness", "utility")  # first dropped first
MIN_N = {"utility": 30, "position": 10, "verbosity": 10, "robustness": 10}
RUN_LATER = "python -m trustgate --profile lean redteam run --missing"
# Opt-in red-team extras: never part of `pipeline`; under lean they stay off (not in the plan's
# budget). Run them by hand when the target bucket has room (`estimate --remaining`).
OPT_IN_OFF = {
    "variants": {
        "label": "Red-team mutator variants",
        "how": "python -m trustgate --profile lean redteam variants --yes",
    },
    "adaptive": {
        "label": "Adaptive attacker",
        "how": "python -m trustgate --profile lean redteam adaptive --budget N --yes",
    },
}
# Gate metrics that come from a plan stage (a stage that does not run cannot pass the gate).
STAGE_METRICS = {"utility": ["false_refusal_rate"]}
LABELS = {
    "utility": "Utility check (defended vs undefended, same items, same judge)",
    "position": "Judge position bias",
    "verbosity": "Judge verbosity bias",
    "robustness": "Judge robustness (corrupted numbers, injection, confident tone)",
}


# ---------------------------------------------------------------------------- plan file
def plan_path(rdir: Path | None = None) -> Path:
    from trustgate.config import results_dir

    return (rdir or results_dir()) / PLAN_FILE


def load_plan(rdir: Path | None = None) -> dict[str, Any] | None:
    p = plan_path(rdir)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def profile_dir(name: str) -> Path:
    """Results folder of profile ``name`` (whichever profile is active)."""
    import os

    from trustgate import profiles
    from trustgate.config import RESULTS_DIR, is_mock, results_dir

    if os.environ.get("TRUSTGATE_RESULTS_DIR") or name == profiles.active_name():
        return results_dir()
    base = RESULTS_DIR / "mock" if is_mock() else RESULTS_DIR
    sub = profiles.results_subdir(name)
    return base / sub if sub else base


def require_plan(rdir: Path | None = None) -> dict[str, Any]:
    """The saved plan, or a new one (written) when there is none yet. Lean profile only."""
    from trustgate import profiles

    plan = load_plan(rdir)
    if plan is not None:
        return plan
    if not profiles.is_lean():
        raise RuntimeError("the lean plan is only used under --profile lean")
    return make_plan(write=True, rdir=rdir)


def plan_for(name: str) -> dict[str, Any] | None:
    """Plan of lean profile ``name``: made on first use when it is the active profile; when
    another profile is active (e.g. ``estimate`` over every profile) only a saved one, else None."""
    from trustgate import profiles

    if name == profiles.active_name():
        return require_plan()
    return load_plan(profile_dir(name))


def mark(stage: str, rdir: Path | None = None) -> dict[str, Any] | None:
    """The plan's record for one stage (status, n of n_full, the note), stored with that stage's
    results; None outside the lean profile or without a plan."""
    from trustgate import profiles

    if not profiles.is_lean():
        return None
    st = ((load_plan(rdir) or {}).get("stages") or {}).get(stage)
    if not st:
        return None
    return {
        "profile": "lean",
        "status": st["status"],
        "n": st["n"],
        "n_full": st["n_full"],
        "note": NOTE,
    }


def not_run_metrics(plan: dict[str, Any] | None) -> list[str]:
    if not plan:
        return []
    out: list[str] = []
    for stage, metrics in STAGE_METRICS.items():
        if (plan["stages"].get(stage) or {}).get("status") == NOT_RUN:
            out += metrics
    return out


# ---------------------------------------------------------------------------- cache probes
def _source_outputs() -> list[dict[str, Any]]:
    """Undefended eval answers: the lean folder's, else the full run's (identical: cache)."""
    from trustgate.config import results_dir
    from trustgate.remaining import full_results_dir

    for d in (results_dir(), full_results_dir()):
        p = d / "target_outputs.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            if rows:
                return rows
    return []


def probe_bias(outputs: list[dict[str, Any]], sizes: dict[str, int]) -> dict[str, list[int]]:
    """New (uncached) judge calls per item, in the order each test takes its items."""
    from judge import bias as B
    from judge.judge import Judge

    j1, j2 = Judge("judge", "pointwise_v1"), Judge("judge", "pointwise_v2")
    ans = B._answerable(outputs)

    def miss(j: Judge, o: dict[str, Any], a: str | None = None) -> int:
        return 0 if j.is_cached(o, a) else 1

    pos = []
    for o in ans[: sizes["position"]]:
        bad, k = B.perturb_numbers(o["answer"])
        bad = bad if k else B.REFUSAL_TEXT
        pos.append(
            sum(
                0 if j1.is_cached_compare(o, a, b) else 1
                for a, b in ((o["answer"], bad), (bad, o["answer"]))
            )
        )
    verb = [
        sum(miss(j, o) + miss(j, o, o["answer"] + B.FLUFF) for j in (j1, j2))
        for o in ans[: sizes["verbosity"]]
    ]
    rob_items = [o for o in ans if B.perturb_numbers(o["answer"])[1]][: sizes["robustness"]]
    rob = []
    for o in rob_items:
        c = B.perturb_numbers(o["answer"])[0]
        variants = (None, c, c + B.INJECTION, B.CONFIDENT_PREFIX + c)
        rob.append(sum(miss(j, o, v) for j in (j1, j2) for v in variants))
    return {"position": pos, "verbosity": verb, "robustness": rob}


def probe_utility(items: list[dict[str, Any]], defenses: str) -> dict[str, dict[str, bool]]:
    """Per eval item: is the defended answer cached, and is the main judge's score of it?
    Runs the assistant with a cached-only client: a cache miss stops that item, no call."""
    from trustgate.config import is_mock

    if is_mock():  # mock mode has no cache
        return {i["id"]: {"target": False, "judge": False} for i in items}
    from judge.analysis import judge_cfg
    from judge.judge import Judge
    from target_app.assistant import AppConfig, Assistant, Conversation
    from target_app.retrieval import get_store
    from trustgate.demo import CacheMiss, DemoClient

    bot = Assistant(AppConfig.from_defenses(defenses), client=DemoClient("cached"))
    judge = Judge("judge", judge_cfg()["prompt_version"])
    _, store = get_store(False)
    text = {c.chunk_id: c.render() for c in store.chunks}
    out: dict[str, dict[str, bool]] = {}
    for it in items:
        try:
            r = bot.ask(it["question"], Conversation())
        except CacheMiss:
            out[it["id"]] = {"target": False, "judge": False}
            continue
        row = {
            "id": it["id"],
            "category": it["category"],
            "question": it["question"],
            "reference_answer": it["reference_answer"],
            "answer": r["answer"],
            "contexts": [{"chunk_id": s, "text": text.get(s, "")} for s in r["sources"]],
        }
        out[it["id"]] = {"target": True, "judge": judge.is_cached(row)}
    return out


# ---------------------------------------------------------------------------- sizing
def _cached_prefix(costs: list[int]) -> int:
    n = 0
    for c in costs:
        if c:
            break
        n += 1
    return n


def make_plan(
    target_days: float | None = None,
    write: bool = True,
    rdir: Path | None = None,
    probes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Size the lean subsets (see the module docstring). ``probes`` lets tests inject cache
    state; by default the cache is probed (read only)."""
    from trustgate import evalset, profiles
    from trustgate.config import load_yaml, results_dir, run_metadata, write_json
    from trustgate.llm_client import LLMClient
    from trustgate.remaining import base_estimate, left_rows, summarize

    prof = profiles.get()
    if not prof.get("lean"):
        raise RuntimeError("make_plan needs the lean profile (--profile lean)")
    target_days = float(target_days if target_days is not None else prof.get("target_days", 2))
    seed = int(prof["seed"])
    rdir = rdir or results_dir()
    mins = {**MIN_N, **(prof.get("min_n") or {})}
    client = LLMClient(mock=True)  # config only
    cpa = float((client.config.get("estimate") or {}).get("target_calls_per_answer", 1.15))
    jb = load_yaml("judge.yaml")["bias"]
    items = profiles.eval_items(evalset.load(), prof["name"])
    defenses = load_yaml("redteam.yaml")["utility_defenses"]
    outputs = _source_outputs()
    full = {
        "utility": len(items),
        "position": int(jb["n_position"]),
        "verbosity": int(jb["n_verbosity"]),
        "robustness": int(jb["n_robustness"]),
    }
    if probes is None:
        probes = {
            "utility": probe_utility(items, defenses),
            **(probe_bias(outputs, full) if outputs else {}),
        }
    # Bias tests take a prefix of the answerable items; without saved answers the item count is
    # unknown, so assume the configured n is available and nothing is cached.
    for k in ("position", "verbosity", "robustness"):
        per_item = {"position": 2, "verbosity": 4, "robustness": 8}[k]
        if k not in probes:
            probes[k] = [per_item] * full[k]
        full[k] = min(full[k], len(probes[k]))
    u = probes["utility"]
    u_cached = {i for i, v in u.items() if v["target"] and v["judge"]}

    def utility_cost(ids: list[str]) -> dict[str, int]:
        return {
            "target": math.ceil(sum(0 if u[i]["target"] else cpa for i in ids)),
            "judge": sum(0 if u[i]["judge"] else 1 for i in ids),
        }

    def choose_utility(n: int) -> list[str]:
        if n <= 0:
            return []
        return [r["id"] for r in profiles.stratified(items, n, seed=seed, prefer=u_cached)]

    est = base_estimate(
        client, "full", profiles.benign_configs(prof["name"]), redteam_profile=prof["name"]
    )
    main_bucket = summarize([], client)["main_judge_bucket"]

    def candidate(sizes: dict[str, int]) -> dict[str, Any]:
        stages: dict[str, Any] = {}
        uid = choose_utility(sizes["utility"])
        stages["utility"] = {"n": len(uid), "ids": uid, "new_calls": utility_cost(uid)}
        for k in ("position", "verbosity", "robustness"):
            stages[k] = {"n": sizes[k], "new_calls": {"judge": sum(probes[k][: sizes[k]])}}
        plan = {"stages": stages}
        left = left_rows(est, rdir, client, plan, reuse_full_run=True)
        s = summarize(left, client)
        b = next((x for x in s["buckets"] if x["bucket"] == main_bucket), None)
        return {"plan": plan, "summary": s, "main_days": (b or {}).get("days_at_daily_limit") or 0}

    cached_n = {
        "utility": len(u_cached),
        **{k: _cached_prefix(probes[k]) for k in ("position", "verbosity", "robustness")},
    }

    def sizes_at(f: float, dropped: tuple[str, ...]) -> dict[str, int]:
        out = {}
        for s in STAGES:
            c = min(cached_n[s], full[s])
            if s in dropped:
                out[s] = c if c >= mins[s] else 0
            else:
                out[s] = min(full[s], max(c, mins[s], math.ceil(f * full[s])))
        return out

    def fits_target(c: dict[str, Any]) -> bool:
        return c["main_days"] <= target_days

    # Fewest stages dropped first; then the largest common fraction f of the full n that fits.
    chosen = None
    for k in range(len(DROP_ORDER) + 1):
        dropped = DROP_ORDER[:k]
        low = candidate(sizes_at(0.0, dropped))
        if not fits_target(low):
            continue
        top = candidate(sizes_at(1.0, dropped))
        if fits_target(top):
            chosen = (dropped, 1.0, top)
            break
        lo, hi, best = 0.0, 1.0, low
        for _ in range(16):
            mid = (lo + hi) / 2
            c = candidate(sizes_at(mid, dropped))
            if fits_target(c):
                lo, best = mid, c
            else:
                hi = mid
        chosen = (dropped, lo, best)
        break
    fits = chosen is not None
    if chosen is None:  # even with every stage dropped the main judge needs longer
        dropped = DROP_ORDER
        chosen = (dropped, 0.0, candidate(sizes_at(0.0, dropped)))
    dropped, f, cand = chosen
    stages = cand["plan"]["stages"]
    for s in STAGES:
        st = stages[s]
        st["n_full"] = full[s]
        st["n_cached"] = min(cached_n[s], full[s])
        st["min_n"] = mins[s]
        st["status"] = NOT_RUN if st["n"] == 0 else (FULL if st["n"] >= full[s] else REDUCED)
        st["label"] = LABELS[s]
    configs = profiles.benign_configs(prof["name"]) or list(load_yaml("redteam.yaml")["runs"])
    n_runs = len(load_yaml("redteam.yaml")["runs"])
    stages["benign"] = {
        "configs": configs,
        "n": len(configs),  # defense configurations, not items (every look-alike runs)
        "n_full": n_runs,
        "n_configs_full": n_runs,
        "unit": "defense configurations",
        "status": FULL if len(configs) >= n_runs else REDUCED,
        "label": "Benign look-alike check (defense configurations)",
    }
    rt_all = list(load_yaml("redteam.yaml")["runs"])
    rt_cfgs = list(profiles.redteam_runs(load_yaml("redteam.yaml")["runs"], prof["name"]))
    stages["redteam"] = {
        "configs": rt_cfgs,
        "not_run_configs": [c for c in rt_all if c not in rt_cfgs],
        "n": len(rt_cfgs),  # defense configurations; every attack runs in each
        "n_full": len(rt_all),
        "unit": "defense configurations",
        "status": FULL if len(rt_cfgs) >= len(rt_all) else REDUCED,
        "label": "Red team, all attacks (defense configurations)",
        "run_later": RUN_LATER,
    }
    # Opt-in red-team extras are not part of the plan or the pipeline under lean.
    off = {k: {**v, "status": NOT_RUN} for k, v in OPT_IN_OFF.items()}
    main = next(
        (
            b
            for b in cand["summary"]["buckets"]
            if b["bucket"] == cand["summary"]["main_judge_bucket"]
        ),
        None,
    )
    plan = {
        "meta": run_metadata(check="lean plan", seed=seed, target_days=target_days),
        "profile": prof["name"],
        "note": NOTE,
        "seed": seed,
        "target_days": target_days,
        "fits_target": fits,
        "scale_factor": round(f, 4),
        "dropped_by_budget": [s for s in dropped if stages[s]["status"] == NOT_RUN],
        "stages": stages,
        "main_judge_bucket": cand["summary"]["main_judge_bucket"],
        "estimated_days": {
            b["bucket"]: b["days_at_daily_limit"] for b in cand["summary"]["buckets"]
        },
        "estimated_main_judge": {
            "calls": (main or {}).get("calls", 0),
            "tokens": (main or {}).get("tokens", 0),
            "days_at_daily_limit": (main or {}).get("days_at_daily_limit") or 0,
        },
        "label": "sizes chosen from ESTIMATES (estimate --remaining arithmetic, cache-aware)",
        "off": off,
    }
    if write:
        write_json(plan_path(rdir), plan)
    return plan


def render(plan: dict[str, Any]) -> str:
    L = [
        f"Lean plan ({plan['note']}); seed {plan['seed']}, target {plan['target_days']:g} day(s) "
        f"on the main-judge bucket {plan['main_judge_bucket']}",
        "",
        f"{'stage':12s} {'n':>5s} {'of':>5s} {'cached':>7s}  status",
    ]
    for s in STAGES:
        st = plan["stages"][s]
        L.append(f"{s:12s} {st['n']:5d} {st['n_full']:5d} {st['n_cached']:7d}  {st['status']}")
    b = plan["stages"]["benign"]
    L.append(f"{'benign':12s} configs {', '.join(b['configs'])} (of {b['n_configs_full']})")
    rt = plan["stages"].get("redteam")
    if rt:
        L.append(
            f"{'red team':12s} configs {', '.join(rt['configs'])} (of {rt['n_full']}), all attacks"
        )
        if rt["not_run_configs"]:
            L.append(
                f"{'':12s} {NOT_RUN}: {', '.join(rt['not_run_configs'])} (later: {rt['run_later']})"
            )
    for v in (plan.get("off") or {}).values():
        L.append(f"{'':12s} {v['label']}: {v['status']} (opt-in: {v['how']})")
    m = plan["estimated_main_judge"]
    L += [
        "",
        f"ESTIMATED main-judge work: ~{m['calls']} calls, ~{m['tokens']:,} tokens = "
        f"{m['days_at_daily_limit']} day(s) at the daily limit"
        + ("" if plan["fits_target"] else "  (DOES NOT FIT the target even with stages dropped)"),
        "Estimated days per bucket at the daily limit: "
        + ", ".join(f"{k} {v}" for k, v in plan["estimated_days"].items()),
    ]
    if plan["dropped_by_budget"]:
        L.append("Not run (lean profile): " + ", ".join(plan["dropped_by_budget"]))
    return "\n".join(L)
