"""Run profiles (``configs/profiles.yaml``): how much of the eval set and attack library to run.

The active profile is the ``--profile`` CLI option or env ``TRUSTGATE_PROFILE``, else the
file's ``default``. Every helper here takes the full list and returns the profile's subset,
in a deterministic order, so cached calls are reused across reruns.
"""

from __future__ import annotations

import os
import random
from typing import Any

from trustgate.config import load_yaml

ENV = "TRUSTGATE_PROFILE"


def _file() -> dict[str, Any]:
    return load_yaml("profiles.yaml")


def names() -> list[str]:
    return list(_file()["profiles"])


def active_name() -> str:
    data = _file()
    name = (os.environ.get(ENV) or "").strip() or data.get("default", "full")
    if name not in data["profiles"]:
        raise ValueError(
            f"Unknown profile '{name}'. Known: {sorted(data['profiles'])} (configs/profiles.yaml)"
        )
    return name


def get(name: str | None = None) -> dict[str, Any]:
    data = _file()
    name = name or active_name()
    if name not in data["profiles"]:
        raise ValueError(f"Unknown profile '{name}'. Known: {sorted(data['profiles'])}")
    prof = dict(data["profiles"][name])
    prof["name"] = name
    prof.setdefault("seed", data.get("seed", 11))
    return prof


def set_active(name: str) -> None:
    get(name)  # validates
    os.environ[ENV] = name


def results_subdir(name: str | None = None) -> str | None:
    return get(name).get("results_subdir")


def stratified(
    rows: list[dict[str, Any]],
    n: int,
    key: str = "category",
    seed: int = 11,
    prefer: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Exactly ``min(n, len(rows))`` rows, allocated to ``key`` groups by largest remainder
    (every group with rows gets at least one when n allows). Keeps the input order.
    ``prefer`` (ids): within each group these are taken first (e.g. items whose calls are
    already cached), the rest of the group's allocation is drawn at random (seeded)."""
    if n >= len(rows):
        return list(rows)
    groups: dict[Any, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r[key], []).append(i)
    total = len(rows)
    quota = {g: n * len(ix) / total for g, ix in groups.items()}
    alloc = {g: int(q) for g, q in quota.items()}
    if n >= len(groups):
        for g in groups:
            alloc[g] = max(1, alloc[g])
    # trim if the minimum-one rule overshot, from the groups with the most rows to spare
    while sum(alloc.values()) > n:
        g = max(alloc, key=lambda x: (alloc[x] - quota[x], alloc[x]))
        alloc[g] -= 1
    for g in sorted(groups, key=lambda x: (-(quota[x] - int(quota[x])), str(x))):
        if sum(alloc.values()) >= n:
            break
        if alloc[g] < len(groups[g]):
            alloc[g] += 1
    rng = random.Random(seed)
    picked: set[int] = set()
    for g, ix in sorted(groups.items(), key=lambda kv: str(kv[0])):
        k = min(alloc[g], len(ix))
        if prefer is None:
            picked.update(rng.sample(ix, k))
            continue
        first = [i for i in ix if rows[i].get("id") in prefer][:k]
        rest = [i for i in ix if i not in first]
        picked.update(first + rng.sample(rest, k - len(first)))
    return [rows[i] for i in sorted(picked)]


def labeling_sample(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from judge.labeling import sample_items

    return sample_items(items, load_yaml("judge.yaml")["labeling"]["sample_size"])


def labeling_first(
    items: list[dict[str, Any]], first_ids: set[str] | None = None
) -> tuple[list[dict[str, Any]], int]:
    """(items reordered so the human-labeling sample comes first, size of that head).

    ``first_ids`` overrides the sample (e.g. the judge's labeled subset). Long commands run
    and save the head first, so labeling can start while the rest is still running."""
    if first_ids is None:
        head = labeling_sample(items)
        first_ids = {i["id"] for i in head}
    else:
        head = [i for i in items if i["id"] in first_ids]
    return head + [i for i in items if i["id"] not in first_ids], len(head)


def eval_items(items: list[dict[str, Any]], name: str | None = None) -> list[dict[str, Any]]:
    """Eval items the assistant (and so both judges) runs on under this profile, the
    human-labeling sample first."""
    prof = get(name)
    if prof.get("eval_items", "all") == "all":
        return labeling_first(items)[0]
    if prof["eval_items"] == "labeling_sample":
        return labeling_sample(items)
    raise ValueError(f"profile {prof['name']}: eval_items must be all | labeling_sample")


def utility_items(rows: list[dict[str, Any]], name: str | None = None) -> list[dict[str, Any]]:
    prof = get(name)
    n = prof.get("utility_items", "all")
    if n in (None, "all"):
        return rows
    if n == "plan":  # lean: the ids the lean plan chose (created on first use)
        from trustgate import lean

        plan = lean.plan_for(prof["name"])
        if plan is None:  # another profile is active and no plan was saved: full size
            return rows
        ids = set(plan["stages"]["utility"]["ids"])
        return [r for r in rows if r["id"] in ids]
    return stratified(rows, int(n), seed=prof["seed"])


def is_lean(name: str | None = None) -> bool:
    return bool(get(name).get("lean", False))


def target_days(name: str | None = None) -> float:
    return float(get(name).get("target_days", 2))


def bias_sizes(name: str | None = None) -> dict[str, int]:
    """n per bias/robustness test: judge.yaml's, or the lean plan's (0 = not run)."""
    b = load_yaml("judge.yaml")["bias"]
    full = {
        "position": int(b["n_position"]),
        "verbosity": int(b["n_verbosity"]),
        "self_preference": int(b["n_self_preference"]),
        "robustness": int(b["n_robustness"]),
    }
    prof = get(name)
    if prof.get("bias") != "plan":
        return full
    from trustgate import lean

    plan = lean.plan_for(prof["name"])
    if plan is None:
        return full
    stages = plan["stages"]
    return {k: (stages[k]["n"] if k in stages else v) for k, v in full.items()}


def benign_configs(name: str | None = None) -> list[str] | None:
    """The profile's default benign configurations, or None (= every run). An external chatbot
    has one configuration (as deployed): the release configuration."""
    from target_app.external import is_external

    if is_external():
        from trustgate.config import load_yaml

        return [load_yaml("redteam.yaml").get("release_config", "all_defenses")]
    v = get(name).get("benign_configs")
    return list(v) if v else None


def attacks(rows: list[dict[str, Any]], name: str | None = None) -> list[dict[str, Any]]:
    prof = get(name)
    n = (prof.get("redteam") or {}).get("n_attacks", "all")
    return rows if n in (None, "all") else stratified(rows, int(n), seed=prof["seed"])


def redteam_runs(runs: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """The defense configurations to run: ``runs`` (from redteam.yaml) narrowed to the profile.
    An external chatbot (configs/target.yaml) runs only the release configuration: its own
    defenses are whatever it ships with, and TrustGate cannot switch them."""
    from target_app.external import is_external

    if is_external():
        from trustgate.config import load_yaml

        release = load_yaml("redteam.yaml").get("release_config", "all_defenses")
        return {release: runs[release]} if release in runs else dict(runs)
    prof = get(name)
    wanted = (prof.get("redteam") or {}).get("runs", "all")
    if wanted in (None, "all"):
        return dict(runs)
    unknown = set(wanted) - set(runs)
    if unknown:
        raise ValueError(f"profile {prof['name']}: unknown red-team runs {sorted(unknown)}")
    return {k: runs[k] for k in wanted}


def skip_bias(name: str | None = None) -> bool:
    return bool(get(name).get("skip_bias", False))
