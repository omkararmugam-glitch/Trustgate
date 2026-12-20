"""Which judge model scored each stage, read from the result files themselves.

Every results file stamps its run with ``meta.models`` (role -> provider/model at run time), and
newer files also with an explicit ``judge_role`` / ``judge_model``. ``stages(rdir)`` returns one
row per (stage, model) with the file and JSON path the model was read from, so the generated
docs can trace it (``Claims.v(file, path, "text")``) and the dashboard can show it. Nothing here
is typed by hand: a stage without a results file is reported as not run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trustgate.config import load_yaml

# (stage, file patterns, role the stage uses when the file does not say, validated vs humans)
STAGES: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    ("Eval answers (main judge)", ("judge_scores.meta.json",), "judge", True),
    ("Judge sanity check", ("judge_sanity.json",), "judge", True),
    ("Judge quality vs human labels", ("judge_quality.json",), "judge", True),
    ("Utility check (defended answers)", ("utility_check*.json",), "judge", True),
    ("Red-team success criteria", ("redteam_{run}.json",), "redteam_judge", False),
    (
        "Benign look-alikes: answered correctly",
        ("redteam_benign_{run}.json",),
        "redteam_judge",
        False,
    ),
)


def _read(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _files(rdir: Path, patterns: tuple[str, ...]) -> list[Path]:
    runs = list(load_yaml("redteam.yaml").get("runs", {}))
    out: list[Path] = []
    for pat in patterns:
        if "{run}" in pat:
            out += [rdir / pat.format(run=r) for r in runs if (rdir / pat.format(run=r)).exists()]
        else:
            out += sorted(rdir.glob(pat))
    return out


def model_path(data: Any, role: str) -> tuple[list[Any], str] | None:
    """(JSON path, model) of the judge model recorded in a results file: the explicit
    ``judge_model`` if present, else the model the run's role map gives the stage's role."""
    if not isinstance(data, dict):
        return None
    meta_key = "meta" if isinstance(data.get("meta"), dict) else None
    base = [meta_key] if meta_key else []
    meta: dict[str, Any] = data["meta"] if meta_key else data
    if isinstance(meta.get("judge_model"), str) and meta["judge_model"]:
        return [*base, "judge_model"], meta["judge_model"]
    models = meta.get("models") or {}
    r = meta.get("judge_role") or role
    for cand in (r, "judge"):
        if isinstance(models.get(cand), str):
            return [*base, "models", cand], models[cand]
    return None


def stages(rdir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for stage, patterns, role, validated in STAGES:
        groups: dict[str, dict[str, Any]] = {}
        for p in _files(rdir, patterns):
            data = _read(p)
            found = model_path(data, role)
            if not found:
                continue
            path, model = found
            meta = (data.get("meta") if isinstance(data.get("meta"), dict) else data) or {}
            g = groups.setdefault(
                model,
                {
                    "stage": stage,
                    "model": model,
                    "file": p.name,
                    "path": path,
                    "role": meta.get("judge_role") or role,
                    "role_recorded": bool(meta.get("judge_role")),
                    "validated_against_humans": validated,
                    "n_files": 0,
                    "mock": meta.get("mode") == "mock",
                },
            )
            g["n_files"] += 1
        if groups:
            rows += list(groups.values())
        else:
            rows.append(
                {
                    "stage": stage,
                    "model": None,
                    "file": None,
                    "path": None,
                    "role": role,
                    "role_recorded": False,
                    "validated_against_humans": validated,
                    "n_files": 0,
                    "mock": False,
                }
            )
    return rows


def main_and_redteam_differ(rows: list[dict[str, Any]]) -> bool | None:
    """True when the red-team/benign stages were scored by a different model than the main judge;
    None when either side has no results yet."""
    main = {r["model"] for r in rows if r["validated_against_humans"] and r["model"]}
    other = {r["model"] for r in rows if not r["validated_against_humans"] and r["model"]}
    if not main or not other:
        return None
    return bool(other - main)
