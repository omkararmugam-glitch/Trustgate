"""Human label storage: one JSONL file per rater, with timestamps, edit history and backups.

Layout (real mode; mock mode uses ``results/mock/labels/`` so mock labels never mix with real)::

    data/labels/me.jsonl            # primary rater
    data/labels/second.jsonl        # second rater (overlap items only)
    data/labels/overlap_ids.json    # the ~40 items both raters label (seeded, stratified, fixed once)
    data/labels/backups/            # a timestamped copy of a rater file before every write (git-ignored)

One row per item::

    {"item_id": "FAC-002", "rater": "me", "scores": {"faithfulness": 5, ..., "numerical_accuracy": null},
     "unsure": false, "notes": "", "timestamp": "...", "created": "...", "history": [<earlier versions>]}

``null`` = not applicable (only for dimensions with ``allow_na``). Every write is atomic
(``safe_io``), so a crash or an OneDrive lock never leaves a half-written file.

Legacy labels in ``data/human_labels/<name>.csv`` (the earlier format) are merged in on first
use, renamed by ``labeling.legacy_rater_map`` in configs/judge.yaml. The CSV files are never
modified or deleted.

This module never reads judge outputs: labeling must stay blind to judge scores.
"""

from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import re
import shutil
from pathlib import Path
from typing import Any

from trustgate.config import DATA_DIR, RESULTS_DIR, is_mock, load_yaml

RATER_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
KEEP_BACKUPS = 30
OVERLAP_FILE = "overlap_ids.json"
SPLIT_FILE = "split.json"


# ---------------------------------------------------------------------------- paths + config
def labels_dir() -> Path:
    path = (RESULTS_DIR / "mock" / "labels") if is_mock() else (DATA_DIR / "labels")
    path.mkdir(parents=True, exist_ok=True)
    return path


def legacy_dir() -> Path | None:
    """Real labels in the earlier CSV format. Mock mode has none to migrate (mock CSVs were
    simulated and are regenerated)."""
    return None if is_mock() else DATA_DIR / "human_labels"


def labeling_cfg() -> dict[str, Any]:
    return load_yaml("judge.yaml").get("labeling", {})


def rubric_dims() -> tuple[list[str], set[str]]:
    from judge.judge import load_rubric

    dims = load_rubric()["dimensions"]
    return list(dims), {d for d, s in dims.items() if s.get("allow_na")}


def check_rater(rater: str) -> str:
    if not RATER_RE.match(rater or ""):
        raise ValueError(f"rater name must match {RATER_RE.pattern}: {rater!r}")
    return rater


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------- read / write
def _path(rater: str) -> Path:
    return labels_dir() / f"{check_rater(rater)}.jsonl"


def _load(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                out[row["item_id"]] = row
    return out


def read(rater: str) -> dict[str, dict[str, Any]]:
    """Rows for ``rater`` keyed by item id (store format)."""
    migrate_legacy()
    return _load(_path(rater))


def flat(row: dict[str, Any]) -> dict[str, Any]:
    """Store row -> the flat shape analysis code uses: {item_id, rater, notes, timestamp, unsure, <dim>: v}."""
    return {
        "item_id": row["item_id"],
        "rater": row.get("rater"),
        "notes": row.get("notes", ""),
        "timestamp": row.get("timestamp", ""),
        "unsure": bool(row.get("unsure", False)),
        **row.get("scores", {}),
    }


def read_flat(rater: str) -> dict[str, dict[str, Any]]:
    return {k: flat(v) for k, v in read(rater).items()}


def backup(rater: str) -> Path | None:
    """Copy the rater's current file to backups/<rater>-<UTC timestamp>.jsonl; keep the newest N."""
    src = _path(rater)
    if not src.exists():
        return None
    bdir = labels_dir() / "backups"
    bdir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%S%fZ")
    dst = bdir / f"{rater}-{stamp}.jsonl"
    shutil.copy2(src, dst)
    olds = sorted(bdir.glob(f"{rater}-*.jsonl"))
    for p in olds[:-KEEP_BACKUPS]:
        with contextlib.suppress(OSError):
            p.unlink()
    return dst


def _write_all(rater: str, rows: dict[str, dict[str, Any]]) -> Path:
    from trustgate.safe_io import atomic_write_text

    backup(rater)
    path = _path(rater)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
    atomic_write_text(path, text)
    return path


def save(
    rater: str,
    item_id: str,
    scores: dict[str, int | None],
    notes: str = "",
    unsure: bool = False,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Create or update one label. The previous version (if any) is kept in ``history``."""
    rows = read(rater)
    dims, allow_na = rubric_dims()
    errs = validate_row(
        {"item_id": item_id, "scores": scores, "unsure": unsure, "notes": notes}, dims, allow_na
    )
    if errs:
        raise ValueError("; ".join(errs))
    now = timestamp or _now()
    prev = rows.get(item_id)
    history = list(prev.get("history", [])) if prev else []
    if prev:
        history.append({k: prev.get(k) for k in ("scores", "unsure", "notes", "timestamp")})
    row = {
        "item_id": item_id,
        "rater": rater,
        "scores": {d: scores.get(d) for d in dims},
        "unsure": bool(unsure),
        "notes": notes or "",
        "timestamp": now,
        "created": prev.get("created", prev.get("timestamp")) if prev else now,
        "history": history,
    }
    rows[item_id] = row
    _write_all(rater, rows)
    return row


def list_raters() -> list[str]:
    migrate_legacy()
    return sorted(p.stem for p in labels_dir().glob("*.jsonl") if RATER_RE.match(p.stem))


def label_counts() -> dict[str, int]:
    return {r: len(read(r)) for r in list_raters()}


# ---------------------------------------------------------------------------- legacy CSV
def _legacy_rows(path: Path, dims: list[str]) -> list[dict[str, Any]]:
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            scores: dict[str, int | None] = {}
            for d in dims:
                v = (row.get(d) or "").strip()
                scores[d] = None if v in ("", "NA", "na") else int(v)
            out.append(
                {
                    "item_id": row["item_id"],
                    "scores": scores,
                    "notes": row.get("notes", "") or "",
                    "timestamp": row.get("timestamp", "") or "",
                }
            )
    return out


def migrate_legacy() -> dict[str, int]:
    """Merge legacy ``<legacy_dir>/<name>.csv`` labels into the JSONL store (idempotent).

    A legacy row is added if the target rater has no label for that item, or replaces it if the
    legacy row is newer. Legacy files are only read."""
    ldir = legacy_dir()
    if ldir is None or not ldir.exists():
        return {}
    files = sorted(ldir.glob("*.csv"))
    if not files:
        return {}
    dims, _ = rubric_dims()
    name_map = labeling_cfg().get("legacy_rater_map") or {}
    added: dict[str, int] = {}
    for f in files:
        target = check_rater(str(name_map.get(f.stem, f.stem)))
        path = labels_dir() / f"{target}.jsonl"
        rows = _load(path)
        changed = 0
        for lr in _legacy_rows(f, dims):
            cur = rows.get(lr["item_id"])
            if cur and cur.get("timestamp", "") >= lr["timestamp"]:
                continue
            history = list(cur.get("history", [])) if cur else []
            if cur:
                history.append({k: cur.get(k) for k in ("scores", "unsure", "notes", "timestamp")})
            rows[lr["item_id"]] = {
                "item_id": lr["item_id"],
                "rater": target,
                "scores": lr["scores"],
                "unsure": False,
                "notes": lr["notes"],
                "timestamp": lr["timestamp"],
                "created": cur.get("created", lr["timestamp"]) if cur else lr["timestamp"],
                "history": history,
                "migrated_from": str(f.relative_to(f.parents[2])).replace("\\", "/"),
            }
            changed += 1
        if changed:
            _write_all(target, rows)
            added[target] = added.get(target, 0) + changed
    return added


# ---------------------------------------------------------------------------- validation
def validate_row(row: dict[str, Any], dims: list[str], allow_na: set[str]) -> list[str]:
    errs = []
    iid = row.get("item_id")
    if not isinstance(iid, str) or not iid:
        return ["missing item_id"]
    scores = row.get("scores")
    if not isinstance(scores, dict):
        return [f"{iid}: 'scores' must be an object"]
    missing = [d for d in dims if d not in scores]
    if missing:
        errs.append(f"{iid}: missing dimension(s) {missing}")
    extra = [d for d in scores if d not in dims]
    if extra:
        errs.append(f"{iid}: unknown dimension(s) {extra}")
    for d in dims:
        v = scores.get(d, "absent")
        if v == "absent":
            continue
        if v is None:
            if d not in allow_na:
                errs.append(f"{iid}: {d} cannot be N/A")
        elif isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            errs.append(f"{iid}: {d} must be an integer 1-5{' or null' if d in allow_na else ''}")
    if not isinstance(row.get("unsure", False), bool):
        errs.append(f"{iid}: 'unsure' must be true/false")
    if not isinstance(row.get("notes", ""), str):
        errs.append(f"{iid}: 'notes' must be text")
    return errs


def validate_rows(
    rows: list[dict[str, Any]], known_ids: set[str] | None = None
) -> tuple[list[str], list[str]]:
    """(errors, warnings) for an import: schema, duplicates, missing dimensions, unknown items."""
    dims, allow_na = rubric_dims()
    errors, warnings, seen = [], [], set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            errors.append(f"row {i}: not an object")
            continue
        errors += [f"row {i}: {e}" for e in validate_row(row, dims, allow_na)]
        iid = row.get("item_id")
        if iid in seen:
            errors.append(f"row {i}: duplicate item_id {iid}")
        seen.add(iid)
        if known_ids is not None and isinstance(iid, str) and iid not in known_ids:
            warnings.append(f"row {i}: {iid} is not in the eval set")
    return errors, warnings


# ---------------------------------------------------------------------------- import / export
def export(rater: str, path: Path) -> int:
    """Write the rater's labels to ``path`` (.jsonl: store rows; .csv: one column per dimension)."""
    from trustgate.safe_io import atomic_write_text

    rows = list(read(rater).values())
    dims, _ = rubric_dims()
    if path.suffix.lower() == ".csv":
        import io

        buf = io.StringIO()
        w = csv.DictWriter(
            buf, fieldnames=["item_id", "rater", *dims, "unsure", "notes", "timestamp"]
        )
        w.writeheader()
        for r in rows:
            sc = r.get("scores", {})
            w.writerow(
                {
                    "item_id": r["item_id"],
                    "rater": r.get("rater", rater),
                    **{d: ("NA" if sc.get(d) is None else sc[d]) for d in dims},
                    "unsure": r.get("unsure", False),
                    "notes": r.get("notes", ""),
                    "timestamp": r.get("timestamp", ""),
                }
            )
        atomic_write_text(path, buf.getvalue(), newline="")
    else:
        atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return len(rows)


def _read_import(path: Path) -> list[dict[str, Any]]:
    dims, _ = rubric_dims()
    if path.suffix.lower() == ".csv":
        out = []
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                scores: dict[str, Any] = {}
                for d in dims:
                    if d not in row:
                        continue
                    v = (row.get(d) or "").strip()
                    scores[d] = None if v.upper() in ("", "NA") else (int(v) if v.isdigit() else v)
                out.append(
                    {
                        "item_id": row.get("item_id"),
                        "scores": scores,
                        "unsure": str(row.get("unsure", "")).strip().lower()
                        in ("true", "1", "yes"),
                        "notes": row.get("notes", "") or "",
                        "timestamp": row.get("timestamp", "") or "",
                    }
                )
        return out
    rows = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as e:
                    rows.append({"_parse_error": f"line {n}: {e}"})
    return rows


def import_file(
    path: Path, rater: str, known_ids: set[str] | None = None, dry_run: bool = False
) -> dict[str, Any]:
    """Validate then merge labels from ``path`` into ``rater``. Nothing is written if any row is
    invalid. Existing labels for the same item are replaced, the old version kept in history."""
    check_rater(rater)
    rows = _read_import(path)
    parse_errors = [r["_parse_error"] for r in rows if "_parse_error" in r]
    rows = [r for r in rows if "_parse_error" not in r]
    errors, warnings = validate_rows(rows, known_ids)
    errors = parse_errors + errors
    report = {
        "rows": len(rows),
        "errors": errors,
        "warnings": warnings,
        "imported": 0,
        "dry_run": dry_run,
    }
    if errors or dry_run:
        return report
    cur = read(rater)
    dims, _ = rubric_dims()
    for r in rows:
        prev = cur.get(r["item_id"])
        history = list(prev.get("history", [])) if prev else []
        if prev:
            history.append({k: prev.get(k) for k in ("scores", "unsure", "notes", "timestamp")})
        ts = r.get("timestamp") or _now()
        cur[r["item_id"]] = {
            "item_id": r["item_id"],
            "rater": rater,
            "scores": {d: r["scores"].get(d) for d in dims},
            "unsure": bool(r.get("unsure", False)),
            "notes": r.get("notes", ""),
            "timestamp": ts,
            "created": prev.get("created", ts) if prev else ts,
            "history": history,
            "imported_from": path.name,
        }
    _write_all(rater, cur)
    report["imported"] = len(rows)
    return report


# ---------------------------------------------------------------------------- overlap + split
def _fixed_ids(name: str, build) -> dict[str, Any]:
    """Load ``name`` from the labels dir, or build and save it once. Never silently changed."""
    path = labels_dir() / name
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    from trustgate.config import write_json

    obj = build()
    write_json(path, obj)
    return obj


def overlap_ids(sample: list[dict[str, Any]], n: int | None = None, seed: int = 41) -> list[str]:
    """Items both raters label: ``n`` (default labeling.second_rater_n) from the labeling sample,
    stratified by category, seeded. Saved once to overlap_ids.json and reused afterwards."""
    from trustgate.profiles import stratified

    n = n or int(labeling_cfg().get("second_rater_n", 40))
    sample_ids = sorted(r["id"] for r in sample)

    def build() -> dict[str, Any]:
        rows = sorted(sample, key=lambda r: r["id"])
        picked = stratified(rows, n, seed=seed)
        return {
            "ids": [r["id"] for r in picked],
            "n": len(picked),
            "seed": seed,
            "stratified_by": "category",
            "drawn_from": f"labeling sample ({len(sample_ids)} items)",
            "created": _now(),
        }

    obj = _fixed_ids(OVERLAP_FILE, build)
    stray = [i for i in obj["ids"] if i not in set(sample_ids)]
    if stray:
        raise ValueError(
            f"{OVERLAP_FILE} lists items outside the labeling sample: {stray[:5]}. "
            "Delete the file only if no second-rater labels exist yet."
        )
    return list(obj["ids"])


def human_human_stats(
    a: str, b: str, ids: list[str] | None = None, n_boot: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Weighted kappa (quadratic) with bootstrap CI per dimension and overall, on the items both
    raters labeled (restricted to ``ids`` if given)."""
    from judge.metrics import bootstrap_ci, weighted_kappa

    la, lb = read_flat(a), read_flat(b)
    common = sorted(set(la) & set(lb) & (set(ids) if ids is not None else set(la)))
    dims, _ = rubric_dims()
    if not common:
        return {"status": "human-human agreement: not measured (no overlapping labels)", "n": 0}
    out: dict[str, Any] = {
        "raters": [a, b],
        "n": len(common),
        "metric": "quadratic-weighted Cohen's kappa, 95% percentile bootstrap CI",
        "n_boot": n_boot,
        "seed": seed,
        "by_dimension": {},
    }
    for d in [*dims, "overall"]:
        if d == "overall":  # mean of a rater's applicable dimensions, rounded to the 1-5 scale
            va = [_mean(la[i], dims) for i in common]
            vb = [_mean(lb[i], dims) for i in common]
        else:
            va = [la[i].get(d) for i in common]
            vb = [lb[i].get(d) for i in common]
        out["by_dimension"][d] = bootstrap_ci(weighted_kappa, va, vb, n_boot=n_boot, seed=seed)
    return out


def _mean(row: dict[str, Any], dims: list[str]) -> float | None:
    vals = [row[d] for d in dims if row.get(d) is not None]
    return sum(vals) / len(vals) if vals else None
