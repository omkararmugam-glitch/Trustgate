"""Save and restore a run's progress as one zip file.

A hosted dashboard (Streamlit Community Cloud) loses its disk on every restart, and a free-quota
run takes days. The bundle holds everything a run needs to resume or to be published:

- ``results/`` (except ``results/mock/``): pipeline outputs, scorecard, gate
- ``.cache/llm/``, ``.cache/usage.jsonl``, ``.cache/quota_state.json``: every model answer
  already paid for, the usage log and today's quota counters, so a restored run resumes
  without repeating a single call
- ``data/labels/*.jsonl|json``: the human labels and the fixed labeling split

It never holds ``.env``, Streamlit secrets or anything else: restore accepts only paths under
those same prefixes, refuses absolute paths, ``..`` and links, and caps the unpacked size.

CLI: ``trustgate backup [-o file.zip]`` and ``trustgate restore file.zip``; dashboard: the
Run page's "Save / restore progress" panel.
"""

from __future__ import annotations

import io
import stat
import zipfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from trustgate.config import REPO_ROOT

MANIFEST = "TRUSTGATE_BUNDLE.txt"
MAX_UNPACKED = 2 * 1024**3  # 2 GiB: far above a real run, small enough to stop a zip bomb

# (prefix, allowed file suffixes or None for any)
_INCLUDE: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    ("results/", None),
    (".cache/llm/", (".json",)),
    (".cache/usage.jsonl", None),
    (".cache/quota_state.json", None),
    ("data/labels/", (".jsonl", ".json")),
)
_EXCLUDE = ("results/mock/", "data/labels/backups/")


def allowed(rel: str) -> bool:
    """Is ``rel`` (a POSIX path relative to the repo root) part of a bundle?"""
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not p.parts or rel.endswith("/"):
        return False
    if any(rel.startswith(x) for x in _EXCLUDE):
        return False
    for prefix, suffixes in _INCLUDE:
        hit = rel.startswith(prefix) if prefix.endswith("/") else rel == prefix
        if hit:
            return suffixes is None or rel.endswith(suffixes)
    return False


def files(root: Path = REPO_ROOT) -> list[Path]:
    out: list[Path] = []
    for prefix, _ in _INCLUDE:
        base = root / prefix
        cands = [base] if base.is_file() else (sorted(base.rglob("*")) if base.is_dir() else [])
        for f in cands:
            if f.is_file() and not f.is_symlink() and allowed(f.relative_to(root).as_posix()):
                out.append(f)
    return out


def make_bundle(root: Path = REPO_ROOT) -> bytes:
    """The bundle as zip bytes (for a download button or a file)."""
    buf = io.BytesIO()
    fs = files(root)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(
            MANIFEST,
            f"TrustGate progress bundle\ncreated {datetime.now(UTC).isoformat(timespec='seconds')}\n"
            f"files {len(fs)}\nRestore: python -m trustgate restore <this file>, or the "
            "dashboard's Run page.\n",
        )
        for f in fs:
            z.write(f, f.relative_to(root).as_posix())
    return buf.getvalue()


def summary(root: Path = REPO_ROOT) -> dict[str, int]:
    """Counts of what a bundle would hold, by area."""
    out = {"results": 0, "llm_cache": 0, "labels": 0, "other": 0}
    for f in files(root):
        rel = f.relative_to(root).as_posix()
        key = (
            "results"
            if rel.startswith("results/")
            else "llm_cache"
            if rel.startswith(".cache/llm/")
            else "labels"
            if rel.startswith("data/labels/")
            else "other"
        )
        out[key] += 1
    return out


def restore_bundle(data: bytes | Path, root: Path = REPO_ROOT) -> dict[str, int]:
    """Unpack a bundle into ``root``. Files already there are overwritten, except that a label
    file is merged per item (the newer timestamp wins) so labels made since the backup survive.
    Raises ValueError on a file that is not a TrustGate bundle."""
    try:
        return _restore(data, root)
    except zipfile.BadZipFile as e:
        raise ValueError(f"not a zip file: {e}") from None


def _restore(data: bytes | Path, root: Path) -> dict[str, int]:
    src = io.BytesIO(data) if isinstance(data, bytes) else open(data, "rb")  # noqa: SIM115
    written = skipped = 0
    with src, zipfile.ZipFile(src) as z:
        infos = z.infolist()
        if MANIFEST not in {i.filename for i in infos}:
            raise ValueError("not a TrustGate progress bundle (no manifest inside)")
        if sum(i.file_size for i in infos) > MAX_UNPACKED:
            raise ValueError("bundle too large to unpack")
        for i in infos:
            name = i.filename
            is_link = stat.S_ISLNK(i.external_attr >> 16)
            if name == MANIFEST or i.is_dir():
                continue
            if is_link or not allowed(name):
                skipped += 1
                continue
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            body = z.read(i)
            if name.startswith("data/labels/") and name.endswith(".jsonl") and dest.exists():
                body = _merge_labels(dest.read_bytes(), body)
            tmp = dest.with_name(dest.name + ".restore-tmp")
            tmp.write_bytes(body)
            tmp.replace(dest)
            written += 1
    return {"written": written, "skipped": skipped}


def _merge_labels(old: bytes, new: bytes) -> bytes:
    import json

    rows: dict[str, dict] = {}
    for blob in (old, new):
        for line in blob.decode("utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(r.get("item_id"))
            if key not in rows or str(r.get("timestamp", "")) >= str(
                rows[key].get("timestamp", "")
            ):
                rows[key] = r
    return ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows.values()) + "\n").encode()
