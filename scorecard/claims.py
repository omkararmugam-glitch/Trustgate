"""Traceable numbers for generated doc blocks, and ``verify-claims`` (H1).

Generators (scorecard/report.py) never format a result directly: they call ``Claims.v`` with a
results file and a JSON path. That reads the value at generation time, formats it, and records
{block, file, path, fmt, value, display}. ``write_manifest`` stores the records, the sha256 of
every source file and of every generated block in ``docs/claims.json`` (committed).

``verify`` checks, for every generated block:
  1. every number outside `code spans` is the display string of a recorded claim (no number
     typed by hand), apart from a short list of fixed methodological constants;
  2. the block text still has the sha256 recorded when it was generated (no hand edits);
  3. when the source file is present (locally; CI has no results/), the value at the recorded
     path, formatted again, equals the display string; a changed source file is reported.
Blocks with free text that may contain digits (attack transcripts) skip check 1 and rely on
2 and on regeneration from the source file.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from scorecard.views import NOT_MEASURED
from trustgate.config import REPO_ROOT

MANIFEST = REPO_ROOT / "docs" / "claims.json"

# (doc, block id, start marker, end marker, number-scan)
BLOCKS = (
    ("README.md", "readme", "<!-- RESULTS:START -->", "<!-- RESULTS:END -->", True),
    ("docs/FINDINGS.md", "findings", "<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->", True),
    (
        "docs/RESUME_AND_INTERVIEW.md",
        "resume",
        "<!-- RESUME:START -->",
        "<!-- RESUME:END -->",
        True,
    ),
    (
        "docs/JUDGE_MODEL_CARD.md",
        "modelcard",
        "<!-- MODELCARD:START -->",
        "<!-- MODELCARD:END -->",
        True,
    ),
    ("docs/THREAT_MODEL.md", "residual", "<!-- RESIDUAL:START -->", "<!-- RESIDUAL:END -->", False),
    (
        "docs/LIMITATIONS.md",
        "limitations",
        "<!-- JUDGES:START -->",
        "<!-- JUDGES:END -->",
        True,
    ),
)
# Fixed methodological constants that may appear in block prose (not results).
STATIC_NUMBERS = ("95%", "1-5", "±1", "50/50", "2,000")

FORMATS = {
    "pct": lambda v: f"{v:.1%}",
    "f2": lambda v: f"{v:.2f}",
    "f3": lambda v: f"{v:.3f}",
    "int": lambda v: str(int(v)),
    "text": lambda v: str(v),
}


# Generated documents whose numbers verify-claims does NOT check, and why. Listed in the
# command's output and in the README so nobody reads them as traced.
UNCOVERED = {
    "docs/JUDGE_ERROR_ANALYSIS.md": "regenerated whole by `judge errors`; quotes per-item text and "
    "scores, so its numbers have no JSON path in the manifest",
}


def sha(text: str | bytes) -> str:
    b = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(b).hexdigest()


def dig(obj: Any, path: list[Any]) -> Any:
    for p in path:
        if isinstance(obj, dict):
            obj = obj.get(p)
        elif isinstance(obj, list) and isinstance(p, int) and -len(obj) <= p < len(obj):
            obj = obj[p]
        else:
            return None
        if obj is None:
            return None
    return obj


class Claims:
    def __init__(self, rdir: Path, refuse_mock: bool = True) -> None:
        self.rdir = rdir
        self.refuse_mock = refuse_mock
        self.block = ""
        self.items: list[dict[str, Any]] = []
        self._cache: dict[str, Any] = {}
        self.sources: dict[str, str] = {}

    def load(self, file: str) -> Any:
        if file not in self._cache:
            p = self.rdir / file
            try:
                raw = p.read_bytes()
                data = json.loads(raw.decode("utf-8"))
            except (OSError, ValueError):
                data = None
            if data is not None:
                if (
                    self.refuse_mock
                    and isinstance(data, dict)
                    and (data.get("meta") or {}).get("mode") == "mock"
                ):
                    raise RuntimeError(f"{p} is a mock result; refusing to publish it.")
                self.sources[file] = sha(raw)
            self._cache[file] = data
        return self._cache[file]

    def raw(self, file: str, path: list[Any]) -> Any:
        return dig(self.load(file), path)

    def v(self, file: str, path: list[Any], fmt: str = "f2") -> str:
        val = self.raw(file, path)
        if val is None or (isinstance(val, float) and val != val):
            return NOT_MEASURED
        display = FORMATS[fmt](val)
        self.items.append(
            {
                "block": self.block,
                "file": file,
                "path": path,
                "fmt": fmt,
                "value": val,
                "display": display,
            }
        )
        return display

    def ci(self, file: str, base: list[Any], fmt: str = "f2", est: str | None = None) -> str:
        """'est [lo, hi]' from a block holding estimate|rate|value, ci_low, ci_high."""
        blk = self.raw(file, base)
        if not isinstance(blk, dict):
            return NOT_MEASURED
        key = est or next(
            (k for k in ("estimate", "rate", "value") if blk.get(k) is not None), None
        )
        if key is None:
            return NOT_MEASURED
        e = self.v(file, [*base, key], fmt)
        if blk.get("ci_low") is None or blk.get("ci_high") is None:
            return e
        return (
            f"{e} [{self.v(file, [*base, 'ci_low'], fmt)}, {self.v(file, [*base, 'ci_high'], fmt)}]"
        )


# ---------------------------------------------------------------------------- blocks in docs
def block_body(text: str, start: str, end: str) -> str | None:
    a, b = text.find(start), text.find(end)
    if a < 0 or b < a:
        return None
    return text[a + len(start) : b].strip("\n")


def replace_block(text: str, start: str, end: str, body: str) -> str:
    a, b = text.find(start), text.find(end)
    if a < 0 or b < a:
        raise ValueError(f"markers {start} / {end} not found")
    return text[: a + len(start)] + "\n" + body.strip("\n") + "\n" + text[b:]


def write_manifest(claims: Claims, written: dict[str, str], path: Path | None = None) -> Path:
    from trustgate.config import run_metadata
    from trustgate.safe_io import atomic_write_text

    meta = run_metadata(check="claims manifest")
    path = path or MANIFEST
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    blocks = {k: v for k, v in (old.get("blocks") or {}).items() if k not in written}
    blocks.update({bid: {"sha256": sha(body)} for bid, body in written.items()})
    items = [i for i in old.get("claims", []) if i["block"] not in written] + claims.items
    obj = {
        "generated_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": meta.get("git_commit"),
        # the folder the numbers were read from (a profile's subfolder, e.g. results/lean/);
        # verify-claims reads the same folder
        "results_dir": _rel_dir(claims.rdir),
        "sources": {**(old.get("sources") or {}), **claims.sources},
        "blocks": blocks,
        "claims": items,
    }
    atomic_write_text(path, json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")
    return path


# ---------------------------------------------------------------------------- verify
_CODE = re.compile(r"`[^`\n]*`")
_NUM = re.compile(r"\d[\d,.]*%?")


def _strip(body: str, displays: list[str]) -> str:
    s = _CODE.sub(" ", body)
    s = re.sub(r"<(img|source|picture)[^>]*>", " ", s)  # image file names
    # Fixed wording first: a short traced display (e.g. "0") must not split "50/50" first.
    for c in STATIC_NUMBERS:
        s = s.replace(c, " ")
    for d in sorted(set(displays), key=len, reverse=True):
        s = s.replace(d, " ")
    return s


def _rel_dir(rdir: Path) -> str:
    try:
        return rdir.resolve().relative_to(REPO_ROOT.resolve()).as_posix().rstrip("/") + "/"
    except ValueError:
        return str(rdir)


def verify(
    rdir: Path | None = None, root: Path = REPO_ROOT, manifest: Path | None = None
) -> dict[str, Any]:
    """``rdir`` None: the folder the manifest was generated from (default results/)."""
    manifest = manifest or (root / "docs" / "claims.json")
    man = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    if rdir is None:
        rdir = root / (man.get("results_dir") or "results/")
    claims = man.get("claims", [])
    problems: list[str] = []
    notes: list[str] = []
    n_checked_src = n_absent = 0
    for doc, bid, start, end, scan in BLOCKS:
        path = root / doc
        if not path.exists():
            problems.append(f"{doc}: file missing")
            continue
        body = block_body(path.read_text(encoding="utf-8"), start, end)
        if body is None:
            problems.append(f"{doc}: markers {start} ... {end} missing")
            continue
        rec = (man.get("blocks") or {}).get(bid)
        if rec and rec.get("sha256") != sha(body):
            problems.append(
                f"{doc} [{bid}]: block text differs from the generated one (hand edit?)"
            )
        if scan:
            left = _NUM.findall(_strip(body, [c["display"] for c in claims if c["block"] == bid]))
            left = [x for x in left if x.strip(".,")]
            if left:
                problems.append(
                    f"{doc} [{bid}]: numbers not traceable to results: {sorted(set(left))[:12]}"
                )
        elif not rec and _NUM.search(_CODE.sub(" ", body)):
            problems.append(
                f"{doc} [{bid}]: block has numbers but no manifest record; run "
                "`python -m trustgate report --readme`"
            )
        if bid == "residual" and (rdir / "redteam_residual_risk.json").exists():
            from redteam.analysis import residual_block

            risk = json.loads((rdir / "redteam_residual_risk.json").read_text(encoding="utf-8"))
            if (risk.get("meta") or {}).get("mode") != "mock":
                n_checked_src += 1
                if residual_block(risk).strip("\n") != body:
                    problems.append(
                        f"{doc} [residual]: differs from what results/redteam_residual_risk.json "
                        "gives; run `python -m trustgate report --readme`"
                    )
    # 3. source values
    cache: dict[str, Any] = {}
    for c in claims:
        f = rdir / c["file"]
        if not f.exists():
            n_absent += 1
            continue
        if c["file"] not in cache:
            raw = f.read_bytes()
            cache[c["file"]] = (json.loads(raw.decode("utf-8")), sha(raw))
            if (man.get("sources") or {}).get(c["file"]) != cache[c["file"]][1]:
                notes.append(f"{c['file']} changed since the docs were generated")
        data = cache[c["file"]][0]
        val = dig(data, c["path"])
        now = NOT_MEASURED if val is None else FORMATS[c["fmt"]](val)
        n_checked_src += 1
        if now != c["display"]:
            problems.append(
                f"[{c['block']}] {c['file']}:{'/'.join(map(str, c['path']))} is {now}, "
                f"docs say {c['display']}"
            )
    if claims and n_absent == len(claims):
        notes.append(
            "results/ not present here (e.g. CI): checked block text against the manifest only"
        )
    if not claims:
        notes.append("no generated results yet: checked that blocks contain no untraced numbers")
    stale = [n for n in notes if "changed since" in n]
    if stale:
        notes.append("rerun `python -m trustgate report --readme --resume` to refresh the docs")
    return {
        "results_dir": _rel_dir(rdir),
        "ok": not problems,
        "problems": problems,
        "notes": notes,
        "n_claims": len(claims),
        "n_checked_against_source": n_checked_src,
        "n_source_absent": n_absent,
    }


def render(r: dict[str, Any]) -> str:
    lines = [
        f"verify-claims: {'OK' if r['ok'] else 'FAILED'}: {r['n_claims']} recorded claims, "
        f"{r['n_checked_against_source']} re-read from {r.get('results_dir', 'results/')}, {r['n_source_absent']} with source absent"
    ]
    lines += [f"  PROBLEM: {p}" for p in r["problems"]]
    lines += [f"  note: {n}" for n in r["notes"]]
    lines += [f"  not covered: {d} ({why})" for d, why in UNCOVERED.items()]
    return "\n".join(lines)
