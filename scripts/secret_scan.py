"""Scan files (or the whole git history) for things that look like API keys. Prints only the
file, line and pattern name, never the matched text.

    python scripts/secret_scan.py                 # every tracked + staged file
    python scripts/secret_scan.py --history       # every commit's diff (git log -p --all)
    python scripts/secret_scan.py FILE [FILE ...] # given files (pre-commit passes these)

Exit 1 if anything is found.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "groq key (gsk_)": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "google key (AIza)": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "openai/anthropic-style key (sk-)": re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{20,}"),
    "aws access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "key assignment": re.compile(
        r"(?i)\b[A-Z0-9_]*(?:API_KEY|SECRET|TOKEN)\s*[=:]\s*['\"]?[A-Za-z0-9_\-]{24,}"
    ),
    "long hex": re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{40,}(?![0-9a-fA-F])"),
    "long base64": re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{48,}={0,2}(?![A-Za-z0-9+/])"),
}

# Long hex/base64 that is not a secret: cache keys, fingerprints, digests in tests and docs.
ALLOW_LINE = re.compile(
    r"sha256|fingerprint|digest|cache_key|hexdigest|commit|sha1|secret-scan: ok", re.IGNORECASE
)
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".npy", ".pdf", ".zip", ".lock"}
SKIP_NAMES = {"secret_scan.py", "test_secret_scan.py"}


# Known non-secrets, reviewed by hand: obvious placeholders in tests and the synthetic base64
# payloads of the obfuscation attacks (they decode to attack text, not credentials).
PLACEHOLDER = re.compile(r"FAKE|ABCDEFGH|XXXXXXXX|0123456789|PLACEHOLDER", re.IGNORECASE)
ALLOW_BASE64_IN = ("data/attacks/", "redteam/mutators", "tests/")


def scan_text(text: str, where: str) -> list[str]:
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        if "secret-scan: ok" in line:
            continue
        for name, pat in PATTERNS.items():
            m = pat.search(line)
            if not m:
                continue
            if name in ("long hex", "long base64") and (
                ALLOW_LINE.search(line)
                or any(a in where.replace(chr(92), "/") for a in ALLOW_BASE64_IN)
            ):
                continue
            if PLACEHOLDER.search(m.group(0)):
                continue
            hits.append(f"{where}:{n}: {name}")
    return hits


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [ROOT / p for p in out.splitlines() if p]


def scan_files(paths: list[Path]) -> list[str]:
    hits = []
    for p in paths:
        if p.suffix.lower() in SKIP_SUFFIXES or p.name in SKIP_NAMES or not p.is_file():
            continue
        if p.name == ".env":
            hits.append(f"{p}: .env must never be committed")
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        try:
            rel = p.relative_to(ROOT)
        except ValueError:
            rel = p
        hits += scan_text(text, str(rel))
    return hits


def scan_history() -> list[str]:
    out = subprocess.run(
        ["git", "log", "-p", "--all", "--no-color", "--format=commit %h"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    ).stdout
    hits, commit, fname = [], "?", "?"
    for line in out.splitlines():
        if line.startswith("commit "):
            commit = line.split()[1]
        elif line.startswith("+++ "):
            fname = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("+") and Path(fname).name not in SKIP_NAMES:
            if Path(fname).suffix.lower() in SKIP_SUFFIXES:
                continue
            for h in scan_text(line[1:], f"{commit}:{fname}"):
                hits.append(h.replace(":1:", ":", 1))
    return sorted(set(hits))


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--history":
        hits, what = scan_history(), "git history"
    elif argv:
        hits, what = scan_files([Path(a).resolve() for a in argv]), f"{len(argv)} file(s)"
    else:
        hits, what = scan_files(tracked_files()), "tracked + untracked (not ignored) files"
    if hits:
        print(f"secret scan: {len(hits)} possible secret(s) in {what} (matched text not shown):")
        for h in hits:
            print(f"  {h}")
        return 1
    print(f"secret scan: clean ({what})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
