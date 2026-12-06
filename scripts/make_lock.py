"""Write requirements.lock: exact versions of the dependency closure of TrustGate's core
dependencies plus the given extras (default: dev, dashboard), as installed in the running
interpreter, i.e. the versions the tests were run with.

Platform-specific dependencies keep their environment marker (e.g. ``; sys_platform == "win32"``)
so the lock installs on Linux CI as well. The ``embeddings`` extra (torch, faiss) is not locked:
CI and mock mode use the hashing embedder. Usage: python scripts/make_lock.py [extra ...]
"""

from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_VARS = ("sys_platform", "platform_system", "os_name", "platform_machine")


def project_requirements(extras: list[str]) -> list[Requirement]:
    import tomllib

    py = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    reqs = [Requirement(r) for r in py["dependencies"]]
    for e in extras:
        reqs += [Requirement(r) for r in py["optional-dependencies"][e]]
    return reqs


def platform_part(marker: Marker | None) -> str | None:
    if marker is None:
        return None
    text = str(marker)
    return text if any(v in text for v in PLATFORM_VARS) else None


def closure(roots: list[Requirement]) -> dict[str, tuple[str, str | None]]:
    """name -> (version, platform marker or None). Follows every requirement whose marker is true
    in this interpreter for the extras asked for; keeps platform markers so other OSes skip them."""
    out: dict[str, tuple[str, str | None]] = {}
    stack: list[tuple[str, frozenset[str], str | None]] = [
        (r.name, frozenset(r.extras), platform_part(r.marker))
        for r in roots
        if r.marker is None or r.marker.evaluate({"extra": ""})
    ]
    seen: set[tuple[str, frozenset[str], str | None]] = set()
    while stack:
        key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        raw_name, extras, mark = key
        name = canonicalize_name(raw_name)
        try:
            dist = metadata.distribution(raw_name)
        except metadata.PackageNotFoundError:
            print(f"warning: {raw_name} not installed; skipped", file=sys.stderr)
            continue
        prev = out.get(name)
        out[name] = (dist.version, None if (prev and prev[1] is None) or mark is None else mark)
        for r in dist.requires or []:
            sub = Requirement(r)
            if sub.marker is not None and not any(
                sub.marker.evaluate({"extra": e}) for e in (extras or {""})
            ):
                continue
            stack.append((sub.name, frozenset(sub.extras), platform_part(sub.marker) or mark))
    return out


def read_lock(path: Path) -> dict[str, tuple[str, Marker | None]]:
    out: dict[str, tuple[str, Marker | None]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        r = Requirement(line)
        ver = next(iter(r.specifier)).version
        out[canonicalize_name(r.name)] = (ver, r.marker)
    return out


def check(extras: list[str], lock_path: Path) -> list[str]:
    """Problems with the lock on THIS platform, after `pip install --no-deps -r requirements.lock`:
    every requirement reachable from TrustGate's core + extras whose marker is true here must be
    pinned in the lock (with a marker true here) and installed at that version."""
    lock = read_lock(lock_path)
    here = {n: v for n, (v, m) in lock.items() if m is None or m.evaluate({"extra": ""})}
    problems: list[str] = []
    stack = [(r, "pyproject.toml") for r in project_requirements(extras)]
    seen: set[tuple[str, frozenset[str]]] = set()
    while stack:
        req, parent = stack.pop()
        envs = [{"extra": e} for e in (extras if parent == "pyproject.toml" else [""])]
        if req.marker is not None and not any(req.marker.evaluate(e) for e in envs):
            continue
        name = canonicalize_name(req.name)
        if name == "trustgate":
            continue
        key = (name, frozenset(req.extras))
        if key in seen:
            continue
        seen.add(key)
        if name not in here:
            problems.append(
                f"{name} (needed by {parent}) is not pinned for this platform "
                f"({platform.system()}, sys_platform={sys.platform})"
            )
            continue
        try:
            dist = metadata.distribution(req.name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name}=={here[name]} is pinned but not installed")
            continue
        if dist.version != here[name]:
            problems.append(f"{name}: installed {dist.version}, lock pins {here[name]}")
        for sub in dist.requires or []:
            s = Requirement(sub)
            if s.marker is not None and not any(
                s.marker.evaluate({"extra": e}) for e in (req.extras or {""})
            ):
                continue
            stack.append((s, name))
    return problems


def main() -> int:
    args = sys.argv[1:]
    if args[:1] == ["--check"]:
        extras = args[1:] or ["dev", "dashboard"]
        problems = check(extras, ROOT / "requirements.lock")
        if problems:
            print("requirements.lock is incomplete for this platform:", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            print(
                "Regenerate the lock on this platform (see README, 'Regenerating the lock') and "
                "merge platform-marked lines, or add the missing pins with a marker such as "
                '`; sys_platform == "linux"`.',
                file=sys.stderr,
            )
            return 1
        print(f"requirements.lock: complete for {platform.system()} ({sys.platform})")
        return 0
    extras = args or ["dev", "dashboard"]
    pins = closure(project_requirements(extras))
    pins.pop("trustgate", None)
    lines = [
        "# requirements.lock: exact versions TrustGate was tested with.",
        f"# Python {platform.python_version()} ({platform.system()}); extras locked: {', '.join(extras)}.",
        "# Generated by `python scripts/make_lock.py`; install with",
        "#   python -m pip install -r requirements.lock && python -m pip install -e . --no-deps",
        "# The `embeddings` extra (sentence-transformers, faiss-cpu) is not locked: mock mode and CI",
        "# use the hashing embedder.",
    ]
    for name in sorted(pins):
        ver, mark = pins[name]
        lines.append(f"{name}=={ver}" + (f"; {mark}" if mark else ""))
    (ROOT / "requirements.lock").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"requirements.lock: {len(pins)} packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
