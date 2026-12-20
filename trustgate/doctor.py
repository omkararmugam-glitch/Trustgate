"""`trustgate doctor`: offline preflight checks before a run.

Checks the Python version, the installed packages against ``requirements.lock``, the API keys
the active profile's roles need (present or not; values are never read out), the data files
and that the results folder is writable. Makes no API call and writes nothing outside a
temporary file in the results folder.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from trustgate.config import DATA_DIR, REPO_ROOT, is_mock, results_dir

OK, WARN, FAIL, INFO = "OK", "WARN", "FAIL", "INFO"
# Imports every run needs; a missing one is a FAIL. Other lock differences are warnings.
CORE_MODULES = ("numpy", "scipy", "sklearn", "pandas", "matplotlib", "yaml", "httpx", "typer")
TESTED_PYTHONS = {(3, 12), (3, 13)}


@dataclass
class Check:
    name: str
    status: str
    detail: str


def check_python(version: tuple[int, int] | None = None) -> Check:
    v = version or (sys.version_info.major, sys.version_info.minor)
    label = f"Python {v[0]}.{v[1]}"
    if v in TESTED_PYTHONS:
        return Check("python", OK, label)
    if v >= (3, 11):
        return Check("python", WARN, f"{label}: supported, but CI tests only 3.12 and 3.13")
    return Check("python", FAIL, f"{label}: TrustGate needs Python 3.11 or newer (3.12 tested)")


def lock_pins(lock_path: Path) -> dict[str, str]:
    """Package -> pinned version, for the lock lines whose marker is true on this platform."""
    pins: dict[str, str] = {}
    for line in lock_path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        spec = next(iter(req.specifier), None)
        if spec is not None and spec.operator == "==":
            pins[canonicalize_name(req.name)] = spec.version
    return pins


def check_packages(lock_path: Path | None = None) -> Check:
    lock_path = lock_path or REPO_ROOT / "requirements.lock"
    if not lock_path.exists():
        return Check("packages", WARN, f"{lock_path.name} not found")
    missing: list[str] = []
    differ: list[str] = []
    for name, want in sorted(lock_pins(lock_path).items()):
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if have != want:
            differ.append(f"{name} {have} (lock {want})")
    fix = "run: python -m pip install -r requirements.lock"
    absent_core = [m for m in CORE_MODULES if importlib.util.find_spec(m) is None]
    if absent_core:
        return Check("packages", FAIL, f"not installed: {', '.join(absent_core)}; {fix}")
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        return Check(
            "packages",
            WARN,
            f"{len(missing)} locked package(s) not installed: {shown} (fine for a hosted "
            f"dashboard installed from requirements.txt); for the exact pins {fix}",
        )
    if differ:
        shown = ", ".join(differ[:3]) + (" ..." if len(differ) > 3 else "")
        return Check("packages", WARN, f"{len(differ)} differ from the lock: {shown}; {fix}")
    return Check("packages", OK, "installed versions match requirements.lock")


def check_keys(config: dict[str, Any] | None = None, mock: bool | None = None) -> list[Check]:
    """One check per provider the active profile's roles use: is its key env var set?"""
    from trustgate.llm_client import KEY_ENV, LLMClient, LLMError

    mock = is_mock() if mock is None else mock
    try:
        client = LLMClient(mock=True, config=config)
        providers = sorted(
            {client.role_settings(r)["provider"] for r in client.pcfg.get("roles", {})}
        )
    except (LLMError, KeyError) as e:
        return [Check("config", FAIL, f"configs/models.yaml: {e}")]
    out = [Check("profile", INFO, f"provider {client.provider}, mode {'mock' if mock else 'real'}")]
    for name in providers:
        cfg = client.provider_cfg(name)
        env = cfg.get("api_key_env") or KEY_ENV.get(cfg.get("kind", name), "")
        if not env:
            out.append(Check(f"key:{name}", WARN, "no api_key_env configured"))
        elif os.environ.get(env):
            out.append(Check(f"key:{name}", OK, f"{env} is set"))
        elif mock:
            out.append(Check(f"key:{name}", INFO, f"{env} not set (not needed in mock mode)"))
        else:
            out.append(Check(f"key:{name}", FAIL, f"{env} not set: add it to .env"))
    return out


def check_target() -> Check:
    """Which chatbot is under test; for an external one, its URL and the env vars it needs."""
    from target_app.external import env_refs, target_cfg

    cfg = target_cfg()
    if cfg["kind"] == "builtin":
        return Check("target", OK, "built-in Northwind Bank assistant")
    if cfg["kind"] != "http":
        return Check("target", FAIL, f"configs/target.yaml: unknown kind '{cfg['kind']}'")
    url = (cfg.get("http") or {}).get("url")
    if not url:
        return Check("target", FAIL, "configs/target.yaml: http.url is required")
    unset = [v for v in env_refs(cfg) if not os.environ.get(v)]
    if unset:
        return Check("target", FAIL, f"external chatbot {url}: {', '.join(unset)} not set")
    return Check("target", OK, f"external chatbot {url}")


def check_embeddings(mock: bool | None = None) -> Check:
    """Real runs embed the documents with sentence-transformers unless told otherwise."""
    import importlib.util

    from trustgate.config import load_yaml

    mock = is_mock() if mock is None else mock
    backend = os.environ.get("TRUSTGATE_EMBEDDINGS") or (
        "hashing" if mock else load_yaml("app.yaml")["embeddings"]["backend"]
    )
    if backend == "hashing":
        return Check("embeddings", OK if mock else WARN, "hashing (offline fallback)")
    if importlib.util.find_spec("sentence_transformers") is None:
        return Check(
            "embeddings",
            FAIL,
            'sentence-transformers not installed: python -m pip install -e ".[embeddings]"',
        )
    return Check("embeddings", OK, f"{backend}")


def check_data(data_dir: Path | None = None) -> Check:
    data_dir = data_dir or DATA_DIR
    needed = ["docs", "eval", "attacks", "customers.json", "benign_lookalikes.yaml"]
    missing = [n for n in needed if not (data_dir / n).exists()]
    if missing:
        return Check("data", FAIL, f"missing under data/: {', '.join(missing)}")
    n_docs = len(list((data_dir / "docs").glob("*.md")))
    return Check("data", OK, f"{n_docs} policy docs, eval set and attack library present")


def check_results_dir(path: Path | None = None) -> Check:
    path = path or results_dir()
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path, prefix=".doctor-", delete=True):
            pass
    except OSError as e:
        return Check("results", FAIL, f"{path} is not writable: {e}")
    return Check(
        "results",
        OK,
        f"{path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path} is writable",
    )


def run_all() -> list[Check]:
    return [
        check_python(),
        check_packages(),
        *check_keys(),
        check_target(),
        check_embeddings(),
        check_data(),
        check_results_dir(),
    ]


def render(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = [f"  {c.status:4s}  {c.name:{width}s}  {c.detail}" for c in checks]
    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    verdict = (
        f"{n_fail} problem(s) to fix before a run"
        if n_fail
        else "ready" + (f" ({n_warn} warning(s))" if n_warn else "")
    )
    return "\n".join(["TrustGate doctor", *lines, f"Result: {verdict}"])
