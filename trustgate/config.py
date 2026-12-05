"""Paths, YAML config loading, run mode (mock vs real) and run metadata."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
NEWLINE = chr(10)
CACHE_DIR = REPO_ROOT / ".cache"

try:  # load .env if present; never required
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover
    pass


def load_yaml(name: str | Path) -> dict[str, Any]:
    """Load a YAML file. Bare names resolve inside ``configs/``."""
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = CONFIG_DIR / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def is_mock() -> bool:
    """True when deterministic offline mock mode is active (env TRUSTGATE_MOCK)."""
    return os.environ.get("TRUSTGATE_MOCK", "0").strip().lower() in {"1", "true", "yes"}


def set_mock(flag: bool) -> None:
    os.environ["TRUSTGATE_MOCK"] = "1" if flag else "0"


def mode() -> str:
    return "mock" if is_mock() else "real"


def results_dir(mock: bool | None = None) -> Path:
    """Where outputs go. Mock outputs are segregated so they can never be quoted as results;
    a profile with ``results_subdir`` (configs/profiles.yaml) gets its own folder below that."""
    from trustgate.profiles import results_subdir

    override = os.environ.get("TRUSTGATE_RESULTS_DIR")
    if override:  # a snapshot or CI fixture, used as is (no mock/profile subfolders)
        path = Path(override)
        if not path.is_absolute():
            path = REPO_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path
    mock = is_mock() if mock is None else mock
    path = RESULTS_DIR / "mock" if mock else RESULTS_DIR
    sub = results_subdir()
    if sub:
        path = path / sub
    path.mkdir(parents=True, exist_ok=True)
    return path


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # pragma: no cover
        return "unknown"


def _profile_name() -> str:
    from trustgate.profiles import active_name

    return active_name()


def config_hashes() -> dict[str, str]:
    """Short sha256 of every file that shapes a run: configs, rubric, prompts, eval set, attacks."""
    import hashlib

    files = sorted(CONFIG_DIR.glob("*.yaml"))
    for sub in ("judge/prompts", "target_app/prompts"):
        files += sorted((REPO_ROOT / sub).glob("*.txt"))
    files += sorted((DATA_DIR / "eval").glob("*.jsonl")) + sorted(
        (DATA_DIR / "attacks").glob("*.yaml")
    )
    out = {}
    for f in files:
        try:
            out[f.relative_to(REPO_ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()[
                :12
            ]
        except OSError:
            continue
    return out


def role_models() -> dict[str, str]:
    """role -> provider/model for the active provider (env overrides included)."""
    try:
        cfg = load_yaml("models.yaml")
        provider = os.environ.get("TRUSTGATE_PROVIDER") or cfg.get("provider")
        roles = (cfg.get("providers", {}).get(provider) or {}).get("roles", {})
        out = {}
        for role, s in roles.items():
            model = os.environ.get(f"TRUSTGATE_MODEL_{role.upper()}") or s.get("model")
            out[role] = f"{s.get('provider', provider)}/{model}"
        return out
    except Exception:  # noqa: BLE001 - provenance must never stop a run
        return {}


def run_metadata(**extra: Any) -> dict[str, Any]:
    """Stamp every saved result with provenance so numbers can be traced to a run: mode, time,
    git commit, provider, profile, role -> model, and hashes of every config/prompt/data file.
    Seeds are passed in ``extra`` by the code that uses them."""
    return {
        "mode": mode(),
        "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "provider": os.environ.get("TRUSTGATE_PROVIDER")
        or load_yaml("models.yaml").get("provider"),
        "profile": _profile_name(),
        "models": role_models(),
        "config_hashes": config_hashes(),
        **extra,
    }


def write_json(path: Path, obj: Any) -> Path:
    """Atomic, retried write (see safe_io); raises only if the file stays locked."""
    from trustgate.safe_io import atomic_write_text

    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))
    return path


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Atomic, retried write (see safe_io); raises only if the file stays locked."""
    from trustgate.safe_io import atomic_write_text

    atomic_write_text(
        path, "".join(json.dumps(r, ensure_ascii=False, default=str) + NEWLINE for r in rows)
    )
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
