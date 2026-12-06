"""requirements.lock completeness check (scripts/make_lock.py --check). Offline."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_lock", ROOT / "scripts" / "make_lock.py")
assert _spec and _spec.loader
ML = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ML)


def test_lock_marker_for_other_platform_is_not_counted_here(tmp_path):
    lock = tmp_path / "requirements.lock"
    lock.write_text('# c\nfoo==1.0; sys_platform == "nonexistent-os"\nbar==2.0\n', encoding="utf-8")
    pins = ML.read_lock(lock)
    assert pins["bar"][0] == "2.0" and pins["foo"][1] is not None


def test_missing_pin_is_reported_clearly(tmp_path):
    lines = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if not ln.startswith("typer==")]
    assert len(kept) == len(lines) - 1
    lock = tmp_path / "requirements.lock"
    lock.write_text("\n".join(kept) + "\n", encoding="utf-8")
    problems = ML.check(["dev", "dashboard"], lock)
    assert any(p.startswith("typer ") and "not pinned for this platform" in p for p in problems)
