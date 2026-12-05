"""Crash-safe file writes for Windows and synced folders (OneDrive, Dropbox, antivirus).

On Windows, ``os.replace`` fails with ``PermissionError`` ([WinError 5] Access is denied) while
another process (a sync client, an indexer, a reader in another thread) has the target open.
These locks are short, so every write here goes to a unique temp file and the replace is
retried with jittered backoff. Appends to logs are serialised by a per-file lock and retried.

``strict=True`` (results files): after the last try the error is raised, because silently
losing a result is worse than stopping. ``strict=False`` (quota state, LLM cache, usage log):
a warning is logged and ``False`` returned; the caller keeps its data in memory and the next
write tries again.
"""

from __future__ import annotations

import contextlib
import logging
import os
import random
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger("trustgate.io")

TRIES = 10
BASE_DELAY_S = 0.05
MAX_DELAY_S = 0.5
RETRY_ERRORS = (PermissionError, OSError)

_sleep: Callable[[float], None] = time.sleep  # tests patch this
_replace: Callable[[str | os.PathLike, str | os.PathLike], None] = os.replace  # and this

_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def path_lock(path: Path) -> threading.Lock:
    """One lock per file per process."""
    key = os.path.normcase(str(Path(path).resolve()))
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.Lock())


def backoff(attempt: int) -> float:
    """Delay before retry ``attempt`` (1-based): 50 ms doubling to 500 ms, with jitter."""
    return min(MAX_DELAY_S, BASE_DELAY_S * 2 ** (attempt - 1)) * random.uniform(0.5, 1.0) + 0.025


def _retry(action: Callable[[], None], what: str, path: Path, tries: int) -> Exception | None:
    """Run ``action`` up to ``tries`` times; returns the last error, or None on success."""
    last: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            action()
            if attempt > 1:
                log.info("%s %s succeeded on try %d", what, path, attempt)
            return None
        except RETRY_ERRORS as e:
            last = e
            if attempt < tries:
                _sleep(max(BASE_DELAY_S, backoff(attempt)))
    return last


def atomic_write_text(
    path: Path | str,
    text: str,
    *,
    strict: bool = True,
    tries: int = TRIES,
    newline: str | None = None,
    warn: bool = True,
) -> bool:
    """Write ``text`` to ``path`` atomically (temp file + replace, retried). True on success."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")

    def write_tmp() -> None:
        with open(tmp, "w", encoding="utf-8", newline=newline) as fh:
            fh.write(text)

    err = _retry(write_tmp, "write", tmp, tries)
    if err is None:
        err = _retry(lambda: _replace(tmp, path), "replace", path, tries)
    if err is None:
        return True
    with contextlib.suppress(OSError):
        tmp.unlink(missing_ok=True)
    if strict:
        raise err
    if warn:
        log.warning(
            "could not write %s after %d tries (%s); keeping data in memory, will retry on "
            "the next update. If the repo is in OneDrive or another synced folder, move it.",
            path,
            tries,
            err,
        )
    return False


def append_text(path: Path | str, text: str, *, strict: bool = False, tries: int = TRIES) -> bool:
    """Append ``text`` to ``path`` under a per-file lock, retrying while the file is locked."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def append() -> None:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(text)

    with path_lock(path):
        err = _retry(append, "append", path, tries)
    if err is None:
        return True
    if strict:
        raise err
    log.warning("could not append to %s after %d tries (%s); line dropped.", path, tries, err)
    return False


def synced_folder_warning(path: Path | str) -> str | None:
    """A warning if ``path`` is inside a OneDrive folder (sync can lock files mid-write)."""
    if "onedrive" in str(path).lower():
        return (
            f"warning: the repo is inside a OneDrive folder ({path}). OneDrive sync can lock "
            "files while TrustGate writes them (cache, quota state, results); writes are retried, "
            "but a non-synced folder (e.g. C:\\dev\\trustgate) is recommended for long runs."
        )
    return None
