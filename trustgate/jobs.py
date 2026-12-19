"""Background jobs for the dashboard's Run page.

A job is a list of ``trustgate`` commands run one after another in a detached process, so a
run keeps going when the browser tab closes or Streamlit reruns the page. Each job has a slot
(``run`` for pipeline steps, ``label`` for the labeling app); one job per slot at a time. The
slot's state lives in ``.cache/jobs/<slot>.json`` and its output in ``.cache/jobs/<slot>.log``.

The runner is this module: ``python -m trustgate.jobs <state file>``. It runs each command,
stops at the first non-zero exit and writes the exit code back to the state file.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

from trustgate.config import CACHE_DIR, REPO_ROOT

JOBS_DIR = CACHE_DIR / "jobs"

# Exit codes the CLI documents, in words for the page.
EXIT_MEANING = {
    0: "finished",
    1: "failed (or the gate said FAIL)",
    3: "results missing: run the earlier steps first",
    75: "daily quota reached: start the same step again tomorrow, it resumes from the cache",
    -1: "stopped",
}


def _paths(slot: str, jobs_dir: Path | None = None) -> tuple[Path, Path]:
    d = jobs_dir or JOBS_DIR
    return d / f"{slot}.json", d / f"{slot}.log"


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _read(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":  # os.kill(pid, 0) would terminate the process on Windows
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def status(slot: str, jobs_dir: Path | None = None) -> dict[str, Any] | None:
    """The slot's last job, with ``running`` (bool) and ``outcome`` (words) filled in."""
    state_path, _ = _paths(slot, jobs_dir)
    state = _read(state_path)
    if state is None:
        return None
    rc = state.get("returncode")
    state["running"] = rc is None and pid_alive(state.get("pid"))
    if rc is None and not state["running"]:
        state["outcome"] = "ended without reporting (process killed?)"
    elif rc is not None:
        state["outcome"] = EXIT_MEANING.get(rc, f"exit code {rc}")
    else:
        state["outcome"] = "running"
    return state


def log_tail(slot: str, lines: int = 200, jobs_dir: Path | None = None) -> str:
    _, log_path = _paths(slot, jobs_dir)
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def start(
    slot: str,
    title: str,
    commands: list[list[str]],
    env: dict[str, str] | None = None,
    jobs_dir: Path | None = None,
) -> dict[str, Any]:
    """Start ``commands`` (each the arguments after ``python -m trustgate``) in the background.
    ``env`` is added to this process's environment for the job only (e.g. an API key typed in
    the page); it is never written to disk. Raises RuntimeError if the slot is busy."""
    cur = status(slot, jobs_dir)
    if cur and cur["running"]:
        raise RuntimeError(f"'{cur['title']}' is still running; stop it first")
    state_path, log_path = _paths(slot, jobs_dir)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "slot": slot,
        "title": title,
        "commands": commands,
        "started": _now(),
        "finished": None,
        "returncode": None,
        "step": 0,
        "pid": None,
    }
    _write(state_path, state)
    log = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 - handed to the child
    kwargs: dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x00000200 | 0x08000000  # NEW_PROCESS_GROUP | NO_WINDOW
    else:
        kwargs["start_new_session"] = True
    child_env = {**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1", "TRUSTGATE_PROGRESS": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "trustgate.jobs", str(state_path)],
        cwd=REPO_ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=child_env,
        **kwargs,
    )
    log.close()
    state["pid"] = proc.pid
    _write(state_path, state)
    return state


def stop(slot: str, jobs_dir: Path | None = None) -> bool:
    """Stop the slot's running job and every command it started. True if one was running."""
    state_path, log_path = _paths(slot, jobs_dir)
    cur = status(slot, jobs_dir)
    if not cur or not cur["running"]:
        return False
    pid = int(cur["pid"])
    if sys.platform == "win32":
        subprocess.call(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(pid, signal.SIGTERM)
    state = _read(state_path) or cur
    state.update(returncode=-1, finished=_now())
    _write(state_path, state)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write("\n[stopped from the dashboard]\n")
    return True


def _run(state_path: Path) -> int:
    """Runner body: run each command, stop at the first failure, record the exit code."""
    state = _read(state_path) or {}
    rc = 0
    for i, args in enumerate(state.get("commands", [])):
        state["step"] = i + 1
        _write(state_path, state)
        print(f"$ trustgate {' '.join(args)}", flush=True)
        rc = subprocess.call([sys.executable, "-m", "trustgate", *args], cwd=REPO_ROOT)
        print(f"[exit {rc}]", flush=True)
        if rc != 0:
            break
    latest = _read(state_path) or state
    if latest.get("returncode") is None:  # not already marked stopped
        latest.update(returncode=rc, finished=_now())
        _write(state_path, latest)
    return rc


if __name__ == "__main__":
    sys.exit(_run(Path(sys.argv[1])))
