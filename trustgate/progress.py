"""Live progress for long phases, and ``python -m trustgate status``.

A ``Progress`` tracker counts finished items for one stage (e.g. "judge: labeling sample"),
reads the usage log that ``LLMClient`` already appends to (``.cache/usage.jsonl``) for
calls/min, tokens/min and cache hit rate, and reads ``.cache/quota_state.json`` for daily quota
used/remaining. It prints one line to stderr every few seconds and writes the same numbers to
``.cache/progress.json`` so ``status`` (a separate process) can show them.

Nothing here makes an API call or touches anything that feeds an LLM cache key. Every file read
tolerates a concurrent writer (partial last line, missing file, OneDrive lock).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from trustgate.config import CACHE_DIR, RESULTS_DIR

PROGRESS_FILE = CACHE_DIR / "progress.json"
USAGE_FILE = CACHE_DIR / "usage.jsonl"
QUOTA_FILE = CACHE_DIR / "quota_state.json"
STALE_AFTER_S = 15 * 60


def progress_path() -> Path:
    """Mock runs report to their own file, so ``status`` never shows a mock run as the real one."""
    from trustgate.config import is_mock

    return CACHE_DIR / (
        "progress.mock.json" if is_mock() else "progress.json"
    )  # no update for this long: the run is probably not running


def _quiet() -> bool:
    return os.environ.get("TRUSTGATE_PROGRESS", "1").strip().lower() in {"0", "off", "false", "no"}


def _read_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def read_usage_since(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """New complete rows of the usage log after byte ``offset``, and the new offset.
    A half-written last line (concurrent append) is left for the next read."""
    rows: list[dict[str, Any]] = []
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
    except OSError:
        return rows, offset
    end = data.rfind(b"\n")
    if end < 0:
        return rows, offset
    for line in data[: end + 1].splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows, offset + end + 1


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def quota_rows(models: Iterable[tuple[str, str]] | None = None) -> list[dict[str, Any]]:
    """Daily usage vs configured limits per (provider, model) bucket, from disk only."""
    state = _read_json(QUOTA_FILE) or {}
    try:
        from trustgate.llm_client import LLMClient

        client = LLMClient(mock=False, cache_dir=CACHE_DIR / "llm")
    except Exception:  # noqa: BLE001 - status must work even with a broken config
        client = None
    from trustgate.quota import provider_day

    providers = ((client.config if client else None) or {}).get("providers", {})
    wanted = set(models) if models is not None else None
    out = []
    for key, s in sorted(state.items()):
        provider, _, model = key.partition("|")
        if wanted is not None and (provider, model) not in wanted:
            continue
        lim = None
        if client is not None:
            try:
                lim = client.limits(model, provider)
            except Exception:  # noqa: BLE001
                lim = None
        today = provider_day(providers.get(provider) or {})
        stale = s.get("day") != today
        req, tok = (0, 0) if stale else (s.get("requests", 0), s.get("tokens", 0))
        rpd = getattr(lim, "requests_per_day", None)
        tpd = getattr(lim, "tokens_per_day", None)
        out.append(
            {
                "bucket": key,
                "day": s.get("day"),
                "requests": req,
                "tokens": tok,
                "requests_per_day": rpd,
                "tokens_per_day": tpd,
                "requests_left": None if rpd is None else max(0, rpd - req),
                "tokens_left": None if tpd is None else max(0, tpd - tok),
                "exhausted": None if stale else s.get("exhausted"),
                "today": not stale,
            }
        )
    return out


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds < 0:
        return "?"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Progress:
    """Thread-safe progress counter for one stage. Use as a context manager or call close()."""

    def __init__(
        self,
        stage: str,
        total: int,
        *,
        done: int = 0,
        every_s: float = 5.0,
        stream=None,
        clock: Callable[[], float] = time.time,
        usage_file: Path | None = None,
        progress_file: Path | None = None,
    ) -> None:
        self.stage, self.total, self.done = stage, total, done
        self.every_s, self.clock = every_s, clock
        self.stream = stream if stream is not None else sys.stderr
        self.usage_file = usage_file or USAGE_FILE
        self.progress_file = progress_file or progress_path()
        self.started = clock()
        self._offset = _file_size(self.usage_file)
        self._calls: list[tuple[float, int, bool]] = []  # (ts, tokens, cached)
        self._models: set[tuple[str, str]] = set()
        self._lock = threading.Lock()
        self._last_emit = 0.0
        self.emit(force=True)

    # -------------------------------------------------------------- counting
    def tick(self, n: int = 1) -> None:
        with self._lock:
            self.done += n
        self.emit(force=self.done >= self.total)

    def wrap(self, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def inner(x: Any) -> Any:
            try:
                return fn(x)
            finally:
                self.tick()

        return inner

    # -------------------------------------------------------------- numbers
    def _refresh_usage(self) -> None:
        rows, self._offset = read_usage_since(self.usage_file, self._offset)
        for r in rows:
            tok = int(r.get("input_tokens", 0) or 0) + int(r.get("output_tokens", 0) or 0)
            self._calls.append((float(r.get("ts", self.clock())), tok, bool(r.get("cached"))))
            if r.get("provider") and r.get("model"):
                self._models.add((r["provider"], r["model"]))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_usage()
            now = self.clock()
            recent = [(t, tok) for t, tok, cached in self._calls if not cached and now - t <= 60]
            n_calls = len(self._calls)
            n_cached = sum(1 for _, _, c in self._calls if c)
            elapsed = max(1e-9, now - self.started)
            rate = self.done / elapsed if self.done else 0.0
            left = max(0, self.total - self.done)
            return {
                "stage": self.stage,
                "done": self.done,
                "total": self.total,
                "pid": os.getpid(),
                "started": self.started,
                "updated": now,
                "elapsed_s": round(elapsed, 1),
                "calls_per_min": len(recent),
                "tokens_per_min": sum(tok for _, tok in recent),
                "llm_calls": n_calls,
                "cache_hits": n_cached,
                "cache_hit_rate": (n_cached / n_calls) if n_calls else None,
                "eta_s": (left / rate) if rate > 0 else (0.0 if left == 0 else None),
                "quota": quota_rows(self._models) if self._models else [],
            }

    def line(self, snap: dict[str, Any] | None = None) -> str:
        s = snap or self.snapshot()
        hit = "-" if s["cache_hit_rate"] is None else f"{s['cache_hit_rate']:.0%}"
        quota = (
            "; ".join(
                f"{q['bucket'].split('|')[-1]} {q['requests']}/{q['requests_per_day'] or '?'} req "
                f"{q['tokens']:,}/{(q['tokens_per_day'] or 0):,} tok"
                for q in s["quota"]
            )
            or "quota: no calls yet"
        )
        return (
            f"[{s['stage']}] {s['done']}/{s['total']} | {s['calls_per_min']} calls/min "
            f"{s['tokens_per_min']:,} tok/min | ETA {_fmt_eta(s['eta_s'])} | cache hits {hit} | {quota}"
        )

    def emit(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._last_emit < self.every_s:
            return
        self._last_emit = now
        try:
            snap = self.snapshot()
            if not _quiet():
                print(self.line(snap), file=self.stream, flush=True)
            from trustgate.safe_io import atomic_write_text

            atomic_write_text(
                self.progress_file, json.dumps(snap, indent=1), strict=False, warn=False
            )
        except Exception:  # noqa: BLE001 - progress display must never stop a run
            pass

    def close(self) -> None:
        self.emit(force=True)

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def tracked_map(pool, fn: Callable[[Any], Any], items: list[Any], stage: str) -> list[Any]:
    """``pool.map`` with a progress line. Keeps input order."""
    with Progress(stage, len(items)) as p:
        return list(pool.map(p.wrap(fn), items))


# ---------------------------------------------------------------------------- status
def _meta(path: Path) -> dict[str, Any] | None:
    return _read_json(path.with_suffix(".meta.json"))


def _count_lines(path: Path) -> int:
    try:
        with open(path, "rb") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def status(results: Path | None = None) -> dict[str, Any]:
    """Everything ``status`` shows, read from disk. No API calls, no writes."""
    rdir = results or RESULTS_DIR
    prog = _read_json(progress_path())
    if prog:
        age = time.time() - float(prog.get("updated", 0))
        prog["age_s"] = round(age, 1)
        prog["probably_running"] = age < STALE_AFTER_S and prog.get("done", 0) < prog.get(
            "total", 0
        )
    files = {}
    for name in (
        "target_outputs.jsonl",
        "judge_scores.jsonl",
        "target_outputs_defended.jsonl",
        "judge_scores_defended.jsonl",
    ):
        p = rdir / name
        if p.exists():
            m = _meta(p) or {}
            files[name] = {
                "rows": _count_lines(p),
                "of": m.get("n_total"),
                "complete": m.get("complete", True),
                "stage": m.get("stage"),
            }
    for p in sorted(rdir.glob("*.json")):
        if p.name.endswith(".meta.json"):
            continue
        d = _read_json(p)
        meta = d.get("meta", {}) if isinstance(d, dict) else {}
        files[p.name] = {"timestamp": meta.get("timestamp"), "mode": meta.get("mode")}
    usage = {"calls": 0, "cache_hits": 0}
    rows, _ = read_usage_since(USAGE_FILE, 0)
    for r in rows:
        usage["calls"] += 1
        usage["cache_hits"] += int(bool(r.get("cached")))
    labels = {}
    try:
        from judge.labels_store import label_counts

        labels = label_counts()
    except Exception:  # noqa: BLE001
        labels = {}
    return {
        "progress": prog,
        "results_dir": str(rdir),
        "files": files,
        "quota_today": quota_rows(),
        "usage_log": usage,
        "labels": labels,
    }


def render_status(s: dict[str, Any]) -> str:
    out = []
    p = s["progress"]
    if p:
        state = (
            "RUNNING (updated {:.0f}s ago)".format(p["age_s"])
            if p.get("probably_running")
            else f"last update {p['age_s'] / 60:.0f} min ago (not running, or between stages)"
        )
        hit = "-" if p.get("cache_hit_rate") is None else f"{p['cache_hit_rate']:.0%}"
        out.append(f"progress: [{p['stage']}] {p['done']}/{p['total']}  {state}")
        out.append(
            f"  {p['calls_per_min']} calls/min, {p['tokens_per_min']:,} tok/min, "
            f"ETA {_fmt_eta(p.get('eta_s'))}, cache hits {hit}"
        )
    else:
        out.append("progress: no run has reported progress yet (.cache/progress.json missing)")
    out.append(f"results in {s['results_dir']}:")
    if not s["files"]:
        out.append("  (none yet)")
    for name, f in s["files"].items():
        if "rows" in f:
            done = "complete" if f["complete"] else f"PARTIAL ({f.get('stage')})"
            of = f"/{f['of']}" if f.get("of") else ""
            out.append(f"  {name:34s} {f['rows']}{of} rows, {done}")
        else:
            out.append(f"  {name:34s} {f.get('mode') or '?'} {f.get('timestamp') or ''}")
    out.append("daily quota (provider day; buckets used today):")
    for q in s["quota_today"]:
        if not q["today"]:
            continue
        rl = "?" if q["requests_left"] is None else q["requests_left"]
        tl = "?" if q["tokens_left"] is None else f"{q['tokens_left']:,}"
        ex = "  EXHAUSTED" if q["exhausted"] else ""
        out.append(
            f"  {q['bucket']:36s} {q['requests']} req ({rl} left), {q['tokens']:,} tok ({tl} left){ex}"
        )
    u = s["usage_log"]
    rate = f"{u['cache_hits'] / u['calls']:.0%}" if u["calls"] else "-"
    out.append(f"usage log: {u['calls']} calls, {u['cache_hits']} cache hits ({rate})")
    if s["labels"]:
        out.append("human labels: " + ", ".join(f"{k} {v}" for k, v in s["labels"].items()))
    return "\n".join(out)
