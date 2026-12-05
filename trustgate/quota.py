"""Client-side quota enforcement: requests/tokens per minute and per day.

- Per-minute limits (RPM, TPM) are sliding 60 s windows kept in memory.
- Per-day limits (RPD, TPD) are counted in a small JSON state file so they survive restarts.
  Each bucket resets when its provider's calendar day changes (``daily_reset_tz``).
- A bucket is one provider (``scope: provider``, e.g. a key-wide quota) or one provider+model
  (``scope: model``, e.g. Groq and Gemini, whose limits are per model).
- When a daily quota is used up, or the provider says so with a 429, the bucket is marked
  exhausted for the rest of that day and every later call raises ``QuotaExhausted`` at once,
  without touching the network.

Limit values in ``configs/models.yaml`` are either a number or ``{value: N, verified: ...}``;
``verified`` is kept only for display (``trustgate estimate``).
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from trustgate.errors import QUOTA_MESSAGE, QuotaExhausted
from trustgate.safe_io import atomic_write_text

# Process-wide: every read-modify-write of any quota state file holds this lock, so threads
# (and several store objects for one file) never interleave a change and its save.
STATE_LOCK = threading.RLock()
log = logging.getLogger("trustgate.quota")

LIMIT_KEYS = ("requests_per_minute", "requests_per_day", "tokens_per_minute", "tokens_per_day")


# ---------------------------------------------------------------------------- limits config
@dataclass
class Limits:
    requests_per_minute: int | None = None
    requests_per_day: int | None = None
    tokens_per_minute: int | None = None
    tokens_per_day: int | None = None
    verified: dict[str, str] = field(default_factory=dict)  # key -> "unverified" | date | note

    def get(self, key: str) -> int | None:
        return getattr(self, key)


def _value(raw: Any) -> tuple[int | None, str | None]:
    if isinstance(raw, dict):
        v = raw.get("value")
        return (int(v) if v is not None else None), str(raw.get("verified", "unverified"))
    return (int(raw) if raw is not None else None), None


def limits_for(pcfg: dict[str, Any], model: str) -> Limits:
    """Effective limits for ``model`` on a provider: ``limits.default`` overlaid by
    ``limits.per_model[model]``. Falls back to the legacy ``rate_limit`` block."""
    out = Limits()
    lcfg = pcfg.get("limits")
    if lcfg is None:  # legacy: rate_limit.max_requests_per_minute (+ per_model RPM)
        rl = pcfg.get("rate_limit", {}) or {}
        rpm = (rl.get("per_model", {}) or {}).get(model, rl.get("max_requests_per_minute"))
        out.requests_per_minute = int(rpm) if rpm else None
        return out
    layers = [lcfg.get("default", {}) or {}]
    if lcfg.get("scope", "provider") == "model":
        layers.append((lcfg.get("per_model", {}) or {}).get(model, {}) or {})
    for layer in layers:
        for key in LIMIT_KEYS:
            if key in layer:
                val, ver = _value(layer[key])
                setattr(out, key, val)
                if ver is not None:
                    out.verified[key] = ver
                else:
                    out.verified.pop(key, None)
    return out


def bucket_name(provider: str, pcfg: dict[str, Any], model: str) -> str:
    scope = (pcfg.get("limits") or {}).get("scope", "model" if "limits" not in pcfg else "provider")
    return provider if scope == "provider" else f"{provider}|{model}"


def provider_day(pcfg: dict[str, Any], now: dt.datetime | None = None) -> str:
    """Calendar day (ISO date) in the provider's quota time zone (default UTC)."""
    tz_name = (pcfg.get("limits") or {}).get("daily_reset_tz", "UTC")
    now = now or dt.datetime.now(dt.UTC)
    try:
        from zoneinfo import ZoneInfo

        tz = dt.UTC if tz_name in ("UTC", None) else ZoneInfo(tz_name)
    except Exception:  # tz database missing: UTC is a safe, documented fallback
        tz = dt.UTC
    return now.astimezone(tz).date().isoformat()


# ---------------------------------------------------------------------------- daily state
class DailyUsageStore:
    """Per-bucket daily counters persisted to JSON (atomic replace on every change).

    File shape: {bucket: {"day": "YYYY-MM-DD", "requests": n, "tokens": n, "exhausted": reason|null}}.
    A bucket whose stored day differs from today is reset on first use. Holds no secrets.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = STATE_LOCK
        self.save_failures = 0  # consecutive failed saves (counters stay in memory)
        with self._lock:
            self._data: dict[str, dict[str, Any]] = self._load()

    def _load(self) -> dict[str, dict[str, Any]]:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save(self) -> bool:
        """Write the counters (atomic, retried). Never raises: if the file stays locked (OneDrive,
        antivirus), the counters stay in memory, a warning is logged once per failure streak,
        and the next update saves again. While failing, fewer tries are made per update so a
        stuck file cannot slow every request."""
        text = json.dumps(self._data, indent=1, sort_keys=True)
        try:
            ok = atomic_write_text(
                self.path,
                text,
                strict=False,
                tries=10 if not self.save_failures else 3,
                warn=not self.save_failures,
            )
        except Exception as e:  # noqa: BLE001 - bookkeeping must never stop a run
            log.warning("quota state save failed: %s", e)
            ok = False
        if ok:
            if self.save_failures:
                log.warning(
                    "quota state saved again after %d failed attempt(s)", self.save_failures
                )
            self.save_failures = 0
        else:
            self.save_failures += 1
        return ok

    def _bucket(self, bucket: str, day: str) -> dict[str, Any]:
        b = self._data.get(bucket)
        if b is None or b.get("day") != day:
            b = self._data[bucket] = {"day": day, "requests": 0, "tokens": 0, "exhausted": None}
        return b

    def snapshot(self, bucket: str, day: str) -> dict[str, Any]:
        with self._lock:
            return dict(self._bucket(bucket, day))

    def add(self, bucket: str, day: str, *, requests: int = 0, tokens: int = 0) -> dict[str, Any]:
        with self._lock:
            b = self._bucket(bucket, day)
            b["requests"] += requests
            b["tokens"] += tokens
            self._save()
            return dict(b)

    def mark_exhausted(self, bucket: str, day: str, reason: str) -> None:
        with self._lock:
            self._bucket(bucket, day)["exhausted"] = reason
            self._save()


_STORES: dict[str, DailyUsageStore] = {}
_STORES_LOCK = threading.Lock()


def get_store(path: Path) -> DailyUsageStore:
    """One store object per state file per process, so threads share counters."""
    key = str(Path(path).resolve())
    with _STORES_LOCK:
        if key not in _STORES:
            _STORES[key] = DailyUsageStore(Path(path))
        return _STORES[key]


# ---------------------------------------------------------------------------- rate limiter
class RateLimiter:
    """Sliding-window limiter: at most ``max_per_minute`` acquisitions in any 60 s window."""

    def __init__(
        self,
        max_per_minute: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_s: float = 60.0,
    ) -> None:
        self.max = int(max_per_minute) if max_per_minute else 0
        self.window = window_s
        self._clock, self._sleep = clock, sleep
        self._stamps: deque[float] = deque()
        self._lock = threading.Lock()
        self.waited_s = 0.0

    def acquire(self) -> float:
        """Block until a request may be sent. Returns seconds waited."""
        if self.max <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._stamps and now - self._stamps[0] >= self.window:
                    self._stamps.popleft()
                if len(self._stamps) < self.max:
                    self._stamps.append(now)
                    self.waited_s += waited
                    return waited
                delay = self.window - (now - self._stamps[0]) + 0.01
            self._sleep(delay)
            waited += delay


class TokenWindow:
    """Sliding 60 s token budget. Reserves an estimate up front, corrected after the call."""

    def __init__(
        self,
        max_per_minute: int | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        window_s: float = 60.0,
    ) -> None:
        self.max = int(max_per_minute) if max_per_minute else 0
        self.window = window_s
        self._clock, self._sleep = clock, sleep
        self._entries: deque[list[float]] = deque()  # [timestamp, tokens]
        self._lock = threading.Lock()
        self._blocked_until = 0.0

    def block_for(self, seconds: float) -> None:
        """The server said the per-minute budget is spent (429): no thread reserves until then."""
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + max(0.0, seconds))

    def used(self) -> float:
        with self._lock:
            return self._used(self._clock())

    def _used(self, now: float) -> float:
        while self._entries and now - self._entries[0][0] >= self.window:
            self._entries.popleft()
        return sum(e[1] for e in self._entries)

    def reserve(self, tokens: int) -> list[float] | None:
        if self.max <= 0:
            return None
        while True:
            with self._lock:
                now = self._clock()
                if now < self._blocked_until:  # server-side 429: everyone waits
                    delay = self._blocked_until - now
                else:
                    used = self._used(now)
                    # A single request bigger than the whole budget is let through on an empty window.
                    if used + tokens <= self.max or not self._entries:
                        entry = [now, float(tokens)]
                        self._entries.append(entry)
                        return entry
                    delay = self.window - (now - self._entries[0][0]) + 0.01
            self._sleep(delay)

    def settle(self, entry: list[float] | None, actual_tokens: int) -> None:
        if entry is not None:
            with self._lock:
                entry[1] = float(actual_tokens)


# ---------------------------------------------------------------------------- guard
@dataclass
class Ticket:
    bucket: str
    day: str
    tpm_entry: list[float] | None


class QuotaGuard:
    """All four limits for one bucket."""

    def __init__(
        self,
        bucket: str,
        limits: Limits,
        store: DailyUsageStore,
        day_fn: Callable[[], str],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.bucket, self.limits, self.store, self.day_fn = bucket, limits, store, day_fn
        self.rpm = RateLimiter(limits.requests_per_minute, clock=clock, sleep=sleep)
        self.tpm = TokenWindow(limits.tokens_per_minute, clock=clock, sleep=sleep)

    def _exhaust(self, day: str, reason: str) -> QuotaExhausted:
        self.store.mark_exhausted(self.bucket, day, reason)
        return QuotaExhausted(
            f"{QUOTA_MESSAGE} ({self.bucket}: {reason})", bucket=self.bucket, reason=reason
        )

    def check_daily(self, est_tokens: int = 0) -> str:
        """Raise QuotaExhausted if today's budget is spent. Returns today's day key."""
        day = self.day_fn()
        snap = self.store.snapshot(self.bucket, day)
        if snap.get("exhausted"):
            raise QuotaExhausted(
                f"{QUOTA_MESSAGE} ({self.bucket}: {snap['exhausted']})",
                bucket=self.bucket,
                reason=snap["exhausted"],
            )
        rpd, tpd = self.limits.requests_per_day, self.limits.tokens_per_day
        if rpd is not None and snap["requests"] >= rpd:
            raise self._exhaust(day, f"requests_per_day {snap['requests']}/{rpd} used")
        if tpd is not None and snap["tokens"] + est_tokens > tpd:
            raise self._exhaust(day, f"tokens_per_day {snap['tokens']}/{tpd} used")
        return day

    def before_request(self, est_tokens: int, tpm_tokens: int | None = None) -> Ticket:
        """Wait for per-minute capacity, then count the request against today's quota.

        ``tpm_tokens`` (default ``est_tokens``) is reserved in the shared per-minute token window
        before sending: the prompt estimate plus ``max_tokens``, as providers such as Groq count
        it. ``after_response`` replaces the reservation with the real usage. The daily check
        uses ``est_tokens``, so a large ``max_tokens`` does not end the day early."""
        self.check_daily(est_tokens)
        self.rpm.acquire()
        entry = self.tpm.reserve(est_tokens if tpm_tokens is None else tpm_tokens)
        day = self.check_daily(est_tokens)  # another thread may have used the last slot meanwhile
        self.store.add(self.bucket, day, requests=1)
        return Ticket(self.bucket, day, entry)

    def after_response(self, ticket: Ticket, tokens: int) -> None:
        self.tpm.settle(ticket.tpm_entry, tokens)
        if tokens:
            self.store.add(self.bucket, ticket.day, tokens=tokens)

    def server_exhausted(self, ticket: Ticket, reason: str) -> QuotaExhausted:
        """The provider reported the daily quota as used up (429)."""
        return self._exhaust(ticket.day, reason)
