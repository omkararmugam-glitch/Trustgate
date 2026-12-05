"""Quota guard: limits config, persisted daily counters, per-minute windows (no network)."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from trustgate import quota as Q
from trustgate.errors import QUOTA_MESSAGE, QuotaExhausted


def _clock():
    now = [0.0]
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    return now, slept, (lambda: now[0]), sleep


def _guard(tmp_path, *, day="2026-12-02", store=None, **limits):
    store = store or Q.DailyUsageStore(tmp_path / "quota_state.json")
    day_box = [day]
    now, slept, clock, sleep = _clock()
    g = Q.QuotaGuard(
        "prov|m", Q.Limits(**limits), store, lambda: day_box[0], clock=clock, sleep=sleep
    )
    return g, store, day_box, slept


# ---------------------------------------------------------------------------- config
def test_limits_values_verified_flags_and_per_model_overlay():
    pcfg = {
        "limits": {
            "scope": "model",
            "default": {
                "requests_per_minute": {"value": 30, "verified": "unverified"},
                "tokens_per_day": 1000,
            },
            "per_model": {
                "big": {
                    "requests_per_day": {"value": 5, "verified": "2026-12-02"},
                    "tokens_per_day": {"value": None, "verified": "unverified"},
                }
            },
        }
    }
    lim = Q.limits_for(pcfg, "big")
    assert (lim.requests_per_minute, lim.requests_per_day, lim.tokens_per_day) == (30, 5, None)
    assert lim.verified == {
        "requests_per_minute": "unverified",
        "requests_per_day": "2026-12-02",
        "tokens_per_day": "unverified",
    }
    assert Q.limits_for(pcfg, "other").tokens_per_day == 1000
    assert Q.bucket_name("groq", pcfg, "big") == "groq|big"
    assert Q.bucket_name("mistral", {"limits": {"scope": "provider"}}, "x") == "mistral"


def test_legacy_rate_limit_block_still_read():
    pcfg = {"rate_limit": {"max_requests_per_minute": 10, "per_model": {"slow": 2}}}
    assert Q.limits_for(pcfg, "fast").requests_per_minute == 10
    assert Q.limits_for(pcfg, "slow").requests_per_minute == 2


def test_provider_day_uses_configured_time_zone():
    utc_late = dt.datetime(2026, 12, 3, 5, 0, tzinfo=dt.UTC)  # 21:00 on Dec 2 in Los Angeles
    assert Q.provider_day({}, utc_late) == "2026-12-03"
    assert (
        Q.provider_day({"limits": {"daily_reset_tz": "America/Los_Angeles"}}, utc_late)
        == "2026-12-02"
    )


# ---------------------------------------------------------------------------- daily limits
def test_requests_per_day_stops_before_sending(tmp_path):
    g, _, _, _ = _guard(tmp_path, requests_per_day=3)
    for _ in range(3):
        g.after_response(g.before_request(10), 10)
    with pytest.raises(QuotaExhausted, match=QUOTA_MESSAGE) as exc:
        g.before_request(10)
    assert exc.value.bucket == "prov|m" and "requests_per_day 3/3" in exc.value.reason


def test_tokens_per_day_counts_actual_tokens(tmp_path):
    g, store, _, _ = _guard(tmp_path, tokens_per_day=1000)
    g.after_response(g.before_request(100), 900)
    assert store.snapshot("prov|m", "2026-12-02")["tokens"] == 900
    with pytest.raises(QuotaExhausted, match="tokens_per_day"):
        g.before_request(200)  # 900 + 200 > 1000


def test_daily_counter_survives_restart_and_resets_next_day(tmp_path):
    g, _, _, _ = _guard(tmp_path, requests_per_day=2)
    g.before_request(1)
    g.before_request(1)
    # "restart": a fresh store reads the same state file
    g2, store2, day, _ = _guard(
        tmp_path, store=Q.DailyUsageStore(tmp_path / "quota_state.json"), requests_per_day=2
    )
    with pytest.raises(QuotaExhausted):
        g2.before_request(1)
    state = json.loads((tmp_path / "quota_state.json").read_text(encoding="utf-8"))
    assert state["prov|m"]["requests"] == 2 and state["prov|m"]["exhausted"]
    day[0] = "2026-12-03"  # calendar day changes -> counters and flag reset
    g2.before_request(1)
    assert store2.snapshot("prov|m", "2026-12-03")["requests"] == 1


def test_server_reported_exhaustion_blocks_rest_of_day(tmp_path):
    g, _, day, _ = _guard(tmp_path)  # no configured daily limit at all
    ticket = g.before_request(1)
    with pytest.raises(QuotaExhausted):
        raise g.server_exhausted(ticket, "daily limit: 429 requests per day")
    with pytest.raises(QuotaExhausted, match="requests per day"):
        g.before_request(1)
    day[0] = "2026-12-03"
    g.before_request(1)


# ---------------------------------------------------------------------------- per-minute limits
def test_tokens_per_minute_waits_for_window(tmp_path):
    g, _, _, slept = _guard(tmp_path, tokens_per_minute=1000)
    g.after_response(g.before_request(600), 600)
    g.after_response(g.before_request(300), 300)
    assert slept == []
    g.before_request(300)  # 600 + 300 + 300 > 1000: wait for the first to expire
    assert slept and sum(slept) == pytest.approx(60.01, abs=0.05)


def test_tpm_estimate_is_corrected_by_actual_usage(tmp_path):
    g, _, _, slept = _guard(tmp_path, tokens_per_minute=1000)
    g.after_response(g.before_request(900), 100)  # estimate 900, actually used 100
    g.before_request(800)
    assert slept == []


def test_oversized_request_is_not_blocked_forever(tmp_path):
    g, _, _, slept = _guard(tmp_path, tokens_per_minute=100)
    g.before_request(5000)
    assert slept == []


def test_requests_per_minute_waits(tmp_path):
    g, _, _, slept = _guard(tmp_path, requests_per_minute=2)
    g.before_request(1)
    g.before_request(1)
    g.before_request(1)
    assert sum(slept) == pytest.approx(60.01, abs=0.05)
