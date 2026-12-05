"""Per-minute 429s (TPM/RPM) are waited out without using retry attempts; the shared token
window keeps parallel workers under TPM; daily 429s still stop the run. Offline, fake clock."""

from __future__ import annotations

import threading

import pytest

from trustgate import openai_compat as OC
from trustgate import quota as Q
from trustgate.errors import QuotaExhausted
from trustgate.llm_client import LLMClient, LLMError, LLMResponse, _Retryable, auto_workers

TPM_MSG = (
    "429: Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` service tier "
    "`on_demand` on tokens per minute (TPM): Limit 8000, Used 7419, Requested 2213. "
    "Please try again in 1.24s. Need more tokens? Upgrade to Dev Tier today."
)
TPD_MSG = (
    "429: Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): Limit 200000, "
    "Used 199500, Requested 2213. Please try again in 6m30s."
)


class FakeTime:
    """Shared simulated clock: sleep() advances it. Thread-safe."""

    def __init__(self):
        self.t = 1000.0
        self.lock = threading.Lock()
        self.sleeps: list[float] = []

    def clock(self) -> float:
        with self.lock:
            return self.t

    def sleep(self, s: float) -> None:
        with self.lock:
            self.sleeps.append(s)
            self.t += max(0.0, s)


def tpm429(msg=TPM_MSG, retry_after=None):
    return _Retryable(
        msg, retry_after=retry_after, rate_limited=True, daily=OC.is_daily_limit(msg), status=429
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    ft = FakeTime()
    c = LLMClient(mock=False, cache_dir=tmp_path, clock=ft.clock, sleep=ft.sleep)
    c.notices = []
    monkeypatch.setattr(c, "notify", c.notices.append)
    c.ft = ft
    return c


def ok(req, text="ok", in_tok=100, out_tok=50):
    return LLMResponse(
        content=[{"type": "text", "text": text}],
        model=req["model"],
        stop_reason="end_turn",
        input_tokens=in_tok,
        output_tokens=out_tok,
    )


def _msgs(tag="x"):
    return [{"role": "user", "content": f"question {tag}"}]


# ---------------------------------------------------------------------------- parsing
@pytest.mark.parametrize(
    "msg, secs",
    [
        ("Please try again in 7.66s.", 7.66),
        ("try again in 1m2.5s", 62.5),
        ("try again in 450ms", 0.45),
        ("Try again in 2h3m", 7380.0),
        ("no hint", None),
    ],
)
def test_parse_try_again(msg, secs):
    assert OC.parse_try_again(msg) == secs


# ---------------------------------------------------------------------------- retry semantics
def test_tpm_429s_do_not_use_attempts(client, monkeypatch):
    calls = []

    def attempt(req):
        calls.append(req)
        if len(calls) <= 8:  # more 429s than max_attempts (5)
            raise tpm429()
        return ok(req)

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    resp = client.complete("judge", "sys", _msgs())
    assert resp.text == "ok" and len(calls) == 9
    waits = [s for s in client.ft.sleeps if s >= 1.24 + 1.0 - 1e-9]
    assert len(client.notices) == 8 and all(
        "waiting" in n and "rate limit" in n for n in client.notices
    )
    assert all(1.24 + 1.0 <= s <= 1.24 + 2.0 for s in waits[:8])  # try-again time + 1-2 s jitter


def test_retry_after_header_wins_over_message(client, monkeypatch):
    seq = [tpm429(retry_after=3.0)]
    monkeypatch.setattr(
        client, "_attempt_openai", lambda req: (_ for _ in ()).throw(seq.pop()) if seq else ok(req)
    )
    client.complete("judge", "sys", _msgs("h"))
    assert "waiting" in client.notices[0]
    assert any(4.0 <= s <= 5.0 for s in client.ft.sleeps)


def test_rate_limit_waits_are_capped(client, monkeypatch):
    calls = []

    def attempt(req):
        calls.append(1)
        raise tpm429()

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    with pytest.raises(LLMError, match="60 consecutive waits"):
        client.complete("judge", "sys", _msgs("cap"))
    assert len(calls) == 61


def test_other_errors_still_use_the_attempt_budget(client, monkeypatch):
    calls = []

    def attempt(req):
        calls.append(1)
        raise _Retryable("503: overloaded", status=503)

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    with pytest.raises(LLMError, match="after 5 attempts"):
        client.complete("judge", "sys", _msgs("5xx"))
    assert len(calls) == 5 and not client.notices


def test_daily_429_still_stops_the_run(client, monkeypatch):
    calls = []

    def attempt(req):
        calls.append(1)
        raise tpm429(TPD_MSG)

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    with pytest.raises(QuotaExhausted) as exc:
        client.complete("judge", "sys", _msgs("tpd"))
    assert len(calls) == 1 and exc.value.provider == "groq" and not client.notices


def test_429_pauses_the_shared_window_for_other_workers():
    ft = FakeTime()
    w = Q.TokenWindow(8000, clock=ft.clock, sleep=ft.sleep)
    w.block_for(5.0)
    start = ft.clock()
    w.reserve(10)
    assert ft.clock() - start >= 5.0


# ---------------------------------------------------------------------------- shared TPM window
def test_two_workers_never_exceed_tpm_in_a_simulated_minute(client, monkeypatch):
    """Each call really uses most of max_tokens. Reserving only prompt + a fixed reserve (the
    old behaviour) would let two workers overshoot; prompt + max_tokens must not."""
    tpm = client.limits("openai/gpt-oss-20b", "groq").tokens_per_minute
    assert tpm == 8000
    sent: list[tuple[float, int]] = []
    lock = threading.Lock()

    def attempt(req):
        prompt = len(req["system"]) // 4 + 200
        used_out = int(req["max_tokens"] * 0.8)  # 3,200 of 4,000
        with lock:
            sent.append((client.ft.clock(), prompt + used_out))
        return ok(req, in_tok=prompt, out_tok=used_out)

    monkeypatch.setattr(client, "_attempt_openai", attempt)

    def worker(k):
        for i in range(6):
            client.complete("judge", "s" * 2000, _msgs(f"{k}-{i}"))

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(sent) == 12
    for t0, _ in sent:
        in_window = sum(tok for t, tok in sent if t0 <= t < t0 + 60)
        assert in_window <= tpm, f"{in_window} tokens sent within 60 s of {t0}"


def test_reservation_is_reconciled_with_real_usage(client, monkeypatch):
    monkeypatch.setattr(client, "_attempt_openai", lambda req: ok(req, in_tok=300, out_tok=100))
    client.complete("judge", "sys", _msgs("rec"))
    assert client.guard("openai/gpt-oss-20b", "groq").tpm.used() == 400  # not prompt + max_tokens


# ---------------------------------------------------------------------------- workers
class _FakeClient:
    def __init__(self, tpm, mock=False):
        self.mock, self.tpm, self.notices = mock, tpm, []

    def role_settings(self, role):
        return {"provider": "p", "model": f"m-{role}"}

    def limits(self, model, provider):
        return Q.Limits(tokens_per_minute=self.tpm)

    def notify(self, msg):
        self.notices.append(msg)


def test_auto_workers():
    low = _FakeClient(8000)
    assert auto_workers(["judge"], None, client=low) == 1
    assert auto_workers(["judge"], "auto", client=low) == 1
    assert len(low.notices) == 1 and "workers=1" in low.notices[0] and "8,000 TPM" in low.notices[0]
    assert auto_workers(["judge"], 3, client=low) == 3  # explicit wins
    assert auto_workers(["judge"], None, client=_FakeClient(30000)) == 4
    assert auto_workers(["judge"], None, client=_FakeClient(None)) == 4  # no TPM configured
    assert auto_workers(["judge"], None, client=_FakeClient(8000, mock=True)) == 4


def test_groq_default_config_runs_one_worker(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = LLMClient(mock=False, cache_dir=tmp_path)
    monkeypatch.setattr(c, "notify", lambda m: None)
    from trustgate.config import load_yaml

    assert (
        load_yaml("judge.yaml")["workers"] == "auto"
        and load_yaml("redteam.yaml")["workers"] == "auto"
    )
    assert auto_workers(["judge", "judge_secondary"], "auto", client=c) == 1
