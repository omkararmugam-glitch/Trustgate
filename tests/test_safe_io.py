"""Windows/OneDrive file locking: retried atomic writes, non-fatal quota saves, thread safety,
and responses cached before quota bookkeeping. All offline."""

from __future__ import annotations

import json
import logging
import os
import threading

import pytest

from trustgate import quota as Q
from trustgate import safe_io as S
from trustgate.llm_client import LLMClient, LLMResponse


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(S, "_sleep", slept.append)
    return slept


def flaky_replace(monkeypatch, failures: int | None):
    """os.replace that raises PermissionError ``failures`` times (None = always), then works."""
    state = {"calls": 0, "fail": failures}

    def replace(src, dst):
        state["calls"] += 1
        if state["fail"] is None or state["fail"] > 0:
            if state["fail"] is not None:
                state["fail"] -= 1
            raise PermissionError(5, "Access is denied", str(dst))
        os.replace(src, dst)
    monkeypatch.setattr(S, "_replace", replace)
    return state


# ---------------------------------------------------------------------------- retry helper
def test_replace_retried_until_it_succeeds(tmp_path, monkeypatch, no_sleep):
    state = flaky_replace(monkeypatch, 3)
    path = tmp_path / "x.json"
    assert S.atomic_write_text(path, '{"a": 1}')
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert state["calls"] == 4 and len(no_sleep) == 3
    assert all(0.05 <= d <= 0.5 + 0.025 for d in no_sleep)       # 50-500 ms (+ jitter floor)
    assert not list(tmp_path.glob("*.tmp"))                       # temp file consumed


def test_backoff_grows_and_is_capped():
    for attempt in range(1, 12):
        d = S.backoff(attempt)
        assert 0.05 <= d <= 0.525
    assert max(S.backoff(10) for _ in range(50)) > max(S.backoff(1) for _ in range(50))


def test_permanent_failure_strict_raises_nonstrict_warns(tmp_path, monkeypatch, caplog):
    state = flaky_replace(monkeypatch, None)
    with pytest.raises(PermissionError):
        S.atomic_write_text(tmp_path / "r.json", "{}")            # results: never silently lost
    assert state["calls"] == S.TRIES
    caplog.set_level(logging.WARNING)
    assert S.atomic_write_text(tmp_path / "c.json", "{}", strict=False) is False
    assert "could not write" in caplog.text and "OneDrive" in caplog.text
    assert not list(tmp_path.glob("*.tmp"))                       # no temp litter


def test_append_retries_and_serialises(tmp_path, monkeypatch):
    path = tmp_path / "log.jsonl"
    real_open = open
    fails = {"n": 2}

    def flaky_open(p, mode="r", *a, **k):
        if "a" in mode and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError(5, "Access is denied", str(p))
        return real_open(p, mode, *a, **k)
    monkeypatch.setattr("builtins.open", flaky_open)
    assert S.append_text(path, "one\n")
    monkeypatch.setattr("builtins.open", real_open)

    def worker(i):
        for j in range(50):
            S.append_text(path, json.dumps({"t": i, "j": j}) + "\n")
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "one" and len(lines) == 1 + 8 * 50
    assert all(json.loads(x) for x in lines[1:])                 # no interleaved partial lines


def test_synced_folder_warning():
    assert "OneDrive" in S.synced_folder_warning(r"C:\Users\x\OneDrive\Documents\Trustgate")
    assert S.synced_folder_warning(r"C:\dev\trustgate") is None


def test_cli_prints_onedrive_warning_to_stderr(monkeypatch, capsys):
    import sys

    from trustgate import cli, config

    monkeypatch.setattr(config, "REPO_ROOT", config.Path(r"C:\Users\x\OneDrive\Trustgate"))
    monkeypatch.setattr(sys, "argv", ["trustgate", "--mock", "usage"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code in (0, None)
    out = capsys.readouterr()
    assert "OneDrive" in out.err and "OneDrive" not in out.out


# ---------------------------------------------------------------------------- quota store
def test_quota_save_failure_keeps_counters_and_retries_later(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    store = Q.DailyUsageStore(tmp_path / "quota_state.json")
    flaky_replace(monkeypatch, None)
    for _ in range(3):
        store.add("groq|m", "2026-12-04", requests=1, tokens=10)   # must not raise
    assert store.snapshot("groq|m", "2026-12-04")["requests"] == 3
    assert store.save_failures == 3
    assert caplog.text.count("could not write") == 1               # one warning per failure streak
    monkeypatch.setattr(S, "_replace", os.replace)               # the lock is released
    store.add("groq|m", "2026-12-04", requests=1)
    assert store.save_failures == 0
    saved = json.loads((tmp_path / "quota_state.json").read_text(encoding="utf-8"))
    assert saved["groq|m"]["requests"] == 4 and saved["groq|m"]["tokens"] == 30
    assert Q.DailyUsageStore(tmp_path / "quota_state.json").snapshot("groq|m", "2026-12-04")["requests"] == 4


def test_quota_store_many_threads(tmp_path, monkeypatch):
    path = tmp_path / "quota_state.json"
    flaky_replace(monkeypatch, 5)                                 # a few locked moments mid-run
    stores = [Q.DailyUsageStore(path), Q.get_store(path)]         # two objects, one process lock
    assert stores[0]._lock is stores[1]._lock is Q.STATE_LOCK
    errors = []

    def worker(k):
        try:
            for _ in range(40):
                stores[0].add("b", "2026-12-04", requests=1, tokens=2)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    snap = stores[0].snapshot("b", "2026-12-04")
    assert snap["requests"] == 16 * 40 and snap["tokens"] == 16 * 40 * 2
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["b"]["requests"] == 16 * 40


# ---------------------------------------------------------------------------- response first
def test_response_cached_before_bookkeeping_and_kept_if_it_fails(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    caplog.set_level(logging.WARNING)
    client = LLMClient(mock=False, cache_dir=tmp_path)
    request = client.build_request("judge", "sys", [{"role": "user", "content": "hi"}])
    from trustgate.llm_client import cache_key

    key = cache_key(request)
    seen = {}

    def attempt(req):
        return LLMResponse(content=[{"type": "text", "text": "paid answer"}], model=req["model"],
                           stop_reason="end_turn", input_tokens=10, output_tokens=5)

    guard = client.guard(request["model"], "groq")
    real_after = guard.after_response

    def after_response(ticket, tokens):
        seen["cached_at_bookkeeping"] = client._cache_path(key).exists()
        raise PermissionError(5, "Access is denied", "quota_state.json")

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    monkeypatch.setattr(guard, "after_response", after_response)
    try:
        resp = client.complete("judge", "sys", [{"role": "user", "content": "hi"}])
    finally:
        monkeypatch.setattr(guard, "after_response", real_after)
    assert resp.text == "paid answer" and not resp.cached
    assert seen["cached_at_bookkeeping"] is True                   # saved before bookkeeping ran
    assert "bookkeeping failed" in caplog.text
    again = client.complete("judge", "sys", [{"role": "user", "content": "hi"}])
    assert again.cached and again.text == "paid answer"           # rerun: no second paid call


def test_cache_write_failure_does_not_lose_the_response(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    client = LLMClient(mock=False, cache_dir=tmp_path)
    flaky_replace(monkeypatch, None)
    monkeypatch.setattr(client, "_attempt_openai", lambda req: LLMResponse(
        content=[{"type": "text", "text": "ok"}], model=req["model"], stop_reason="end_turn"))
    assert client.complete("judge", "sys", [{"role": "user", "content": "x"}]).text == "ok"
