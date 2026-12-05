"""Long runs survive daily quotas: stop cleanly, then a rerun makes only the missing calls."""

from __future__ import annotations

import datetime as dt
import json
import sys

import httpx
import pytest

from tests.test_openai_compat import KEY_A, KEY_B, Server, config, ok
from trustgate import evalset
from trustgate import llm_client as L
from trustgate.config import results_dir
from trustgate.errors import QUOTA_MESSAGE, QuotaExhausted
from trustgate.llm_client import LLMClient


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    monkeypatch.delenv("TRUSTGATE_MAX_RPM", raising=False)
    monkeypatch.setenv("ALPHA_TEST_KEY", KEY_A)
    monkeypatch.setenv("BETA_TEST_KEY", KEY_B)
    monkeypatch.setattr(L, "_LIMITERS", {})
    monkeypatch.setattr(L.Q, "_STORES", {})
    day = [dt.datetime(2026, 12, 2, 12, tzinfo=dt.UTC)]

    def client(server, rpd):
        return LLMClient(
            mock=False,
            config=config(rpd=rpd),
            cache_dir=tmp_path,
            sleep=lambda s: None,
            http_transport=httpx.MockTransport(server),
            now=lambda: day[0],
        )

    client.day = day
    return client


def test_client_rerun_only_sends_missing_calls(env):
    prompts = [f"question {i}" for i in range(5)]
    server = Server(
        lambda req: ok(f"answer to {json.loads(req.content)['messages'][-1]['content']}")
    )
    first = env(server, rpd=3)
    done = []
    with pytest.raises(QuotaExhausted):
        for p in prompts:
            done.append(first.complete("judge", "s", [{"role": "user", "content": p}]))
    assert len(done) == 3 and len(server.requests) == 3

    env.day[0] += dt.timedelta(days=1)  # quota resets on the next calendar day
    rerun = env(server, rpd=3)
    out = [rerun.complete("judge", "s", [{"role": "user", "content": p}]) for p in prompts]
    assert [r.cached for r in out] == [True, True, True, False, False]
    assert len(server.requests) == 5  # 3 yesterday + only the 2 missing today
    assert out[4].text == "answer to question 4"


def test_eval_run_resumes_after_daily_quota(env, monkeypatch):
    """The real eval runner (retrieval, prompt, assistant) on a fake provider with RPD=2."""
    items = evalset.load()[:4]
    server = Server(lambda req: ok("Answer [NWB-01#1]"))
    out_name = "test_resume_outputs.jsonl"
    path = results_dir() / out_name
    try:
        client = env(server, rpd=2)
        monkeypatch.setattr("target_app.assistant.get_client", lambda: client)
        with pytest.raises(QuotaExhausted):
            evalset.run_target(items, out_name=out_name, workers=1)
        assert len(server.requests) == 2 and not path.exists()  # no partial results file

        env.day[0] += dt.timedelta(days=1)
        client = env(server, rpd=2)
        monkeypatch.setattr("target_app.assistant.get_client", lambda: client)
        evalset.run_target(items, out_name=out_name, workers=1)
        assert len(server.requests) == 4  # 2 + the 2 that were missing; nothing repeated
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        assert [r["id"] for r in rows] == [i["id"] for i in items]
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".meta.json").unlink(missing_ok=True)


def test_cli_prints_quota_message_and_exits_75(monkeypatch, capsys):
    from trustgate import cli

    def stop(*a, **k):
        raise QuotaExhausted(
            "x",
            bucket="groq|openai/gpt-oss-120b",
            reason="requests_per_day 1000/1000 used",
            provider="groq",
            model="openai/gpt-oss-120b",
        )

    monkeypatch.setattr(evalset, "run_target", stop)
    monkeypatch.setattr(sys, "argv", ["trustgate", "eval", "run", "--limit", "1"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == cli.QUOTA_EXIT_CODE == 75
    out = capsys.readouterr()
    assert f"{QUOTA_MESSAGE} (provider: groq, model: openai/gpt-oss-120b)" in out.out
    assert "groq|openai/gpt-oss-120b" in out.err


@pytest.mark.parametrize(
    "command", [["judge", "run"], ["redteam", "run", "-c", "baseline"], ["redteam", "utility"]]
)
def test_every_long_command_stops_cleanly(monkeypatch, capsys, command):
    from trustgate import cli

    def stop(*a, **k):
        raise QuotaExhausted("x", bucket="b", reason="r")

    monkeypatch.setattr("judge.analysis.run_judges", stop)
    monkeypatch.setattr("redteam.runner.run_all", stop)
    monkeypatch.setattr("redteam.utility.run_utility", stop)
    monkeypatch.setattr("trustgate.config.read_jsonl", lambda p: [])
    monkeypatch.setattr(sys, "argv", ["trustgate", *command])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 75 and QUOTA_MESSAGE in capsys.readouterr().out
