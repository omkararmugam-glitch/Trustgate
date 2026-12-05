"""`trustgate estimate` output and `trustgate smoke` (mocked transport; no key ever printed)."""

from __future__ import annotations

import logging
import sys

import httpx
import pytest

from tests.test_openai_compat import KEY_A, KEY_B, Server, config, ok
from trustgate import estimate as E
from trustgate import llm_client as L
from trustgate.config import load_yaml


# ---------------------------------------------------------------------------- estimate
def _with_scope(monkeypatch, scope):
    real = E.load_yaml

    def fake(name):
        cfg = real(name)
        if name == "judge.yaml":
            cfg["second_judge"] = {"scope": scope}
        return cfg

    monkeypatch.setattr(E, "load_yaml", fake)


def _calls(est, phase, role):
    return sum(
        r["calls"] for r in est["rows"] if r["phase"].startswith(phase) and r["role"] == role
    )


def test_estimate_reflects_labeled_subset_scope(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    _with_scope(monkeypatch, "labeled_subset")
    est = E.build()
    n = est["second_judge"]["of"]
    assert est["second_judge"]["scope"] == "labeled_subset"
    assert load_yaml("judge.yaml")["labeling"]["sample_size"] <= est["second_judge"]["items"] < n
    assert _calls(est, "judge scoring", "judge") == n
    assert _calls(est, "judge scoring", "judge_secondary") == est["second_judge"]["items"]
    assert _calls(est, "utility check", "judge_secondary") == 0


def test_estimate_scope_all_costs_more_second_judge_calls(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    _with_scope(monkeypatch, "labeled_subset")
    subset = E.build()
    _with_scope(monkeypatch, "all")
    full = E.build()
    n = full["second_judge"]["of"]
    assert _calls(full, "judge scoring", "judge_secondary") == n
    assert _calls(full, "utility check", "judge_secondary") == n

    def groq_calls(est):
        return next(p["calls"] for p in est["providers"] if p["provider"] == "groq")

    assert groq_calls(subset) < groq_calls(full)


def test_estimate_prints_days_per_provider(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    est = E.build()
    text = E.render(est)
    assert "Days needed per provider" in text and "Second judge scope: labeled_subset" in text
    providers = {p["provider"]: p for p in est["providers"]}
    assert set(providers) == {"groq"}
    groq = providers["groq"]
    assert groq["days"] and groq["days"] >= 1 and f"{groq['days']} day(s)" in text
    buckets = {b["bucket"] for b in est["budgets"]}
    assert {
        "groq|openai/gpt-oss-120b",
        "groq|qwen/qwen3.8-27b",
        "groq|openai/gpt-oss-20b",
    } <= buckets


def test_estimate_marks_provider_without_daily_limit(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "mistral")
    est = E.build()
    providers = {p["provider"]: p for p in est["providers"]}
    assert providers["mistral"]["days"] is None and "no daily limit configured" in E.render(est)


# ---------------------------------------------------------------------------- smoke
@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    monkeypatch.setenv("ALPHA_TEST_KEY", KEY_A)
    monkeypatch.setenv("BETA_TEST_KEY", KEY_B)
    monkeypatch.setattr(L, "_LIMITERS", {})
    monkeypatch.setattr(L.Q, "_STORES", {})

    def install(handler):
        real = L.LLMClient

        def factory(*a, **k):
            return real(
                mock=False,
                config=config(),
                cache_dir=tmp_path,
                sleep=lambda s: None,
                http_transport=httpx.MockTransport(handler),
            )

        monkeypatch.setattr(L, "LLMClient", factory)

    return install


def _route(alpha, beta):
    def handler(request):
        return (alpha if request.url.host == "alpha.test" else beta)(request)

    return Server(handler)


def _run_cli(monkeypatch, *args):
    from trustgate import cli

    monkeypatch.setattr(sys, "argv", ["trustgate", "smoke", *args])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def test_smoke_reports_402_and_auth_error_without_keys(
    fake_env, monkeypatch, capsys, caplog, tmp_path
):
    caplog.set_level(logging.DEBUG)
    pay = httpx.Response(402, json={"error": {"message": f"Payment required for key {KEY_A}"}})
    auth = httpx.Response(
        401, json={"error": {"message": f"Invalid API Key {KEY_B} Bearer {KEY_B}"}}
    )
    fake_env(_route(lambda r: pay, lambda r: auth))
    assert _run_cli(monkeypatch) == 1
    out = capsys.readouterr()
    lines = out.out.strip().splitlines()
    alpha = next(x for x in lines if x.startswith("alpha"))
    beta = next(x for x in lines if x.startswith("beta"))
    assert "a-model" in alpha and " 402 " in alpha and "plan not activated or no credits" in alpha
    assert "b-model" in beta and "auth error" in beta
    for key in (KEY_A, KEY_B):
        assert key not in out.out + out.err + caplog.text
        for f in tmp_path.rglob("*"):
            if f.is_file():
                assert key not in f.read_text(encoding="utf-8", errors="ignore")


def test_smoke_ok_and_429(fake_env, monkeypatch, capsys):
    limited = httpx.Response(
        429,
        headers={"retry-after": "3"},
        json={"error": {"message": f"Rate limit reached: requests per day {KEY_B}"}},
    )
    fake_env(_route(lambda r: ok("OK"), lambda r: limited))
    assert _run_cli(monkeypatch) == 1
    out = capsys.readouterr().out
    alpha = next(x for x in out.splitlines() if x.startswith("alpha"))
    beta = next(x for x in out.splitlines() if x.startswith("beta"))
    assert " OK " in alpha and " 429 " in beta and "daily quota" in beta
    assert KEY_A not in out and KEY_B not in out


def test_smoke_missing_key_is_auth_error(fake_env, monkeypatch, capsys):
    monkeypatch.delenv("BETA_TEST_KEY")
    fake_env(_route(lambda r: ok("OK"), lambda r: ok("OK")))
    _run_cli(monkeypatch)
    beta = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("beta"))
    assert "auth error" in beta and "BETA_TEST_KEY is not set" in beta


def test_smoke_all_ok_exits_zero(fake_env, monkeypatch, capsys):
    fake_env(_route(lambda r: ok("OK"), lambda r: ok("OK")))
    assert _run_cli(monkeypatch) == 0
    assert capsys.readouterr().out.count(" OK ") == 2
