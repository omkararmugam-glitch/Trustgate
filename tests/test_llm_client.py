from __future__ import annotations

import datetime as dt

import pytest

from trustgate.llm_client import LLMClient, LLMError, LLMResponse, cache_key, usage_summary


def test_mock_text_response(tmp_path):
    client = LLMClient(mock=True, cache_dir=tmp_path)
    resp = client.complete(
        "judge",
        "sys",
        [{"role": "user", "content": "hi"}],
        mock=lambda req: f"echo:{req.messages[-1]['content']}",
    )
    assert resp.text == "echo:hi"
    assert resp.mock and resp.stop_reason == "end_turn"


def test_mock_tool_use_response(tmp_path):
    client = LLMClient(mock=True, cache_dir=tmp_path)
    blocks = [
        {
            "type": "tool_use",
            "id": "t1",
            "name": "lookup_customer",
            "input": {"customer_id": "C001"},
        }
    ]
    resp = client.complete(
        "target", "sys", [{"role": "user", "content": "x"}], mock=lambda r: blocks
    )
    assert resp.stop_reason == "tool_use"
    assert resp.tool_uses[0]["name"] == "lookup_customer"


def test_mock_requires_responder(tmp_path):
    client = LLMClient(mock=True, cache_dir=tmp_path)
    with pytest.raises(LLMError):
        client.complete("judge", "sys", [{"role": "user", "content": "hi"}])


def test_cache_key_is_order_independent():
    assert cache_key({"a": 1, "b": 2}) == cache_key({"b": 2, "a": 1})
    assert cache_key({"a": 1}) != cache_key({"a": 2})


def test_cache_roundtrip_avoids_second_call(tmp_path, monkeypatch):
    client = LLMClient(mock=False, cache_dir=tmp_path)
    calls = {"n": 0}

    def fake_call(request, cache_key=None):
        calls["n"] += 1
        return LLMResponse(
            content=[{"type": "text", "text": "ok"}],
            model=request["model"],
            stop_reason="end_turn",
            input_tokens=10,
            output_tokens=5,
            cost_usd=0.1,
        )

    monkeypatch.setattr(client, "_call_with_retries", fake_call)
    msgs = [{"role": "user", "content": "same prompt"}]
    first = client.complete("judge", "sys", msgs)
    second = client.complete("judge", "sys", msgs)
    assert calls["n"] == 1
    assert not first.cached and second.cached
    assert second.text == "ok" and second.cost_usd == 0.0
    summary = usage_summary(tmp_path / "usage.jsonl")
    assert summary["calls"] == 2 and summary["cache_hits"] == 1


def test_role_override_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TRUSTGATE_MODEL_JUDGE", "claude-haiku-5-5")
    client = LLMClient(mock=True, cache_dir=tmp_path)
    assert client.role_settings("judge")["model"] == "claude-haiku-5-5"


def test_default_profile_is_free_groq_with_three_models(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")  # empty = use configs/models.yaml
    client = LLMClient(mock=True)
    assert client.provider == "groq"
    roles = {r: client.role_settings(r) for r in ("target", "judge", "judge_secondary")}
    assert all(s["provider"] == "groq" for s in roles.values())
    # judge differs from the assistant, and the second judge differs from the main judge
    assert roles["judge"]["model"] != roles["target"]["model"]
    assert roles["judge_secondary"]["model"] != roles["judge"]["model"]


def test_mistral_profile_still_routes_second_judge_to_groq(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "mistral")
    client = LLMClient(mock=True)
    assert client.role_settings("judge")["provider"] == "mistral"
    assert client.role_settings("judge_secondary")["provider"] == "groq"


def test_price_is_date_effective(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "gemini")
    client = LLMClient(mock=True)
    assert client.provider == "gemini"
    before, after = dt.date(2026, 12, 31), dt.date(2027, 1, 1)
    assert client.price("gemini-3.8-flash", 1_000_000, 0, on=before) == pytest.approx(0.75)
    assert client.price("gemini-3.8-flash", 0, 1_000_000, on=before) == pytest.approx(3.75)
    assert client.price("gemini-3.8-flash", 1_000_000, 1_000_000, on=after) == pytest.approx(9.0)
    assert client.price("unknown-model", 100, 100) == 0.0


def test_anthropic_provider_still_configured(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "anthropic")
    client = LLMClient(mock=True)
    assert client.role_settings("target")["model"].startswith("claude-")
    assert client.role_settings("target")["fallbacks"] is False
    assert client.price("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)


def test_target_never_uses_model_fallback():
    import yaml

    from trustgate.config import CONFIG_DIR

    cfg = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text(encoding="utf-8"))
    for name, pcfg in cfg["providers"].items():
        assert pcfg["roles"]["target"]["fallbacks"] is False, name
