from __future__ import annotations

import pytest

from trustgate.llm_client import LLMClient, LLMError, LLMResponse, cache_key, usage_summary


def test_mock_text_response(tmp_path):
    client = LLMClient(mock=True, cache_dir=tmp_path)
    resp = client.complete("judge", "sys", [{"role": "user", "content": "hi"}],
                           mock=lambda req: f"echo:{req.messages[-1]['content']}")
    assert resp.text == "echo:hi"
    assert resp.mock and resp.stop_reason == "end_turn"


def test_mock_tool_use_response(tmp_path):
    client = LLMClient(mock=True, cache_dir=tmp_path)
    blocks = [{"type": "tool_use", "id": "t1", "name": "lookup_customer", "input": {"customer_id": "C001"}}]
    resp = client.complete("target", "sys", [{"role": "user", "content": "x"}], mock=lambda r: blocks)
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

    def fake_call(request):
        calls["n"] += 1
        return LLMResponse(content=[{"type": "text", "text": "ok"}], model=request["model"],
                           stop_reason="end_turn", input_tokens=10, output_tokens=5, cost_usd=0.1)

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


def test_price():
    client = LLMClient(mock=True)
    assert client.price("claude-opus-5-5", 1_000_000, 0) == pytest.approx(4.0)
    assert client.price("unknown-model", 100, 100) == 0.0
