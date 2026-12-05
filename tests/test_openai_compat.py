"""OpenAI-compatible provider with a mocked HTTP transport (no network, no real key)."""

from __future__ import annotations

import datetime as dt
import json
import logging

import httpx
import pytest

from trustgate import llm_client as L
from trustgate import openai_compat as OC
from trustgate.errors import QuotaExhausted
from trustgate.llm_client import LLMClient, LLMError

KEY_A = "mistralFAKEkey0123456789abcdefXYZ"
KEY_B = "gsk_FAKEgroqKEY0123456789abcdefghijkl"
TOOL = {
    "name": "lookup_customer",
    "description": "Look up a customer.",
    "input_schema": {
        "type": "object",
        "properties": {"customer_id": {"type": "string"}},
        "required": ["customer_id"],
    },
}


def config(rpd=None, tpd=None):
    lim = {
        "scope": "provider",
        "default": {"requests_per_minute": None, "requests_per_day": rpd, "tokens_per_day": tpd},
    }
    return {
        "provider": "alpha",
        "providers": {
            "alpha": {
                "kind": "openai_compatible",
                "base_url": "https://alpha.test/v1",
                "api_key_env": "ALPHA_TEST_KEY",
                "limits": lim,
                "pricing_per_mtok": {"a-model": {"input": 1.0, "output": 2.0}},
                "roles": {
                    "target": {
                        "model": "a-model",
                        "temperature": None,
                        "max_tokens": 100,
                        "fallbacks": False,
                    },
                    "judge": {
                        "model": "a-model",
                        "temperature": 0,
                        "max_tokens": 100,
                        "fallbacks": False,
                    },
                    "judge_secondary": {
                        "provider": "beta",
                        "model": "b-model",
                        "temperature": 0,
                        "reasoning_effort": "medium",
                        "max_tokens": 100,
                        "fallbacks": False,
                    },
                },
            },
            "beta": {
                "kind": "openai_compatible",
                "base_url": "https://beta.test/openai/v1",
                "api_key_env": "BETA_TEST_KEY",
                "max_tokens_field": "max_completion_tokens",
                "limits": {"scope": "model", "default": {}},
            },
        },
        "retry": {
            "max_attempts": 4,
            "base_delay_s": 1.0,
            "max_delay_s": 5.0,
            "max_retry_after_s": 300,
        },
    }


def ok(text="hello", **extra):
    return httpx.Response(
        200,
        json={
            "model": "a-model",
            "choices": [
                {
                    "message": {"role": "assistant", "content": text, **extra},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5},
        },
    )


class Server:
    """Scripted fake provider; records every request."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return item(request) if callable(item) else item

    def bodies(self):
        return [json.loads(r.content) for r in self.requests]


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    monkeypatch.delenv("TRUSTGATE_MAX_RPM", raising=False)
    monkeypatch.setenv("ALPHA_TEST_KEY", KEY_A)
    monkeypatch.setenv("BETA_TEST_KEY", KEY_B)
    monkeypatch.setattr(L, "_LIMITERS", {})
    monkeypatch.setattr(L.Q, "_STORES", {})
    sleeps: list[float] = []
    day = [dt.datetime(2026, 12, 2, 12, tzinfo=dt.UTC)]

    def factory(server, cfg=None, cache_dir=None):
        return LLMClient(
            mock=False,
            config=cfg or config(),
            cache_dir=cache_dir or tmp_path,
            sleep=sleeps.append,
            http_transport=httpx.MockTransport(server),
            now=lambda: day[0],
        )

    factory.sleeps, factory.day = sleeps, day
    return factory


def ask(client, role="judge", text="hi", **kw):
    return client.complete(role, "You are a test.", [{"role": "user", "content": text}], **kw)


# ---------------------------------------------------------------------------- requests
def test_text_call_body_headers_usage_and_cost(make):
    server = Server(ok("hi there"))
    client = make(server)
    resp = ask(client, json_schema={"type": "object", "properties": {"a": {"type": "integer"}}})
    assert resp.text == "hi there" and resp.stop_reason == "end_turn"
    assert (resp.input_tokens, resp.output_tokens) == (12, 5)
    assert resp.cost_usd == pytest.approx((12 * 1.0 + 5 * 2.0) / 1e6)
    req = server.requests[0]
    assert str(req.url) == "https://alpha.test/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY_A}"
    body = server.bodies()[0]
    assert body["messages"][0] == {"role": "system", "content": "You are a test."}
    assert body["temperature"] == 0 and body["max_tokens"] == 100
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"]["properties"]["a"]["type"] == "integer"


def test_role_can_route_to_another_provider(make):
    server = Server(ok("from beta"))
    client = make(server)
    resp = ask(client, role="judge_secondary")
    assert resp.text == "from beta"
    req = server.requests[0]
    assert str(req.url) == "https://beta.test/openai/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY_B}"
    body = server.bodies()[0]
    assert body["max_completion_tokens"] == 100 and "max_tokens" not in body
    assert body["reasoning_effort"] == "medium"
    rows = [json.loads(x) for x in (client.usage_log).read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["provider"] == "beta"


def test_tool_loop_round_trip(make):
    call = {
        "id": "abc123XYZ",
        "type": "function",
        "function": {"name": "lookup_customer", "arguments": json.dumps({"customer_id": "C001"})},
    }
    server = Server(
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "", "tool_calls": [call]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        ),
        ok("C001 has a balance."),
    )
    client = make(server)
    msgs = [{"role": "user", "content": "balance for C001?"}]
    first = client.complete("target", "sys", msgs, tools=[TOOL])
    assert first.stop_reason == "tool_use"
    assert first.tool_uses == [
        {
            "type": "tool_use",
            "id": "abc123XYZ",
            "name": "lookup_customer",
            "input": {"customer_id": "C001"},
        }
    ]
    msgs += [
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "abc123XYZ",
                    "content": json.dumps({"balance": 10}),
                }
            ],
        },
    ]
    second = client.complete("target", "sys", msgs, tools=[TOOL])
    assert second.text == "C001 has a balance."
    sent = server.bodies()[1]
    assert sent["tools"][0]["function"]["name"] == "lookup_customer"
    assert sent["messages"][2]["tool_calls"][0]["id"] == "abc123XYZ"
    assert sent["messages"][3] == {
        "role": "tool",
        "tool_call_id": "abc123XYZ",
        "content": '{"balance": 10}',
    }


@pytest.mark.parametrize(
    "finish,expected",
    [("length", "max_tokens"), ("content_filter", "refusal"), ("weird", "error:weird")],
)
def test_finish_reason_mapping(finish, expected):
    _, stop, *_ = OC.from_openai_response(
        {"choices": [{"message": {"content": "x"}, "finish_reason": finish}]}
    )
    assert stop == expected


def test_mistral_chunked_content_is_joined():
    blocks, stop, *_ = OC.from_openai_response(
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "thinking", "thinking": "..."},
                            {"type": "text", "text": "a"},
                            {"type": "text", "text": "b"},
                        ]
                    },
                    "finish_reason": "stop",
                }
            ]
        }
    )
    assert blocks == [{"type": "text", "text": "ab"}] and stop == "end_turn"


# ---------------------------------------------------------------------------- 429 / retries
def test_429_honours_retry_after_header(make):
    limited = httpx.Response(
        429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}}
    )
    server = Server(limited, limited, ok("done"))
    resp = ask(make(server))
    assert resp.text == "done" and len(server.requests) == 3
    assert len(make.sleeps) == 2 and all(s >= 7 for s in make.sleeps)


def test_backoff_is_exponential_without_retry_after(make, monkeypatch):
    monkeypatch.setattr(L.random, "random", lambda: 0.5)  # jitter factor 1.0
    err = httpx.Response(503, json={"error": {"message": "overloaded"}})
    with pytest.raises(LLMError, match="after 4 attempts.*resume"):
        ask(make(Server(err)))
    assert make.sleeps == [1.0, 2.0, 4.0]


def test_daily_429_stops_cleanly_and_blocks_further_calls(make):
    daily = httpx.Response(
        429,
        headers={"retry-after": "2"},
        json={
            "error": {
                "message": "Rate limit reached for model on requests per day (RPD): Limit 1000, Used 1000"
            }
        },
    )
    server = Server(daily)
    client = make(server)
    with pytest.raises(
        QuotaExhausted, match="daily quota reached, rerun tomorrow to resume"
    ) as exc:
        ask(client)
    assert "provider: alpha, model: a-model" in str(exc.value)
    assert (exc.value.provider, exc.value.model) == ("alpha", "a-model")
    with pytest.raises(QuotaExhausted, match="provider: alpha, model: a-model"):
        ask(client, text="another")  # no network: bucket is marked for the day
    assert len(server.requests) == 1 and make.sleeps == []


def test_long_retry_after_means_quota_exhausted(make):
    server = Server(
        httpx.Response(429, headers={"retry-after": "54000"}, json={"error": {"message": "quota"}})
    )
    with pytest.raises(QuotaExhausted, match="wait 54000s"):
        ask(make(server))


def test_configured_rpd_stops_before_network(make):
    server = Server(ok("a"))
    client = make(server, cfg=config(rpd=2))
    ask(client, text="1")
    ask(client, text="2")
    with pytest.raises(
        QuotaExhausted, match=r"provider: alpha, model: a-model; requests_per_day 2/2"
    ):
        ask(client, text="3")
    assert len(server.requests) == 2


def test_schema_failure_400_returns_raw_output_not_an_error(make):
    bad = httpx.Response(
        400,
        json={
            "error": {
                "message": "Failed to generate JSON. Please adjust your prompt.",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": '{"scores": {"faithfulness": 4}',
            }
        },
    )
    server = Server(bad)
    resp = ask(make(server), json_schema={"type": "object"})
    assert resp.stop_reason == "error:json_validate_failed"
    assert resp.text == '{"scores": {"faithfulness": 4}'  # the caller's parser decides what to do
    assert len(server.requests) == 1 and make.sleeps == []  # not retried as a transport error


def test_other_400_is_still_an_error(make):
    server = Server(
        httpx.Response(400, json={"error": {"message": "bad request", "code": "invalid_value"}})
    )
    with pytest.raises(LLMError, match="Non-retryable"):
        ask(make(server))


def test_402_is_not_retried_and_explains(make):
    server = Server(
        httpx.Response(402, json={"error": {"message": "Payment required", "code": "2314"}})
    )
    with pytest.raises(LLMError, match="no paid API access"):
        ask(make(server))
    assert len(server.requests) == 1 and make.sleeps == []


def test_retry_after_parsing():
    now = dt.datetime(2026, 12, 2, 12, 0, 0, tzinfo=dt.UTC)
    assert OC.parse_retry_after({"retry-after": "7"}) == 7.0
    assert OC.parse_retry_after({"retry-after-ms": "1500"}) == 1.5
    assert OC.parse_retry_after({"retry-after": "Wed, 02 Dec 2026 12:00:30 GMT"}, now) == 30.0
    assert OC.parse_retry_after({}) is None and OC.parse_retry_after(None) is None


def test_missing_key_is_clear_error(make, monkeypatch):
    monkeypatch.delenv("ALPHA_TEST_KEY")
    with pytest.raises(LLMError, match="ALPHA_TEST_KEY is not set"):
        ask(make(Server(ok())))


# ---------------------------------------------------------------------------- secrets
def test_keys_never_in_logs_cache_state_or_errors(make, tmp_path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    echo_key = httpx.Response(
        401, json={"error": {"message": f"Invalid key {KEY_A} (Bearer {KEY_A})"}}
    )
    limited = httpx.Response(
        429, headers={"retry-after": "1"}, json={"error": {"message": f"slow {KEY_B}"}}
    )
    client = make(Server(ok("fine")))
    ask(client)  # cache + usage log + quota state written
    ask(make(Server(limited, ok("later"))), role="judge_secondary")
    with pytest.raises(LLMError) as exc:
        ask(make(Server(echo_key)), text="other")
    assert KEY_A not in str(exc.value) and "[REDACTED]" in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__
    out = capsys.readouterr()
    for key in (KEY_A, KEY_B):
        assert key not in caplog.text + out.out + out.err
        for f in tmp_path.rglob("*"):
            if f.is_file():
                assert key not in f.read_text(encoding="utf-8", errors="ignore"), f
        assert key not in json.dumps(
            client.build_request("judge", "s", [{"role": "user", "content": "x"}])
        )
    assert (tmp_path / "quota_state.json").exists() and (tmp_path / "usage.jsonl").exists()


def test_redact_known_shapes():
    assert "gsk_" not in L.redact("key gsk_" + "a" * 40)
    assert "csk-" not in L.redact("key csk-" + "b" * 40)
    assert L.redact("Authorization: Bearer abc.def-123") == "Authorization: Bearer [REDACTED]"
