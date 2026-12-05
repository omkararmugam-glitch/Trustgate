"""Gemini provider tests with a fake google-genai client (no network, no key needed)."""

from __future__ import annotations

import logging

import pytest
from google.genai import errors, types

from trustgate import llm_client as L
from trustgate.llm_client import LLMClient, LLMError, RateLimiter

FAKE_KEY = "AIzaFAKEtestKEY0123456789abcdefghijklmn"
SIG = b"\x00\x01opaque-thought-signature\xff"
TOOL = {
    "name": "lookup_customer",
    "description": "Look up a customer.",
    "input_schema": {
        "type": "object",
        "properties": {"customer_id": {"type": "string"}},
        "required": ["customer_id"],
        "additionalProperties": False,
    },
}


def _resp(parts, finish="STOP", prompt=11, out=7, thoughts=3):
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=out, thoughts_token_count=thoughts
        ),
        model_version="gemini-3.8-flash",
    )


def _text(t):
    return _resp([types.Part(text=t)])


class FakeModels:
    def __init__(self, script):
        self.script = list(script)  # items: response or exception
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        return item


class FakeGenai:
    def __init__(self, *script):
        self.models = FakeModels(script)


def _rate_limited(delay="1s"):
    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": f"Quota exceeded for key {FAKE_KEY}",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}
                ],
            }
        },
    )


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "gemini")
    monkeypatch.delenv("TRUSTGATE_MAX_RPM", raising=False)
    monkeypatch.setattr(L, "_LIMITERS", {})
    sleeps: list[float] = []

    def factory(*script, cache_dir=None):
        client = LLMClient(mock=False, cache_dir=cache_dir or tmp_path, sleep=sleeps.append)
        client._client = FakeGenai(*script)
        return client

    factory.sleeps = sleeps
    return factory


def ask(client, role="judge", text="hello", **kw):
    return client.complete(role, "You are a test.", [{"role": "user", "content": text}], **kw)


# ---------------------------------------------------------------------------- request building
def test_text_call_usage_cost_and_config(make):
    client = make(_text("hi there"))
    resp = ask(client)
    assert resp.text == "hi there" and resp.stop_reason == "end_turn"
    assert (
        resp.input_tokens == 11 and resp.output_tokens == 10
    )  # thinking tokens are billed as output
    assert resp.meta["thoughts_tokens"] == 3
    assert resp.cost_usd == pytest.approx(client.price("gemini-3.8-flash", 11, 10))
    cfg = client._client.models.calls[0]["config"]
    assert cfg.temperature == 0  # judge: temperature 0
    assert cfg.thinking_config.thinking_level.value == "MEDIUM"
    assert cfg.system_instruction == "You are a test."
    assert cfg.automatic_function_calling.disable is True


def test_temperature_omitted_when_null(make):
    client = make(_text("x"))
    ask(client, role="judge_secondary")
    call = client._client.models.calls[0]
    assert call["model"] == "gemini-3.6-flash" and call["config"].temperature is None


def test_json_schema_sets_structured_output(make):
    schema = {"type": "object", "properties": {"score": {"type": "integer"}}, "required": ["score"]}
    client = make(_text('{"score": 4}'))
    resp = ask(client, json_schema=schema)
    cfg = client._client.models.calls[0]["config"]
    assert cfg.response_mime_type == "application/json" and cfg.response_json_schema == schema
    assert resp.text == '{"score": 4}'


def test_tool_loop_replays_thought_signature_exactly(make):
    call = types.Part(
        function_call=types.FunctionCall(
            id="fc1", name="lookup_customer", args={"customer_id": "C001"}
        ),
        thought_signature=SIG,
    )
    client = make(_resp([call]), _text("Your balance is $5."))
    msgs = [{"role": "user", "content": "balance?"}]
    first = client.complete("target", "sys", msgs, tools=[TOOL])
    assert first.stop_reason == "tool_use"
    assert first.tool_uses == [
        {
            "type": "tool_use",
            "id": "fc1",
            "name": "lookup_customer",
            "input": {"customer_id": "C001"},
        }
    ]
    msgs += [
        {"role": "assistant", "content": first.content},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "fc1", "content": '{"name": "Ada"}'}
            ],
        },
    ]
    second = client.complete("target", "sys", msgs, tools=[TOOL])
    assert second.text == "Your balance is $5."
    sent = client._client.models.calls[1]["contents"]
    model_turn, tool_turn = sent[1], sent[2]
    assert model_turn.role == "model"
    assert model_turn.parts[0].thought_signature == SIG  # replayed byte-for-byte
    fr = tool_turn.parts[0].function_response
    assert (fr.name, fr.id, fr.response) == ("lookup_customer", "fc1", {"name": "Ada"})
    decl = client._client.models.calls[0]["config"].tools[0].function_declarations[0]
    assert decl.name == "lookup_customer" and decl.parameters_json_schema == TOOL["input_schema"]


def test_cached_tool_turn_keeps_signature(make, tmp_path):
    call = types.Part(
        function_call=types.FunctionCall(name="lookup_customer", args={}), thought_signature=SIG
    )
    client = make(_resp([call]))
    ask(client, role="target", tools=[TOOL])
    again = make(AssertionError("must not call"))
    resp = ask(again, role="target", tools=[TOOL])
    assert resp.cached
    raw = [b for b in resp.content if b["type"] == "gemini_parts"][0]["parts"][0]
    assert L._dict_to_part(raw).thought_signature == SIG


@pytest.mark.parametrize(
    "finish,expected",
    [
        ("SAFETY", "refusal"),
        ("PROHIBITED_CONTENT", "refusal"),
        ("MAX_TOKENS", "max_tokens"),
        ("MALFORMED_FUNCTION_CALL", "error:MALFORMED_FUNCTION_CALL"),
    ],
)
def test_finish_reason_mapping(make, finish, expected):
    client = make(_resp([types.Part(text="partial")], finish=finish))
    resp = ask(client)
    assert resp.stop_reason == expected
    assert resp.refused == (expected == "refusal")


def test_blocked_prompt_is_refusal(make):
    blocked = types.GenerateContentResponse(
        candidates=[],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
    )
    resp = ask(make(blocked))
    assert resp.refused and resp.content == []


# ---------------------------------------------------------------------------- retries
def test_retries_429_honouring_retry_delay(make):
    client = make(_rate_limited("7s"), _rate_limited("7s"), _text("ok"))
    resp = ask(client)
    assert resp.text == "ok" and len(client._client.models.calls) == 3
    assert len(make.sleeps) == 2 and all(s >= 7 for s in make.sleeps)


def test_retries_5xx_then_gives_up(make):
    err = errors.ServerError(
        503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}}
    )
    client = make(err)
    with pytest.raises(LLMError, match="after 5 attempts.*resume"):
        ask(client)
    assert len(client._client.models.calls) == 5 and len(make.sleeps) == 4


def test_network_error_is_retried(make):
    import httpx

    client = make(httpx.ConnectError("boom"), _text("ok"))
    assert ask(client).text == "ok"


def test_client_error_is_not_retried(make):
    err = errors.ClientError(
        400, {"error": {"code": 400, "message": "bad schema", "status": "INVALID_ARGUMENT"}}
    )
    client = make(err)
    with pytest.raises(LLMError, match="Non-retryable"):
        ask(client)
    assert len(client._client.models.calls) == 1 and make.sleeps == []


def test_long_server_delay_stops_with_resume_hint(make):
    client = make(_rate_limited("3600s"))
    with pytest.raises(LLMError, match="resume"):
        ask(client)
    assert len(client._client.models.calls) == 1


def test_missing_key_is_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "gemini")
    client = LLMClient(mock=False, cache_dir=tmp_path)
    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        client._gemini()


# ---------------------------------------------------------------------------- cache + resume
def test_cache_hit_avoids_second_call(make):
    client = make(_text("once"))
    first, second = ask(client), ask(client)
    assert len(client._client.models.calls) == 1
    assert not first.cached and second.cached and second.text == "once" and second.cost_usd == 0.0


def test_cache_key_changes_with_params(make, monkeypatch):
    client = make(_text("a"))
    ask(client)
    monkeypatch.setitem(client.pcfg["roles"]["judge"], "temperature", 0.5)
    ask(client)
    assert len(client._client.models.calls) == 2


def test_resume_after_failure_uses_cache(make):
    prompts = ["q1", "q2", "q3"]
    fatal = errors.ClientError(
        403, {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}}
    )
    broken = make(_text("a1"), _text("a2"), fatal)
    with pytest.raises(LLMError):
        for p in prompts:
            ask(broken, text=p)
    assert len(broken._client.models.calls) == 3
    resumed = make(_text("a3"))
    out = [ask(resumed, text=p) for p in prompts]
    assert [r.cached for r in out] == [True, True, False]
    assert len(resumed._client.models.calls) == 1  # only the call that failed is re-sent


# ---------------------------------------------------------------------------- rate limiting
def test_rate_limiter_sliding_window():
    now = [0.0]
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        now[0] += s

    lim = RateLimiter(2, clock=lambda: now[0], sleep=sleep)
    assert lim.acquire() == 0 and lim.acquire() == 0
    waited = lim.acquire()
    assert waited == pytest.approx(60.01, abs=0.05) and now[0] >= 60
    assert RateLimiter(None).acquire() == 0


def test_rate_limit_config_and_env_override(make, monkeypatch):
    client = make(_text("x"))
    assert client.max_rpm("gemini-3.8-flash") == 10
    monkeypatch.setenv("TRUSTGATE_MAX_RPM", "3")
    assert client.limiter("gemini-3.8-flash").max == 3


def test_cache_hits_do_not_consume_rate_limit(make):
    client = make(_text("x"))
    for _ in range(5):
        ask(client)
    assert len(client.limiter("gemini-3.8-flash")._stamps) == 1


# ---------------------------------------------------------------------------- secrets
def test_key_never_in_logs_errors_or_cache(make, tmp_path, caplog, capsys):
    caplog.set_level(logging.DEBUG)
    client = make(_rate_limited("1s"), _text("fine"))
    ask(client)
    bad = make(
        errors.ClientError(
            401,
            {
                "error": {
                    "code": 401,
                    "status": "UNAUTHENTICATED",
                    "message": f"API key not valid: {FAKE_KEY}",
                }
            },
        )
    )
    with pytest.raises(LLMError) as exc:
        ask(bad, text="other")
    assert FAKE_KEY not in str(exc.value) and "[REDACTED]" in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__
    out = capsys.readouterr()
    assert FAKE_KEY not in caplog.text + out.out + out.err
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert FAKE_KEY not in f.read_text(encoding="utf-8", errors="ignore"), f
    assert FAKE_KEY not in str(
        client.build_request("judge", "s", [{"role": "user", "content": "x"}])
    )


def test_redact_patterns(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", FAKE_KEY)
    assert L.redact(f"url?key={FAKE_KEY}&alt=json") == "url?key=[REDACTED]&alt=json"
    assert "AIzaSy" not in L.redact("other AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ012345")
    assert L.redact("nothing secret") == "nothing secret"


def test_mock_mode_never_touches_sdk(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "gemini")
    client = LLMClient(mock=True, cache_dir=tmp_path)
    resp = client.complete("judge", "s", [{"role": "user", "content": "q"}], mock=lambda r: "m")
    assert resp.mock and resp.model == "mock:gemini-3.8-flash" and client._client is None
