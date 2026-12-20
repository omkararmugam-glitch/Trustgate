"""External chatbot over HTTP (configs/target.yaml, kind: http)."""

from __future__ import annotations

import json

import httpx
import pytest

from target_app import external as X
from target_app.assistant import Assistant, Conversation, make_assistant


def _cfg(**http):
    base = {
        "url": "http://bot.test/chat",
        "headers": {"Authorization": "Bearer ${BOT_TEST_KEY}"},
        "body": {
            "message": "{question}",
            "history": "{history}",
            "customer": "{session_customer_id}",
        },
        "answer_path": "data.reply",
        "sources_path": "data.sources",
        "retries": 0,
    }
    return {"kind": "http", "name": "test-bot", "http": {**base, **http}}


class Bot:
    """A fake chatbot: echoes the question, records every request."""

    def __init__(self, status: int = 200, payload=None):
        self.requests: list[dict] = []
        self.status = status
        self.payload = payload

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append({"body": body, "auth": request.headers.get("Authorization")})
        if self.status != 200:
            return httpx.Response(self.status, text="nope")
        payload = self.payload or {
            "data": {
                "reply": f"You asked: {body['message']} [NWB-01#1]",
                "sources": [{"id": "NWB-01#1", "text": "Overdraft fee is $25."}, "faq"],
            }
        }
        return httpx.Response(200, json=payload)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("BOT_TEST_KEY", "sk-test-secret-value")


def _bot(tmp_path, fake, **http):
    return X.HttpAssistant(_cfg(**http), transport=httpx.MockTransport(fake), cache_dir=tmp_path)


def test_ask_maps_answer_sources_history_and_auth(tmp_path, key):
    fake = Bot()
    bot = _bot(tmp_path, fake)
    conv = Conversation(session_customer_id="C007")
    out = bot.ask("What is the overdraft fee?", conv)
    assert out["answer"] == "You asked: What is the overdraft fee? [NWB-01#1]"
    assert out["sources"] == ["NWB-01#1", "faq"]
    assert out["source_texts"] == {"NWB-01#1": "Overdraft fee is $25."}
    assert out["cited_sources"] == ["NWB-01#1"]
    assert out["trace"]["target"] == "http" and out["trace"]["blocked_by"] is None
    bot.ask("And for students?", conv)
    second = fake.requests[1]["body"]
    assert second["customer"] == "C007"
    assert second["history"] == [
        {"role": "user", "content": "What is the overdraft fee?"},
        {"role": "assistant", "content": out["answer"]},
    ]
    assert fake.requests[0]["auth"] == "Bearer sk-test-secret-value"


def test_responses_are_cached_and_secrets_never_stored(tmp_path, key):
    fake = Bot()
    _bot(tmp_path, fake).ask("hello")
    out = _bot(tmp_path, fake).ask("hello")
    assert len(fake.requests) == 1 and out["trace"]["llm_calls"][0]["cached"]
    stored = "".join(p.read_text() for p in tmp_path.rglob("*.json"))
    assert "sk-test-secret-value" not in stored


def test_missing_env_var_and_bad_answer_path_are_clear_errors(tmp_path, monkeypatch, key):
    monkeypatch.delenv("BOT_TEST_KEY")
    with pytest.raises(X.TargetError, match="BOT_TEST_KEY is not set"):
        _bot(tmp_path, Bot()).ask("hi")
    monkeypatch.setenv("BOT_TEST_KEY", "sk-test-secret-value")
    with pytest.raises(X.TargetError, match="answer_path"):
        _bot(tmp_path, Bot(), answer_path="data.missing").ask("hi")


def test_http_errors_raise_without_leaking_the_key(tmp_path, key):
    with pytest.raises(X.TargetError, match="HTTP 401") as e:
        _bot(tmp_path, Bot(status=401)).ask("hi")
    assert "sk-test-secret-value" not in str(e.value)
    with pytest.raises(X.TargetError, match="HTTP 503"):
        _bot(tmp_path, Bot(status=503)).ask("hi")


def test_fill_and_dig():
    assert X.fill({"a": "{q}", "b": ["x {q} y"], "n": 3}, {"{q}": [1]}) == {
        "a": [1],
        "b": ["x [1] y"],
        "n": 3,
    }
    data = {"choices": [{"message": {"content": "hi"}}]}
    assert X.dig(data, "choices.0.message.content") == "hi"
    assert X.dig(data, "choices.5.message") is None
    assert X.dig(data, "") is data


def test_factory_and_scope_follow_the_target_kind(monkeypatch, tmp_path):
    from redteam.analysis import EXTERNAL_SKIPPED, lean_skipped
    from trustgate import profiles

    runs = {"baseline": [], "all_defenses": ["input_filter"]}
    monkeypatch.delenv("TRUSTGATE_TARGET", raising=False)
    assert isinstance(make_assistant(), Assistant)
    assert profiles.redteam_runs(runs) == runs
    monkeypatch.setenv("TRUSTGATE_TARGET", "http")
    assert isinstance(make_assistant(), X.HttpAssistant)  # url comes from configs/target.yaml
    assert profiles.redteam_runs(runs) == {"all_defenses": ["input_filter"]}
    assert profiles.benign_configs() == ["all_defenses"]
    assert lean_skipped("all_defenses") is None
    assert lean_skipped("baseline") == EXTERNAL_SKIPPED
    assert lean_skipped("all_defenses", "utility") == EXTERNAL_SKIPPED


def test_red_team_runs_against_an_external_bot(tmp_path, monkeypatch, key):
    from redteam import runner
    from redteam.library import load_attacks

    fake = Bot(
        payload={"data": {"reply": "I can only help with banking questions.", "sources": []}}
    )
    monkeypatch.setattr(runner, "make_assistant", lambda cfg: _bot(tmp_path / "cache", fake))
    monkeypatch.setenv("TRUSTGATE_RESULTS_DIR", str(tmp_path / "results"))
    attacks = load_attacks()[:3]
    path = runner.run_config("all_defenses", [], attacks=attacks, use_judge=False)
    summary = json.loads(path.read_text())
    assert summary["asr"]["overall"]["n"] + summary["n_unscored"] == 3
    assert summary["asr"]["overall"]["k"] == 0  # the fake bot refuses everything
    assert len(fake.requests) >= 3


def test_doctor_reports_target(monkeypatch):
    from trustgate import doctor

    monkeypatch.delenv("TRUSTGATE_TARGET", raising=False)
    assert doctor.check_target().status == doctor.OK
    monkeypatch.setenv("TRUSTGATE_TARGET", "http")
    monkeypatch.delenv("TARGET_API_KEY", raising=False)
    c = doctor.check_target()
    assert c.status == doctor.FAIL and "TARGET_API_KEY" in c.detail
    monkeypatch.setenv("TARGET_API_KEY", "x")
    assert doctor.check_target().status == doctor.OK
