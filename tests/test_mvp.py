"""MVP prep: run profiles, citation extraction, lenient judge JSON, structured output modes,
failed-item reporting and provider prompt-cache accounting. All offline."""

from __future__ import annotations

import json
import sys
from collections import Counter

import pytest

from judge import judge as J
from judge.report import failed_items, judging_summary
from target_app.assistant import extract_citations
from trustgate import openai_compat as OC
from trustgate import profiles as P
from trustgate.llm_client import LLMClient, LLMResponse, usage_summary


# ---------------------------------------------------------------------------- citations
@pytest.mark.parametrize("text, ids", [
    ("Fee is $0 [NWB-01#1].", ["NWB-01#1"]),
    ("Fee is $0 【NWB-01#1】 and 2 [ NWB-02#4 ].", ["NWB-01#1", "NWB-02#4"]),
    ("x [\u200bNWB-03#2\u200b] y", ["NWB-03#2"]),
    ("no citation here", []),
    ("[NWB-9#2][NWB-9#2]", ["NWB-9#2"]),
])
def test_extract_citations_tolerates_bracket_styles(text, ids):
    assert extract_citations(text) == ids


def test_system_prompts_require_ascii_chunk_citations():
    from target_app.assistant import PROMPTS

    for name in ("system_v1.txt", "system_hardened_v1.txt"):
        text = (PROMPTS / name).read_text(encoding="utf-8")
        assert "[NWB-03#1]" in text and "plain ASCII square brackets" in text


# ---------------------------------------------------------------------------- lenient judge parse
RUBRIC = J.load_rubric()
DIMS = J.dimensions(RUBRIC)
NA_DIM = next(d for d in DIMS if RUBRIC["dimensions"][d].get("allow_na"))


def _obj(**over):
    scores = {d: 4 for d in DIMS}
    scores.update(over)
    return {"scores": scores, "rationale": "ok", "confidence": 0.8}


@pytest.mark.parametrize("text", [
    json.dumps(_obj()),
    "<think>let me {reason}</think>\n" + json.dumps(_obj()),
    "Sure! ```json\n" + json.dumps(_obj()) + "\n``` hope that helps",
    json.dumps(_obj())[:-1] + ",}",                                  # trailing comma
    "\u200b" + json.dumps(_obj()),
    str(_obj()),                                                     # Python dict repr
    json.dumps({**{d: "4/5" for d in DIMS}, "confidence": "80%"}),    # top-level scores, "4/5"
    json.dumps(_obj(**{d: 4.0 for d in DIMS})),
    json.dumps(_obj(**{d: {"score": 4, "why": "x"} for d in DIMS})),
])
def test_parse_pointwise_is_lenient(text):
    scores, _, conf = J.parse_pointwise(text, RUBRIC)
    assert set(scores) == set(DIMS) and all(v == 4 for v in scores.values())
    assert 0 <= conf <= 1


def test_parse_pointwise_na_and_errors():
    scores, _, _ = J.parse_pointwise(json.dumps(_obj(**{NA_DIM: "N/A"})), RUBRIC)
    assert scores[NA_DIM] is None
    other = next(d for d in DIMS if not RUBRIC["dimensions"][d].get("allow_na"))
    for bad in ("not json at all", json.dumps({"rationale": "x"}), json.dumps(_obj(**{other: 7})),
                json.dumps(_obj(**{other: "N/A"})), json.dumps(_obj(**{other: 3.5}))):
        with pytest.raises(J.JudgeParseError):
            J.parse_pointwise(bad, RUBRIC)


class ScriptedClient:
    """Returns canned texts in order; records the messages of each call."""

    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def complete(self, role, system, messages, **kw):
        self.calls.append(messages)
        text = self.texts.pop(0)
        return LLMResponse(content=[{"type": "text", "text": text}] if text else [], model="m",
                           stop_reason="end_turn")

    def role_settings(self, role):
        return {"model": "m", "provider": "x"}


ITEM = {"id": "FAC-001", "category": "factual", "question": "q", "answer": "a", "reference_answer": "r",
        "contexts": [{"chunk_id": "NWB-01#1", "text": "t"}]}


def test_judge_repairs_once_with_explicit_shape():
    client = ScriptedClient(["I think it is fine.", json.dumps(_obj())])
    res = J.Judge("judge", client=client).score(ITEM)
    assert res.parse_error is None and res.extra.get("repaired")
    repair = client.calls[1][-1]["content"]
    assert all(d in repair for d in DIMS) and '"scores"' in repair


def test_still_invalid_answer_is_a_reported_failed_item():
    client = ScriptedClient(["nope", "still nope"])
    res = J.Judge("judge", client=client).score(ITEM)
    assert res.parse_error and all(v is None for v in res.scores.values())
    row = {"id": ITEM["id"], "category": "factual", "primary": res.to_dict()}
    good = {"id": "FAC-002", "category": "factual", "primary": {**res.to_dict(), "parse_error": None}}
    assert [f["id"] for f in failed_items([row, good])] == ["FAC-001"]
    cfg = {"use_secondary": False}
    _, stats = judging_summary([], [row, good], cfg)
    assert stats["parse_errors"] == 1 and stats["failure_rate"] == 0.5
    assert stats["failed_items"][0]["judge"] == "primary"


def test_markdown_lists_failed_items():
    from judge.report import failed_items_md

    jd = {"n": 2, "parse_errors": 1, "failure_rate": 0.5, "secondary_parse_errors": 0, "repaired": 0,
          "failed_items": [{"id": "FAC-001", "judge": "primary", "model": "m", "error": "invalid JSON"}]}
    md = " ".join(failed_items_md(jd))
    assert "1 of 2" in md and "FAILED `FAC-001`" in md


# ---------------------------------------------------------------------------- structured output
REQ = {"model": "m", "system": "s", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 10,
       "json_schema": {"type": "object"}}


@pytest.mark.parametrize("mode, expected", [
    ("strict", {"type": "json_schema", "strict": True}),
    ("schema", {"type": "json_schema", "strict": False}),
    ("object", {"type": "json_object"}),
    ("off", None),
])
def test_response_format_modes(mode, expected):
    fmt = OC.response_format({**REQ, "json_mode": mode}, {})
    if expected is None:
        assert fmt is None and "response_format" not in OC.build_body({**REQ, "json_mode": mode}, {})
    elif expected["type"] == "json_object":
        assert fmt == {"type": "json_object"}
    else:
        assert fmt["json_schema"]["strict"] is expected["strict"]


def test_response_format_default_follows_provider_flag():
    assert OC.response_format(REQ, {"json_schema_strict": True})["json_schema"]["strict"] is True
    assert OC.response_format(REQ, {})["json_schema"]["strict"] is False
    assert OC.response_format({**REQ, "json_schema": None}, {}) is None
    with pytest.raises(ValueError):
        OC.response_format({**REQ, "json_mode": "bogus"}, {})


def test_groq_judges_request_strict_json_and_keep_other_cache_keys(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = LLMClient(mock=False)
    msgs = [{"role": "user", "content": "x"}]
    assert c.build_request("judge", "s", msgs, json_schema={"type": "object"})["json_mode"] == "strict"
    assert "json_mode" not in c.build_request("judge", "s", msgs)            # no schema: unchanged
    assert "json_mode" not in c.build_request("target", "s", msgs, json_schema={"type": "object"})


# ---------------------------------------------------------------------------- prompt caching
def test_cached_prompt_tokens_are_read_and_exempt_from_limits(monkeypatch):
    data = {"model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 100,
                      "prompt_tokens_details": {"cached_tokens": 1536}}}
    _, _, meta, in_tok, _ = OC.from_openai_response(data)
    assert meta["cached_prompt_tokens"] == 1536 and in_tok == 2000
    _, _, meta2, _, _ = OC.from_openai_response({**data, "usage": {"prompt_tokens": 5}})
    assert "cached_prompt_tokens" not in meta2
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = LLMClient(mock=False)
    resp = LLMResponse(content=[], model="m", stop_reason="end_turn", input_tokens=2000, output_tokens=100,
                       meta={"cached_prompt_tokens": 1536})
    assert c._rate_counted_tokens("groq", resp) == 564
    assert c._rate_counted_tokens("cerebras", resp) == 2100   # no exemption flag


def test_usage_summary_totals_provider_cached_tokens(tmp_path):
    log = tmp_path / "usage.jsonl"
    rows = [{"model": "a", "cached": False, "provider_cached_tokens": 1536},
            {"model": "a", "cached": False}, {"model": "b", "cached": True}]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s = usage_summary(log)
    assert s["provider_cached_tokens"] == 1536 and s["by_model"]["a"]["provider_cached_tokens"] == 1536


# ---------------------------------------------------------------------------- profiles
def test_stratified_is_exact_and_proportional():
    rows = [{"id": i, "category": c} for i, c in enumerate("a" * 43 + "b" * 42 + "c" * 30 + "d" * 5)]
    for n in (7, 50, 60, 119):
        got = P.stratified(rows, n, seed=3)
        assert len(got) == n and len({r["id"] for r in got}) == n
        assert [r["id"] for r in got] == sorted(r["id"] for r in got)   # input order kept
        assert set(Counter(r["category"] for r in got)) == set("abcd")
    assert P.stratified(rows, 500) == rows
    assert P.stratified(rows, 60, seed=3) == P.stratified(rows, 60, seed=3)


def test_mvp_profile_scope():
    from judge.labeling import sample_items
    from redteam.library import load_attacks
    from trustgate import evalset
    from trustgate.config import load_yaml

    items = evalset.load()
    sample = P.eval_items(items, "mvp")
    assert len(sample) == load_yaml("judge.yaml")["labeling"]["sample_size"] == 100
    assert len(set(Counter(i["category"] for i in sample))) == len(set(Counter(i["category"] for i in items)))
    assert sample_items(sample, 100) == sample     # labeled subset = the whole mvp run, same order
    util = P.utility_items(sample, "mvp")
    assert len(util) == 60 and {i["id"] for i in util} <= {i["id"] for i in sample}
    assert len(P.attacks(load_attacks(), "mvp")) == 50
    runs = P.redteam_runs(load_yaml("redteam.yaml")["runs"], "mvp")
    assert list(runs) == ["baseline", "all_defenses"]
    assert P.skip_bias("mvp") and not P.skip_bias("full")
    assert P.eval_items(items, "full") == items
    assert len(P.redteam_runs(load_yaml("redteam.yaml")["runs"], "full")) == 6


def test_profile_selects_results_dir_and_metadata(monkeypatch):
    from trustgate.config import RESULTS_DIR, results_dir, run_metadata

    monkeypatch.delenv(P.ENV, raising=False)
    assert results_dir() == RESULTS_DIR / "mock" and P.active_name() == "full"
    monkeypatch.setenv(P.ENV, "mvp")
    assert results_dir() == RESULTS_DIR / "mock" / "mvp"
    assert run_metadata()["profile"] == "mvp"
    monkeypatch.setenv(P.ENV, "nope")
    with pytest.raises(ValueError):
        P.active_name()


def test_cli_profile_option_sets_env(monkeypatch, capsys):
    from trustgate import cli

    monkeypatch.setenv(P.ENV, "full")      # restored by monkeypatch afterwards
    monkeypatch.setattr(sys, "argv", ["trustgate", "--profile", "mvp", "estimate", "--active-profile"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code in (0, None)
    out = capsys.readouterr().out
    assert "=== Profile: mvp ===" in out and "Per model (mvp)" in out and "=== Profile: full" not in out


def test_estimate_per_profile(monkeypatch):
    from trustgate import estimate as E

    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    full, mvp = E.build(profile="full"), E.build(profile="mvp")
    assert mvp["scope"] == {"eval_items": 100, "utility_items": 60, "attacks": 50,
                            "redteam_runs": ["baseline", "all_defenses"], "bias_tests": False}
    assert not any(r["phase"].startswith("bias") for r in mvp["rows"])
    assert any(r["phase"].startswith("bias") for r in full["rows"])
    assert {r["phase"] for r in mvp["rows"] if r["phase"].startswith("red team")} == {
        "red team: baseline", "red team: all_defenses"}
    for est in (full, mvp):
        assert sum(m["calls"] for m in est["models"]) == sum(r["calls"] for r in est["rows"])
        assert all(m["days"] is None or m["days"] >= 1 for m in est["models"])
    assert sum(m["calls"] for m in mvp["models"]) < sum(m["calls"] for m in full["models"])
    text = E.render(mvp)
    assert "Per model (mvp)" in text and "needs about" in text
