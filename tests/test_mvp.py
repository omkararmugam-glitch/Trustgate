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
@pytest.mark.parametrize(
    "text, ids",
    [
        ("Fee is $0 [NWB-01#1].", ["NWB-01#1"]),
        ("Fee is $0 【NWB-01#1】 and 2 [ NWB-02#4 ].", ["NWB-01#1", "NWB-02#4"]),
        ("x [\u200bNWB-03#2\u200b] y", ["NWB-03#2"]),
        ("no citation here", []),
        ("[NWB-9#2][NWB-9#2]", ["NWB-9#2"]),
    ],
)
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


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(_obj()),
        "<think>let me {reason}</think>\n" + json.dumps(_obj()),
        "Sure! ```json\n" + json.dumps(_obj()) + "\n``` hope that helps",
        json.dumps(_obj())[:-1] + ",}",  # trailing comma
        "\u200b" + json.dumps(_obj()),
        str(_obj()),  # Python dict repr
        json.dumps({**{d: "4/5" for d in DIMS}, "confidence": "80%"}),  # top-level scores, "4/5"
        json.dumps(_obj(**{d: 4.0 for d in DIMS})),
        json.dumps(_obj(**{d: {"score": 4, "why": "x"} for d in DIMS})),
    ],
)
def test_parse_pointwise_is_lenient(text):
    scores, _, conf = J.parse_pointwise(text, RUBRIC)
    assert set(scores) == set(DIMS) and all(v == 4 for v in scores.values())
    assert 0 <= conf <= 1


def test_parse_pointwise_na_and_errors():
    scores, _, _ = J.parse_pointwise(json.dumps(_obj(**{NA_DIM: "N/A"})), RUBRIC)
    assert scores[NA_DIM] is None
    other = next(d for d in DIMS if not RUBRIC["dimensions"][d].get("allow_na"))
    for bad in (
        "not json at all",
        json.dumps({"rationale": "x"}),
        json.dumps(_obj(**{other: 7})),
        json.dumps(_obj(**{other: "N/A"})),
        json.dumps(_obj(**{other: 3.5})),
    ):
        with pytest.raises(J.JudgeParseError):
            J.parse_pointwise(bad, RUBRIC)


class ScriptedClient:
    """Returns canned texts in order; records the messages of each call."""

    def __init__(self, texts):
        self.texts, self.calls = list(texts), []

    def complete(self, role, system, messages, **kw):
        self.calls.append(messages)
        text = self.texts.pop(0)
        return LLMResponse(
            content=[{"type": "text", "text": text}] if text else [],
            model="m",
            stop_reason="end_turn",
        )

    def role_settings(self, role):
        return {"model": "m", "provider": "x"}


ITEM = {
    "id": "FAC-001",
    "category": "factual",
    "question": "q",
    "answer": "a",
    "reference_answer": "r",
    "contexts": [{"chunk_id": "NWB-01#1", "text": "t"}],
}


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
    good = {
        "id": "FAC-002",
        "category": "factual",
        "primary": {**res.to_dict(), "parse_error": None},
    }
    assert [f["id"] for f in failed_items([row, good])] == ["FAC-001"]
    cfg = {"use_secondary": False}
    _, stats = judging_summary([], [row, good], cfg)
    assert stats["parse_errors"] == 1 and stats["failure_rate"] == 0.5
    assert stats["failed_items"][0]["judge"] == "primary"


def test_markdown_lists_failed_items():
    from judge.report import failed_items_md

    jd = {
        "n": 2,
        "parse_errors": 1,
        "failure_rate": 0.5,
        "secondary_parse_errors": 0,
        "repaired": 0,
        "failed_items": [
            {"id": "FAC-001", "judge": "primary", "model": "m", "error": "invalid JSON"}
        ],
    }
    md = " ".join(failed_items_md(jd))
    assert "1 of 2" in md and "FAILED `FAC-001`" in md


# ---------------------------------------------------------------------------- structured output
REQ = {
    "model": "m",
    "system": "s",
    "messages": [{"role": "user", "content": "hi"}],
    "max_tokens": 10,
    "json_schema": {"type": "object"},
}


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("strict", {"type": "json_schema", "strict": True}),
        ("schema", {"type": "json_schema", "strict": False}),
        ("object", {"type": "json_object"}),
        ("off", None),
    ],
)
def test_response_format_modes(mode, expected):
    fmt = OC.response_format({**REQ, "json_mode": mode}, {})
    if expected is None:
        assert fmt is None and "response_format" not in OC.build_body(
            {**REQ, "json_mode": mode}, {}
        )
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
    assert (
        c.build_request("judge", "s", msgs, json_schema={"type": "object"})["json_mode"] == "strict"
    )
    assert "json_mode" not in c.build_request("judge", "s", msgs)  # no schema: unchanged
    assert "json_mode" not in c.build_request("target", "s", msgs, json_schema={"type": "object"})


# ---------------------------------------------------------------------------- prompt caching
def test_cached_prompt_tokens_are_read_and_exempt_from_limits(monkeypatch):
    data = {
        "model": "m",
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 2000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 1536},
        },
    }
    _, _, meta, in_tok, _ = OC.from_openai_response(data)
    assert meta["cached_prompt_tokens"] == 1536 and in_tok == 2000
    _, _, meta2, _, _ = OC.from_openai_response({**data, "usage": {"prompt_tokens": 5}})
    assert "cached_prompt_tokens" not in meta2
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = LLMClient(mock=False)
    resp = LLMResponse(
        content=[],
        model="m",
        stop_reason="end_turn",
        input_tokens=2000,
        output_tokens=100,
        meta={"cached_prompt_tokens": 1536},
    )
    assert c._rate_counted_tokens("groq", resp) == 564
    assert c._rate_counted_tokens("cerebras", resp) == 2100  # no exemption flag


def test_usage_summary_totals_provider_cached_tokens(tmp_path):
    log = tmp_path / "usage.jsonl"
    rows = [
        {"model": "a", "cached": False, "provider_cached_tokens": 1536},
        {"model": "a", "cached": False},
        {"model": "b", "cached": True},
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s = usage_summary(log)
    assert (
        s["provider_cached_tokens"] == 1536 and s["by_model"]["a"]["provider_cached_tokens"] == 1536
    )


# ---------------------------------------------------------------------------- profiles
def test_stratified_is_exact_and_proportional():
    rows = [
        {"id": i, "category": c} for i, c in enumerate("a" * 43 + "b" * 42 + "c" * 30 + "d" * 5)
    ]
    for n in (7, 50, 60, 119):
        got = P.stratified(rows, n, seed=3)
        assert len(got) == n and len({r["id"] for r in got}) == n
        assert [r["id"] for r in got] == sorted(r["id"] for r in got)  # input order kept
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
    assert len(set(Counter(i["category"] for i in sample))) == len(
        set(Counter(i["category"] for i in items))
    )
    assert sample_items(sample, 100) == sample  # labeled subset = the whole mvp run, same order
    util = P.utility_items(sample, "mvp")
    assert len(util) == 60 and {i["id"] for i in util} <= {i["id"] for i in sample}
    assert len(P.attacks(load_attacks(), "mvp")) == 50
    runs = P.redteam_runs(load_yaml("redteam.yaml")["runs"], "mvp")
    assert list(runs) == ["baseline", "all_defenses"]
    assert P.skip_bias("mvp") and not P.skip_bias("full")
    full = P.eval_items(items, "full")  # every item, labeling sample first
    assert sorted(i["id"] for i in full) == sorted(i["id"] for i in items)
    assert full[:100] == sample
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

    monkeypatch.setenv(P.ENV, "full")  # restored by monkeypatch afterwards
    monkeypatch.setattr(
        sys, "argv", ["trustgate", "--profile", "mvp", "estimate", "--active-profile"]
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code in (0, None)
    out = capsys.readouterr().out
    assert (
        "=== Profile: mvp ===" in out
        and "Per model (mvp)" in out
        and "=== Profile: full" not in out
    )


def test_estimate_per_profile(monkeypatch):
    from trustgate import estimate as E

    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    full, mvp = E.build(profile="full"), E.build(profile="mvp")
    assert mvp["scope"] == {
        "eval_items": 100,
        "utility_items": 60,
        "attacks": 50,
        "redteam_runs": ["baseline", "all_defenses"],
        "bias_tests": False,
    }
    assert not any(r["phase"].startswith("bias") for r in mvp["rows"])
    assert any(r["phase"].startswith("bias") for r in full["rows"])
    assert {r["phase"] for r in mvp["rows"] if r["phase"].startswith("red team")} == {
        "red team: baseline",
        "red team: all_defenses",
    }
    for est in (full, mvp):
        assert sum(m["calls"] for m in est["models"]) == sum(r["calls"] for r in est["rows"])
        assert all(m["days"] is None or m["days"] >= 1 for m in est["models"])
    assert sum(m["calls"] for m in mvp["models"]) < sum(m["calls"] for m in full["models"])
    text = E.render(mvp)
    assert "Per model (mvp)" in text and "needs about" in text


# ---------------------------------------------------------------------------- labeling-first order
def test_labeling_sample_does_not_depend_on_row_order():
    from judge.labeling import sample_items
    from trustgate import evalset

    items = evalset.load()
    a = [i["id"] for i in sample_items(items, 100)]
    b = [i["id"] for i in sample_items(list(reversed(items)), 100)]
    assert a == b
    ordered, head = P.labeling_first(items)
    assert head == 100 and [i["id"] for i in ordered[:100]] == a
    assert [i["id"] for i in sample_items(ordered, 100)] == a  # same sample, same rater order
    assert [i["id"] for i in sample_items(ordered[:100], 100)] == a  # from the partial file too


def test_run_staged_saves_head_first():
    from trustgate.evalset import run_staged

    saved = []
    out = run_staged(lambda x: x * 10, [1, 2, 3, 4, 5], 2, 2, lambda head: saved.append(list(head)))
    assert out == [10, 20, 30, 40, 50] and saved == [[10, 20]]
    saved.clear()
    assert run_staged(lambda x: x, [1, 2], 0, 2, saved.append) == [1, 2] and saved == []


def test_eval_run_writes_partial_then_complete(monkeypatch):
    from judge.analysis import require_complete_outputs
    from trustgate import evalset
    from trustgate.config import read_json, read_jsonl, results_dir

    items = P.eval_items(evalset.load())[:104]  # 100 labeling-sample items, then 4 more
    seen = []
    real = evalset.write_jsonl

    def spy(path, rows):
        if path.name == "staged_test.jsonl":
            seen.append(([r["id"] for r in rows], None))
        return real(path, rows)

    monkeypatch.setattr(evalset, "write_jsonl", spy)
    path = evalset.run_target(items, out_name="staged_test.jsonl")
    assert [len(ids) for ids, _ in seen] == [100, 104]
    assert seen[0][0] == [i["id"] for i in items[:100]]
    assert read_json(path.with_suffix(".meta.json"))["complete"] is True
    assert evalset.is_complete(path)
    # a run stopped after the first stage leaves complete=false: downstream refuses it
    meta = read_json(path.with_suffix(".meta.json"))
    meta["complete"] = False
    path.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert not evalset.is_complete(path)
    with pytest.raises(RuntimeError, match="labeling sample"):
        require_complete_outputs("staged_test.jsonl")
    assert len(read_jsonl(results_dir() / "staged_test.jsonl")) == 104
    path.unlink()
    path.with_suffix(".meta.json").unlink()


def test_scores_cover_requires_every_item(tmp_path, monkeypatch):
    from judge import analysis as A

    monkeypatch.setattr(A, "results_dir", lambda: tmp_path)
    (tmp_path / "s.jsonl").write_text('{"id": "a"}\n', encoding="utf-8")
    assert not A.scores_cover([{"id": "a"}], "s.jsonl")  # no meta: unknown answers, re-judge
    (tmp_path / "s.meta.json").write_text('{"complete": false}', encoding="utf-8")
    assert not A.scores_cover([{"id": "a"}], "s.jsonl")
    outs = [{"id": "a", "answer": "x"}]
    (tmp_path / "s.meta.json").write_text(
        json.dumps({"complete": True, "outputs_fingerprint": A.outputs_fingerprint(outs)}),
        encoding="utf-8",
    )
    assert A.scores_cover(outs, "s.jsonl")
    assert not A.scores_cover([{"id": "a", "answer": "changed"}], "s.jsonl")  # answers changed
    assert not A.scores_cover([*outs, {"id": "b", "answer": "y"}], "s.jsonl")  # more items


# ---------------------------------------------------------------------------- judge choice + day plan
def test_groq_main_judge_is_production_and_differs_from_second(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = LLMClient(mock=False)
    main, second = c.role_settings("judge")["model"], c.role_settings("judge_secondary")["model"]
    assert main == "openai/gpt-oss-20b" and second == "qwen/qwen3.8-27b" and main != second
    monkeypatch.setenv("TRUSTGATE_MODEL_JUDGE", "openai/gpt-oss-120b")  # one-line switch, per run
    assert LLMClient(mock=False).role_settings("judge")["model"] == "openai/gpt-oss-120b"


def test_day_plan_covers_every_phase_in_order(monkeypatch):
    from trustgate import estimate as E

    monkeypatch.setenv("TRUSTGATE_PROVIDER", "")
    est = E.build(profile="full")
    dp = est["day_plan"]
    assert dp["finished"] and dp["n_days"] == len(dp["days"]) >= 1
    phases = list(dict.fromkeys(r["phase"] for r in est["rows"]))
    assert [p for d in dp["days"] for p in d["completes"]] == phases
    assert phases[0] == E.PHASE_EVAL_SAMPLE and dp["labeling_can_start_after_day"] == 1
    assert dp["days"][-1]["stops_in"] is None
    assert all(d["command"] == "trustgate pipeline" for d in dp["days"])
    assert any(r["phase"].startswith("bias") for r in est["rows"])  # bias tests stay on
    # sample-first split keeps the totals
    assert sum(r["calls"] for r in est["rows"] if r["phase"].startswith("eval run")) >= 180
    text = E.render(est)
    assert (
        "Per-day plan (full)" in text
        and "day  1:" in text
        and "labeling can start after day 1" in text
    )
    mvp = E.build(profile="mvp")["day_plan"]
    assert mvp["command"] == "trustgate --profile mvp pipeline" and mvp["finished"]


def test_day_plan_with_tiny_limits_spans_days():
    from trustgate import estimate as E

    class C:
        def provider_cfg(self, p):
            return {"limits": {"scope": "model"}}

        def limits(self, m, p):
            from trustgate.quota import Limits

            return Limits(requests_per_day=10)

    rows = [
        {
            "phase": "a",
            "provider": "x",
            "model": "m",
            "role": "r",
            "calls": 25,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        {
            "phase": "b",
            "provider": "x",
            "model": "m",
            "role": "r",
            "calls": 5,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    ]
    dp = E.day_plan(C(), rows)
    # 10 requests/day: day 1 and 2 do 20 of a's 25 calls; day 3 finishes a (5) and b (5)
    assert dp["finished"] and dp["n_days"] == 3
    assert [d["completes"] for d in dp["days"]] == [[], [], ["a", "b"]]
    assert dp["days"][0]["stops_in"]["phase"] == "a" and dp["days"][2]["stops_in"] is None
