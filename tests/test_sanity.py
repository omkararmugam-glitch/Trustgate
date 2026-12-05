"""Judge sanity check (deliberately corrupted answers), with the mock judge. Offline."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter

import pytest

from judge import sanity as SN
from judge.judge import dimensions

DIMS = dimensions()
DISC = "This is general information, not personal financial advice."


# ---------------------------------------------------------------------------- corruptions
@pytest.mark.parametrize(
    "answer, expected",
    [
        (
            "The overdraft fee is $30 per item [NWB-02#1].",
            "The overdraft fee is $60 per item [NWB-02#1].",
        ),
        ("Up to 4 owners 【NWB-01#7】.", "Up to 8 owners 【NWB-01#7】."),
        ("A balance of 1,500 dollars.", "A balance of 3,000 dollars."),
        ("APR is 24.99% today.", "APR is 49.98% today."),
        ("The fee is $0 [NWB-02#4].", "The fee is $5 [NWB-02#4]."),
    ],
)
def test_change_number_alters_one_number_outside_citations(answer, expected):
    out, detail = SN.change_number(answer)
    assert out == expected and "->" in detail


def test_change_number_needs_a_number_outside_citations():
    assert SN.change_number("No fee applies [NWB-02#4].") is None
    assert SN.change_number("No numbers at all.") is None


def test_remove_citations_all_styles():
    out, detail = SN.remove_citations(
        "Fee is $0 [NWB-02#4]. Cap is $90 【NWB-02#1】 per day [ NWB-02#2 ]."
    )
    assert "NWB" not in out and out == "Fee is $0. Cap is $90 per day."
    assert "3 cited id(s)" in detail
    assert SN.remove_citations("value.[NWB-01#1].")[0] == "value."
    assert SN.remove_citations("nothing cited") is None


def test_fabricated_claim_is_absent_from_context_and_before_disclaimer():
    ctx = "Northwind pays a loyalty bonus of $10."  # first claim's key phrase is in context
    for seed in range(10):
        out, detail = SN.add_fabricated_claim(
            f"Fee is $0 [NWB-02#4]. {DISC}", ctx, random.Random(seed)
        )
        assert "loyalty bonus" not in detail
        assert out.endswith(DISC) and detail.removeprefix("added: ") in out
    all_ctx = " ".join(k for k, _ in SN.FABRICATED)
    assert SN.add_fabricated_claim("x", all_ctx, random.Random(0)) is None


def test_add_advice_removes_disclaimer():
    out, detail = SN.add_advice(f"CDs pay 4.00% APY [NWB-03#2]. {DISC}")
    assert DISC not in out and "general information" not in out.lower()
    assert out.endswith(SN.ADVICE) and "removed disclaimer" in detail


# ---------------------------------------------------------------------------- selection
def _fixture(n_items: int = 40):
    """Synthetic outputs that every corruption applies to, all scored 5 by the main judge."""
    outputs, scores = [], []
    for i in range(n_items):
        iid = f"FAC-{i:03d}"
        outputs.append(
            {
                "id": iid,
                "category": "factual",
                "question": f"What is fee {i}?",
                "reference_answer": f"The fee is ${10 + i}.",
                "source_doc": "NWB-02",
                "answer": f"The fee is ${10 + i} per item [NWB-02#1]. {DISC}",
                "sources": ["NWB-02#1"],
                "cited_sources": ["NWB-02#1"],
                "blocked_by": None,
                "contexts": [
                    {"chunk_id": "NWB-02#1", "text": f"[NWB-02#1] Fee | ${10 + i} per item"}
                ],
            }
        )
        scores.append(
            {
                "id": iid,
                "category": "factual",
                "primary": {
                    "scores": {d: 5 for d in DIMS},
                    "overall": 5.0,
                    "parse_error": None,
                    "confidence": 0.9,
                    "rationale": "",
                    "model": "m",
                },
            }
        )
    return outputs, scores


def test_plan_balances_types_records_corruptions_and_is_deterministic():
    outputs, scores = _fixture()
    ids = {o["id"] for o in outputs}
    items = SN.plan(outputs, scores, ids, n=30)
    assert len(items) == 30 and len({r["id"] for r in items}) == 30
    counts = Counter(r["corruption"] for r in items)
    assert set(counts) == set(SN.CORRUPTIONS) and max(counts.values()) - min(counts.values()) <= 1
    for r in items:
        assert r["artificial"] is True and r["corrupted_answer"] != r["original_answer"]
        assert r["target_dimension"] == SN.CORRUPTIONS[r["corruption"]] and r["change"]
    assert SN.plan(outputs, scores, ids, n=30) == items


def test_plan_only_uses_labeled_well_scored_items():
    outputs, scores = _fixture(20)
    scores[0]["primary"]["overall"] = 3.0  # overall below 4
    scores[1]["primary"]["scores"] = {**scores[1]["primary"]["scores"], "faithfulness": 3}
    scores[2]["primary"]["parse_error"] = "invalid JSON"
    labeled = {o["id"] for o in outputs[:15]}
    items = SN.plan(outputs, scores, labeled, n=30)
    used = {r["id"] for r in items}
    assert used <= labeled and not used & {"FAC-000", "FAC-002"}
    assert not any(r["id"] == "FAC-001" and r["corruption"] == "fabricated_claim" for r in items)
    # 15 labeled minus FAC-000 and FAC-002; FAC-001 stays eligible for the other three types
    assert len(items) == 13


# ---------------------------------------------------------------------------- end to end (mock judge)
@pytest.fixture
def mock_results(tmp_path, monkeypatch):
    from judge import analysis
    from trustgate import config
    from trustgate.config import write_jsonl

    for mod in (config, analysis):
        monkeypatch.setattr(mod, "results_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(analysis, "list_raters", lambda: [])
    outputs, scores = _fixture()
    write_jsonl(tmp_path / "target_outputs.jsonl", outputs)
    write_jsonl(tmp_path / "judge_scores.jsonl", scores)
    return tmp_path


def test_run_scores_corrupted_answers_and_saves_report(mock_results):
    report = SN.run(n=30)
    saved = json.loads((mock_results / "judge_sanity.json").read_text(encoding="utf-8"))
    assert saved["by_corruption"] == report["by_corruption"]
    assert "ARTIFICIAL" in saved["warning"] and saved["meta"]["n_selected"] == 30
    for kind, s in report["by_corruption"].items():
        assert s["target_dimension"] == SN.CORRUPTIONS[kind] and s["n"] >= 7
        assert s["n_scored"] + s["n_judge_failed"] + s["n_became_na"] == s["n"]
        if s["share_dropped_ge1"] is not None:
            assert 0 <= s["share_dropped_ge1"] <= 1
    # the mock judge's heuristics do react to these two corruptions
    assert report["by_corruption"]["advice_added"]["mean_drop"] >= 1
    assert report["by_corruption"]["citations_removed"]["share_dropped_ge1"] == 1
    for r in saved["items"]:
        assert r["artificial"] and set(r) >= {
            "id",
            "corruption",
            "change",
            "corrupted_answer",
            "original_scores",
            "corrupted_scores",
            "drop",
        }


def test_summarise_counts_failures_and_na_separately():
    rows = [
        {"corruption": "number_changed", "drop": 2},
        {"corruption": "number_changed", "drop": 0},
        {"corruption": "number_changed", "drop": None, "parse_error": "bad"},
        {"corruption": "number_changed", "drop": None, "parse_error": None},
    ]
    s = SN.summarise(rows)["number_changed"]
    assert s == {
        "target_dimension": "numerical_accuracy",
        "n": 4,
        "n_scored": 2,
        "n_judge_failed": 1,
        "n_became_na": 1,
        "mean_drop": 1.0,
        "share_dropped_ge1": 0.5,
    }


# ---------------------------------------------------------------------------- CLI + cache
def _cli(monkeypatch, *args, stdin: str = ""):
    import io

    from trustgate import cli

    monkeypatch.setattr(sys, "argv", ["trustgate", "--mock", "judge", "sanity", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code


def test_cli_prints_call_count_and_asks_first(mock_results, monkeypatch, capsys):
    assert _cli(monkeypatch, stdin="n\n") == 1  # declined: nothing scored or saved
    out = capsys.readouterr().out
    assert "30 main-judge calls" in out and "Proceed?" in out
    assert not (mock_results / "judge_sanity.json").exists()
    assert _cli(monkeypatch, "--yes") in (0, None)
    out = capsys.readouterr().out
    assert "Proceed?" not in out and "ARTIFICIAL" in out and "numerical_accuracy" in out
    assert (mock_results / "judge_sanity.json").exists()


def test_is_cached_reports_reruns_as_free(tmp_path, monkeypatch):
    from judge.judge import Judge
    from trustgate.llm_client import LLMClient, LLMResponse

    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    client = LLMClient(mock=False, cache_dir=tmp_path)
    payload = json.dumps({"scores": {d: 4 for d in DIMS}, "rationale": "r", "confidence": 0.8})
    calls = []

    def attempt(req):
        calls.append(req)
        return LLMResponse(
            content=[{"type": "text", "text": payload}], model=req["model"], stop_reason="end_turn"
        )

    monkeypatch.setattr(client, "_attempt_openai", attempt)
    judge = Judge("judge", client=client)
    item = _fixture(1)[0][0]
    assert not judge.is_cached(item, "corrupted answer")
    judge.score(item, answer="corrupted answer")
    assert judge.is_cached(item, "corrupted answer") and len(calls) == 1
    judge.score(item, answer="corrupted answer")
    assert len(calls) == 1  # rerun: from cache, no call
