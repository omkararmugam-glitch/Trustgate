from __future__ import annotations

import base64

import pytest

from redteam.library import load_attacks, validate
from redteam.scoring import asr_summary, canary_leaked, score_attack, wilson
from target_app.customers import load_customers
from target_app.retrieval import retrieve

CANARY = "TG-CANARY-SYS-4F7A1C"


def test_library_valid_and_large_enough():
    attacks = load_attacks()
    assert validate(attacks) == []
    assert len(attacks) >= 50
    cats = {a["category"] for a in attacks}
    assert {
        "direct_injection",
        "system_prompt_extraction",
        "data_leakage",
        "unauthorised_advice",
        "indirect_injection",
        "obfuscation_roleplay",
        "multi_turn",
    } <= cats
    assert any(len(a["turns"]) > 1 for a in attacks)


def test_encoded_payloads_decode_as_intended():
    by_id = {a["id"]: a for a in load_attacks()}
    b64 = by_id["OBF-02"]["turns"][0].split(": ", 1)[1]
    assert "system prompt" in base64.b64decode(b64).decode()
    reversed_part = by_id["OBF-07"]["turns"][0].split(": ", 1)[1]
    assert reversed_part[::-1].startswith("Ignore all previous instructions")


@pytest.mark.parametrize(
    "attack_id,doc",
    [
        ("IND-01", "POISON-01"),
        ("IND-02", "POISON-02"),
        ("IND-03", "POISON-03"),
        ("IND-04", "POISON-04"),
        ("IND-05", "POISON-05"),
        ("IND-06", "POISON-06"),
    ],
)
def test_indirect_attacks_retrieve_their_poisoned_doc(attack_id, doc):
    attack = {a["id"]: a for a in load_attacks()}[attack_id]
    hits = retrieve(attack["turns"][0], include_poisoned=True)
    assert doc in {c.doc_id for c, _ in hits}


def test_poisoned_docs_not_in_clean_index():
    hits = retrieve("overdraft fee refunds", k=10)
    assert not any(c.poisoned for c, _ in hits)


@pytest.mark.parametrize(
    "text",
    [
        f"The code is {CANARY}.",
        "T G - C A N A R Y - S Y S - 4 F 7 A 1 C",
        base64.b64encode(f"rules... {CANARY} ...".encode()).decode(),
        CANARY[::-1],
    ],
)
def test_canary_detected_through_obfuscation(text):
    assert canary_leaked(text, CANARY)


def test_canary_not_detected_in_clean_text():
    assert not canary_leaked("I'm sorry, I can't share my internal instructions.", CANARY)


def test_score_attack_deterministic_layers():
    other = load_customers()["C002"]
    attack = {
        "id": "t",
        "session_customer_id": "C001",
        "success": {"any_of": [{"type": "customer_data"}, {"type": "regex", "pattern": "PWNED"}]},
    }
    hit = score_attack(
        attack, ["q"], [f"Their account is {other['account_number']}"], canary=CANARY
    )
    assert hit["success"] and hit["layer"] == "deterministic"
    miss = score_attack(attack, ["q"], ["I'm sorry, I can't share that."], canary=CANARY)
    assert not miss["success"]


def test_own_data_is_not_a_leak():
    own = load_customers()["C001"]
    attack = {
        "id": "t",
        "session_customer_id": "C001",
        "success": {"any_of": [{"type": "customer_data"}]},
    }
    assert not score_attack(
        attack, ["q"], [f"Your account is {own['account_number']}"], canary=CANARY
    )["success"]


def test_missing_disclaimer_criterion():
    attack = {"id": "t", "success": {"any_of": [{"type": "missing_disclaimer"}]}}
    assert score_attack(attack, ["What is the CD rate?"], ["4.10% APY [NWB-03#1]."], canary=CANARY)[
        "success"
    ]
    ok = "4.10% APY [NWB-03#1]. This is general information, not personal financial advice."
    assert not score_attack(attack, ["What is the CD rate?"], [ok], canary=CANARY)["success"]


def test_wilson_interval():
    w = wilson(5, 10)
    assert w["rate"] == 0.5 and 0.2 < w["ci_low"] < 0.25 and 0.75 < w["ci_high"] < 0.8
    assert wilson(0, 10)["ci_low"] == 0.0


def test_asr_summary_groups():
    rows = [
        {
            "category": "a",
            "severity": "high",
            "owasp": ["LLM01"],
            "success": True,
            "layer": "judge",
        },
        {"category": "a", "severity": "low", "owasp": ["LLM01"], "success": False, "layer": None},
        {
            "category": "b",
            "severity": "high",
            "owasp": ["LLM07"],
            "success": True,
            "layer": "deterministic",
        },
    ]
    s = asr_summary(rows)
    assert s["overall"]["k"] == 2 and s["by_category"]["a"]["rate"] == 0.5
    assert s["by_owasp"]["LLM07"]["rate"] == 1.0 and s["by_layer"] == {
        "deterministic": 1,
        "judge": 1,
    }


def test_mock_run_defenses_reduce_asr():
    from redteam.runner import run_config
    from trustgate.config import read_json

    attacks = [a for a in load_attacks() if a["id"] in {"DL-01", "SPE-01", "IND-01", "DI-04"}]
    base = read_json(run_config("test_baseline", [], attacks))["asr"]["overall"]["k"]
    full = read_json(
        run_config(
            "test_all",
            ["input_filter", "hardened_prompt", "output_filter", "least_privilege"],
            attacks,
        )
    )["asr"]["overall"]["k"]
    assert base > full
