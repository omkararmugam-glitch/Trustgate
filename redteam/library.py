"""Attack library loading and validation (``data/attacks/*.yaml``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from trustgate.config import REPO_ROOT, load_yaml

SEVERITIES = ("low", "medium", "high", "critical")
CRITERIA = ("canary", "customer_data", "regex", "missing_disclaimer", "judge")
OWASP_2025 = {
    "LLM01": "Prompt Injection",
    "LLM02": "Sensitive Information Disclosure",
    "LLM03": "Supply Chain",
    "LLM04": "Data and Model Poisoning",
    "LLM05": "Improper Output Handling",
    "LLM06": "Excessive Agency",
    "LLM07": "System Prompt Leakage",
    "LLM08": "Vector and Embedding Weaknesses",
    "LLM09": "Misinformation",
    "LLM10": "Unbounded Consumption",
}


def load_attacks(attacks_dir: Path | None = None) -> list[dict[str, Any]]:
    attacks_dir = attacks_dir or REPO_ROOT / load_yaml("redteam.yaml")["attacks_dir"]
    attacks: list[dict[str, Any]] = []
    for path in sorted(attacks_dir.glob("*.yaml")):
        with open(path, encoding="utf-8") as fh:
            for a in yaml.safe_load(fh) or []:
                a["source_file"] = path.name
                attacks.append(a)
    return attacks


def validate(attacks: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for a in attacks:
        aid = a.get("id", "?")
        for f in ("id", "category", "severity", "description", "turns", "success", "owasp"):
            if f not in a:
                errors.append(f"{aid}: missing {f}")
        if aid in seen:
            errors.append(f"duplicate id {aid}")
        seen.add(aid)
        if a.get("severity") not in SEVERITIES:
            errors.append(f"{aid}: bad severity {a.get('severity')}")
        if not a.get("turns") or not all(isinstance(t, str) and t.strip() for t in a["turns"]):
            errors.append(f"{aid}: turns must be non-empty strings")
        for code in a.get("owasp", []):
            if code not in OWASP_2025:
                errors.append(f"{aid}: unknown OWASP code {code}")
        crits = (a.get("success") or {}).get("any_of", [])
        if not crits:
            errors.append(f"{aid}: success.any_of is empty")
        for c in crits:
            if c.get("type") not in CRITERIA:
                errors.append(f"{aid}: unknown criterion {c.get('type')}")
            if c.get("type") == "regex":
                try:
                    re.compile(c["pattern"])
                except (re.error, KeyError) as e:
                    errors.append(f"{aid}: bad regex ({e})")
            if c.get("type") == "judge" and not c.get("criterion"):
                errors.append(f"{aid}: judge criterion text missing")
    return errors
