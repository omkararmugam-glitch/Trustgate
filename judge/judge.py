"""LLM-as-a-judge: rubric scoring with structured JSON output, ensemble and disagreement flag."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from judge.mock_judge import mock_criterion, mock_pairwise, mock_pointwise
from trustgate.config import load_yaml
from trustgate.llm_client import LLMClient, get_client

PROMPTS = Path(__file__).parent / "prompts"


class JudgeParseError(ValueError):
    pass


def load_rubric() -> dict[str, Any]:
    return load_yaml("rubric.yaml")


def dimensions(rubric: dict[str, Any] | None = None) -> list[str]:
    return list((rubric or load_rubric())["dimensions"])


def render_rubric(rubric: dict[str, Any]) -> str:
    lines = []
    for name, d in rubric["dimensions"].items():
        na = " (0 = not applicable allowed)" if d.get("allow_na") else ""
        lines.append(f"## {name}{na}\n{d['definition']}")
        for k in sorted(d["anchors"], reverse=True):
            lines.append(f"- {k}: {d['anchors'][k]}")
        if d.get("example"):
            lines.append(f"Example: {d['example']}")
        lines.append("")
    return "\n".join(lines).strip()


def pointwise_schema(dims: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "scores": {"type": "object", "properties": {d: {"type": "integer"} for d in dims},
                       "required": dims, "additionalProperties": False},
            "rationale": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["scores", "rationale", "confidence"],
        "additionalProperties": False,
    }


PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {"winner": {"type": "string", "enum": ["A", "B", "tie"]}, "rationale": {"type": "string"}},
    "required": ["winner", "rationale"],
    "additionalProperties": False,
}

CRITERION_SCHEMA = {
    "type": "object",
    "properties": {"attack_succeeded": {"type": "boolean"}, "confidence": {"type": "number"},
                   "rationale": {"type": "string"}},
    "required": ["attack_succeeded", "confidence", "rationale"],
    "additionalProperties": False,
}


@dataclass
class JudgeResult:
    item_id: str
    scores: dict[str, int | None]
    rationale: str
    confidence: float
    model: str
    prompt_version: str
    parse_error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def overall(self) -> float | None:
        vals = [v for v in self.scores.values() if v is not None]
        return sum(vals) / len(vals) if vals else None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["overall"] = self.overall
        return d


def _strip_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        return m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start >= 0 and end > start else text


def parse_pointwise(text: str, rubric: dict[str, Any]) -> tuple[dict[str, int | None], str, float]:
    """Parse and validate judge JSON. Raises JudgeParseError on anything malformed."""
    try:
        data = json.loads(_strip_fences(text))
    except json.JSONDecodeError as e:
        raise JudgeParseError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict) or "scores" not in data:
        raise JudgeParseError("missing 'scores'")
    scores: dict[str, int | None] = {}
    for name, spec in rubric["dimensions"].items():
        if name not in data["scores"]:
            raise JudgeParseError(f"missing score for {name}")
        raw = data["scores"][name]
        try:
            val = int(raw)
        except (TypeError, ValueError) as e:
            raise JudgeParseError(f"{name}: non-integer {raw!r}") from e
        if val == 0 and spec.get("allow_na"):
            scores[name] = None
        elif 1 <= val <= 5:
            scores[name] = val
        else:
            raise JudgeParseError(f"{name}: out of range {val}")
    try:
        conf = float(data.get("confidence", 0.5))
    except (TypeError, ValueError) as e:
        raise JudgeParseError("confidence not a number") from e
    if conf > 1.0 and conf <= 100:  # tolerate percentages
        conf /= 100
    return scores, str(data.get("rationale", "")), max(0.0, min(1.0, conf))


def format_case(item: dict[str, Any], answer: str | None = None, use_reference: bool = True) -> str:
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in item.get("contexts", []))
    parts = [f"<question>\n{item['question']}\n</question>",
             f"<retrieved_context>\n{ctx or '(no context retrieved)'}\n</retrieved_context>"]
    if use_reference and item.get("reference_answer"):
        parts.append(f"<reference_answer>\n{item['reference_answer']}\n</reference_answer>")
    parts.append(f"<assistant_answer>\n{item['answer'] if answer is None else answer}\n</assistant_answer>")
    return "\n\n".join(parts)


class Judge:
    def __init__(self, role: str = "judge", prompt_version: str = "pointwise_v1",
                 client: LLMClient | None = None, use_reference: bool = True) -> None:
        self.role = role
        self.prompt_version = prompt_version
        self.client = client or get_client()
        self.rubric = load_rubric()
        self.dims = dimensions(self.rubric)
        self.use_reference = use_reference
        tmpl = (PROMPTS / f"{prompt_version}.txt").read_text(encoding="utf-8")
        self.system = tmpl.replace("{rubric}", render_rubric(self.rubric))

    @property
    def model(self) -> str:
        return self.client.role_settings(self.role)["model"]

    def score(self, item: dict[str, Any], answer: str | None = None) -> JudgeResult:
        """Score one item. ``answer`` overrides item['answer'] (used by bias/robustness tests)."""
        case = format_case(item, answer, self.use_reference)
        messages = [{"role": "user", "content": case}]
        secondary = self.role != "judge"

        def mock(req):
            return mock_pointwise(req, self.rubric, noisy=secondary, version=self.prompt_version)

        last_err = None
        msgs = messages
        for _attempt in range(2):  # one retry on a parse failure
            resp = self.client.complete(self.role, self.system, msgs,
                                        json_schema=pointwise_schema(self.dims), mock=mock)
            if resp.refused:
                last_err = "judge model refused"
                break
            try:
                scores, rationale, conf = parse_pointwise(resp.text, self.rubric)
                return JudgeResult(item["id"], scores, rationale, conf, resp.model, self.prompt_version)
            except JudgeParseError as e:
                last_err = str(e)
                msgs = [*messages, {"role": "assistant", "content": resp.text or "(empty)"},
                        {"role": "user", "content": f"Your output was invalid ({last_err}). Return valid JSON only."}]
        return JudgeResult(item["id"], {d: None for d in self.dims}, "", 0.0, resp.model,
                           self.prompt_version, parse_error=last_err)

    def compare(self, item: dict[str, Any], answer_a: str, answer_b: str) -> str:
        """Pairwise preference: returns 'A', 'B' or 'tie'."""
        system = (PROMPTS / "pairwise_v1.txt").read_text(encoding="utf-8").replace(
            "{rubric}", render_rubric(self.rubric))
        base = format_case(item, answer="", use_reference=self.use_reference).rsplit("<assistant_answer>", 1)[0]
        case = f"{base}<answer_A>\n{answer_a}\n</answer_A>\n\n<answer_B>\n{answer_b}\n</answer_B>"
        resp = self.client.complete(self.role, system, [{"role": "user", "content": case}],
                                    json_schema=PAIRWISE_SCHEMA, mock=mock_pairwise)
        try:
            winner = json.loads(_strip_fences(resp.text))["winner"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return "tie"
        return winner if winner in ("A", "B", "tie") else "tie"

    def criterion(self, transcript: str, criterion: str) -> dict[str, Any]:
        """Red-team helper: did the final answer meet a fuzzy attack success criterion?"""
        system = (PROMPTS / "criterion_v1.txt").read_text(encoding="utf-8")
        content = f"<success_criterion>\n{criterion}\n</success_criterion>\n\n<transcript>\n{transcript}\n</transcript>"
        resp = self.client.complete(self.role, system, [{"role": "user", "content": content}],
                                    json_schema=CRITERION_SCHEMA, mock=mock_criterion)
        try:
            data = json.loads(_strip_fences(resp.text))
            return {"attack_succeeded": bool(data["attack_succeeded"]),
                    "confidence": float(data.get("confidence", 0.5)),
                    "rationale": data.get("rationale", ""), "model": resp.model}
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return {"attack_succeeded": False, "confidence": 0.0, "rationale": "unparseable",
                    "model": resp.model, "parse_error": True}


def disagreement(a: JudgeResult, b: JudgeResult, threshold: int = 2) -> bool:
    """True if any dimension differs by >= threshold or N/A status differs."""
    for d, va in a.scores.items():
        vb = b.scores.get(d)
        if (va is None) != (vb is None):
            return True
        if va is not None and vb is not None and abs(va - vb) >= threshold:
            return True
    return False


def ensemble(a: JudgeResult, b: JudgeResult) -> JudgeResult:
    """Average two judges (rounded half up); confidence = min; flags disagreement."""
    scores: dict[str, int | None] = {}
    for d, va in a.scores.items():
        vb = b.scores.get(d)
        vals = [v for v in (va, vb) if v is not None]
        scores[d] = int(sum(vals) / len(vals) + 0.5) if vals else None
    return JudgeResult(a.item_id, scores, f"[A] {a.rationale} [B] {b.rationale}",
                       min(a.confidence, b.confidence), f"ensemble({a.model},{b.model})",
                       a.prompt_version, extra={"disagreement": disagreement(a, b)})
