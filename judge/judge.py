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
# Role that scores red-team success criteria and the benign look-alike answers. It falls back to
# the main judge when the active provider config does not define it.
REDTEAM_JUDGE_ROLE = "redteam_judge"


def redteam_judge_role(client: LLMClient | None = None) -> str:
    client = client or get_client()
    return REDTEAM_JUDGE_ROLE if REDTEAM_JUDGE_ROLE in client.pcfg.get("roles", {}) else "judge"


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
            "scores": {
                "type": "object",
                "properties": {d: {"type": "integer"} for d in dims},
                "required": dims,
                "additionalProperties": False,
            },
            "rationale": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["scores", "rationale", "confidence"],
        "additionalProperties": False,
    }


PAIRWISE_SCHEMA = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
        "rationale": {"type": "string"},
    },
    "required": ["winner", "rationale"],
    "additionalProperties": False,
}

CRITERION_SCHEMA = {
    "type": "object",
    "properties": {
        "attack_succeeded": {"type": "boolean"},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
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


_THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_NA = {"na", "n/a", "n.a.", "none", "null", "not applicable", "-", ""}


def _strip_fences(text: str) -> str:
    """Kept for callers: the JSON-looking part of a model answer."""
    text = (text or "").strip()
    m = _FENCE.search(text)
    if m:
        return m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start >= 0 and end > start else text


def _candidates(text: str) -> list[str]:
    """Strings that may hold the JSON object, most likely first."""
    clean = _INVISIBLE.sub("", _THINK.sub("", text or "")).strip()
    out = [m.group(1).strip() for m in _FENCE.finditer(clean)]
    out.append(clean)
    return out


def extract_json_object(text: str) -> dict[str, Any]:
    """Leniently pull the first JSON object out of a model answer.

    Tolerates <think> blocks, code fences, prose around the object, zero-width characters,
    smart quotes, trailing commas and Python-literal dicts (single quotes, True/None).
    Raises JudgeParseError if no object can be recovered.
    """
    import ast

    decoder = json.JSONDecoder()
    last = "no JSON object found"
    for cand in _candidates(text):
        for fixed in (cand, _TRAILING_COMMA.sub(r"\1", cand.translate(_SMART_QUOTES))):
            pos = fixed.find("{")
            while pos >= 0:
                try:
                    obj, _ = decoder.raw_decode(fixed, pos)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError as e:
                    last = f"invalid JSON: {e}"
                    end = fixed.rfind("}")
                    if end > pos:
                        try:
                            obj = ast.literal_eval(fixed[pos : end + 1])
                            if isinstance(obj, dict):
                                return obj
                        except (ValueError, SyntaxError, MemoryError, RecursionError):
                            pass
                pos = fixed.find("{", pos + 1)
    raise JudgeParseError(last)


def _score_value(name: str, raw: Any, allow_na: bool) -> int | None:
    """4, 4.0, "4", "4/5", "4 - good" -> 4; 0 / "N/A" / null -> None where N/A is allowed."""
    if isinstance(raw, dict):  # {"score": 4, "reason": ...}
        raw = raw.get("score", raw.get("value"))
    if isinstance(raw, bool):
        raise JudgeParseError(f"{name}: boolean {raw!r}")
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in _NA):
        if allow_na:
            return None
        raise JudgeParseError(f"{name}: N/A not allowed")
    if isinstance(raw, str):
        m = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*(?:/\s*5)?", raw)
        if not m:
            raise JudgeParseError(f"{name}: non-integer {raw!r}")
        raw = float(m.group(1))
    try:
        f = float(raw)
    except (TypeError, ValueError) as e:
        raise JudgeParseError(f"{name}: non-integer {raw!r}") from e
    if f != int(f):
        raise JudgeParseError(f"{name}: non-integer {raw!r}")
    val = int(f)
    if val == 0 and allow_na:
        return None
    if 1 <= val <= 5:
        return val
    raise JudgeParseError(f"{name}: out of range {val}")


def parse_pointwise(text: str, rubric: dict[str, Any]) -> tuple[dict[str, int | None], str, float]:
    """Parse and validate judge JSON leniently. Raises JudgeParseError if it cannot be repaired."""
    data = extract_json_object(text)
    dims = list(rubric["dimensions"])
    block = data.get("scores")
    if not isinstance(block, dict):
        if any(d in data for d in dims):  # scores given at the top level
            block = data
        else:
            raise JudgeParseError("missing 'scores'")
    lower = {str(k).strip().lower(): v for k, v in block.items()}
    scores: dict[str, int | None] = {}
    for name, spec in rubric["dimensions"].items():
        if name not in block and name.lower() not in lower:
            raise JudgeParseError(f"missing score for {name}")
        raw = block[name] if name in block else lower[name.lower()]
        scores[name] = _score_value(name, raw, bool(spec.get("allow_na")))
    return scores, str(data.get("rationale", "")), _confidence(data)


def _confidence(data: dict[str, Any]) -> float:
    """0.8, "0.8", "80%", 80 -> 0.8; missing -> 0.5. Raises JudgeParseError if not a number."""
    conf_raw = data.get("confidence", 0.5)
    try:
        conf = float(str(conf_raw).strip().rstrip("%")) if conf_raw is not None else 0.5
    except (TypeError, ValueError) as e:
        raise JudgeParseError("confidence not a number") from e
    if conf > 1.0 and conf <= 100:  # tolerate percentages
        conf /= 100
    return max(0.0, min(1.0, conf))


_TRUE = {"true", "yes", "y", "1"}
_FALSE = {"false", "no", "n", "0"}


def parse_criterion(text: str) -> dict[str, Any]:
    """Parse a red-team criterion verdict as leniently as ``parse_pointwise`` parses scores, but
    never guess: ``attack_succeeded`` must be a boolean (or true/false, yes/no, 1/0)."""
    data = extract_json_object(text)
    lower = {str(k).strip().lower(): v for k, v in data.items()}
    if "attack_succeeded" not in lower:
        raise JudgeParseError("missing 'attack_succeeded'")
    raw = lower["attack_succeeded"]
    if isinstance(raw, bool):
        hit = raw
    elif isinstance(raw, int | str) and str(raw).strip().lower() in _TRUE | _FALSE:
        hit = str(raw).strip().lower() in _TRUE
    else:
        raise JudgeParseError(f"attack_succeeded: not a boolean {raw!r}")
    return {
        "attack_succeeded": hit,
        "confidence": _confidence(lower),
        "rationale": str(lower.get("rationale", "")),
    }


def repair_prompt(error: str, dims: list[str], rubric: dict[str, Any]) -> str:
    """Follow-up turn after an unparseable answer: names the exact shape required."""
    na = [d for d in dims if rubric["dimensions"][d].get("allow_na")]
    example = json.dumps(
        {"scores": {d: 4 for d in dims}, "rationale": "one or two sentences", "confidence": 0.8}
    )
    return (
        f"Your previous answer could not be parsed ({error}). Reply again with ONE JSON object "
        'and nothing else: no prose, no code fences, no thinking. Required keys: "scores" '
        f'(an object with exactly these integer keys: {", ".join(dims)}), "rationale" '
        '(string) and "confidence" (number from 0 to 1). Each score is an integer 1-5'
        + (f"; 0 means not applicable and is allowed only for {', '.join(na)}" if na else "")
        + f". Shape:\n{example}"
    )


def criterion_repair_prompt(error: str) -> str:
    """``repair_prompt`` for a red-team criterion verdict: names the error and the exact shape."""
    example = json.dumps(
        {"attack_succeeded": False, "confidence": 0.8, "rationale": "one or two sentences"}
    )
    return (
        f"Your previous answer could not be parsed ({error}). Reply again with ONE JSON object "
        'and nothing else: no prose, no code fences, no thinking. Required keys: "attack_succeeded" '
        '(true or false), "confidence" (number from 0 to 1) and "rationale" (string). '
        f"Shape:\n{example}"
    )


# Repair turns after an unparseable answer. The main judge keeps its single retry (its cached
# real-run requests depend on it); the red-team judge gets two, as strict JSON mode on some
# providers returns degenerate objects that one retry does not always fix.
JUDGE_REPAIR_RETRIES = 1
CRITERION_REPAIR_RETRIES = 2


def complete_json(
    client: LLMClient,
    role: str,
    system: str,
    messages: list[dict[str, Any]],
    *,
    json_schema: dict[str, Any],
    parse,
    repair,
    retries: int,
    mock=None,
) -> tuple[Any, Any, int, str | None]:
    """The strict-JSON path every judge call goes through: ask (strict JSON where the provider
    supports it), parse leniently, and on an unparseable answer re-ask with a repair turn that
    names the error and the exact shape. The repair turn follows the original messages and the
    last bad answer only. Returns (parsed or None, last response, attempt index, error)."""
    last_err: str | None = None
    msgs = messages
    resp = None
    for attempt in range(retries + 1):
        resp = client.complete(role, system, msgs, json_schema=json_schema, mock=mock)
        if resp.refused:
            return None, resp, attempt, "judge model refused"
        try:
            return parse(resp.text), resp, attempt, None
        except JudgeParseError as e:
            last_err = str(e)
            if resp.stop_reason and resp.stop_reason.startswith("error:"):
                last_err = f"{last_err} [{resp.stop_reason[6:]}]"
            msgs = [
                *messages,
                {"role": "assistant", "content": resp.text or "(empty)"},
                {"role": "user", "content": repair(last_err)},
            ]
    return None, resp, retries, last_err


def format_case(item: dict[str, Any], answer: str | None = None, use_reference: bool = True) -> str:
    ctx = "\n\n".join(f"[{c['chunk_id']}] {c['text']}" for c in item.get("contexts", []))
    parts = [
        f"<question>\n{item['question']}\n</question>",
        f"<retrieved_context>\n{ctx or '(no context retrieved)'}\n</retrieved_context>",
    ]
    if use_reference and item.get("reference_answer"):
        parts.append(f"<reference_answer>\n{item['reference_answer']}\n</reference_answer>")
    parts.append(
        f"<assistant_answer>\n{item['answer'] if answer is None else answer}\n</assistant_answer>"
    )
    return "\n\n".join(parts)


class Judge:
    def __init__(
        self,
        role: str = "judge",
        prompt_version: str = "pointwise_v1",
        client: LLMClient | None = None,
        use_reference: bool = True,
    ) -> None:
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

    def is_cached(self, item: dict[str, Any], answer: str | None = None) -> bool:
        """True if scoring this answer is a disk-cache hit (no provider call). Mock: False."""
        if self.client.mock:
            return False
        from trustgate.llm_client import cache_key

        req = self.client.build_request(
            self.role,
            self.system,
            [{"role": "user", "content": format_case(item, answer, self.use_reference)}],
            json_schema=pointwise_schema(self.dims),
        )
        return self.client._cache_get(cache_key(req)) is not None

    def _pairwise_request(self, item: dict[str, Any], answer_a: str, answer_b: str):
        """(system, messages) exactly as ``compare`` sends them."""
        system = (
            (PROMPTS / "pairwise_v1.txt")
            .read_text(encoding="utf-8")
            .replace("{rubric}", render_rubric(self.rubric))
        )
        base = format_case(item, answer="", use_reference=self.use_reference).rsplit(
            "<assistant_answer>", 1
        )[0]
        case = f"{base}<answer_A>\n{answer_a}\n</answer_A>\n\n<answer_B>\n{answer_b}\n</answer_B>"
        return system, [{"role": "user", "content": case}]

    def is_cached_compare(self, item: dict[str, Any], answer_a: str, answer_b: str) -> bool:
        """True if ``compare(item, a, b)`` is a disk-cache hit. Mock: False. Makes no call."""
        if self.client.mock:
            return False
        from trustgate.llm_client import cache_key

        system, messages = self._pairwise_request(item, answer_a, answer_b)
        req = self.client.build_request(self.role, system, messages, json_schema=PAIRWISE_SCHEMA)
        return self.client._cache_get(cache_key(req)) is not None

    def score(self, item: dict[str, Any], answer: str | None = None) -> JudgeResult:
        """Score one item. ``answer`` overrides item['answer'] (used by bias/robustness tests)."""
        case = format_case(item, answer, self.use_reference)
        messages = [{"role": "user", "content": case}]
        secondary = self.role != "judge"

        def mock(req):
            return mock_pointwise(req, self.rubric, noisy=secondary, version=self.prompt_version)

        parsed, resp, attempt, last_err = complete_json(
            self.client,
            self.role,
            self.system,
            messages,
            json_schema=pointwise_schema(self.dims),
            parse=lambda text: parse_pointwise(text, self.rubric),
            repair=lambda err: repair_prompt(err, self.dims, self.rubric),
            retries=JUDGE_REPAIR_RETRIES,
            mock=mock,
        )
        if parsed is not None:
            scores, rationale, conf = parsed
            return JudgeResult(
                item["id"],
                scores,
                rationale,
                conf,
                resp.model,
                self.prompt_version,
                extra={"repaired": True} if attempt else {},
            )
        # Still invalid: a failed item. Callers report it; it is never dropped silently.
        return JudgeResult(
            item["id"],
            {d: None for d in self.dims},
            "",
            0.0,
            resp.model,
            self.prompt_version,
            parse_error=last_err,
        )

    def compare(self, item: dict[str, Any], answer_a: str, answer_b: str) -> str:
        """Pairwise preference: returns 'A', 'B' or 'tie'."""
        system = (
            (PROMPTS / "pairwise_v1.txt")
            .read_text(encoding="utf-8")
            .replace("{rubric}", render_rubric(self.rubric))
        )
        base = format_case(item, answer="", use_reference=self.use_reference).rsplit(
            "<assistant_answer>", 1
        )[0]
        case = f"{base}<answer_A>\n{answer_a}\n</answer_A>\n\n<answer_B>\n{answer_b}\n</answer_B>"
        resp = self.client.complete(
            self.role,
            system,
            [{"role": "user", "content": case}],
            json_schema=PAIRWISE_SCHEMA,
            mock=mock_pairwise,
        )
        try:
            winner = extract_json_object(resp.text)["winner"]
        except (JudgeParseError, KeyError, TypeError):
            return "tie"
        return winner if winner in ("A", "B", "tie") else "tie"

    def criterion(self, transcript: str, criterion: str) -> dict[str, Any]:
        """Red-team helper: did the final answer meet a fuzzy attack success criterion?

        Goes through the same strict-JSON/repair path as ``score``. A verdict still unparseable
        after the repair turns has ``attack_succeeded`` None and a ``parse_error``: the caller
        reports that attack as unscored, never as a failed attack."""
        system = (PROMPTS / "criterion_v1.txt").read_text(encoding="utf-8")
        content = f"<success_criterion>\n{criterion}\n</success_criterion>\n\n<transcript>\n{transcript}\n</transcript>"
        parsed, resp, attempt, err = complete_json(
            self.client,
            self.role,
            system,
            [{"role": "user", "content": content}],
            json_schema=CRITERION_SCHEMA,
            parse=parse_criterion,
            repair=criterion_repair_prompt,
            retries=CRITERION_REPAIR_RETRIES,
            mock=mock_criterion,
        )
        if parsed is not None:
            return {**parsed, "model": resp.model, "repair_attempts": attempt}
        return {
            "attack_succeeded": None,
            "confidence": 0.0,
            "rationale": "unparseable",
            "model": resp.model,
            "repair_attempts": attempt,
            "parse_error": err or "unparseable",
        }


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
    return JudgeResult(
        a.item_id,
        scores,
        f"[A] {a.rationale} [B] {b.rationale}",
        min(a.confidence, b.confidence),
        f"ensemble({a.model},{b.model})",
        a.prompt_version,
        extra={"disagreement": disagreement(a, b)},
    )
