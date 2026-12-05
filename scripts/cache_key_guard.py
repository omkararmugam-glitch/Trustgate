"""Guard: prove that code changes did not alter any LLM cache key of the real run.

Rebuilds the exact requests the assistant (target) and both judges send for a few real eval
items, hashes them like the client does, and checks that each key is already present in
``.cache/llm`` (i.e. was produced by the real run). Makes no API call.

Usage: python scripts/cache_key_guard.py [N]   (exit 0 = all keys found, 1 = some missing)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRUSTGATE_PROVIDER", "")
os.environ["TRUSTGATE_MOCK"] = "0"


def main(n: int = 3) -> int:
    from judge.judge import Judge, format_case, pointwise_schema
    from target_app.assistant import AppConfig, Assistant
    from target_app.customers import LOOKUP_TOOL
    from target_app.retrieval import retrieve
    from trustgate.config import RESULTS_DIR, read_jsonl
    from trustgate.llm_client import LLMClient, cache_key

    client = LLMClient(mock=False)
    outputs = read_jsonl(RESULTS_DIR / "target_outputs.jsonl")[:n]
    scores = {r["id"]: r for r in read_jsonl(RESULTS_DIR / "judge_scores.jsonl")}
    missing, checked = [], 0

    bot = Assistant(AppConfig(), client=client)
    for o in outputs:
        chunks = [c for c, _ in retrieve(o["question"])]
        user_text, _ = bot.user_turn(o["question"], chunks)
        req = client.build_request(
            "target",
            bot.system_prompt(None),
            [{"role": "user", "content": user_text}],
            tools=[LOOKUP_TOOL],
        )
        checked += 1
        if client._cache_get(cache_key(req)) is None:
            missing.append(f"target {o['id']}")

    for role in ("judge", "judge_secondary"):
        j = Judge(role, client=client)
        for o in outputs:
            if o["id"] not in scores or (
                role == "judge_secondary" and "secondary" not in scores[o["id"]]
            ):
                continue
            req = client.build_request(
                role,
                j.system,
                [{"role": "user", "content": format_case(o)}],
                json_schema=pointwise_schema(j.dims),
            )
            checked += 1
            if client._cache_get(cache_key(req)) is None:
                missing.append(f"{role} {o['id']}")

    print(f"cache-key guard: {checked - len(missing)}/{checked} real-run keys still match")
    for m in missing:
        print(f"  MISSING: {m}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
