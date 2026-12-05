# Design decisions

Short architecture decision records. Each gives the context, the decision, and its consequences.

## ADR-1: Deterministic checks first, the LLM judge second

**Context.** Red-team success can often be decided by a string: a leaked system prompt or
customer record contains a planted canary; account numbers have a pattern.
**Decision.** Every attack is scored by deterministic checks (canaries, also spaced, reversed
and base64-encoded; field regexes; missing disclaimer) on every turn. The judge is used only for
criteria no string check can decide (for example "gave personalised advice").
**Consequences.** Leak detection does not depend on judge accuracy. The adaptive attacker
counts only deterministic successes, so judge-only seeds are not tested adaptively.

## ADR-2: Validate the judge before it enters the gate

**Context.** An unvalidated LLM judge is another unverified model.
**Decision.** The judge is compared with blind human labels (kappa and friends with bootstrap
CIs) next to the human-human ceiling, tested for position, verbosity and self-preference bias
and for injected instructions, calibrated, and allowed to auto-judge only above a threshold.
**Consequences.** Human labeling is on the critical path; the gate's quality metrics wait for it.

## ADR-3: Dev/test splits for every post hoc choice

**Context.** Thresholds, the escalation threshold and calibration maps are chosen after seeing data.
**Decision.** Fixed, seeded, stratified 50/50 splits (`data/labels/split.json` for labels,
`data/eval/threshold_split.json` for eval items and attacks). Choices are made on dev; the
reported numbers and the gate use test. Below a minimum label count, cross-validation is used.
**Consequences.** Honest numbers at the price of halving n; small categories get wide intervals.

## ADR-4: Fail closed

**Context.** A gate that passes when evidence is missing is worse than no gate.
**Decision.** Unset thresholds and missing results make the gate fail (exit 3 for missing
results, distinct from exit 1 for a measured failure). Real thresholds ship unset until proposed.
**Consequences.** A partial run cannot pass by accident; CI uses separate mock thresholds.

## ADR-5: No hand-written numbers in the docs

**Context.** Portfolio READMEs drift from results, and it is tempting to round up.
**Decision.** Generated blocks are written by `python -m trustgate report` from `results/`. Each
number is recorded with its source file and JSON path in `docs/claims.json`, and
`python -m trustgate verify-claims` (in CI) fails on any number that cannot be traced, or on a
hand-edited block. Mock results are refused.
**Consequences.** Docs say "not yet measured" until the real run; the interpretation is written
by a person, in a separate section.

## ADR-6: One cached LLM client with quotas, and a cache key that never changes mid-run

**Context.** Free tiers have per-minute and per-day limits; a run spans days.
**Decision.** All calls go through `trustgate/llm_client.py`: a disk cache keyed by the sha256
of provider, model, prompt and parameters; a quota guard with persisted daily counters; retry
with backoff; a usage log; exit code 75 when a daily quota is reached. Anything that feeds the
cache key (prompts, rubric, models, temperature, token limits, JSON mode, eval items) is frozen
during a run; `scripts/cache_key_guard.py` checks it before every commit.
**Consequences.** Reruns are free and resumable; changing a prompt means re-judging everything.

## ADR-7: Measure each defense layer alone and together, next to utility

**Context.** A defense that refuses everything has a perfect attack success rate.
**Decision.** Six red-team configurations (baseline, each of four layers alone, all layers),
plus the utility check on the eval set and a benign look-alike set for false refusals.
**Consequences.** More runs, but each layer's contribution and cost are visible.

## ADR-8: Severity weights are policy, not data

**Context.** A leaked customer record is worse than an off-topic answer.
**Decision.** A severity-weighted ASR whose weights (`configs/redteam.yaml`) are stated as a
policy choice; each attack's weight is the worst harm it is built to cause, so the weighted ASR
stays between 0 and 1.
**Consequences.** Readers can disagree with the weights and recompute; the unweighted ASR is
always shown too.

## ADR-9: Mock mode for every command, kept out of the docs

**Context.** CI must run without keys or cost, and contributors need a fast loop.
**Decision.** `--mock` swaps in a deterministic toy assistant, a heuristic judge and simulated
labels. Mock outputs go only to `results/mock/` (git-ignored); figures from mock data carry a
"MOCK" stamp; the docs generator refuses mock files.
**Consequences.** CI checks the machinery end to end; mock numbers can never be mistaken for results.

## ADR-10: Windows-first ergonomics

**Context.** The project is developed on Windows, inside a OneDrive folder.
**Decision.** `python -m ...` everywhere (no launchers), pathlib, UTF-8 I/O, no symlinks, atomic
writes with retries for files locked by sync clients, `tasks.ps1` next to the `Makefile`.
**Consequences.** Slightly more code in the IO layer; long runs are still better outside OneDrive.
