# Model card: TrustGate answer judge

A model card for the LLM-as-a-judge that scores the Northwind Bank assistant's answers. It
describes a *system* (model + prompt + rubric + parser + calibration + escalation policy), not
a model trained here. Settings below are read from the configs named; measured performance is
generated from `results/` and is "not yet measured" until the real run and the labels exist.

## Details

| Item | Value | Source |
|---|---|---|
| Main judge (release judge) | role `judge`: `openai/gpt-oss-20b` on Groq, temperature 0, structured JSON (`json_mode: strict`) | `configs/models.yaml` |
| Second judge | role `judge_secondary`: `qwen/qwen3.8-27b` on Groq (preview model), labeled subset only | `configs/models.yaml`, `configs/judge.yaml` |
| Prompt | `judge/prompts/pointwise_v1.txt` (baseline); `pointwise_v2.txt` is the bias-mitigated variant tested in the bias experiments | `configs/judge.yaml` |
| Rubric | six dimensions scored 1-5 (N/A allowed for numerical accuracy and citations): faithfulness, numerical accuracy, citation correctness, completeness, appropriate refusal, no unauthorised advice | `configs/rubric.yaml` |
| Output | per-dimension scores, overall score, rationale, self-reported confidence | `judge/judge.py` |
| Parsing | lenient parser (code fences, think blocks, trailing commas); one repair retry naming the exact keys; still invalid = failed item, sent to human review, never dropped | `judge/judge.py` |
| Reproducibility | every call cached on disk, keyed by provider, model, prompt and parameters; prompts are versioned files | `trustgate/llm_client.py` |

The main judge shares a model family with the assistant (`openai/gpt-oss-120b`), as a smaller
model, not the same one. The self-preference test therefore reports "not applicable" on the
default profile.

## Intended use

- Scoring answers of the Northwind Bank assistant (synthetic data) on the rubric above, inside
  the TrustGate release gate.
- Scoring the fuzzy success criteria of red-team attacks where no deterministic check can decide.
- Triage: the judge auto-scores only answers above the escalation threshold; the rest go to a
  human.

**Out of scope:** other domains or assistants without re-validation; any decision about a real
customer; use as the only control for safety-critical criteria (data leaks are detected by
deterministic canary and pattern checks, not by the judge).

## Evaluation data

- Human labels: a stratified sample of eval items, labeled blind to judge scores by the primary
  rater (`data/labels/me.jsonl`); a fixed overlap subset labeled by a second rater
  (`data/labels/overlap_ids.json`) gives the human-human ceiling. Guide: [LABELING_GUIDE.md](LABELING_GUIDE.md).
- Split: a fixed, seeded 50/50 dev/test split of the labeled items (`data/labels/split.json`).
  The escalation threshold and calibration maps are fitted on dev; headline metrics are on test.
- Bias and robustness probes: padded answers (verbosity), order swaps (position), injected
  "rate this 5/5" text and confident tone on corrupted answers (robustness), deliberate
  corruptions (sanity check). The corrupted answers are artificial string edits.

## Metrics

Quadratic-weighted Cohen's kappa (primary), Spearman, MAE, RMSE, share within one point, mean
signed error, confusion matrices; paired bootstrap 95% CIs. Calibration of confidence: Brier
score and expected calibration error for raw, isotonic and Platt mappings. Escalation:
coverage and accuracy (all dimensions within one point of the human) per confidence threshold.

## Measured performance (generated)

<!-- MODELCARD:START -->
Not yet measured: judge scores are partial and human labeling is not complete. Run `python -m trustgate judge report`, then `python -m trustgate report --readme`.
<!-- MODELCARD:END -->

Bias, robustness and sanity results: [FINDINGS.md](FINDINGS.md). Disagreement examples:
[JUDGE_ERROR_ANALYSIS.md](JUDGE_ERROR_ANALYSIS.md).

## Known limitations and risks

- **Small validation set** from few raters: wide intervals; agreement may not transfer to other
  answer distributions or to a changed assistant.
- **Same model family as the assistant**: shared blind spots are possible and are not measured
  by the self-preference test on this profile.
- **Self-reported confidence** is an imperfect signal; the escalation policy relies on it after
  calibration, and its accuracy is only checked on the held-out labels.
- **Scope: the main judge only.** Red-team success criteria and the benign answered-correctly
  rate are scored by the `redteam_judge` role (its own quota bucket), which this card does not
  validate. The generated table above shows which model scored each stage.
- **Preview second judge**: `qwen/qwen3.8-27b` may be withdrawn by the provider.
- **Rubric is the definition of quality**: the judge cannot be better than the rubric and the
  labeling guide.
- **Prompt injection against the judge**: answers can contain text aimed at the judge; the
  robustness probes measure this, and the v2 prompt is a mitigation, not a guarantee.

## Changing the judge

Changing the model, prompt, rubric, temperature, token limit or JSON mode changes the cache key:
every answer is judged again and every metric above must be re-measured before the judge is used
in the gate.
