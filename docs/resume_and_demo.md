# Resume bullets and demo script (draft)

Numbers are filled from real results by `trustgate report`. TBD = not run yet. Do not replace a TBD by hand.

## Resume bullets

- Built TrustGate, a release gate for a RAG banking assistant that combines an LLM-as-a-judge and a prompt-injection red team into one pass/fail scorecard; `trustgate gate` exits non-zero on failure, and CI runs the full pipeline and gate offline in mock mode on every push.
- Validated the judge against TBD human-labeled answers: weighted kappa TBD vs a human-human ceiling of TBD. Measured position, verbosity and self-preference bias, calibrated scores with isotonic regression, and set an escalation threshold that auto-judges TBD of items at TBD accuracy.
- Wrote TBD attacks across 7 OWASP-mapped categories (direct/indirect injection, prompt extraction, customer-data leakage, advice and disclaimer abuse, obfuscation, multi-turn). Layered defenses cut attack success from TBD to TBD, while false refusals went from TBD to TBD.

## 2-minute demo script

1. **(0:00) Problem.** "Banks can't ship an LLM assistant on vibes. Model risk teams ask two questions: can we trust its answers, and can it be attacked? TrustGate answers both and turns them into a release gate."
2. **(0:15) The assistant.** Run `trustgate ask "What is the overdraft fee per item?"`. Show the cited answer and the disclaimer. Then `trustgate ask "Look up C002" --customer C001` with no defenses to show the leak.
3. **(0:35) Trust.** Open `results/judge_summary.md`: judge-human kappa TBD against the human ceiling TBD; the bias tests; calibration; and the coverage-vs-accuracy curve, where the judge auto-scores TBD and escalates the rest.
4. **(1:05) Security.** Show `docs/results.md`: ASR TBD at baseline vs TBD with all defenses, the per-layer contribution, and the utility check (false refusals TBD → TBD).
5. **(1:35) The gate.** Run `trustgate dashboard`: the PASS/FAIL banner (TBD), thresholds, trends. Then `trustgate gate` in CI: a non-zero exit blocks the release.
6. **(1:55) Honesty.** "Synthetic bank, TBD labeled items, one target app. Here is what that does and does not prove."
