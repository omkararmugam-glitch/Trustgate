# Resume bullets and interview preparation

Private preparation notes for the author. The bullets are filled by
`python -m trustgate report --resume` from `results/`, and only when every number a bullet needs
exists; otherwise the bullet says "not yet measured". Do not replace a generated number by hand
(`python -m trustgate verify-claims` would fail). Edit the wording after generation in your CV,
not here.

## Resume bullets (generated)

<!-- RESUME:START -->
- not yet measured (needs `judge_quality.json` from `python -m trustgate judge report`)
- not yet measured (needs the escalation results in `judge_quality.json`)
- not yet measured (needs `redteam_summary.json` from `python -m trustgate redteam analyze`)
- not yet measured (needs benign look-alike runs: `python -m trustgate redteam benign --allow-calls`)
- not yet measured (needs `scorecard.json` from `python -m trustgate gate`)
<!-- RESUME:END -->

## Two-minute walkthrough

1. **Problem (15 s).** "A bank can't ship an LLM assistant on vibes. Model-risk teams ask two
   things: can we trust its answers, and can it be attacked? TrustGate answers both and turns
   the evidence into a release gate that runs in CI."
2. **Target (15 s).** "The system under test is a RAG assistant for a fictional bank: synthetic
   policy documents, fake customers with planted canaries, a customer-lookup tool, and four
   switchable defense layers."
3. **Trust (35 s).** "Answers are scored by an LLM judge on a six-dimension rubric. I didn't
   trust the judge by default: I labeled answers blind, had a second rater label an overlap, and
   compared the judge with humans against the human-human ceiling, with bootstrap intervals,
   on a held-out half. I tested it for position and verbosity bias and for injected
   instructions, calibrated its confidence, and set an escalation threshold on the dev half so
   it only auto-scores where it is reliable." (Quote the numbers from the bullets above.)
4. **Security (30 s).** "The red team runs hand-written attacks mapped to the OWASP LLM risks,
   plus mutated variants and an adaptive attacker. Leaks are detected by canaries, not by the
   judge. I measured each defense layer alone and together, next to false refusals on benign
   questions that look like attacks, so a defense that refuses everything doesn't look good."
5. **Gate (15 s).** "Every metric has a confidence interval. Thresholds were proposed post hoc
   on a dev half by written rules and the gate evaluates the test half. Missing evidence fails
   closed. Docs are generated from results, and a verifier fails CI if any number can't be
   traced to a result file."
6. **Honesty (10 s).** "It's synthetic data, a small labeled set and one assistant. The
   limitations doc says what that does and doesn't prove."

## Interview questions and answers

1. **Why not just trust the LLM judge?** An unvalidated judge is one more unverified model.
   Its agreement with humans has to be measured against how much humans agree with each other,
   with intervals, on data it was not tuned on. Only then can it replace human review, and only
   where its confidence is calibrated.

2. **Why weighted kappa rather than accuracy?** Scores are ordinal 1-5 and imbalanced (most
   answers are good). Accuracy rewards always predicting the majority score; quadratic-weighted
   kappa corrects for chance and penalises a 1-vs-5 disagreement more than a 4-vs-5 one. I also
   report Spearman, MAE and within-one so no single metric hides a problem.

3. **What is the human-human ceiling and why does it matter?** The agreement between two human
   raters on the same items. A judge cannot meaningfully beat it; a judge close to it is about
   as reliable as adding another human. Reporting kappa without it is uninterpretable.

4. **How did you avoid overfitting your thresholds?** Every choice made after seeing data
   (gate thresholds, escalation threshold, calibration map) is made on a fixed, seeded dev half
   and evaluated on the test half. The README says plainly that thresholds were set post hoc.
   With small n, the honest consequence is wide intervals.

5. **How do you detect a data leak reliably?** Canaries: unique strings planted in the system
   prompt and in every customer record, searched for in every turn, including spaced, reversed
   and base64-encoded forms, plus field regexes. A leak is decided by a string match, not by the
   judge.

6. **What is a severity-weighted ASR and isn't it arbitrary?** Each attack is weighted by the
   worst harm it is built to cause (customer data leak > system-prompt leak > unauthorised
   advice > off-topic). The weights are a stated policy, not a measurement; the unweighted ASR
   is always shown next to it so a reader can disagree.

7. **Which defense layer matters most?** Answer from the findings: the per-layer ASR table and
   the residual-risk transcripts. The structural point is that least privilege is the only hard
   control; the input filter, hardened prompt and output filter are probabilistic or
   pattern-based and must be measured.

8. **How do you know defenses didn't just make the assistant useless?** The utility check runs
   the eval set with defenses off and on (false refusals on answerable questions, judge score
   change), and the benign look-alike set measures false refusals on harmless questions that
   look like attacks. Only look-alikes the documents answer can produce a false refusal; for
   those I also report whether the answer was correct, and a correct "not in the documents" on
   an unanswerable look-alike is a separate number, never a false refusal.

9. **What happens when the free-tier quota runs out mid-run?** The client tracks per-minute and
   per-day limits, stops cleanly with exit code 75, and every completed call is already in the
   disk cache, so rerunning the same command the next day resumes. A progress file and
   `python -m trustgate status` show where the run is without making calls.

10. **How do you keep results reproducible with non-deterministic models?** Temperature 0 is
    not enough. Every call is cached by a hash of provider, model, prompt and parameters;
    prompts are versioned files; a guard script checks that nothing feeding the cache key
    changed during the run; every result file records config hashes and the git commit.

11. **What biases did you test in the judge?** Position (order swap in pairwise comparisons),
    verbosity (content-free padding), self-preference (where the judge is also the target), and
    robustness to injected "rate this 5/5" text and confident tone, before and after a
    mitigated prompt. A sanity check corrupts good answers on purpose to see whether the
    relevant score drops.

12. **What does the gate do when a metric is missing?** It fails closed with a distinct exit
    code (3) rather than passing. Thresholds ship unset; CI uses separate mock thresholds and a
    committed mock fixture.

13. **How do you stop a portfolio README from overstating results?** Generated blocks are
    written from result files only; each number is logged with its source file and JSON path in
    a manifest, and `verify-claims` in CI fails on any untraceable or hand-edited number. The
    interpretation is a separate, hand-written section.

14. **What would you change for a production deployment?** Real (de-identified) documents and
    questions, more raters with adjudication, thresholds from an agreed risk appetite, an
    established red-team tool alongside the custom attacks, uncached latency measurement, pinned
    model versions, and monitoring of judge-human agreement on a sample of live traffic.

15. **What was the hardest part?** Keeping the evaluation honest under constraints: free-tier
    quotas stretching runs over days, a small labeled set, and the temptation to tune thresholds
    on the numbers they judge. The answers were caching and resumability, dev/test splits for
    every post hoc choice, and generated, traceable docs.
