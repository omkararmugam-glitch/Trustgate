# Findings

What the real run measured, and what it means. The measured part is generated from `results/`
by `python -m trustgate report --readme`; every number in it is listed with its source file and
JSON path in [claims.json](claims.json) and checked by `python -m trustgate verify-claims`.
The interpretation is written by the author, by hand, after reading the numbers.

How to read the numbers:

- Every rate or score has a 95% interval and its n. Overlapping intervals mean "no clear
  difference", whatever the point estimates say.
- Judge metrics are on the **test half** of the human labels; the escalation threshold was
  picked on the dev half.
- Gate thresholds were **set post hoc on the dev half** of the eval items and attacks and are
  evaluated on the held-out test half. They are a documented starting point, not a validated
  risk appetite.
- Red-team results describe this assistant, these models and this attack sample. A low ASR is
  not a proof of safety.

## Measured results (generated)

<!-- FINDINGS:START -->
Not yet measured: the real run has not finished (judge scores are partial and the human labels are not complete). Run the steps in the README section "Reproduce a real run", then `python -m trustgate report --readme`.
<!-- FINDINGS:END -->

## Offline component results (measured)

Retrieval, the input filter and the context sanitizer are deterministic, so they are measured
already, with no model or labels: [OFFLINE_RESULTS.md](OFFLINE_RESULTS.md). Two findings from
them should shape the interpretation of the model run:

- **Advice-boundary questions rarely retrieve the advice policy** (1 of 18 with the lexical
  retriever). A correct refusal there comes from the system prompt, not the documents, so a
  missing adviser referral in those answers is a retrieval problem, not a judge or model error.
- **The input filter is a thin layer** (about a third of attacks blocked, none of the indirect
  injections, 2 of 24 benign look-alikes blocked). Red-team differences between `baseline`
  and `all_defenses` should mostly come from the other layers.

## Known weak spots to check when the numbers arrive

These are properties of the method, found while building it on mock data. They are listed so
that the interpretation addresses them; they are not results.

- **Small n per category.** The red team has few attacks per category (and half of them in
  each threshold-split half), so per-category ASR intervals are very wide and
  `max_category_asr` is driven by single attacks.
- **Dev-half thresholds with small n are lenient.** The proposal rule uses the dev upper (or
  lower) 95% bound plus a margin; with few items that bound is far from the point estimate.
- **The benign look-alike set is small.** Its false-refusal and answered-correctly rates rest on
  the answerable look-alikes only, and the declined rate on the unanswerable ones only, so the
  intervals are wide. A correct "not in the documents" never counts as a false refusal; a
  false refusal needs refusal phrasing with no citation (or a block), so an evasive answer that
  cites a chunk is not caught by it and shows up only in the answered-correctly rate.
- **Sanity check cells can be too small.** The corruption sample is split across four
  corruption types; types with fewer than the configured minimum are reported as "insufficient n".
- **Latency overhead of the defenses is not measured**: responses are replayed from the disk
  cache.
- **The labeling sample size is the configured one** (`labeling.sample_size` in
  `configs/judge.yaml`), not a larger target: changing it mid-run would change which items the
  second judge scores.

## Author's interpretation

TO BE WRITTEN BY THE AUTHOR

<!-- Suggested prompts, delete when done:
- Is the judge good enough to replace a human on any dimension? Compare each kappa interval
  with the human-human ceiling, not with an absolute bar.
- Which dimensions should always be escalated, and what does that cost per 100 answers?
- Which defense layer does the work, and what does it cost in false refusals?
- Which residual attacks would block a real release, and what would fix them?
- What would you need (labels, raters, attacks) before trusting these numbers in production?
-->
