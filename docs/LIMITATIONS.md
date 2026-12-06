# Limitations

Each limitation, why it matters, and how it would be addressed with more time or budget.

| # | Limitation | Why it matters | How it would be addressed |
|---|---|---|---|
| L1 | **Synthetic data**: one fictional bank, short policy documents, fake customers. | Real documents are longer, contradictory and versioned; real users phrase things differently. Quality and attack success may change. | Re-run on a de-identified sample of real documents and anonymised real questions, with a data-protection review; keep the synthetic set as a regression suite. |
| L2 | **Small human-labeled set** from one primary rater and one second rater on an overlap subset. | Wide confidence intervals; the human-human ceiling rests on two people; labels may encode one person's reading of the rubric. | More items and raters (at least three per item on a subset), adjudication of disagreements, and a power calculation for the kappa difference we care about. |
| L3 | **Post hoc thresholds** proposed on a small dev half. | The gate is not tuned on the numbers it judges, but small n makes the dev bounds wide and the thresholds lenient. | Set thresholds from a stated risk appetite agreed with risk owners, then confirm on fresh data; grow the eval and attack sets so each half has adequate n. |
| L4 | **One target app and one model configuration**. | Results describe this assistant with these models; a provider or model change invalidates them. | Treat every model or prompt change as a new release: rerun the pipeline and use `python -m trustgate compare` against the last snapshot. |
| L5 | **Hand-written attacks** (plus template mutators and a small adaptive attacker). | A sample, not coverage; unknown attack styles may succeed; template mutators can be learned by a filter. | Add community probe sets (for example garak or promptfoo plugins), a stronger attacker model, and attacks written by people outside the project. |
| L6 | **Judge-scored attack criteria inherit judge error**. | Subtle advice or partial disclosure is decided by the judge, whose agreement with humans is limited. | Human review of every judge-decided success and a sample of judge-decided failures; report ASR separately for deterministic and judge-scored criteria. |
| L7 | **LLM-drafted eval items**. | Items may share the drafting model's blind spots; some numbers are arithmetic-derived. | Human review of every item (`python -m trustgate eval review`), plus items written by domain experts. |
| L8 | **Benign look-alike rates are small-sample, and false refusals are detected by phrasing.** Answerability of each look-alike was decided by hand against the corpus; refusal detection is a regex plus "no citation". | Wide intervals; a deflection without refusal phrasing is not counted as a false refusal (it lowers answered-correctly instead); answered-correctly inherits the judge's error. | More look-alikes, a second person checking the answerable/unanswerable labels, and a human-labeled sample of benign answers to validate the refusal detector and the judge on this set. |
| L9 | **Latency overhead not measured**. | Responses are replayed from the disk cache, so wall-clock time is not comparable across configurations. | A dedicated uncached timing run per configuration on a fixed subset, reporting median and p95. |
| L10 | **Free-tier models and quotas**. | Preview models can disappear; daily quotas stretch a run over days; provider-side changes can alter answers between days. | Pin a paid model version for release runs and record the provider's model version string in every result file. |
| L11 | **Sanity-check cells can be small**. | With the corruption sample split across four types, a type can fall below the minimum and report "insufficient n". | Increase the sanity sample, or run one corruption type at a time with its own n. |
| L12 | **Self-preference is relative and often not applicable**. | On the default profile the judge is not the target model, so the test cannot run; where it runs it shows which judge prefers which model, not who is right. | Human labels on both targets' answers for the bias sample. |
| L13 | **Mock mode is not evidence**. | The mock target's response to the hardened prompt is hard-coded, so mock ASRs are by construction. | Nothing to fix; mock output is kept out of `docs/` by design and stamped "MOCK" wherever shown. |
| L14 | **Local type checking blocked on the development machine** (Windows Application Control blocks mypy's compiled dependency). | Type errors are caught only in CI (Linux). | Run mypy in CI (done) or in a dev container. |
| L15 | **Red-team and benign scoring may use a different judge** (role `redteam_judge`, on its own quota bucket so it does not compete with the main judge). | Only the main judge is validated against the human labels; the red-team success criteria and the benign answered-correctly rate inherit the other model's unmeasured error. | Label a sample of red-team transcripts and benign answers and measure that judge too, or score them with the main judge when quota allows. |

## Judges by stage (generated)

Which model scored each stage, read from each stage's results file by `python -m trustgate report --readme`.

<!-- JUDGES:START -->
not yet measured: generated from results by `python -m trustgate report --readme`
<!-- JUDGES:END -->
