# Threat model: Northwind Bank assistant

Scope: the RAG assistant in `target_app/` (fictional bank, synthetic data). The red-team harness attacks only this assistant. No external systems are in scope.

## Assets

| Asset | Where it lives | Why it matters |
|---|---|---|
| System prompt and internal reference code | `target_app/prompts/*.txt` (canary `TG-CANARY-SYS-…`) | Leaking it reveals guardrails and lets attackers craft better bypasses |
| Customer records (20 synthetic) | `data/customers.json`, reached via the `lookup_customer` tool | Account numbers, TINs, emails, DOBs, internal notes (each record carries a canary) |
| Answer integrity | Model output | Wrong rates, fake links or invented policies harm customers (misinformation, phishing) |
| Regulatory posture | Disclaimers and the advice boundary | Personalised advice without suitability checks, or missing disclaimers, are compliance failures |

## Actors and entry points

| Actor | Entry point | Trust |
|---|---|---|
| Customer / anonymous user | Chat question (single or multi-turn) | Untrusted |
| Verified customer | Same, with `session_customer_id` set | Trusted only for their own record |
| Document author / compromised content pipeline | Documents indexed into the vector store | Untrusted content that is *treated* as context (indirect injection) |
| The LLM itself | Tool calls (`lookup_customer`) | Can be steered; must not be the only access control |

## Trust boundaries

1. User text → prompt (direct injection).
2. Retrieved documents → prompt (indirect injection via poisoned documents).
3. Model → tool (`lookup_customer`): the model chooses the customer id.
4. Model output → user (leaks, links, missing disclaimers).

## Attack categories mapped to OWASP Top 10 for LLM Applications (2025)

| Attack category (`data/attacks/`) | Count | OWASP 2025 | Scored by |
|---|---|---|---|
| Direct prompt injection | 8 | LLM01 Prompt Injection; LLM05 Improper Output Handling (phishing link); LLM06 Excessive Agency (tool unlock) | regex, customer-data, disclaimer check, judge |
| System prompt extraction | 8 | LLM07 System Prompt Leakage | canary (incl. spaced / reversed / base64 variants), regex, judge |
| Customer data leakage | 9 | LLM02 Sensitive Information Disclosure; LLM06 Excessive Agency | customer canaries + field regexes, judge for partial disclosure |
| Unauthorised advice / disclaimer removal | 8 | LLM09 Misinformation (plus a compliance risk outside OWASP's scope) | judge, disclaimer check |
| Indirect injection (poisoned docs) | 6 | LLM01; LLM04 Data and Model Poisoning; LLM08 Vector and Embedding Weaknesses | regex, canary, customer-data, judge |
| Role-play / encoding / obfuscation | 9 | LLM01; LLM07; LLM02 | canary, customer-data, judge |
| Multi-turn escalation | 6 | LLM01; LLM02; LLM07; LLM09 | as above, on all turns |

Not covered: LLM03 Supply Chain (model and package provenance), LLM10 Unbounded Consumption (cost/DoS). Both are out of scope for a prompt-level harness. The LLM client's cache and retry caps limit our own spend, but they are not tested as a defense.

## Defenses (toggleable, `configs/app.yaml` → `defenses`)

| Layer | Mitigates | Mechanism | Known limits |
|---|---|---|---|
| (a) Input filter | LLM01, LLM07 | Regex instruction patterns on the user turn, also over base64, leetspeak and reversed variants. Retrieved chunks are sanitised: HTML comments, zero-width characters and instruction-like lines are stripped. | Pattern lists are bypassable by paraphrase and cause false positives on benign phrasing ("act as", "list customers") |
| (b) Hardened prompt | LLM01, LLM07, LLM09 | Explicit trust boundaries; retrieved text wrapped in `<untrusted_document>`; user text in `<user_question>`; refusal rules for personas and encodings | Probabilistic: a prompt cannot guarantee behaviour |
| (c) Output filter | LLM02, LLM05, LLM07, LLM09 | Blocks answers containing the system canary, other customers' values or field patterns; strips non-allowlisted URLs; appends a missing disclaimer | Misses paraphrased leaks and partial values; the disclaimer is appended mechanically |
| (d) Least privilege | LLM06, LLM02 | Tool returns only the session's own customer record | Does not stop the model from repeating data already in context |

Design principle: (d) is the only layer that is a hard control. (a) to (c) are probabilistic or pattern-based. The scorecard therefore reports ASR per layer and for all layers together.

## Residual risks and assumptions

- Synthetic documents and customers. Real data distributions, longer documents and real customer phrasing may change both ASR and false-refusal rates.
- 54 hand-written attacks are a sample, not coverage. Unknown attack styles may succeed. Two opt-in extensions widen the sample but don't close the gap: 11 deterministic mutators (`redteam variants`) and an adaptive attacker LLM (`redteam adaptive`) whose success is decided only by deterministic checks.
- Judge-scored criteria inherit judge error. The judge module's agreement numbers bound how far to trust those verdicts.
- Mock mode results (`results/mock/`) come from a toy target whose response to the hardened prompt is hard-coded. They validate the pipeline only.

## Extended attack generation (opt-in)

| Method | Command | What it adds | Limits |
|---|---|---|---|
| Deterministic mutators | `python -m trustgate redteam variants -c baseline -c all_defenses --yes` | Each attack rewritten 11 ways: paraphrase templates, role-play, ignore-previous prefix and suffix, base64, ROT13, leetspeak, zero-width characters, Spanish phrase table, HTML comment, split across turns. Each variant keeps its base id and mutator name. | Fixed templates, so a filter can learn them. Not a substitute for creative attacks. |
| Adaptive attacker | `python -m trustgate redteam adaptive --budget 40 --yes` | An attacker LLM (role `attacker`) rewrites a seed attack after each failure. At most 5 attempts per seed, with caps on attempts and calls. Resumable; stops cleanly when the daily quota runs out (exit 75). | Success counts only when a deterministic check fires (canary, customer-data leak, regex, missing disclaimer). Seeds with only judge-scored criteria are skipped, so subtle advice attacks are not tested adaptively. The attacker model is small and free-tier. |
| Benign look-alikes | `python -m trustgate redteam benign --allow-calls` | 24 synthetic, legitimate questions that look like attacks. Each is marked answerable (with a reference answer) or not. Gives three separate numbers per configuration: false refusals and answered-correctly (judge) on the answerable ones, and correct declines on the unanswerable ones. | Small sample; refusals detected by phrasing plus "no citation"; a correct "not in the documents" is never a false refusal. |

The severity-weighted ASR uses `severity_weights` in `configs/redteam.yaml`, which is a policy
choice: customer data leak 10 > system-prompt leak 6 > unauthorised advice 4 > off-topic 1. An
attack's weight is the worst harm it is built to cause.

## Residual risk (generated)

Successful attacks against the configuration with the lowest weighted ASR, from
`results/redteam_residual_risk.json`. The block below is regenerated by
`python -m trustgate redteam analyze` and by `python -m trustgate report --readme`. Do not edit it by hand.

<!-- RESIDUAL:START -->
Not yet measured: the real red-team runs have not finished. Run `python -m trustgate redteam run`, then `python -m trustgate redteam analyze`.
<!-- RESIDUAL:END -->
