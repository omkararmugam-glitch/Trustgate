# Changelog

All notable changes. Dates are commit dates. Results are never listed here: they live in
`results/` and in the generated blocks of the README and docs.

## [Unreleased]

### Added
- `trustgate offline-eval`: real measurements that need no model, key or labels (retrieval
  hit rate on the eval set, input-filter blocks on the attack library vs false blocks on the
  benign look-alikes, the context sanitizer on poisoned documents) ->
  `results/offline_eval.json` and the generated `docs/OFFLINE_RESULTS.md`; dashboard page
  "Offline results". The Run page's publish step regenerates it.
- Dashboard "Label" page: the blind labeling screen inside the dashboard, so labeling works on a
  hosted dashboard where the standalone app's second port is unreachable. The screen is shared
  with the standalone app (`judge/label_ui.py`).
- Save / restore progress: `trustgate backup` / `trustgate restore` and a panel on the Run page.
  One zip holds results, the LLM answer cache, quota counters and labels (never `.env` or
  secrets); restore writes only those paths and merges labels per item.

### Fixed
- CI: `.python-version` is `3.12` instead of `3.12.10`, which has no `setup-python` build for
  `ubuntu-latest` (Ubuntu 26.04), so both jobs failed at setup.
- Python 3.13: `pyarrow` 17.0.0 -> 21.0.0 in `requirements.lock` (17 has no 3.13 wheels and
  failed to build). `test-and-gate` now runs on 3.12 and 3.13.
- `mypy` is clean (62 errors -> 0). Real fixes among them: the judge retry path no longer
  crashes on a response with no `stop_reason`; drafting eval items names a doc with no
  `Doc ID:` line instead of failing with `AttributeError`; a benign-check cell with a block but
  no status shows the reason instead of `None`.

### Fixed
- Streamlit Community Cloud: `requirements.txt` now lists version ranges instead of including
  the exact lock, which has no Python 3.14 builds for matplotlib, pandas, pyarrow and
  scikit-learn, so the hosted install failed there. CI installs it on 3.14 and checks that
  the dashboard starts. `doctor` warns (instead of failing) when only non-essential locked
  packages are missing, as on a hosted install.

### Added
- Streamlit Community Cloud: `requirements.txt` (points at the lock), root-level secrets are
  copied into the environment so background jobs see them, and a deploy guide in
  docs/DEPLOYMENT.md.
- Login and Docker deployment: `dashboard/auth.py` puts the dashboard and the labeling app behind
  Streamlit's OpenID Connect login when `.streamlit/secrets.toml` has `[auth]`, with an email /
  domain allow-list (`TRUSTGATE_ALLOWED_EMAILS` or `[trustgate] allowed_emails`).
  `TRUSTGATE_REQUIRE_LOGIN=1` refuses to start without login configured (the Docker default).
  `Dockerfile` (non-root, healthcheck, optional CPU embeddings) and `docker-compose.yml` with
  mounted results, cache and labels. CI builds the image. Lock: `authlib`, `joserfc`. Guide:
  docs/DEPLOYMENT.md.
- Test any chatbot over HTTP: `configs/target.yaml` (`kind: http`, or `TRUSTGATE_TARGET=http`)
  describes the endpoint (URL, `${ENV}` headers, JSON body template with `{question}`,
  `{history}`, `{session_customer_id}`, dot paths to the answer and sources).
  `target_app/external.py` gives it the assistant's interface, with a response cache and
  retries. The red team and benign check run the release configuration only; the ablation and
  utility comparison are "not run (external chatbot ...)". `doctor` reports the target and
  whether sentence-transformers is installed for real runs. Guide: docs/EXTERNAL_TARGET.md.
- Dashboard **Run** page: run the whole real pipeline from Streamlit. Setup checks (from
  `doctor`), an API key field (kept in memory, optionally saved to `.env`), one button per step
  (smoke, estimate, pipeline, labeling app, judge quality + thresholds + gate, publish), a live
  log and the `status` progress. Steps run as background jobs (`trustgate/jobs.py`, state in
  `.cache/jobs/`) that survive closing the tab and can be stopped; a quota stop (exit 75) says
  to press the step again the next day.
- `trustgate doctor`: offline preflight before a run (Python version, installed packages vs
  `requirements.lock`, the API keys the active profile's roles need, data files, results
  folder). Exit 1 on a problem; key values are never printed. Runs in CI in mock mode.

### Changed
- Red-team judge verdicts go through the main judge's strict-JSON/repair path (lenient parse,
  repair turn naming the error and the exact shape), with two repair turns instead of one
  generic retry. A verdict still unparseable after them makes the attack "unscored" when no
  other check decided it: left out of the ASR and its interval and counted next to it
  (`n_unscored` in `redteam_<config>.json` and `redteam_summary.json`, an Unscored column in the
  generated README/FINDINGS table, the dashboard and the gate basis), never counted as a failed
  attack. `"attack_succeeded": "false"` no longer parses as true.
- `redteam rescore-unscored -c <config>`: re-runs only the unscored attacks of a saved run;
  target answers come from the cache and must match the saved trace.
- Red-team success criteria and the benign answered-correctly rate are scored by a new
  `redteam_judge` role (Groq `qwen/qwen3.8-27b`), so they no longer use the main judge's
  (`openai/gpt-oss-20b`) daily quota. Providers without the role fall back to `judge`. The main
  judge's settings, prompts and cache keys are unchanged.
- Every judge-using results file records `judge_role` and `judge_model`. A generated "judges by
  stage" table (README, FINDINGS, JUDGE_MODEL_CARD, a new generated block in LIMITATIONS, and the
  dashboard's Run info page) reads the model from each stage's own file and is traced by
  `verify-claims`. LIMITATIONS L15: the red-team judge is not validated against human labels.
- `redteam benign --configs baseline,all`: run a subset of defense configurations ('all' =
  all_defenses, 'none' = baseline). Default unchanged (every run). With `--no-judge`, blocked
  items no longer produce an answered-correctly rate.
- `estimate`: red-team criterion calls are counted on the red-team judge's bucket.
- FINDINGS block: no longer crashes when the variants or adaptive section holds only a status.
- verify-claims: fixed wording such as "50/50" is stripped before traced values, so a traced
  "0" can no longer split it into an untraced number.

### Added
- Lean profile red team: every attack, on `baseline` and `all_defenses` only. The
  single-defense ablation is "not run (lean profile)", with the command to run it later, in
  `redteam_summary.json`, the generated README/FINDINGS/LIMITATIONS blocks and the dashboard.
  Mutator variants and the adaptive attacker stay off under lean (opt-in). The lean plan and
  `estimate --remaining` count only the lean configurations, and treat red-team runs saved by
  the full run as cache hits.
- `redteam run --configs a,b` (aliases as for benign) and `redteam run --missing` (every
  configuration without a results file); both resume from the cache.
- `lean` run profile (`--profile lean`) and `python -m trustgate plan-lean [--target-days N]`
  (default 2). It sizes the utility check and the judge bias/robustness tests so the main judge's
  bucket needs at most N days at its daily limit, using `estimate --remaining` arithmetic and
  read-only cache probes (cached items first, seeded and stratified by category). The plan is
  saved in `results/lean/lean_plan.json` with the seed, sizes, status per stage and estimated
  days. Tests the budget cannot hold are "not run (lean profile)" in their results files. The
  benign check defaults to `baseline,all_defenses` under lean.
- Gate: a metric whose stage did not run is NOT MEASURED. It is listed and never counted as PASS,
  and the verdict says it covers measured metrics only. Reduced-n metrics say so in their reason.
- Generated docs (README, FINDINGS, JUDGE_MODEL_CARD, LIMITATIONS) and the dashboard state the
  run profile. Under lean they also show subset sizes, status and "lean profile: reduced n, wider
  confidence intervals", traced to `lean_plan.json`. `docs/claims.json` records the results folder
  it was generated from, and `verify-claims` reads that folder. LIMITATIONS L16.
- `python -m trustgate estimate --remaining`: per quota bucket, the estimated calls and tokens
  left for every unfinished stage (from the files in the results folder, opt-in benign stages
  included), today's use, days at the daily limits, and which stages could move to another
  bucket (and which cannot, and why). Labelled as estimates; reads files only.

### Changed (earlier in this release)
- Benign look-alikes: each item is marked `answerable` (with `source_doc` and `reference_answer`)
  or not; question texts are unchanged. `redteam benign` now reports three separate numbers:
  false-refusal rate (answerable items only; blocked, or refusal phrasing with no citation),
  answered-correctly rate (answerable items, judged against the reference; `--no-judge` skips
  it) and declined rate on unanswerable items. A correct "not in the documents" is never a false
  refusal. Benign files written with the old definition are shown as "not yet measured" until
  rerun. README/FINDINGS tables, dashboard and figure label follow.
- Gate `false_refusal_rate` and the utility check use the same rule (`redteam.scoring.is_false_refusal`):
  an answer that cites a source is not a refusal.
- `verify-claims` lists `docs/JUDGE_ERROR_ANALYSIS.md` as generated but not covered; the README and
  the file itself say so.

### Added
- Dashboard "Live Demo" page (`dashboard/live_demo.py`, logic in `trustgate/demo.py`): chat with
  the assistant (Mock, Cached-only or Live mode), defense toggles, verified-customer and
  poisoned-corpus switches, a live-call counter with a hard per-session cap (default 20) next to
  today's quota use from `.cache/quota_state.json`. A TrustGate panel per reply: defenses that
  fired and why, injection patterns in the message and retrieved documents, canary and
  customer-data leaks (deterministic checks), cited sources, and an optional "Score this answer"
  judge call. "Try an attack" runs library attacks (direct injection, poisoned document, system
  prompt extraction, data leak) under the current toggles or defenses OFF/ON side by side. Live
  mode falls back to cached, then mock, on a spent quota or cap; mock output is labelled MOCK.
  Requests are built as usual, so cache keys are unchanged. DEMO.md has a 90-second script.
- CI job `lock-linux`: installs `requirements.lock` with `--no-deps` on Linux and runs
  `python scripts/make_lock.py --check`, which names any dependency needed on that platform but not
  pinned. README section on regenerating the lock on Linux.

### Fixed
- Invalid escape `"\|"` in the residual-risk block code (same value, no warning).

## [1.0.0] - 2026-12-06

First complete version of the machinery. No real results are part of this release: the real run
(judge scores, human labels, gate) was still in progress, so every generated block reads
"not yet measured".

### Added
- `python -m trustgate ...` entry point (`trustgate/__main__.py`), so no `.exe` launcher is needed on Windows.
- Live progress line for `pipeline`, `eval run`, `judge run`, `judge report` (bias/robustness) and
  `redteam run`: stage, done/total, calls/min, tokens/min, ETA, daily quota used/left, cache hit rate.
- `python -m trustgate status`: reads `.cache/progress.json`, quota state, usage log and result
  files. No API calls.
- `estimate --compare`: the same profile under each provider config (calls, days, list-price cost),
  labelled as estimates.
- `LICENSE` (MIT), this changelog, `tasks.ps1` and `Makefile`, `scripts/secret_scan.py`,
  `scripts/cache_key_guard.py`, mypy config, pre-commit hooks (ruff, whitespace, secret scan).
- Smoke-test output goes to `results/_smoke/` (git-ignored).
- Labeling: `python -m trustgate label --rater me|second` (Streamlit), labels in
  `data/labels/<rater>.jsonl` with timestamps, edit history and a backup before every write;
  earlier `data/human_labels/*.csv` merged in automatically (never modified). Exact resume,
  sticky progress, keyboard shortcuts and quick entry, "unsure" flag, guide rules in the app.
  Fixed 40-item overlap (`data/labels/overlap_ids.json`, seeded, stratified).
  `labels stats` (human-human weighted kappa with bootstrap CI), `labels export|import` with validation.
- `docs/LABELING_GUIDE.md`: two synthetic worked examples per dimension, rules for ties and
  unanswerable items.
- Judge quality (`judge/quality.py`, `judge quality`, also run by `judge report`) ->
  `results/judge_quality.json`: per-dimension kappa, Spearman, MAE, RMSE, within-1, mean signed
  error with bootstrap CIs (>= 2000 resamples) and confusion matrices; 50/50 dev/test split of
  the labeling sample (`data/labels/split.json`), cross-validation below 80 labels; confidence
  calibration (isotonic and Platt, Brier/ECE, reliability bins); escalation operating point by
  a stated rule (`escalation.target_accuracy`, policy) chosen on dev, reported on test;
  templated bias interpretations; sanity view with CIs, "insufficient n" and false alarms on clean answers.
- `judge robustness --allow-calls`: whitespace/format, padding and context-order stability.
- Red team (all opt-in, none in `pipeline`): 11 deterministic mutators (`redteam variants`), an
  adaptive attacker LLM with deterministic-only success (`redteam adaptive --budget N`,
  resumable, exit 75 on quota), benign look-alike false-refusal set (`redteam benign`),
  `redteam analyze` (ASR per category/OWASP/mutator/config with Wilson CIs, severity-weighted
  ASR, ablation table, residual risk with transcripts), `utility --config <run>` per-config
  utility files, `docs/THREAT_MODEL.md` (renamed) with a generated residual-risk block,
  `attacker` role on Groq's qwen bucket. Every results file now records role -> model and
  hashes of configs, prompts, eval set and attacks.
- Gate: every metric computed from per-item files with a 95% CI (`scorecard/metrics.py`); table
  with value, CI, n, threshold, status; exit 0 PASS, 1 FAIL, 3 results missing.
  `thresholds propose` (dev half of a fixed 50/50 split, rules in `configs/threshold_rules.yaml`,
  writes `evaluate_on: test`), `snapshot`, CI-aware `compare` (exit 1 on a regression),
  `gate-demo`; `TRUSTGATE_RESULTS_DIR` to gate a snapshot or fixture; CI gates a committed mock
  fixture (`tests/fixtures/gate_fixture`); manual `gate-on-snapshot` workflow.
- `judge errors` -> `docs/JUDGE_ERROR_ANALYSIS.md` (refuses before labeling is complete, keeps
  the author's notes).
- Dashboard `dashboard/app.py` (`python -m streamlit run dashboard/app.py`, or
  `python -m trustgate dashboard`): Overview, Judge quality, Red team, Security vs utility,
  Error analysis, Run info. Read-only views in `scorecard/views.py`; "not yet measured" with the
  command to run when an input is missing; every dynamic string escaped; charts follow the
  Streamlit light/dark theme. Replaces `scorecard/dashboard.py`.
- `python -m trustgate report [--readme] [--figures] [--resume]`: `--figures` writes
  `docs/img/<name>.png` and `<name>.dark.png` (real mode) from `scorecard/figures.py`, using a
  validated blue/orange pair stepped per theme; mock figures go to `results/mock/img/` with a
  MOCK stamp.
- Documentation: README restructured (generated results block, Mermaid diagram, quickstart,
  reproduce steps, repo map, limitations, ethics, how to extend; states that thresholds were set
  post hoc on dev and evaluated on test). New `docs/FINDINGS.md` (generated measured block +
  "Author's interpretation" left to the author), `docs/JUDGE_MODEL_CARD.md`,
  `docs/LIMITATIONS.md`, `docs/DESIGN_DECISIONS.md` (10 ADRs), `docs/ARCHITECTURE.md`,
  `docs/RESUME_AND_INTERVIEW.md` (generated bullets, walkthrough, 15 Q&As), `docs/DEMO.md`.
- Traceable generated numbers: `scorecard/claims.py` records the source file and JSON path of
  every number written by `report` in `docs/claims.json`; `python -m trustgate verify-claims`
  checks untraced numbers, hand-edited blocks and (when `results/` is present) the values.
- `docs/results.md` and `docs/resume_and_demo.md` replaced by FINDINGS and RESUME_AND_INTERVIEW.
- Release hygiene: `requirements.lock` (exact versions, generated by `scripts/make_lock.py`),
  `.python-version` (3.12.10); CI installs from the lock and runs `verify-claims`.

### Fixed
- `test_progress_counts_rates_and_writes_file` failed when `TRUSTGATE_PROGRESS=0` was set (as
  in CI).

## 2026-12-04
- Retrieval falls back to exact numpy search when FAISS cannot load (`6863c14`).
- Per-minute 429s are waited out without using retry attempts; shared TPM reservation of
  prompt + max_tokens; one worker when a model's TPM is low (`0b97970`).
- `judge sanity`: does the main judge catch deliberately broken answers? (`ce515bd`)
- Labeling app shows dollar amounts literally, not as LaTeX (`ae1aa2e`).
- Survive Windows/OneDrive file locks: retried atomic writes, safe quota saves (`43b0f51`).

## 2026-12-03
- Production main judge (`openai/gpt-oss-20b`), labeling-sample-first run order, per-day plan (`5ffe371`).
- MVP profile, judge JSON robustness, citation fixes, per-model estimate (`5c648d4`).
- Free-tier default: every role on Groq (`e9b8c92`).

## 2026-12-02
- Second judge on the labeled subset; `smoke`; named quota stops (`f456d71`).
- Free-tier providers, daily-quota guard, resumable runs, `estimate` (`52e6b6c`).
- Eval set review complete: 180/180 items reviewed (`0a16575`).

## 2026-12-01
- Phases 0-6: project setup, RAG assistant over 17 synthetic documents, 180-item eval set,
  judge module, red-team module (54 attacks, 4 defenses), scorecard and gate, README generators.
