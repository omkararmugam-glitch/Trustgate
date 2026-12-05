# Architecture

## Components

```mermaid
flowchart TB
    CLI[trustgate CLI<br/>python -m trustgate] --> EV[trustgate/evalset.py<br/>eval run]
    CLI --> JR[judge/<br/>judge, quality, bias, sanity, errors]
    CLI --> RT[redteam/<br/>runner, mutators, adaptive, analysis, utility]
    CLI --> SC[scorecard/<br/>metrics, build, thresholds, report, claims]
    EV --> TA[target_app/<br/>RAG assistant + defenses + customer tool]
    RT --> TA
    JR --> LLM
    TA --> LLM[trustgate/llm_client.py<br/>disk cache, quota guard, retries, usage log]
    RT --> LLM
    LLM --> P{{Providers<br/>Groq default; Mistral, Gemini, Anthropic, Cerebras}}
    LLM -. mock mode .-> M[target_app/mock_llm.py + judge/mock_judge.py]
    SC --> DOCS[README / docs blocks<br/>+ docs/claims.json]
    SC --> FIG[docs/img figures]
    DB[dashboard/app.py] --> V[scorecard/views.py]
    FIG --> V
```

## Data flow of a real run

```mermaid
sequenceDiagram
    participant U as Author
    participant P as pipeline
    participant R as results/
    participant L as Human raters
    participant G as gate + report
    U->>P: python -m trustgate pipeline (rerun daily on exit 75)
    P->>R: target_outputs*.jsonl, judge_scores*.jsonl, redteam_*.json, utility_check.json
    U->>L: label --rater me / --rater second (blind)
    L->>R: data/labels/*.jsonl (not committed)
    U->>G: judge report, judge sanity
    G->>R: judge_quality.json, judge_sanity.json
    U->>G: thresholds propose (dev half)
    G->>G: configs/thresholds.yaml
    U->>G: gate (test half)
    G->>R: scorecard.json (exit 0/1/3)
    U->>G: report --readme --figures --resume, verify-claims
    G->>G: README + docs blocks, docs/img, docs/claims.json
```

## Where things live

| Concern | Module | Output |
|---|---|---|
| Config, paths, run metadata (config hashes, role models, git commit) | `trustgate/config.py` | `meta` block in every result file |
| LLM calls, cache, quotas, retries | `trustgate/llm_client.py`, `trustgate/quota.py`, `trustgate/openai_compat.py` | `.cache/` (git-ignored), `.cache/usage.jsonl` |
| Progress and status | `trustgate/progress.py` | `.cache/progress.json`, `python -m trustgate status` |
| Safe writes on Windows/OneDrive | `trustgate/safe_io.py` | atomic replace with retries |
| Assistant | `target_app/` | answers with citations and traces |
| Judge scoring | `judge/judge.py`, `judge/prompts/` | `results/judge_scores*.jsonl` |
| Labels | `judge/labels_store.py`, `judge/label_app.py` | `data/labels/<rater>.jsonl` |
| Judge quality | `judge/quality.py` | `results/judge_quality.json` |
| Sanity / bias / robustness | `judge/sanity.py`, `judge/bias.py`, `judge/robustness_checks.py` | `results/judge_sanity.json`, `judge_report.json` |
| Red team | `redteam/runner.py`, `redteam/scoring.py`, `redteam/mutators.py`, `redteam/adaptive.py` | `results/redteam_*.json`, `results/redteam/adaptive/` |
| Red-team analysis | `redteam/analysis.py` | `results/redteam_summary.json`, `redteam_residual_risk.json` |
| Gate metrics and thresholds | `scorecard/metrics.py`, `scorecard/build.py`, `scorecard/thresholds.py` | `results/scorecard.json`, `configs/thresholds.yaml` |
| Docs, figures, traceability | `scorecard/report.py`, `scorecard/figures.py`, `scorecard/claims.py` | README/docs blocks, `docs/img/`, `docs/claims.json` |
| Dashboard | `dashboard/app.py`, `scorecard/views.py` | Streamlit UI |

## Operational notes

- **Quotas.** Per-provider limits (requests and tokens, per minute and per day) are in
  `configs/models.yaml`; limits marked unverified must be checked in the provider console. A
  daily quota stop exits with code 75 and every completed call is already cached, so rerunning
  the same command resumes.
- **Run order.** The labeling sample is processed first and saved as soon as it is complete, so
  labeling can start after the first day. A result file left at the sample stage is marked
  `complete: false` and later phases refuse it.
- **OneDrive.** Sync clients can lock files during a replace (`PermissionError: [WinError 5]`).
  All writes go through a temp file with retried replace; a non-synced folder is still better
  for long runs.
- **Judge output.** Structured JSON where the provider supports it, lenient parsing, one repair
  retry, failed items routed to human review.
- **Provenance.** Every result file records the git commit, the model of each role and the
  hashes of configs, prompts, the eval set and attacks; the dashboard's Run info page flags
  files produced under different configs.
