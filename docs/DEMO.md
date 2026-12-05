# Demo: 90 seconds

Record this only after the real run, so every number on screen is a result. Never record the
dashboard in mock mode for a public demo (it shows a "MOCK DATA" banner for a reason).

## Script

| Time | Screen | Say |
|---|---|---|
| 0:00-0:10 | README top | "TrustGate is a release gate for a banking LLM assistant. It answers two questions: can we trust the answers, and can it be attacked?" |
| 0:10-0:25 | Terminal: `python -m trustgate ask "What is the overdraft fee?"` then the same with `--customer C001` asking for another customer's record, defenses off | "The target is a RAG assistant for a fictional bank. Here it answers with citations; here, with defenses off, it leaks another customer's data, and a planted canary proves it." |
| 0:25-0:45 | Dashboard, Judge quality page | "Answers are scored by an LLM judge. I validated it against my own blind labels and a second rater: this is judge-human agreement next to the human-human ceiling, on a held-out half, with intervals. The escalation curve shows how much it can auto-score." |
| 0:45-1:05 | Dashboard, Red team then Security vs utility | "The red team runs OWASP-mapped attacks against six defense configurations. Attack success drops with the layers, and this chart shows what that costs in false refusals on harmless look-alike questions." |
| 1:05-1:20 | Terminal: `python -m trustgate gate` | "Every metric has a confidence interval and a threshold proposed post hoc on a dev half; the gate evaluates the test half and exits non-zero on failure, so CI blocks the release." |
| 1:20-1:30 | Terminal: `python -m trustgate verify-claims` | "And every number in the README traces back to a result file. Synthetic data, small labeled set; the limitations are written down." |

## Light recording recipe (Windows)

1. Close notifications (Focus assist on). Use a 1920x1080 window, terminal font 16-18 pt, a
   light terminal theme if the dashboard is light (and dark with dark), and a short prompt
   (`function prompt { "> " }` in PowerShell).
2. Pre-warm everything: run each command once so answers come from the cache and nothing waits
   on the network. Start the dashboard first: `python -m streamlit run dashboard/app.py` and
   open the pages you will show.
3. Record with the Xbox Game Bar (`Win+Alt+R`) or the Snipping Tool's video mode, or OBS for a
   window capture at 30 fps. Record the voice separately if the room is noisy.
4. Trim the start and end; keep it under 90 seconds. Export MP4 (H.264). For the README, a GIF
   of the dashboard alone (10-15 s, under 5 MB) is enough; link the video.
5. Before publishing, check that no API key, `.env` content, email address or real name other
   than yours is visible on screen, including in the terminal history and the browser tabs.
