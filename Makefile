# Task runner for macOS/Linux (Windows: use .\tasks.ps1 <target>, same targets).
# Every target calls `python -m ...`, never an installed launcher.
PY ?= python
RATER ?= me

.PHONY: setup test lint mock-all status label judge-report redteam gate report dashboard reproduce

setup:            ## install the package with dev + dashboard extras, and the git hooks
	$(PY) -m pip install -e ".[dev,dashboard]"
	$(PY) -m pre_commit install

test:             ## unit tests (mock mode, offline)
	$(PY) -m pytest -q

lint:             ## ruff lint + format check, mypy (loose)
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

mock-all:         ## full pipeline + gate in mock mode (no API calls, results/mock/)
	$(PY) -m trustgate --mock pipeline --thresholds thresholds.mock.yaml
	$(PY) -m trustgate --mock gate --thresholds thresholds.mock.yaml

status:           ## progress of a running/stopped real run (reads files only)
	$(PY) -m trustgate status

label:            ## blind human labeling app (RATER=me | second)
	$(PY) -m trustgate label --rater $(RATER)

judge-report:     ## judge quality report from saved scores + labels
	$(PY) -m trustgate judge report

redteam:          ## red-team runs for the active profile
	$(PY) -m trustgate redteam run

gate:             ## release gate (exit 1 = FAIL, 3 = results missing)
	$(PY) -m trustgate gate

report:           ## regenerate README/docs blocks and figures from results/
	$(PY) -m trustgate report --readme --figures --resume
	$(PY) -m trustgate verify-claims

dashboard:        ## Streamlit dashboard
	$(PY) -m streamlit run dashboard/app.py

reproduce:        ## the real run, in order (resumable; rerun daily after a quota stop, exit 75)
	$(PY) -m trustgate estimate --active-profile
	$(PY) -m trustgate pipeline
	$(PY) -m trustgate judge report
	$(PY) -m trustgate judge sanity --yes
	$(PY) -m trustgate thresholds propose
	$(PY) -m trustgate gate
	$(PY) -m trustgate report --readme --figures --resume
	$(PY) -m trustgate verify-claims
