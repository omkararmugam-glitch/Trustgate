"""The dashboard's "Run" page: set up and run the whole TrustGate pipeline from the browser.

Every step is a ``trustgate`` CLI command run as a background job (trustgate/jobs.py), so a
run keeps going if the tab closes, and a quota stop (exit 75) is resumed by pressing the same
button the next day. The page shows the job's live log and the run's progress (the same as
``trustgate status``). An API key typed here is kept in this server process's memory and passed
to the jobs; it is written to ``.env`` only if asked, and never shown again.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from trustgate import doctor, jobs, profiles
from trustgate.config import REPO_ROOT, is_mock
from trustgate.display import md_escape as esc

LABEL_PORT = 8502
RUN, LABEL = "run", "label"


def _mode_flags(mock: bool, profile: str) -> list[str]:
    return (["--mock"] if mock else []) + ["--profile", profile]


def steps(mock: bool, profile: str) -> list[dict]:
    """The pipeline as page steps: title, what it does, and the commands it runs."""
    f = _mode_flags(mock, profile)
    thr = ["--thresholds", "thresholds.mock.yaml"] if mock else []
    out = [
        {
            "key": "smoke",
            "title": "1. Test the API key",
            "help": "One tiny call per provider the profile uses.",
            "commands": [[*f, "smoke"]],
            "real_only": True,
        },
        {
            "key": "estimate",
            "title": "2. Estimate calls and days",
            "help": "Calls, tokens and days of free quota still needed. No API calls.",
            "commands": [[*f, "estimate", "--remaining"]],
            "real_only": True,
        },
        {
            "key": "pipeline",
            "title": "3. Run or resume the pipeline",
            "help": "Assistant over the eval set, judge, red team, utility check, scorecard. "
            "Stops with 'daily quota reached' when a free quota runs out: press it again the "
            "next day and it resumes from the cache.",
            "commands": [[*f, "pipeline", *thr]],
        },
        {
            "key": "analyze",
            "title": "5. Judge quality, thresholds and gate",
            "help": "Needs the human labels from step 4. Judge agreement and calibration, the "
            "judge sanity check, thresholds from the dev half, then the gate on the test half.",
            "commands": (
                [[*f, "judge", "report"], [*f, "gate", *thr]]
                if mock
                else [
                    [*f, "judge", "report"],
                    [*f, "judge", "sanity", "--yes"],
                    [*f, "thresholds", "propose"],
                    [*f, "gate"],
                ]
            ),
        },
        {
            "key": "publish",
            "title": "6. Publish results",
            "help": "Regenerate the README results block, docs and figures from results/, then "
            "check every published number traces to a results file. Mock mode writes only "
            "under results/mock/.",
            "commands": [
                [*f, "offline-eval"],
                [*f, "report", "--readme", "--figures", "--resume"],
                [*f, "verify-claims"],
            ],
        },
    ]
    return [s for s in out if not (mock and s.get("real_only"))]


def _save_env(var: str, value: str, path: Path | None = None) -> None:
    """Set ``var=value`` in .env (git-ignored), replacing an existing line."""
    path = path or REPO_ROOT / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [ln for ln in lines if ln.split("=", 1)[0].strip() != var]
    lines.append(f"{var}={value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _setup(mock: bool) -> None:
    st.subheader("Setup")
    checks = [doctor.check_python(), doctor.check_packages(), *doctor.check_keys(mock=mock)]
    checks += [doctor.check_target(), doctor.check_embeddings(mock=mock), doctor.check_data()]
    st.dataframe(
        pd.DataFrame([{"check": c.name, "status": c.status, "detail": c.detail} for c in checks]),
        hide_index=True,
        width="stretch",
    )
    missing = [c for c in checks if c.name.startswith("key:") and c.status == doctor.FAIL]
    if mock:
        st.caption("Mock mode needs no API key.")
        return
    for c in missing:
        var = c.detail.split(" ", 1)[0]
        with st.form(f"key_{var}", clear_on_submit=True):
            st.markdown(esc(f"**{var}** is not set. Paste it here to use it for runs."))
            value = st.text_input(var, type="password", label_visibility="collapsed")
            save = st.checkbox(
                "Also save it to .env (git-ignored) so it survives a restart", value=False
            )
            if st.form_submit_button("Use this key") and value.strip():
                os.environ[var] = value.strip()
                if save:
                    _save_env(var, value.strip())
                st.rerun()


def _start(slot: str, title: str, commands: list[list[str]], env: dict[str, str]) -> None:
    try:
        jobs.start(slot, title, commands, env=env)
    except RuntimeError as e:
        st.error(esc(str(e)))
        return
    st.rerun()


def _job_panel(slot: str, title: str) -> None:
    j = jobs.status(slot)
    if not j:
        st.caption(esc(f"No {title.lower()} job has run yet."))
        return
    n = len(j["commands"])
    head = f"**{j['title']}** · started {j['started'].replace('T', ' ')[:16]} UTC · "
    if j["running"]:
        head += f"running step {j.get('step') or 1} of {n}"
    else:
        head += j["outcome"]
    (
        st.info
        if j["running"]
        else st.success
        if j.get("returncode") == 0
        else st.warning
        if j.get("returncode") in (75, -1)
        else st.error
    )(esc(head))
    st.code(jobs.log_tail(slot) or "(no output yet)", language=None)


def render() -> None:
    st.caption(
        "Run the whole pipeline from here. Each step runs in the background and keeps going "
        "if you close this tab."
    )
    profiles_list = profiles.names()
    c1, c2 = st.columns(2)
    mode = c1.radio(
        "Mode",
        ("Real (API calls)", "Mock (offline, free)"),
        index=1 if is_mock() else 0,
        horizontal=True,
        help="Real mode calls the models in configs/models.yaml and writes results/. Mock mode "
        "uses a toy model and writes only results/mock/.",
    )
    mock = mode.startswith("Mock")
    profile = c2.selectbox(
        "Profile",
        profiles_list,
        index=profiles_list.index(profiles.active_name()),
        help="full: every test. lean: smaller samples, about two days of free quota. "
        "mvp: the labeling sample only.",
    )
    if mock != is_mock():
        st.caption(
            "The other dashboard pages show "
            + ("mock" if is_mock() else "real")
            + " results. Restart the dashboard"
            + (" without" if is_mock() else " with")
            + " `--mock` to see this mode's results there."
        )

    _setup(mock)
    env = {"TRUSTGATE_MOCK": "1" if mock else "0"}

    st.subheader("Steps")
    run = jobs.status(RUN)
    busy = bool(run and run["running"])
    for s in steps(mock, profile):
        a, b = st.columns([1, 3])
        if a.button(s["title"], key=f"step_{s['key']}", disabled=busy, width="stretch"):
            _start(RUN, s["title"], s["commands"], env)
        b.caption(esc(s["help"]))
        if s["key"] == "pipeline":
            _labeling(mock, profile, env)
    if busy and st.button("Stop the running step", type="primary"):
        jobs.stop(RUN)
        st.rerun()

    _backup_panel()
    _live(mock)


def _backup_panel() -> None:
    """Download or restore results, LLM cache, quota counters and labels as one zip."""
    from trustgate import backup

    st.subheader("Save / restore progress")
    st.caption(
        "A hosted dashboard loses its disk when it restarts. Download a progress file after each "
        "day's run and after labeling; upload it after a restart to carry on without repeating "
        "any paid call. It holds results, cached model answers, quota counters and labels, "
        "never API keys."
    )
    c1, c2 = st.columns(2)
    counts = backup.summary()
    c1.caption(
        esc(
            f"Now on disk: {counts['results']} result files, {counts['llm_cache']} cached "
            f"answers, {counts['labels']} label files."
        )
    )
    if c1.button("Prepare progress file"):
        st.session_state["bundle"] = backup.make_bundle()
    if st.session_state.get("bundle"):
        from datetime import UTC, datetime

        c1.download_button(
            "Download progress file",
            st.session_state["bundle"],
            file_name=f"trustgate-progress-{datetime.now(UTC):%Y%m%d-%H%M}.zip",
            mime="application/zip",
            type="primary",
        )
    up = c2.file_uploader("Restore a progress file", type=["zip"])
    if up is not None and c2.button("Restore it"):
        try:
            r = backup.restore_bundle(up.getvalue())
        except (ValueError, OSError) as e:
            c2.error(esc(f"Not restored: {e}"))
        else:
            c2.success(esc(f"Restored {r['written']} files. Press 'Reload results'."))


def _labeling(mock: bool, profile: str, env: dict[str, str]) -> None:
    a, b = st.columns([1, 3])
    a.markdown("**4. Human labels**")
    if mock:
        b.caption("Mock mode simulates the labels; nothing to do.")
        return
    b.caption(
        "Blind labeling of the judge's sample, after step 3: open the **Label** page in the "
        "sidebar (works on a hosted dashboard too). A second person can label the overlap "
        "items there as well; that is optional and adds the human-human agreement ceiling. "
        "The buttons below open the standalone labeling app on port 8502 (local runs only)."
    )
    lab = jobs.status(LABEL)
    c1, c2, c3 = st.columns([1, 1, 2])
    rater = c1.selectbox("Rater", ("me", "second"), label_visibility="collapsed")
    if lab and lab["running"]:
        host = (st.context.headers.get("Host") or "localhost").split(":")[0]
        c3.markdown(f"Labeling app is running: [open it](http://{host}:{LABEL_PORT})")
        if c2.button("Close labeling app"):
            jobs.stop(LABEL)
            st.rerun()
    elif c2.button("Open labeling app"):
        args = [*_mode_flags(mock, profile), "label", "--rater", rater, "--port", str(LABEL_PORT)]
        _start(LABEL, f"Labeling ({rater})", [args], env)
    if c3.button("Label counts"):
        _start(RUN, "Label counts", [[*_mode_flags(mock, profile), "labels", "stats"]], env)


@st.fragment(run_every=3)
def _live(mock: bool) -> None:
    st.subheader("Current step")
    _job_panel(RUN, "Pipeline")
    with st.expander("Run progress (same as `trustgate status`)"):
        from trustgate.config import results_dir
        from trustgate.progress import render_status
        from trustgate.progress import status as status_fn

        st.code(render_status(status_fn(results_dir(mock=mock))), language=None)
