"""Run page and background jobs: start, finish, stop, busy slot, page rendering."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from dashboard import run_page
from trustgate import jobs

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "dashboard" / "app.py")


def _wait(slot: str, d: Path, timeout: float = 60) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        s = jobs.status(slot, d)
        if s and not s["running"]:
            return s
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_job_runs_commands_and_records_exit(tmp_path):
    jobs.start(
        "t", "doctor", [["--mock", "doctor"]], env={"TRUSTGATE_MOCK": "1"}, jobs_dir=tmp_path
    )
    s = _wait("t", tmp_path)
    assert s["returncode"] == 0 and s["outcome"] == "finished"
    log = jobs.log_tail("t", jobs_dir=tmp_path)
    assert "$ trustgate --mock doctor" in log and "TrustGate doctor" in log


def test_job_stops_at_first_failure(tmp_path):
    jobs.start("t", "bad", [["no-such-command"], ["--mock", "doctor"]], jobs_dir=tmp_path)
    s = _wait("t", tmp_path)
    assert s["returncode"] != 0
    assert "TrustGate doctor" not in jobs.log_tail("t", jobs_dir=tmp_path)


def test_quota_exit_code_has_a_resume_hint():
    assert "tomorrow" in jobs.EXIT_MEANING[75]


@pytest.mark.skipif(not hasattr(__import__("os"), "killpg"), reason="POSIX stop path")
def test_busy_slot_refuses_and_stop_works(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys

    state = jobs.start("t", "doctor", [["--mock", "doctor"]], jobs_dir=tmp_path)
    _wait("t", tmp_path)
    # Simulate a running job: point the state at a live sleeping process group.
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        st_path = tmp_path / "t.json"
        data = json.loads(st_path.read_text())
        data.update(pid=p.pid, returncode=None, finished=None)
        st_path.write_text(json.dumps(data))
        assert jobs.status("t", tmp_path)["running"]
        with pytest.raises(RuntimeError):
            jobs.start("t", "again", [["--mock", "doctor"]], jobs_dir=tmp_path)
        assert jobs.stop("t", tmp_path)
        p.wait(timeout=10)
        s = jobs.status("t", tmp_path)
        assert not s["running"] and s["returncode"] == -1 and s["outcome"] == "stopped"
    finally:
        if p.poll() is None:
            p.kill()
    assert state["title"] == "doctor"


def test_steps_mock_skip_real_only_and_use_mock_thresholds():
    mock = run_page.steps(True, "full")
    assert {s["key"] for s in mock} == {"pipeline", "analyze", "publish"}
    for s in mock:
        for c in s["commands"]:
            assert c[0] == "--mock"
    pipe = next(s for s in mock if s["key"] == "pipeline")["commands"][0]
    assert pipe[-2:] == ["--thresholds", "thresholds.mock.yaml"]
    real = run_page.steps(False, "lean")
    assert [s["key"] for s in real] == ["smoke", "estimate", "pipeline", "analyze", "publish"]
    sanity = [c for s in real for c in s["commands"] if "sanity" in c]
    assert sanity and "--yes" in sanity[0]  # a background job cannot answer a prompt
    assert all(c[:2] == ["--profile", "lean"] for s in real for c in s["commands"])


def test_save_env_replaces_existing_line(tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1\nGROQ_API_KEY=old\n", encoding="utf-8")
    run_page._save_env("GROQ_API_KEY", "new", env)
    assert env.read_text(encoding="utf-8") == "A=1\nGROQ_API_KEY=new\n"


def test_run_page_renders(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.sidebar.radio[0].set_value("Run").run()
    assert not at.exception, at.exception
    labels = [b.label for b in at.button]
    assert any("Run or resume the pipeline" in b for b in labels)
