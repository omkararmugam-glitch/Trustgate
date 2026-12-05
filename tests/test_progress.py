"""Progress line, status (disk only, no API calls) and the provider comparison estimate."""

from __future__ import annotations

import contextlib
import io
import json

from trustgate import progress as P


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_progress_counts_rates_and_writes_file(tmp_path, monkeypatch):
    monkeypatch.delenv("TRUSTGATE_PROGRESS", raising=False)  # CI silences progress globally
    usage = tmp_path / "usage.jsonl"
    usage.write_text(
        json.dumps({"ts": 1.0, "model": "old", "cached": False}) + "\n", encoding="utf-8"
    )
    clock, out = Clock(), io.StringIO()
    p = P.Progress(
        "judge",
        4,
        stream=out,
        clock=clock,
        usage_file=usage,
        progress_file=tmp_path / "progress.json",
        every_s=0,
    )
    with open(usage, "a", encoding="utf-8") as fh:  # rows after start only
        for i, cached in enumerate([False, False, True]):
            fh.write(
                json.dumps(
                    {
                        "ts": 1010.0 + i,
                        "provider": "x",
                        "model": "m",
                        "cached": cached,
                        "input_tokens": 100,
                        "output_tokens": 50,
                    }
                )
                + "\n"
            )
        fh.write('{"ts": 999, "half-written')  # concurrent writer: ignored
    clock.t = 1060.0
    p.tick()
    p.tick()
    s = p.snapshot()
    assert (s["done"], s["total"]) == (2, 4)
    assert s["llm_calls"] == 3 and s["cache_hits"] == 1 and abs(s["cache_hit_rate"] - 1 / 3) < 1e-9
    assert s["calls_per_min"] == 2 and s["tokens_per_min"] == 300  # cached calls excluded
    assert abs(s["eta_s"] - 60.0) < 1e-6
    line = out.getvalue().strip().splitlines()[-1]
    assert "[judge] 2/4" in line and "calls/min" in line and "ETA" in line and "cache hits" in line
    saved = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert saved["done"] == 2 and saved["stage"] == "judge"


def test_wrap_counts_even_when_fn_raises(tmp_path):
    p = P.Progress(
        "x",
        2,
        stream=io.StringIO(),
        usage_file=tmp_path / "none.jsonl",
        progress_file=tmp_path / "p.json",
    )
    f = p.wrap(lambda v: 1 / v)
    f(1)
    with contextlib.suppress(ZeroDivisionError):
        f(0)
    assert p.done == 2


def test_quiet_env_suppresses_line(tmp_path, monkeypatch):
    monkeypatch.setenv("TRUSTGATE_PROGRESS", "0")
    out = io.StringIO()
    P.Progress(
        "x", 1, stream=out, usage_file=tmp_path / "u", progress_file=tmp_path / "p.json"
    ).tick()
    assert out.getvalue() == ""


def test_status_reads_disk_only(tmp_path, monkeypatch):
    import trustgate.llm_client as L

    def boom(*a, **k):
        raise AssertionError("status must not call a provider")

    monkeypatch.setattr(L.LLMClient, "_call_with_retries", boom)
    (tmp_path / "target_outputs.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n', encoding="utf-8")
    (tmp_path / "target_outputs.meta.json").write_text(
        json.dumps({"n_total": 5, "complete": False, "stage": "labeling sample"}), encoding="utf-8"
    )
    s = P.status(tmp_path)
    f = s["files"]["target_outputs.jsonl"]
    assert f == {"rows": 2, "of": 5, "complete": False, "stage": "labeling sample"}
    text = P.render_status(s)
    assert "PARTIAL" in text and "2/5" in text


def test_status_cli_runs_in_mock(capsys):
    from typer.testing import CliRunner

    from trustgate.cli import app

    r = CliRunner().invoke(app, ["--mock", "status"])
    assert r.exit_code == 0 and "results in" in r.output


def test_estimate_compare_is_labelled_and_keeps_env(monkeypatch):
    from trustgate.estimate import compare, render_compare

    monkeypatch.setenv("TRUSTGATE_PROVIDER", "groq")
    c = compare(["groq", "anthropic", "nope"], "mvp")
    import os

    assert os.environ["TRUSTGATE_PROVIDER"] == "groq"
    rows = {r["provider"]: r for r in c["rows"]}
    assert rows["groq"]["cost_usd"] is None and rows["groq"]["days"] >= 1
    assert rows["anthropic"]["cost_usd"] > 0 and "error" in rows["nope"]
    assert "ESTIMATES" in render_compare(c)
