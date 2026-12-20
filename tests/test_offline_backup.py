"""Offline measurements (scorecard/offline.py) and progress bundles (trustgate/backup.py)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from scorecard import offline
from trustgate import backup

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def res():
    return offline.run()


def test_offline_eval_measures_real_data(res):
    r = res["retrieval"]["overall"]
    assert r["n"] == 150  # answerable eval items (30 unanswerable have no source doc)
    k = res["retrieval"]["top_k"]
    assert 0 <= r[f"hit@{k}"]["k"] <= r["n"]
    assert r["hit@1"]["k"] <= r[f"hit@{k}"]["k"]
    f = res["input_filter"]
    assert f["attacks_all"]["blocked_any_turn"]["n"] == res["n_attacks"]
    assert f["benign_false_block"]["n"] == res["n_benign"]
    assert f["by_category"]["indirect_injection"]["blocked_any_turn"]["k"] == 0
    s = res["sanitizer"]
    assert len(s["attacks"]) == f["by_category"]["indirect_injection"]["blocked_any_turn"]["n"]


def test_offline_markdown_and_write(res, tmp_path):
    md = offline.render_markdown(res)
    assert md.startswith("# Offline results") and "| **all** |" in md
    paths = offline.write(res, tmp_path, doc=tmp_path / "OFFLINE.md")
    assert json.loads(paths[0].read_text(encoding="utf-8"))["n_attacks"] == res["n_attacks"]
    assert paths[1].read_text(encoding="utf-8") == md


def test_committed_offline_doc_is_current(res):
    """docs/OFFLINE_RESULTS.md is regenerated, not hand-edited (hashing backend in CI)."""
    if res["embedder"] != "hashing-1024":
        pytest.skip("doc is generated with the hashing embedder")
    assert offline.DOC.read_text(encoding="utf-8") == offline.render_markdown(res)


@pytest.mark.parametrize(
    "rel,ok",
    [
        ("results/scorecard.json", True),
        ("results/mock/scorecard.json", False),
        (".cache/llm/ab/abc.json", True),
        (".cache/llm/ab/abc.txt", False),
        (".cache/quota_state.json", True),
        (".cache/jobs/run.json", False),
        ("data/labels/me.jsonl", True),
        ("data/labels/backups/me-1.jsonl", False),
        (".env", False),
        (".streamlit/secrets.toml", False),
        ("results/../.env", False),
        ("/etc/passwd", False),
        ("data/eval/eval.jsonl", False),
    ],
)
def test_bundle_allows_only_progress_files(rel, ok):
    assert backup.allowed(rel) is ok


def _tree(root: Path) -> None:
    (root / "results").mkdir(parents=True)
    (root / "results" / "scorecard.json").write_text("{}", encoding="utf-8")
    (root / "results" / "mock").mkdir()
    (root / "results" / "mock" / "x.json").write_text("{}", encoding="utf-8")
    (root / ".cache" / "llm" / "ab").mkdir(parents=True)
    (root / ".cache" / "llm" / "ab" / "k.json").write_text("{}", encoding="utf-8")
    (root / ".env").write_text("GROQ_API_KEY=secret", encoding="utf-8")
    (root / "data" / "labels").mkdir(parents=True)
    row = {"item_id": "A", "scores": {"x": 1}, "timestamp": "2026-12-01T00:00:00Z"}
    (root / "data" / "labels" / "me.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_bundle_round_trip_and_label_merge(tmp_path):
    src, dst = tmp_path / "a", tmp_path / "b"
    _tree(src)
    data = backup.make_bundle(src)
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "results/scorecard.json" in names and ".cache/llm/ab/k.json" in names
    assert not [n for n in names if "mock" in n or ".env" in n]
    assert b"secret" not in data

    (dst / "data" / "labels").mkdir(parents=True)
    newer = {"item_id": "B", "scores": {"x": 2}, "timestamp": "2026-12-02T00:00:00Z"}
    (dst / "data" / "labels" / "me.jsonl").write_text(json.dumps(newer) + "\n", encoding="utf-8")
    r = backup.restore_bundle(data, dst)
    assert r["written"] == 3 and r["skipped"] == 0
    assert (dst / "results" / "scorecard.json").exists()
    merged = (dst / "data" / "labels" / "me.jsonl").read_text(encoding="utf-8")
    assert {json.loads(x)["item_id"] for x in merged.splitlines()} == {"A", "B"}


def test_restore_refuses_foreign_and_traversal(tmp_path):
    with pytest.raises(ValueError):
        backup.restore_bundle(b"not a zip", tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("results/x.json", "{}")
    with pytest.raises(ValueError, match="manifest"):
        backup.restore_bundle(buf.getvalue(), tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(backup.MANIFEST, "x")
        z.writestr("../evil.txt", "x")
        z.writestr(".env", "GROQ_API_KEY=x")
        z.writestr("results/ok.json", "{}")
    r = backup.restore_bundle(buf.getvalue(), tmp_path / "root")
    assert r == {"written": 1, "skipped": 2}
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "root" / ".env").exists()


def test_label_and_offline_pages_render(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    import trustgate.config as C

    monkeypatch.setattr(C, "results_dir", lambda mock=None: tmp_path)
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    for page in ("Label", "Offline results"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, at.exception


def test_offline_figure_renders(res, tmp_path):
    out = offline.figure(res, tmp_path / "f.png")
    assert out.stat().st_size > 10_000
