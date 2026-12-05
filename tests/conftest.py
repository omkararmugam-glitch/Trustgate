"""All tests run in mock mode: offline, deterministic, free."""

import os

os.environ["TRUSTGATE_MOCK"] = "1"
os.environ.setdefault("TRUSTGATE_EMBEDDINGS", "hashing")
os.environ.pop("TRUSTGATE_PROFILE", None)  # tests choose their profile explicitly

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_labels(tmp_path, monkeypatch):
    """Labels written by a test go to a temp folder, never to data/labels or results/mock/labels."""
    from judge import labels_store

    d = tmp_path / "labels"
    d.mkdir()

    def labels_dir():
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(labels_store, "labels_dir", labels_dir)
    return d
