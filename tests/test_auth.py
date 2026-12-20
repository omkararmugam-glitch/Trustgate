"""Dashboard login gate (dashboard/auth.py)."""

from __future__ import annotations

from pathlib import Path

from dashboard import auth

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_is_allowed_by_email_and_domain():
    allowed = {"me@example.com", "@corp.com"}
    assert auth.is_allowed("ME@example.com", allowed)
    assert auth.is_allowed("anyone@corp.com", allowed)
    assert not auth.is_allowed("other@example.com", allowed)
    assert not auth.is_allowed(None, allowed)
    assert auth.is_allowed("x@y.z", set())  # no list = anyone who can log in


def test_allowed_emails_from_env(monkeypatch):
    monkeypatch.setenv("TRUSTGATE_ALLOWED_EMAILS", " A@b.com, @c.org ,")
    assert auth.allowed_emails() == {"a@b.com", "@c.org"}


def _app(monkeypatch, tmp_path, secrets=None, require=None):
    from streamlit.testing.v1 import AppTest

    from trustgate import jobs

    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path)
    if require is not None:
        monkeypatch.setenv("TRUSTGATE_REQUIRE_LOGIN", require)
    at = AppTest.from_file(APP, default_timeout=30)
    for k, v in (secrets or {}).items():
        at.secrets[k] = v
    return at.run()


def test_local_use_without_auth_opens_the_dashboard(monkeypatch, tmp_path):
    monkeypatch.delenv("TRUSTGATE_REQUIRE_LOGIN", raising=False)
    at = _app(monkeypatch, tmp_path)
    assert not at.exception and at.sidebar.radio  # pages visible


def test_required_login_without_auth_config_refuses(monkeypatch, tmp_path):
    at = _app(monkeypatch, tmp_path, require="1")
    assert not at.exception
    assert any("Login is required but not configured" in e.value for e in at.error)
    assert not at.sidebar.radio


def test_configured_auth_asks_to_log_in(monkeypatch, tmp_path):
    secrets = {
        "auth": {
            "redirect_uri": "http://localhost:8501/oauth2callback",
            "cookie_secret": "x" * 32,
            "client_id": "id",
            "client_secret": "secret",
            "server_metadata_url": "https://example.com/.well-known/openid-configuration",
        }
    }
    at = _app(monkeypatch, tmp_path, secrets=secrets, require="1")
    assert not at.exception
    assert [b.label for b in at.button] == ["Log in"]
    assert not at.sidebar.radio


def test_root_secrets_are_exported_to_env(monkeypatch):
    monkeypatch.setattr(
        auth, "_secrets", lambda: {"TG_TEST_ROOT": "v", "TG_TEST_SET": "new", "auth": {"a": 1}}
    )
    monkeypatch.delenv("TG_TEST_ROOT", raising=False)
    monkeypatch.setenv("TG_TEST_SET", "old")
    auth.export_root_secrets()
    import os

    assert os.environ["TG_TEST_ROOT"] == "v"
    assert os.environ["TG_TEST_SET"] == "old"
    assert "auth" not in os.environ
    monkeypatch.delenv("TG_TEST_ROOT")
