"""Login for the dashboard and the labeling app (Streamlit's built-in OpenID Connect login).

- No ``[auth]`` section in ``.streamlit/secrets.toml``: no login, for local use on your own
  machine. ``TRUSTGATE_REQUIRE_LOGIN=1`` (the Docker image's default) refuses to start like that,
  so a deployed dashboard is never open to anyone with the URL.
- With ``[auth]`` configured: every page asks for a login first (Google, Microsoft, Okta, Auth0
  or any OpenID Connect provider). ``TRUSTGATE_ALLOWED_EMAILS`` (comma-separated) or
  ``[trustgate] allowed_emails`` in secrets.toml limits who may use it once logged in.
See docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import os
from typing import Any

import streamlit as st


def _secrets() -> Any:
    try:
        return st.secrets
    except Exception:  # noqa: BLE001 - no secrets.toml, or an unreadable one
        return {}


def auth_configured() -> bool:
    try:
        return "auth" in _secrets()
    except Exception:  # noqa: BLE001 - Streamlit raises if secrets.toml is missing
        return False


def login_required() -> bool:
    return os.environ.get("TRUSTGATE_REQUIRE_LOGIN", "0").strip().lower() in {"1", "true", "yes"}


def allowed_emails() -> set[str]:
    raw = os.environ.get("TRUSTGATE_ALLOWED_EMAILS")
    if raw is None:
        try:
            raw = _secrets().get("trustgate", {}).get("allowed_emails", "")
        except Exception:  # noqa: BLE001
            raw = ""
    items = [str(x) for x in raw] if isinstance(raw, (list, tuple)) else str(raw).split(",")
    return {e.strip().lower() for e in items if e.strip()}


def is_allowed(email: str | None, allowed: set[str]) -> bool:
    if not allowed:
        return True
    email = (email or "").strip().lower()
    if not email:
        return False
    domain = email.rsplit("@", 1)[-1]
    return email in allowed or f"@{domain}" in allowed  # "@example.com" allows a whole domain


def export_root_secrets() -> None:
    """Copy root-level string secrets (e.g. GROQ_API_KEY, TRUSTGATE_EMBEDDINGS set in Streamlit
    Community Cloud's Secrets box) into the environment, so background jobs inherit them.
    Values already set in the environment win."""
    try:
        items = list(_secrets().items())
    except Exception:  # noqa: BLE001 - no secrets.toml
        return
    for k, v in items:
        if isinstance(v, (str, int, float, bool)) and not isinstance(v, dict):
            os.environ.setdefault(str(k), str(v))


def require_login() -> None:
    """Stop the page unless the visitor may use it. Call right after st.set_page_config."""
    export_root_secrets()
    if not auth_configured():
        if login_required():
            st.error(
                "Login is required but not configured: add an [auth] section to "
                ".streamlit/secrets.toml (see docs/DEPLOYMENT.md), or set "
                "TRUSTGATE_REQUIRE_LOGIN=0 for a private machine."
            )
            st.stop()
        return
    if not st.user.get("is_logged_in", False):
        st.title("TrustGate")
        st.write("Log in to continue.")
        st.button("Log in", on_click=st.login, type="primary")
        st.stop()
    if not is_allowed(st.user.get("email"), allowed_emails()):
        st.error(f"{st.user.get('email') or 'This account'} is not allowed to use this dashboard.")
        st.button("Log out", on_click=st.logout)
        st.stop()


def sidebar_user() -> None:
    """Who is logged in, with a log-out button (nothing when login is off)."""
    if auth_configured() and st.user.get("is_logged_in", False):
        st.caption(f"Logged in as {st.user.get('email') or st.user.get('name') or 'user'}")
        st.button("Log out", on_click=st.logout)
