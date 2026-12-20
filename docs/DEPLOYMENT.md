# Deploying the dashboard

The dashboard (results, the **Run** page and the labeling app) can run on a server so you and a
second rater can use it from a browser. It starts real model runs and holds an API key, so a
deployed dashboard always asks for a login.

## 1. Turn on login

TrustGate uses Streamlit's built-in OpenID Connect login (Google, Microsoft, Okta, Auth0, ...).

1. Create an OAuth client with your provider. For Google: Google Cloud Console → APIs & Services →
   Credentials → Create credentials → OAuth client ID → Web application. Add
   `https://<your host>/oauth2callback` (or `http://localhost:8501/oauth2callback` locally) as an
   authorised redirect URI.
2. `cp .streamlit/secrets.toml.example .streamlit/secrets.toml` and fill in `redirect_uri`,
   `client_id`, `client_secret` and a long random `cookie_secret`
   (`python -c "import secrets; print(secrets.token_urlsafe(32))"`). The file is git-ignored.
3. List who may use it in `allowed_emails` (exact addresses, or `@yourcompany.com` for a whole
   domain), or set `TRUSTGATE_ALLOWED_EMAILS`. Leave it empty to allow anyone your provider lets
   log in.

Without an `[auth]` section the dashboard runs with no login, which is right on your own laptop.
`TRUSTGATE_REQUIRE_LOGIN=1` (the Docker default) makes it refuse to start that way instead.

## 2. Run it with Docker

```bash
cp .env.example .env          # add GROQ_API_KEY here, or paste it on the Run page later
docker compose up --build -d
```

Open http://localhost:8501 (or your server's address behind HTTPS). `results/`, `.cache/` and
`data/labels/` are mounted from the host, so results, the LLM cache and human labels survive a
restart, and a run stopped by a daily quota resumes the next day.

- Image without the local embedding model (smaller, mock runs only):
  `docker compose build --build-arg WITH_EMBEDDINGS=0`.
- The labeling app opens on port 8502 from the Run page. Log in on the dashboard first: the
  labeling app shares the login (same host, same cookie secret).
- On a private machine only you can reach, `TRUSTGATE_REQUIRE_LOGIN=0` in `docker-compose.yml`
  turns the login off.

## 3. Put HTTPS in front

Run it behind a reverse proxy that terminates TLS (Caddy, nginx, a cloud load balancer) and
forwards both 8501 and 8502, with WebSocket support. Use the HTTPS address in `redirect_uri`.

## Limits

- One server process runs the jobs: one pipeline step and one labeling app at a time. It is a
  tool for a small team, not a multi-tenant service.
- An API key pasted on the Run page lives in the server's memory until restart (or in `.env` if
  you tick the box). Anyone allowed to log in can start runs that spend it.
