# Deploying the dashboard

The dashboard (results, the **Run** page and the labeling app) can run on a server so you and a
second rater can use it from a browser. It starts real model runs and holds an API key, so a
deployed dashboard always asks for a login.

## Quickest: Streamlit Community Cloud (free)

Good for showing the dashboard and for running from a browser. Its disk is not kept when the app
restarts or sleeps (after 12 hours without visitors). A multi-day real run still works there:
at the bottom of the **Run** page, press **Download progress file** after each day's run and
after labeling, and **Restore** the file after a restart. It holds results, every cached model
answer, quota counters and labels (never keys), so nothing already paid for is repeated. To
publish, restore the last file on a machine with the repository
(`python -m trustgate restore <file>.zip`), then `report --readme --figures --resume` and commit;
the hosted dashboard then shows the committed results.

1. Sign in at https://share.streamlit.io with your GitHub account and allow access to the
   repository.
2. **Create app** → *Deploy a public app from GitHub*: repository `<you>/Trustgate`, branch
   `main`, main file path `dashboard/app.py`. Pick a URL.
3. **Advanced settings**: any Python version (3.12 to 3.14 are tested), and paste into *Secrets*:

   ```toml
   TRUSTGATE_EMBEDDINGS = "hashing"   # the local embedding model is too big for the free tier
   GROQ_API_KEY = "gsk_..."           # optional: lets the Run page make real calls
   ```

   Every root-level secret becomes an environment variable for the app and its background jobs.
4. **Deploy.** The first build installs `requirements.txt` and takes a few minutes. It holds
   version ranges rather than the exact pins of `requirements.lock`, so it installs on any
   Python version Community Cloud offers; CI checks that the app starts from it.
   If the app shows "Oh no. Error running app", open **Manage app** (bottom right) and read the
   log; to change the Python version, delete the app and deploy it again.

Then, on the app:

- With no results committed yet, every page says "not yet measured". Open **Run**, pick
  **Mock**, and press *Run or resume the pipeline* (about a minute) to see the dashboard
  filled with mock data. Restart the app with `TRUSTGATE_MOCK = "1"` in Secrets to make the
  other pages show the mock results.
- **Protect it before adding an API key.** Anyone with the link could start runs that spend it.
  In the app's *Settings → Sharing*, make it private and invite viewers by email, or add the
  `[auth]` login from step 1 below to the same Secrets box (use your app's URL +
  `/oauth2callback` as `redirect_uri`).
- Label on the dashboard's **Label** page. (The standalone labeling app on port 8502 cannot be
  reached on Community Cloud.)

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
