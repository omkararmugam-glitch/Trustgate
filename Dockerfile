# TrustGate dashboard (Run page, results, labeling app) in one container.
#   docker compose up --build           (see docs/DEPLOYMENT.md)
# Login is required by default (TRUSTGATE_REQUIRE_LOGIN=1): mount a .streamlit/secrets.toml
# with an [auth] section, or set TRUSTGATE_REQUIRE_LOGIN=0 on a machine only you can reach.
FROM python:3.12-slim

# 1 = install sentence-transformers (CPU torch) for real runs; 0 = smaller image that can only
# use the hashing embedder (mock runs, or TRUSTGATE_EMBEDDINGS=hashing).
ARG WITH_EMBEDDINGS=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TRUSTGATE_REQUIRE_LOGIN=1 \
    TRUSTGATE_PROGRESS=0 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.lock ./
RUN python -m pip install -r requirements.lock \
 && if [ "$WITH_EMBEDDINGS" = "1" ]; then \
      python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
      && python -m pip install "sentence-transformers>=3.0" "faiss-cpu>=1.8"; \
    fi

COPY . .
RUN python -m pip install -e . --no-deps \
 && useradd --create-home --uid 1000 trustgate \
 && mkdir -p results .cache data/labels \
 && chown -R trustgate:trustgate /app
USER trustgate

# 8501: dashboard. 8502: labeling app, started from the Run page.
EXPOSE 8501 8502
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.port", "8501"]
