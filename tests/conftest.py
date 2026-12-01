"""All tests run in mock mode: offline, deterministic, free."""

import os

os.environ["TRUSTGATE_MOCK"] = "1"
os.environ.setdefault("TRUSTGATE_EMBEDDINGS", "hashing")
