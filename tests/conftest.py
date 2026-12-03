"""All tests run in mock mode: offline, deterministic, free."""

import os

os.environ["TRUSTGATE_MOCK"] = "1"
os.environ.setdefault("TRUSTGATE_EMBEDDINGS", "hashing")
os.environ.pop("TRUSTGATE_PROFILE", None)   # tests choose their profile explicitly
