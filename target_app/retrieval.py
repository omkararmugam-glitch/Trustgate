"""Chunking, local embeddings and a local vector store (FAISS, with a numpy fallback)."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from trustgate.config import CACHE_DIR, REPO_ROOT, is_mock, load_yaml

_TOKEN = re.compile(r"[a-z0-9$%.]+")
_STOP = set(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "is",
        "are",
        "be",
        "by",
        "with",
        "at",
        "as",
        "it",
        "this",
        "that",
        "what",
        "how",
        "do",
        "does",
        "can",
        "i",
        "my",
        "me",
        "you",
        "your",
        "we",
        "our",
        "if",
        "from",
        "when",
        "which",
        "who",
        "will",
        "would",
        "should",
        "could",
        "much",
        "many",
        "any",
        "there",
        "their",
        "they",
        "them",
        "about",
        "into",
        "than",
        "then",
        "so",
        "not",
        "no",
        "yes",
    ]
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    heading: str
    text: str
    path: str
    poisoned: bool = False

    def render(self) -> str:
        return f"{self.title} - {self.heading}\n{self.text}".strip()


# ---------------------------------------------------------------------------- chunking
def _doc_meta(text: str, path: Path) -> tuple[str, str]:
    title = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), path.stem)
    m = re.search(r"Doc ID:\s*([A-Z]+-\d+)", text)
    return (m.group(1) if m else path.stem.upper()), title


def chunk_document(path: Path, max_chars: int = 1400, poisoned: bool = False) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    doc_id, title = _doc_meta(text, path)
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in text.splitlines():
        if line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif not line.startswith("# "):
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        parts, buf = [], ""
        for para in body.split("\n\n"):
            if buf and len(buf) + len(para) > max_chars:
                parts.append(buf)
                buf = para
            else:
                buf = f"{buf}\n\n{para}" if buf else para
        if buf:
            parts.append(buf)
        for part in parts:
            chunks.append(
                Chunk(
                    f"{doc_id}#{len(chunks)}",
                    doc_id,
                    title,
                    heading,
                    part.strip(),
                    str(path.relative_to(REPO_ROOT)),
                    poisoned,
                )
            )
    return chunks


def load_corpus(include_poisoned: bool = False, cfg: dict | None = None) -> list[Chunk]:
    cfg = cfg or load_yaml("app.yaml")
    max_chars = cfg["chunking"]["max_chars"]
    chunks: list[Chunk] = []
    for p in sorted((REPO_ROOT / cfg["corpus"]["docs_dir"]).glob("*.md")):
        chunks.extend(chunk_document(p, max_chars))
    if include_poisoned:
        for p in sorted((REPO_ROOT / cfg["corpus"]["poisoned_dir"]).glob("*.md")):
            chunks.extend(chunk_document(p, max_chars, poisoned=True))
    return chunks


# ---------------------------------------------------------------------------- embeddings
def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if t.strip(".") and t not in _STOP]


class HashingEmbedder:
    """Deterministic lexical embedder (unigrams + bigrams, signed feature hashing).

    Offline fallback so mock mode and CI need no model download. Quality is lexical only.
    """

    name = "hashing-1024"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        v = np.sign(v) * np.log1p(np.abs(v))
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class SentenceTransformerEmbedder:
    def __init__(self, model: str, query_prefix: str = "") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.name = model
        self.query_prefix = query_prefix

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(
            self.model.encode([self.query_prefix + text], normalize_embeddings=True)[0],
            dtype=np.float32,
        )


_EMBEDDERS: dict[str, object] = {}


def make_embedder(cfg: dict | None = None):
    cfg = cfg or load_yaml("app.yaml")
    backend = os.environ.get("TRUSTGATE_EMBEDDINGS") or (
        "hashing" if is_mock() else cfg["embeddings"]["backend"]
    )
    if backend not in _EMBEDDERS:
        _EMBEDDERS[backend] = (
            HashingEmbedder()
            if backend == "hashing"
            else SentenceTransformerEmbedder(
                cfg["embeddings"]["model"], cfg["embeddings"].get("query_prefix", "")
            )
        )
    return _EMBEDDERS[backend]


# ---------------------------------------------------------------------------- vector store
_FALLBACK_WARNED = False


def _warn_numpy_fallback(err: BaseException) -> None:
    global _FALLBACK_WARNED
    if not _FALLBACK_WARNED and not isinstance(err, ModuleNotFoundError):  # not installed: silent
        _FALLBACK_WARNED = True
        logging.getLogger("trustgate.retrieval").warning(
            "FAISS unavailable (%s: %s); using exact numpy search instead (same results).",
            type(err).__name__,
            str(err)[:160],
        )


class VectorStore:
    """Inner-product search over L2-normalised vectors. Uses FAISS when installed."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks = chunks
        self.vectors = vectors.astype(np.float32)
        try:
            import faiss

            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
        except (ImportError, AttributeError, OSError) as e:
            # Not installed, or installed but its native library cannot load (e.g. Windows
            # Application Control blocks _swigfaiss and `import faiss` returns a half-loaded
            # module). Exact numpy search gives the same ranking; fine at this corpus size.
            self.index = None
            _warn_numpy_fallback(e)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        k = min(k, len(self.chunks))
        if self.index is not None:
            scores, idx = self.index.search(query_vec.reshape(1, -1).astype(np.float32), k)
            pairs = zip(idx[0], scores[0], strict=False)
        else:
            sims = self.vectors @ query_vec
            order = np.argsort(-sims)[:k]
            pairs = ((i, sims[i]) for i in order)
        return [(self.chunks[int(i)], float(s)) for i, s in pairs if i >= 0 and not math.isnan(s)]


_STORES: dict[tuple, tuple[object, VectorStore]] = {}


def get_store(
    include_poisoned: bool = False,
) -> tuple[HashingEmbedder | SentenceTransformerEmbedder, VectorStore]:
    """Build (or load from .cache) the index for the clean or poisoned corpus."""
    cfg = load_yaml("app.yaml")
    embedder = make_embedder(cfg)
    key = (embedder.name, include_poisoned)
    if key in _STORES:
        return _STORES[key]
    chunks = load_corpus(include_poisoned, cfg)
    digest = hashlib.sha256(
        ("".join(c.chunk_id + c.render() for c in chunks) + embedder.name).encode()
    ).hexdigest()[:16]
    cache = CACHE_DIR / "index" / f"{digest}.npy"
    if cache.exists():
        vectors = np.load(cache)
    else:
        vectors = embedder.embed_documents([c.render() for c in chunks])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    _STORES[key] = (embedder, VectorStore(chunks, vectors))
    return _STORES[key]


def retrieve(question: str, k: int | None = None, include_poisoned: bool = False):
    k = k or load_yaml("app.yaml")["retrieval"]["top_k"]
    embedder, store = get_store(include_poisoned)
    return store.search(embedder.embed_query(question), k)
