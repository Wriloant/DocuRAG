"""
Embedding backend.

Production uses **BAAI/bge-m3** through sentence-transformers: it is one of the
strongest open multilingual models, trained on 100+ languages including Bangla,
produces L2-normalised vectors well suited to cosine search, and crucially shares
a single vector space across languages -- so a Bangla query can retrieve an
English chunk and vice-versa, which is exactly what a bilingual corpus needs.

To keep the system runnable without a model download (CI, air-gapped demos),
``embed_backend=hash`` provides a deterministic character n-gram hashing
embedder. It is weaker semantically but keeps the whole pipeline -- chunk, store,
filter, retrieve -- exercisable offline. The two backends are interchangeable
behind ``get_embedder()``.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .config import settings


class STEmbedder:
    """sentence-transformers backend (production)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        self.name = f"st:{model_name}"

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(texts, normalize_embeddings=True,
                              show_progress_bar=False),
            dtype=np.float32,
        )


class HashEmbedder:
    """Offline deterministic fallback -- no downloads, no network."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = "hash"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        grams = tokens + [text[i:i + 3] for i in range(len(text) - 2)]
        for g in grams:
            h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vec(t) for t in texts]).astype(np.float32)


_EMBEDDER = None


def get_embedder():
    """Singleton factory honouring settings.embed_backend ('auto'|'st'|'hash')."""
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER

    backend = settings.embed_backend
    if backend in ("auto", "st"):
        try:
            _EMBEDDER = STEmbedder(settings.embed_model)
            return _EMBEDDER
        except Exception as e:
            if backend == "st":
                raise
            print(f"[embeddings] sentence-transformers unavailable ({e!s:.80}); "
                  f"falling back to offline hashing embedder.")
    _EMBEDDER = HashEmbedder()
    return _EMBEDDER
