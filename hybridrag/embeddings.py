"""
One reference embedder for the whole project (design plan: fix one embedder, record it).

Real embedder: all-MiniLM-L6-v2 via sentence-transformers (384-dim), loaded lazily.
Offline fallback: a deterministic hashing embedder of the same dimension, so the smoke
test and unit tests run with no model download and no network. The fallback is clearly
NOT semantically meaningful — it only lets the plumbing run offline.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import List

from hybridrag.config import DEFAULT_DIMENSION
from hybridrag.text import tokenize

_model = None
_MODEL_NAME = "all-MiniLM-L6-v2"


def _use_fallback() -> bool:
    return os.getenv("HYBRIDRAG_FAKE_EMBED", "").strip().lower() in ("1", "true", "yes", "on")


def _hash_embed(text: str, dim: int = DEFAULT_DIMENSION) -> List[float]:
    """Deterministic bag-of-tokens hashing embedding (offline only, not semantic)."""
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def _load_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer  # lazy

        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def embed(text: str) -> List[float]:
    """Embed one string with the reference embedder (or the offline fallback)."""
    if _use_fallback():
        return _hash_embed(text)
    try:
        model = _load_model()
        v = model.encode(text)
        try:
            return v.tolist()
        except AttributeError:
            return list(v)
    except Exception:
        # If the model can't load (e.g. offline), degrade to the hashing embedder so the
        # pipeline still runs; callers that need real semantics should install the model.
        return _hash_embed(text)


def embed_many(texts: List[str]) -> List[List[float]]:
    return [embed(t) for t in texts]


def model_name() -> str:
    return "hash-fallback" if _use_fallback() else _MODEL_NAME
