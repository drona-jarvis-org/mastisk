"""Text embedders.

* ``FastEmbedEmbedder`` – ONNX Runtime on CPU (no PyTorch), ~130 MB model, a few ms per sentence on Apple Silicon.
* ``HashingEmbedder`` – zero-download feature hashing. Lower quality; used offline, in tests, and as a fallback.

All embedders return L2-normalised float32 rows so cosine similarity is a dot product.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from mastisk.config import EmbedConfig
from mastisk.log import get_logger

log = get_logger("embed")


class Embedder(Protocol):
    dim: int
    name: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    if m.ndim == 1:
        n = float(np.linalg.norm(m))
        return m / n if n > 0 else m
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


_TOKEN_RE = re.compile(r"[a-z0-9_\-\.]+")


class HashingEmbedder:
    """Signed feature hashing over word unigrams, bigrams and character trigrams."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        feats = [f"w:{w}" for w in words]
        feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:], strict=False)]
        for w in words:
            padded = f"#{w}#"
            feats += [f"c:{padded[i:i + 3]}" for i in range(max(1, len(padded) - 2))]
        return feats

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for f in self._features(text):
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            weight = 1.0 if f[0] == "w" else (0.7 if f[0] == "b" else 0.25)
            v[h % self.dim] += weight if (h >> 63) & 1 else -weight
        return _normalize(v)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


class FastEmbedEmbedder:
    def __init__(self, cfg: EmbedConfig, cache_dir: Path):
        from fastembed import TextEmbedding  # lazy: heavy import

        self.name = cfg.model
        self._model = TextEmbedding(model_name=cfg.model, cache_dir=str(cache_dir), threads=cfg.threads)
        probe = next(iter(self._model.embed(["probe"])))
        self.dim = int(len(probe))

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack(list(self._model.passage_embed(list(texts), batch_size=64))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(next(iter(self._model.query_embed(text))))


class CachedEmbedder:
    """LRU cache in front of query embeddings: repeated recalls cost nothing."""

    def __init__(self, inner: Embedder, capacity: int = 2048):
        self.inner = inner
        self.dim = inner.dim
        self.name = inner.name
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._capacity = capacity

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        hit = self._cache.get(text)
        if hit is not None:
            self._cache.move_to_end(text)
            return hit
        v = self.inner.embed_query(text)
        self._cache[text] = v
        if len(self._cache) > self._capacity:
            self._cache.popitem(last=False)
        return v


def make_embedder(cfg: EmbedConfig, cache_dir: Path) -> Embedder:
    if cfg.provider == "fastembed":
        try:
            return CachedEmbedder(FastEmbedEmbedder(cfg, cache_dir))
        except Exception as e:  # noqa: BLE001
            log.warning("fastembed unavailable (%s); falling back to hashing embedder", e)
    return CachedEmbedder(HashingEmbedder(cfg.dim))
