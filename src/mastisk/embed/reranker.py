"""Optional cross-encoder reranker (ONNX, CPU). Scores (query, passage) pairs jointly for sharper ordering."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from mastisk.config import RerankConfig
from mastisk.embed.lazy import LazyModel
from mastisk.log import get_logger

log = get_logger("rerank")


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        """Return scores in [0, 1], one per passage."""
        ...


class CrossEncoderReranker:
    def __init__(self, cfg: RerankConfig, cache_dir: Path):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=cfg.model, cache_dir=str(cache_dir))

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        logits = np.asarray(list(self._model.rerank(query, list(passages))), dtype=np.float32)
        return 1.0 / (1.0 + np.exp(-logits))


class LazyReranker:
    """Loads the cross-encoder on the first long-term recall; unloads it when idle."""

    def __init__(self, cfg: RerankConfig, cache_dir: Path, idle_unload_s: float = 900.0):
        self._lazy: LazyModel[CrossEncoderReranker] = LazyModel(
            "reranker", lambda: CrossEncoderReranker(cfg, cache_dir), idle_unload_s)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        model = self._lazy.get()
        if model is None:
            raise RuntimeError(self._lazy.failed or "reranker unavailable")
        return model.score(query, passages)

    def unload(self) -> bool:
        return self._lazy.unload()

    def maybe_unload(self) -> bool:
        return self._lazy.maybe_unload()


def make_reranker(cfg: RerankConfig, cache_dir: Path) -> Reranker | None:
    return LazyReranker(cfg, cache_dir) if cfg.enabled else None
