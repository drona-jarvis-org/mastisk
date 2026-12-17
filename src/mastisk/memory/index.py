"""In-RAM vector index and the hot tier.

The long-term index is a dense float32 matrix searched by one matrix-vector product. For a personal agent
(10^3–10^5 memories) that is 1–20 ms on Apple Silicon, needs no native extension, and stays exactly
consistent with SQLite. Swap in HNSW (``hnswlib``/``sqlite-vec``) past ~500k memories.

The hot tier is an LRU set of the most recently created or used memories — the "front of memory". Recall
searches it first; a confident hit there skips long-term search and reranking entirely.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable

import numpy as np


class VectorIndex:
    def __init__(self, dim: int, initial_capacity: int = 1024):
        self.dim = dim
        self._mat = np.zeros((initial_capacity, dim), dtype=np.float32)
        self._active = np.zeros(initial_capacity, dtype=bool)
        self._kind = np.zeros(initial_capacity, dtype=np.int8)
        self._ids: list[str] = []
        self._row: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, mem_id: str) -> bool:
        return mem_id in self._row

    def _grow(self) -> None:
        cap = self._mat.shape[0] * 2
        for name in ("_mat", "_active", "_kind"):
            old = getattr(self, name)
            new = np.zeros((cap, *old.shape[1:]), dtype=old.dtype)
            new[: len(old)] = old
            setattr(self, name, new)

    def upsert(self, mem_id: str, vec: np.ndarray, active: bool, kind_code: int) -> None:
        if vec.shape[-1] != self.dim:
            raise ValueError(f"embedding dim {vec.shape[-1]} != index dim {self.dim}")
        row = self._row.get(mem_id)
        if row is None:
            if len(self._ids) >= self._mat.shape[0]:
                self._grow()
            row = len(self._ids)
            self._ids.append(mem_id)
            self._row[mem_id] = row
        self._mat[row] = vec
        self._active[row] = active
        self._kind[row] = kind_code

    def set_active(self, mem_id: str, active: bool) -> None:
        row = self._row.get(mem_id)
        if row is not None:
            self._active[row] = active

    def remove(self, mem_id: str) -> None:
        row = self._row.pop(mem_id, None)
        if row is None:
            return
        last = len(self._ids) - 1
        if row != last:
            moved = self._ids[last]
            self._mat[row] = self._mat[last]
            self._active[row] = self._active[last]
            self._kind[row] = self._kind[last]
            self._ids[row] = moved
            self._row[moved] = row
        self._ids.pop()
        self._active[last] = False

    def vector(self, mem_id: str) -> np.ndarray | None:
        row = self._row.get(mem_id)
        return None if row is None else self._mat[row]

    def similarities(self, q: np.ndarray, ids: Iterable[str]) -> dict[str, float]:
        ids = [i for i in ids if i in self._row]
        if not ids:
            return {}
        rows = np.fromiter((self._row[i] for i in ids), dtype=np.int64)
        sims = self._mat[rows] @ q
        return dict(zip(ids, sims.tolist(), strict=True))

    def search(
        self,
        q: np.ndarray,
        k: int,
        *,
        active_only: bool = True,
        kind_codes: set[int] | None = None,
        restrict: Iterable[str] | None = None,
        inactive_only: bool = False,
    ) -> list[tuple[str, float]]:
        n = len(self._ids)
        if n == 0 or k <= 0:
            return []
        if restrict is not None:
            rows = np.fromiter((self._row[i] for i in restrict if i in self._row), dtype=np.int64)
            if rows.size == 0:
                return []
        else:
            rows = np.arange(n)
        mask = np.ones(rows.size, dtype=bool)
        if active_only:
            mask &= self._active[rows]
        if inactive_only:
            mask &= ~self._active[rows]
        if kind_codes is not None:
            mask &= np.isin(self._kind[rows], list(kind_codes))
        rows = rows[mask]
        if rows.size == 0:
            return []
        sims = self._mat[rows] @ q
        k = min(k, rows.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self._ids[rows[i]], float(sims[i])) for i in top]


class HotTier:
    """LRU of memory ids: newest and most recently used first."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._ids: OrderedDict[str, None] = OrderedDict()

    def touch(self, mem_id: str) -> None:
        self._ids[mem_id] = None
        self._ids.move_to_end(mem_id)
        while len(self._ids) > self.capacity:
            self._ids.popitem(last=False)

    def discard(self, mem_id: str) -> None:
        self._ids.pop(mem_id, None)

    def ids(self) -> list[str]:
        return list(self._ids)

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, mem_id: str) -> bool:
        return mem_id in self._ids
