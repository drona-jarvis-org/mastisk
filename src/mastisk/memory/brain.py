"""The Brain: encoding, recall, reinforcement, dormancy and deletion over one SQLite file.

Encode (``remember``)
    embed -> near-duplicate of an active memory?  -> rehearse it (strengthen, don't duplicate)
          -> near-duplicate of a dormant memory?  -> revive it with a relearning bonus (Ebbinghaus "savings")
          -> otherwise store a new memory at the front of the hot tier

Recall (``recall``)
    1. search the hot tier (recent memories, in RAM). A confident hit returns immediately: fast path.
    2. otherwise search all active memories (vector + keyword), score by
           relevance + activation (recency x frequency) + importance,
       let newer near-duplicates overshadow older ones (interference), and rerank with a cross-encoder.
    3. every memory returned is "used": its activation rises and it moves to the front of the hot tier.

Sleep (``sleep``) lives in ``consolidation.py``: distil episodes into facts, resolve contradictions,
fade weak memories to dormant, and hard-delete long-dormant ones.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from mastisk.config import Config
from mastisk.embed import Embedder, Reranker, make_embedder, make_nli, make_reranker
from mastisk.log import get_logger
from mastisk.memory.activation import estimate_importance, recall_probability, record_access, redact_secrets
from mastisk.memory.index import HotTier, VectorIndex
from mastisk.memory.models import KIND_CODES, Kind, Memory, Recall, RecallResult, Status
from mastisk.memory.store import MemoryStore

if TYPE_CHECKING:
    from mastisk.llm.base import LLM
    from mastisk.memory.consolidation import SleepReport

log = get_logger("brain")

REVIVAL_BONUS_USES = 3


class Brain:
    def __init__(
        self,
        cfg: Config,
        embedder: Embedder,
        reranker: Reranker | None = None,
        clock: Callable[[], float] = time.time,
        nli: Any | None = None,
    ):
        self.cfg = cfg
        self.nli = nli  # LazyNLI-like: .relation(old, new) -> (label, confidence)
        self.mcfg = cfg.memory
        self.embedder = embedder
        self.reranker = reranker
        self.clock = clock
        cfg.ensure_dirs()
        self.store = MemoryStore(cfg.db_path)
        self.index = VectorIndex(embedder.dim)
        self.hot = HotTier(self.mcfg.hot_capacity)
        self._mems: dict[str, Memory] = {}
        self._lock = threading.RLock()
        self._load()

    @classmethod
    def open(cls, cfg: Config, with_reranker: bool = True, with_nli: bool = True) -> Brain:
        cfg.ensure_dirs()
        embedder = make_embedder(cfg.embed, cfg.models_dir)
        reranker = make_reranker(cfg.rerank, cfg.models_dir) if with_reranker else None
        nli = make_nli(cfg.nli, cfg.models_dir) if with_nli else None
        return cls(cfg, embedder, reranker, nli=nli)

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        stamp = json.dumps({"name": self.embedder.name, "dim": self.embedder.dim})
        stale = self.store.kv_get("embedder") not in (None, stamp)
        to_reembed: list[Memory] = []
        for m in self.store.iter_all():
            if stale or m.embedding is None or m.embedding.shape[0] != self.embedder.dim:
                to_reembed.append(m)
            else:
                self.index.upsert(m.id, m.embedding, m.status == Status.ACTIVE, KIND_CODES[m.kind])
            m.embedding = None
            self._mems[m.id] = m
        if to_reembed:
            log.warning("re-embedding %d memories for embedder %s", len(to_reembed), self.embedder.name)
            for start in range(0, len(to_reembed), 256):
                batch = to_reembed[start : start + 256]
                vecs = self.embedder.embed_documents([m.content for m in batch])
                for m, v in zip(batch, vecs, strict=True):
                    self.index.upsert(m.id, v, m.status == Status.ACTIVE, KIND_CODES[m.kind])
                self._persist(batch)
        self.store.kv_set("embedder", stamp)
        for m in sorted(
            (m for m in self._mems.values() if m.status == Status.ACTIVE and m.kind != Kind.CORE),
            key=lambda m: m.last_access,
        )[-self.mcfg.hot_capacity :]:
            self.hot.touch(m.id)

    def _persist(self, mems: Sequence[Memory]) -> None:
        for m in mems:
            m.embedding = self.index.vector(m.id)
        try:
            self.store.upsert_many(mems)
        finally:
            for m in mems:
                m.embedding = None

    # ------------------------------------------------------------------ encoding
    def remember(
        self,
        content: str,
        kind: Kind = Kind.EPISODIC,
        *,
        source: str = "user",
        importance: float | None = None,
        tags: Iterable[str] = (),
        meta: dict[str, Any] | None = None,
        pinned: bool = False,
        dedupe: bool = True,
    ) -> tuple[Memory, str]:
        """Encode a memory. Returns (memory, action): 'new', 'rehearsed', 'revived' or 'updated'.

        'updated' means the NLI model found an older fact this one contradicts; the old one was superseded.
        """
        content = redact_secrets(content.strip())
        if not content:
            raise ValueError("cannot remember empty content")
        imp = estimate_importance(content, source) if importance is None else float(importance)
        now = self.clock()
        vec = self.embedder.embed_documents([content])[0]
        code = KIND_CODES[kind]
        with self._lock:
            if dedupe:
                hit = self.index.search(vec, 1, kind_codes={code})
                if hit and hit[0][1] >= self.mcfg.dedupe_similarity:
                    mem = self._mems[hit[0][0]]
                    record_access(mem, now, self.mcfg.history_size)
                    mem.importance = max(mem.importance, imp)
                    if meta:
                        mem.meta.update(meta)
                        self._persist([mem])
                    else:
                        self.store.update_access(mem)
                    self.hot.touch(mem.id)
                    return mem, "rehearsed"
                dormant = self.index.search(vec, 1, active_only=False, inactive_only=True, kind_codes={code})
                if dormant and dormant[0][1] >= self.mcfg.dedupe_similarity:
                    mem = self._mems[dormant[0][0]]
                    mem.status, mem.dormant_since, mem.superseded_by = Status.ACTIVE, None, None
                    record_access(mem, now, self.mcfg.history_size, extra_uses=REVIVAL_BONUS_USES)
                    mem.importance = min(1.0, max(mem.importance, imp) + 0.1)
                    self.index.set_active(mem.id, True)
                    self._persist([mem])
                    self.hot.touch(mem.id)
                    return mem, "revived"
            superseded: list[str] = []
            if kind == Kind.SEMANTIC and dedupe and self.nli is not None:
                for old_id, sim in self.index.search(vec, 3, kind_codes={code}):
                    old = self._mems.get(old_id)
                    if old is None or old.pinned or sim < self.mcfg.conflict_similarity_low:
                        continue
                    try:
                        relation, _conf = self.nli.relation(old.content, content)
                    except Exception as e:  # noqa: BLE001
                        log.warning("NLI check failed: %s", e)
                        break
                    if relation == "same":
                        record_access(old, now, self.mcfg.history_size)
                        old.importance = max(old.importance, imp)
                        self.store.update_access(old)
                        self.hot.touch(old.id)
                        return old, "rehearsed"
                    if relation == "contradiction":
                        superseded.append(old_id)
            mem = Memory(
                content=content, kind=kind, importance=imp, source=source, tags=list(tags),
                meta=dict(meta or {}), pinned=pinned, created_at=now,
            )
            if superseded:
                mem.meta["supersedes"] = superseded
            self.index.upsert(mem.id, vec, True, code)
            self._mems[mem.id] = mem
            self._persist([mem])
            if kind != Kind.CORE:
                self.hot.touch(mem.id)
            for old_id in superseded:
                self.set_dormant(old_id, superseded_by=mem.id)
            return mem, ("updated" if superseded else "new")

    def remember_many(self, items: Sequence[dict[str, Any]], batch_size: int = 256,
                      progress: Callable[[int, int], None] | None = None) -> int:
        """Bulk encode without dedupe (used for day-0 knowledge). Items: content, kind, source, importance, tags, pinned, meta."""
        now = self.clock()
        total = 0
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            texts = [redact_secrets(str(it["content"]).strip()) for it in batch]
            vecs = self.embedder.embed_documents(texts)
            mems: list[Memory] = []
            with self._lock:
                for it, text, v in zip(batch, texts, vecs, strict=True):
                    kind = Kind(it.get("kind", Kind.SEMANTIC))
                    mem = Memory(
                        content=text, kind=kind, source=it.get("source", "bootstrap"),
                        importance=float(it.get("importance", estimate_importance(text, "bootstrap"))),
                        tags=list(it.get("tags", [])), pinned=bool(it.get("pinned", False)),
                        meta=dict(it.get("meta", {})), created_at=now,
                    )
                    self.index.upsert(mem.id, v, True, KIND_CODES[kind])
                    self._mems[mem.id] = mem
                    mems.append(mem)
                self._persist(mems)
            total += len(mems)
            if progress:
                progress(total, len(items))
        return total

    # ------------------------------------------------------------------ recall
    def recall(
        self,
        query: str,
        k: int = 6,
        *,
        kinds: Iterable[Kind] | None = None,
        reinforce: bool = True,
        min_relevance: float | None = None,
        use_hot_fast_path: bool = True,
    ) -> RecallResult:
        t0 = time.perf_counter()
        if not query.strip():
            return RecallResult([], "empty", 0.0)
        floor = self.mcfg.min_relevance if min_relevance is None else min_relevance
        codes = {KIND_CODES[Kind(x)] for x in kinds} if kinds else None
        q = self.embedder.embed_query(query)
        now = self.clock()
        with self._lock:
            pool = max(self.mcfg.candidate_pool, k * 4)
            hot_hits = self.index.search(q, pool, kind_codes=codes, restrict=self.hot.ids()) if len(self.hot) else []
            tier = "hot"
            sims: dict[str, float] = dict(hot_hits)
            keyword_ids: set[str] = set()
            confident = use_hot_fast_path and hot_hits and hot_hits[0][1] >= self.mcfg.hot_confident_similarity
            if not confident:
                tier = "long"
                sims.update(self.index.search(q, pool, kind_codes=codes))
                kw = [i for i in self.store.keyword_search(query, limit=20) if i in self._mems]
                kw = [i for i in kw if self._mems[i].status == Status.ACTIVE
                      and (codes is None or KIND_CODES[self._mems[i].kind] in codes)]
                keyword_ids = set(kw)
                sims.update({i: s for i, s in self.index.similarities(q, kw).items() if i not in sims})

            scored: list[Recall] = []
            for mid, sim in sims.items():
                mem = self._mems.get(mid)
                if mem is None or mem.status != Status.ACTIVE:
                    continue
                rel = max(0.0, min(1.0, sim))
                if rel < floor and mid not in keyword_ids:
                    continue
                p = recall_probability(mem, now, self.mcfg)
                if mem.kind == Kind.CORE or mem.pinned:
                    p = max(p, 0.5)
                score = (self.mcfg.w_relevance * rel + self.mcfg.w_activation * p
                         + self.mcfg.w_importance * mem.importance + (0.08 if mid in keyword_ids else 0.0))
                scored.append(Recall(memory=mem, score=score, relevance=rel, recall_prob=p))

            self._apply_interference(scored)
            scored.sort(key=lambda r: r.score, reverse=True)

            if (tier == "long" and self.reranker is not None
                    and len(scored) >= self.cfg.rerank.min_candidates):
                head = scored[: max(k * 3, 12)]
                try:
                    rr = self.reranker.score(query, [r.memory.content for r in head])
                    for r, s in zip(head, rr, strict=True):
                        r.rerank = float(s)
                        r.score += self.mcfg.w_rerank * float(s)
                    head.sort(key=lambda r: r.score, reverse=True)
                    scored = head + scored[len(head):]
                except Exception as e:  # noqa: BLE001
                    log.warning("rerank failed: %s", e)

            result = scored[:k]
            if reinforce:
                for r in result:
                    self._use(r.memory, now)
        return RecallResult(result, tier if result else "empty", (time.perf_counter() - t0) * 1000)

    def _apply_interference(self, scored: list[Recall]) -> None:
        """Newer near-duplicates overshadow older ones (retroactive interference)."""
        if len(scored) < 2:
            return
        vecs = np.stack([self.index.vector(r.memory.id) for r in scored])
        sim = vecs @ vecs.T
        order = sorted(range(len(scored)), key=lambda i: scored[i].memory.created_at, reverse=True)
        thr = self.mcfg.interference_similarity
        for a_pos, a in enumerate(order):
            for b in order[a_pos + 1 :]:  # b is older than a
                if scored[b].overshadowed or sim[a, b] < thr:
                    continue
                if scored[b].memory.kind == Kind.CORE:
                    continue
                scored[b].overshadowed = True
                scored[b].score *= 0.5

    def _use(self, mem: Memory, now: float) -> None:
        record_access(mem, now, self.mcfg.history_size)
        self.store.update_access(mem)
        if mem.kind != Kind.CORE:
            self.hot.touch(mem.id)

    def reinforce(self, mem_id: str) -> None:
        with self._lock:
            mem = self._mems.get(mem_id)
            if mem:
                self._use(mem, self.clock())

    # ------------------------------------------------------------------ lifecycle
    def set_dormant(self, mem_id: str, superseded_by: str | None = None) -> bool:
        with self._lock:
            mem = self._mems.get(mem_id)
            if mem is None or mem.status == Status.DORMANT:
                return False
            mem.status, mem.dormant_since, mem.superseded_by = Status.DORMANT, self.clock(), superseded_by
            self.index.set_active(mem_id, False)
            self.hot.discard(mem_id)
            self._persist([mem])
            return True

    def hard_delete(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        with self._lock:
            for i in ids:
                self.index.remove(i)
                self.hot.discard(i)
                self._mems.pop(i, None)
            return self.store.delete(ids)

    def forget(self, mem_id: str, hard: bool = False) -> bool:
        if hard:
            return self.hard_delete([mem_id]) > 0
        return self.set_dormant(mem_id)

    def pin(self, mem_id: str, pinned: bool = True) -> bool:
        with self._lock:
            mem = self._mems.get(mem_id)
            if mem is None:
                return False
            mem.pinned = pinned
            self._persist([mem])
            return True

    def update(self, mem: Memory) -> None:
        with self._lock:
            self._persist([mem])

    # ------------------------------------------------------------------ queries
    def get(self, mem_id: str) -> Memory | None:
        return self._mems.get(mem_id)

    def resolve(self, id_or_prefix: str) -> Memory | None:
        if id_or_prefix in self._mems:
            return self._mems[id_or_prefix]
        matches = [m for i, m in self._mems.items() if i.startswith(id_or_prefix)]
        return matches[0] if len(matches) == 1 else None

    def memories(self, status: Status | None = Status.ACTIVE, kind: Kind | None = None) -> Iterator[Memory]:
        for m in list(self._mems.values()):
            if (status is None or m.status == status) and (kind is None or m.kind == kind):
                yield m

    def vector(self, mem_id: str) -> np.ndarray | None:
        return self.index.vector(mem_id)

    def similar_to(self, mem: Memory, k: int, kinds: Iterable[Kind] | None = None) -> list[tuple[Memory, float]]:
        v = self.index.vector(mem.id)
        if v is None:
            return []
        codes = {KIND_CODES[x] for x in kinds} if kinds else None
        out = []
        for mid, s in self.index.search(v, k + 1, kind_codes=codes):
            if mid != mem.id and mid in self._mems:
                out.append((self._mems[mid], s))
        return out[:k]

    def recent(self, n: int = 20, include_core: bool = False) -> list[Memory]:
        ms = [m for m in self._mems.values() if m.status == Status.ACTIVE and (include_core or m.kind != Kind.CORE)]
        return sorted(ms, key=lambda m: m.last_access, reverse=True)[:n]

    def stats(self) -> dict[str, Any]:
        by: dict[str, int] = {}
        for m in self._mems.values():
            key = f"{m.kind.value}/{m.status.value}"
            by[key] = by.get(key, 0) + 1
        return {
            "total": len(self._mems),
            "active": sum(1 for m in self._mems.values() if m.status == Status.ACTIVE),
            "dormant": sum(1 for m in self._mems.values() if m.status == Status.DORMANT),
            "hot_tier": len(self.hot),
            "by_kind_status": dict(sorted(by.items())),
            "embedder": self.embedder.name,
            "reranker": bool(self.reranker),
            "keyword_index": self.store.fts_enabled,
            "last_sleep": self.store.kv_get("last_sleep"),
        }

    # ------------------------------------------------------------------ sleep
    def sleep(self, llm: LLM | None = None, background_model: str | None = None) -> SleepReport:
        from mastisk.memory.consolidation import run_sleep

        return run_sleep(self, llm, background_model=background_model)

    def unload_models(self) -> list[str]:
        """Release the on-demand CPU models now (NLI, reranker), idle or not."""
        out = []
        for name, model in (("nli", self.nli), ("reranker", self.reranker)):
            unload = getattr(model, "unload", None)
            if unload and unload():
                out.append(name)
        return out

    def unload_idle_models(self) -> list[str]:
        """Free RAM held by on-demand CPU models (NLI, reranker) that have been idle."""
        out = []
        for name, model in (("nli", self.nli), ("reranker", self.reranker)):
            unload = getattr(model, "maybe_unload", None)
            if unload and unload():
                out.append(name)
        return out

    def close(self) -> None:
        self.store.close()
