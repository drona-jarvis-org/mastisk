"""SQLite persistence (WAL) for memories, the audit log, and small key/value state.

Embeddings are stored as float32 blobs next to their rows, so the database file is the whole brain:
copy it and you have copied the agent's mind. An FTS5 index provides keyword recall for exact tokens
(command names, file names) that embeddings blur.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from mastisk.log import get_logger
from mastisk.memory.models import Kind, Memory, Status

log = get_logger("store")

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    content TEXT NOT NULL,
    importance REAL NOT NULL,
    source TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    meta TEXT NOT NULL DEFAULT '{}',
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    last_access REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    history TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by TEXT,
    dormant_since REAL,
    consolidated INTEGER NOT NULL DEFAULT 0,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(status);
CREATE INDEX IF NOT EXISTS idx_mem_kind ON memories(kind);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    session TEXT,
    tool TEXT NOT NULL,
    args TEXT NOT NULL,
    decision TEXT NOT NULL,
    ok INTEGER,
    output TEXT
);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_COLUMNS = (
    "id, kind, content, importance, source, tags, meta, pinned, created_at, last_access, access_count, "
    "history, status, superseded_by, dormant_since, consolidated, embedding"
)


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")  # daemon + CLI may both hold the brain
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self.fts_enabled = self._init_fts()
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _init_fts(self) -> bool:
        try:
            self._conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5("
                "content, id UNINDEXED, tokenize='porter unicode61')"
            )
            return True
        except sqlite3.OperationalError as e:
            log.warning("SQLite FTS5 unavailable (%s); keyword recall disabled", e)
            return False

    # ------------------------------------------------------------------ (de)serialisation
    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        emb = row["embedding"]
        return Memory(
            id=row["id"],
            kind=Kind(row["kind"]),
            content=row["content"],
            importance=row["importance"],
            source=row["source"],
            tags=json.loads(row["tags"]),
            meta=json.loads(row["meta"]),
            pinned=bool(row["pinned"]),
            created_at=row["created_at"],
            last_access=row["last_access"],
            access_count=row["access_count"],
            history=json.loads(row["history"]),
            status=Status(row["status"]),
            superseded_by=row["superseded_by"],
            dormant_since=row["dormant_since"],
            consolidated=bool(row["consolidated"]),
            embedding=np.frombuffer(emb, dtype=np.float32).copy() if emb is not None else None,
        )

    @staticmethod
    def _params(m: Memory) -> tuple[Any, ...]:
        return (
            m.id,
            m.kind.value,
            m.content,
            float(m.importance),
            m.source,
            json.dumps(m.tags),
            json.dumps(m.meta, default=str),
            int(m.pinned),
            m.created_at,
            m.last_access,
            m.access_count,
            json.dumps(m.history),
            m.status.value,
            m.superseded_by,
            m.dormant_since,
            int(m.consolidated),
            None if m.embedding is None else np.asarray(m.embedding, dtype=np.float32).tobytes(),
        )

    # ------------------------------------------------------------------ CRUD
    def upsert(self, mem: Memory) -> None:
        self.upsert_many([mem])

    def upsert_many(self, mems: Iterable[Memory]) -> None:
        mems = list(mems)
        if not mems:
            return
        placeholders = ",".join("?" * 17)
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany(
                    f"INSERT OR REPLACE INTO memories ({_COLUMNS}) VALUES ({placeholders})",
                    [self._params(m) for m in mems],
                )
                if self.fts_enabled:
                    self._conn.executemany("DELETE FROM memories_fts WHERE id = ?", [(m.id,) for m in mems])
                    self._conn.executemany(
                        "INSERT INTO memories_fts (content, id) VALUES (?, ?)", [(m.content, m.id) for m in mems]
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def update_access(self, mem: Memory) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE memories SET last_access=?, access_count=?, history=?, importance=? WHERE id=?",
                (mem.last_access, mem.access_count, json.dumps(mem.history), mem.importance, mem.id),
            )

    def get(self, mem_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {_COLUMNS} FROM memories WHERE id=?", (mem_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def find_by_prefix(self, prefix: str) -> list[Memory]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM memories WHERE id LIKE ? LIMIT 5", (prefix + "%",)
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def delete(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany("DELETE FROM memories WHERE id=?", [(i,) for i in ids])
                if self.fts_enabled:
                    self._conn.executemany("DELETE FROM memories_fts WHERE id=?", [(i,) for i in ids])
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return len(ids)

    def iter_all(self, status: Status | None = None, kind: Kind | None = None) -> Iterator[Memory]:
        clauses, params = [], []
        if status is not None:
            clauses.append("status=?")
            params.append(status.value)
        if kind is not None:
            clauses.append("kind=?")
            params.append(kind.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(f"SELECT {_COLUMNS} FROM memories {where}", params).fetchall()
        for r in rows:
            yield self._row_to_memory(r)

    def recent(self, limit: int, status: Status = Status.ACTIVE) -> list[Memory]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLUMNS} FROM memories WHERE status=? ORDER BY last_access DESC LIMIT ?",
                (status.value, limit),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT kind, status, COUNT(*) AS n FROM memories GROUP BY kind, status"
            ).fetchall()
        return {f"{r['kind']}/{r['status']}": r["n"] for r in rows}

    # ------------------------------------------------------------------ keyword search
    _WORD = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-\.]{1,}")

    def keyword_search(self, query: str, limit: int = 20) -> list[str]:
        if not self.fts_enabled:
            return []
        words = [w for w in self._WORD.findall(query) if len(w) > 2][:12]
        if not words:
            return []
        expr = " OR ".join('"' + w.replace('"', "") + '"' for w in words)
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT id FROM memories_fts WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?", (expr, limit)
                ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r["id"] for r in rows]

    # ------------------------------------------------------------------ audit + kv
    def audit(self, session: str, tool: str, args: dict[str, Any], decision: str, ok: bool | None, output: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit (ts, session, tool, args, decision, ok, output) VALUES (?,?,?,?,?,?,?)",
                (time.time(), session, tool, json.dumps(args, default=str)[:4000], decision,
                 None if ok is None else int(ok), output[:4000]),
            )

    def audit_tail(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def kv_get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def kv_set(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO kv (key, value) VALUES (?, ?)", (key, value))

    def vacuum(self) -> None:
        with self._lock:
            self._conn.execute("VACUUM")

    def close(self) -> None:
        with self._lock:
            self._conn.close()
