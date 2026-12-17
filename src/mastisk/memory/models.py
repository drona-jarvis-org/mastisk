"""Memory data model.

Four memory systems, loosely after human memory:

* EPISODIC   – what happened ("user asked X, I ran Y, it failed because Z"). Fades fastest.
* SEMANTIC   – durable facts and preferences, mostly distilled from episodes during sleep.
* PROCEDURAL – skills: tool sequences that solved a task before.
* CORE       – day-0 knowledge of this Mac and its commands. Pinned: never forgotten.

Lifecycle: ACTIVE -> DORMANT (not retrievable, but re-learning revives it) -> hard-deleted after a grace period.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class Kind(StrEnum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    CORE = "core"


class Status(StrEnum):
    ACTIVE = "active"
    DORMANT = "dormant"


KIND_CODES: dict[Kind, int] = {Kind.EPISODIC: 0, Kind.SEMANTIC: 1, Kind.PROCEDURAL: 2, Kind.CORE: 3}


def new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Memory:
    content: str
    kind: Kind = Kind.EPISODIC
    importance: float = 0.4
    source: str = "user"
    tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    pinned: bool = False
    id: str = field(default_factory=new_id)
    created_at: float = field(default_factory=time.time)
    last_access: float = 0.0
    access_count: int = 0
    history: list[float] = field(default_factory=list)  # most recent exact access times (ascending)
    status: Status = Status.ACTIVE
    superseded_by: str | None = None
    dormant_since: float | None = None
    consolidated: bool = False
    embedding: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.last_access:
            self.last_access = self.created_at
        if not self.history:
            self.history = [self.created_at]

    @property
    def is_forgettable(self) -> bool:
        return not self.pinned and self.kind != Kind.CORE

    def age_text(self, now: float | None = None) -> str:
        return humanize_age((now or time.time()) - self.created_at)


@dataclass
class Recall:
    memory: Memory
    score: float
    relevance: float
    recall_prob: float
    rerank: float | None = None
    overshadowed: bool = False


@dataclass
class RecallResult:
    items: list[Recall]
    tier: str  # "hot" | "long" | "empty"
    elapsed_ms: float

    def __iter__(self):  # convenience
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


def humanize_age(seconds: float) -> str:
    s = max(0, int(seconds))
    if s < 90:
        return "just now"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    if s < 86400 * 60:
        return f"{s // 86400} d ago"
    return f"{s // (86400 * 30)} mo ago"
