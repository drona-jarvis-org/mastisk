"""Sleep: the offline cycle that keeps the brain small, current and useful.

1. Consolidate  – cluster recent episodes and distil each cluster into durable semantic facts (LLM).
                  Consolidated episodes lose importance so their details fade while the gist survives.
2. Reconcile    – compare new facts with similar older ones; if the new one updates or contradicts the old,
                  the old one goes dormant with ``superseded_by`` set (the job an NLI model would do).
3. Forget       – every forgettable memory below the recall threshold fades to dormant with probability
                  ``forget_probability`` (random, weighted by weakness and unimportance).
4. Purge        – dormant memories older than the grace period are deleted for good.

Steps 1–2 need an LLM and are skipped without one; 3–4 always run.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from mastisk.llm.base import LLMError, extract_json
from mastisk.log import get_logger
from mastisk.memory.activation import forget_probability
from mastisk.memory.models import Kind, Memory, Status

if TYPE_CHECKING:
    from mastisk.llm.base import LLM
    from mastisk.memory.brain import Brain

log = get_logger("sleep")

MAX_JUDGEMENTS_PER_SLEEP = 40

_FACTS_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "importance": {"type": "number"}},
                "required": ["text", "importance"],
            },
        }
    },
    "required": ["facts"],
}

_RELATION_SCHEMA = {
    "type": "object",
    "properties": {"relation": {"type": "string", "enum": ["same", "update", "contradiction", "unrelated"]}},
    "required": ["relation"],
}

_CONSOLIDATE_PROMPT = """You are the memory-consolidation process of a personal assistant running on the user's Mac.
Below are related episodes from recent sessions. Extract at most 3 DURABLE facts worth remembering for months:
user preferences, facts about the user's machine/projects/people, or lessons (what worked, what failed and why).
Rules: each fact is one self-contained sentence; no transient details (timestamps, one-off outputs);
never include secrets; return {{"facts": []}} if nothing is durable. importance is 0..1.

Episodes:
{episodes}

Respond with JSON only: {{"facts": [{{"text": "...", "importance": 0.0}}]}}"""

# The prompt above already forbids transient details, and the 0.8B model distilling clusters ignores it:
# a single "how much space do I have?" became the durable fact "Your machine has 8.7 GB of free space",
# which was wrong within the hour. A reading is not knowledge. The discriminator is the *qualifier*, not
# the number — installed capacity ("16 GB of RAM", "a 512 GB SSD") is durable and must survive this.
_VOLATILE_WORDS = (r"free|available|remaining|unused|used|in use|usage|occupied|full|load|uptime|"
                   r"battery|charge|charging|temperature|pressure|speed|bandwidth|ip address")
_VOLATILE_READING = re.compile(
    rf"\b(?:{_VOLATILE_WORDS})\b[^.!?]{{0,40}}?\d|\d[^.!?]{{0,40}}?\b(?:{_VOLATILE_WORDS})\b", re.I)
# Narrow on purpose: "currently running macOS 15.1" is a durable fact and must not be caught.
_VOLATILE_CLOCK = re.compile(r"\b(today is|the (current )?time is|it is (now|currently)|the date is|"
                             r"has been (up|running) for)\b", re.I)


def is_volatile(fact: str) -> bool:
    """True if the sentence states a reading that changes on its own, so storing the value is wrong."""
    return bool(_VOLATILE_READING.search(fact) or _VOLATILE_CLOCK.search(fact))


_RELATION_PROMPT = """Compare two memories about the user's world.
OLD (stored {old_age}): {old}
NEW: {new}

Answer with one relation:
- "same": they say the same thing
- "update": NEW replaces/refines OLD (e.g., changed preference, new value)
- "contradiction": they cannot both be true
- "unrelated": different topics, both can be kept

JSON only: {{"relation": "..."}}"""


@dataclass
class SleepReport:
    started_at: float = field(default_factory=time.time)
    episodes_considered: int = 0
    clusters: int = 0
    facts_created: int = 0
    facts_rehearsed: int = 0
    facts_dropped: int = 0  # volatile readings the distiller offered as durable facts
    superseded: int = 0
    nli_judgements: int = 0
    faded_to_dormant: int = 0
    purged: int = 0
    llm_used: bool = False
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    def summary(self) -> str:
        return (
            f"episodes={self.episodes_considered} clusters={self.clusters} new_facts={self.facts_created} "
            f"rehearsed={self.facts_rehearsed} dropped={self.facts_dropped} superseded={self.superseded} (nli={self.nli_judgements}) faded={self.faded_to_dormant} "
            f"purged={self.purged} llm={'yes' if self.llm_used else 'no'} in {self.duration_s:.1f}s"
        )


def _cluster(brain: Brain, mems: list[Memory], threshold: float, limit: int) -> list[list[Memory]]:
    """Greedy single-pass clustering on embeddings (episodes are few; O(n * clusters) is fine)."""
    clusters: list[tuple[np.ndarray, list[Memory]]] = []
    for m in sorted(mems, key=lambda x: x.created_at):
        v = brain.vector(m.id)
        if v is None:
            continue
        best, best_sim = None, threshold
        for idx, (centroid, _members) in enumerate(clusters):
            s = float(centroid @ v)
            if s >= best_sim:
                best, best_sim = idx, s
        if best is None:
            clusters.append((v.copy(), [m]))
        else:
            centroid, members = clusters[best]
            members.append(m)
            c = centroid * (len(members) - 1) + v
            clusters[best] = (c / (np.linalg.norm(c) or 1.0), members)
    clusters.sort(key=lambda c: -max(m.importance for m in c[1]))
    return [members for _, members in clusters[:limit]]


def _consolidate(brain: Brain, llm: LLM, model: str | None, now: float, report: SleepReport) -> list[Memory]:
    min_age = brain.mcfg.consolidation_min_age_h * 3600
    episodes = [m for m in brain.memories(Status.ACTIVE, Kind.EPISODIC)
                if not m.consolidated and now - m.created_at >= min_age]
    report.episodes_considered = len(episodes)
    new_facts: list[Memory] = []
    for cluster in _cluster(brain, episodes, brain.mcfg.cluster_similarity, brain.mcfg.max_clusters_per_sleep):
        report.clusters += 1
        text = "\n".join(f"- ({m.age_text(now)}) {m.content[:600]}" for m in cluster[:12])
        try:
            resp = llm.chat(
                [{"role": "user", "content": _CONSOLIDATE_PROMPT.format(episodes=text)}],
                json_schema=_FACTS_SCHEMA, model=model, temperature=0.0,
                keep_alive=brain.cfg.llm.fast_keep_alive,
            )
            facts = extract_json(resp.content).get("facts", [])
        except (LLMError, ValueError, AttributeError) as e:
            report.errors.append(f"consolidate: {e}")
            continue
        for f in facts[:3]:
            fact = str(f.get("text", "")).strip()
            if len(fact) < 8:
                continue
            if is_volatile(fact):
                log.info("dropped volatile 'fact': %s", fact[:120])
                report.facts_dropped += 1
                continue
            imp = float(f.get("importance", 0.5))
            imp = max(0.1, min(1.0, max(imp, max(m.importance for m in cluster))))
            mem, action = brain.remember(
                fact, Kind.SEMANTIC, source="consolidation", importance=imp,
                meta={"from_episodes": [m.id for m in cluster], "reconciled": False},
            )
            if action in {"new", "updated"}:
                report.facts_created += 1
                new_facts.append(mem)
            else:
                report.facts_rehearsed += 1
        for m in cluster:
            m.consolidated = True
            m.importance = round(m.importance * 0.6, 3)
            brain.update(m)
    return new_facts


def _reconcile(brain: Brain, llm: LLM, model: str | None, now: float, report: SleepReport) -> None:
    lo, hi = brain.mcfg.conflict_similarity_low, brain.mcfg.conflict_similarity_high
    pending = [m for m in brain.memories(Status.ACTIVE, Kind.SEMANTIC) if not m.meta.get("reconciled", False)]
    pending.sort(key=lambda m: m.created_at, reverse=True)
    judgements = 0
    for new in pending:
        if new.status != Status.ACTIVE:
            continue
        for old, sim in brain.similar_to(new, k=3, kinds=[Kind.SEMANTIC]):
            if judgements >= MAX_JUDGEMENTS_PER_SLEEP:
                break
            if old.created_at >= new.created_at or old.pinned or not (lo <= sim < hi) or old.status != Status.ACTIVE:
                continue
            judgements += 1
            relation = _nli_relation(brain, old.content, new.content)
            if relation is None:  # NLI unsure or unavailable -> ask the LLM
                prompt = _RELATION_PROMPT.format(old=old.content, new=new.content, old_age=old.age_text(now))
                try:
                    resp = llm.chat([{"role": "user", "content": prompt}], json_schema=_RELATION_SCHEMA,
                                    model=model, temperature=0.0, keep_alive=brain.cfg.llm.fast_keep_alive)
                    relation = str(extract_json(resp.content).get("relation", "unrelated")).lower()
                except (LLMError, ValueError, AttributeError) as e:
                    report.errors.append(f"reconcile: {e}")
                    continue
            else:
                report.nli_judgements += 1
            if relation in {"same", "update", "contradiction"}:
                if relation == "same":
                    new.importance = max(new.importance, old.importance)
                    new.access_count += old.access_count
                if brain.set_dormant(old.id, superseded_by=new.id):
                    report.superseded += 1
                    log.info("superseded (%s): %r -> %r", relation, old.content[:60], new.content[:60])
        new.meta["reconciled"] = True
        brain.update(new)


def _nli_relation(brain: Brain, old: str, new: str) -> str | None:
    """Confident NLI verdict ('same' / 'contradiction'), or None to defer to the LLM."""
    if brain.nli is None:
        return None
    try:
        label, _conf = brain.nli.relation(old, new)
    except Exception:  # noqa: BLE001
        return None
    return label if label in {"same", "contradiction"} else None


def _forget(brain: Brain, now: float, rng: random.Random, report: SleepReport) -> None:
    for m in list(brain.memories(Status.ACTIVE)):
        p = forget_probability(m, now, brain.mcfg)
        if p > 0 and rng.random() < p and brain.set_dormant(m.id):
            report.faded_to_dormant += 1


def _purge(brain: Brain, now: float, report: SleepReport) -> None:
    grace = brain.mcfg.dormant_grace_days * 86400
    doomed = [m.id for m in brain.memories(Status.DORMANT) if m.dormant_since and now - m.dormant_since >= grace]
    if doomed:
        report.purged = brain.hard_delete(doomed)


def run_sleep(brain: Brain, llm: LLM | None, background_model: str | None = None) -> SleepReport:
    report = SleepReport()
    t0 = time.perf_counter()
    now = brain.clock()
    rng = random.Random(brain.mcfg.seed)
    model = background_model or brain.cfg.llm.background_model or brain.cfg.llm.fast_model or None
    if llm is not None:
        ok, why = llm.health()
        if ok:
            report.llm_used = True
            _consolidate(brain, llm, model, now, report)
            _reconcile(brain, llm, model, now, report)
        else:
            report.errors.append(f"LLM unavailable, skipped consolidation: {why}")
    _forget(brain, now, rng, report)
    _purge(brain, now, report)
    if report.purged:
        brain.store.vacuum()
    report.duration_s = time.perf_counter() - t0
    brain.store.kv_set("last_sleep", json.dumps({"at": now, "summary": report.summary()}))
    log.info("sleep: %s", report.summary())
    return report
