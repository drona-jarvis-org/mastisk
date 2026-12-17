"""Procedural memory: what worked, and what did not.

A **skill** is learned when a task finishes with every action succeeding. Re-solving the same kind of task
rehearses the skill (activation and success count go up); unused skills fade like any other memory.

A **lesson** is the other half: a tool call that was really attempted and really failed. Without it the
model repeats the same wrong move every time the task comes round — it once sent a shell command to the
AppleScript tool three turns running, then told the user it was incapable of opening an app it can open.
Both live in procedural memory and both come back through :func:`skill_hints`; ``meta["failed"]`` tells
them apart, and the prompt shows lessons as things to avoid.
"""

from __future__ import annotations

import json
from typing import Any

from mastisk.llm.base import ToolCall
from mastisk.memory import Brain, Kind, Recall

_SKIP_TOOLS = {"remember", "recall", "forget"}

# A refusal is the user's choice, not a fact about the world; re-asking next time is correct.
NOT_A_LESSON = {"declined", "deny"}

# These fail for reasons that say nothing about the approach — an empty search today is not evidence
# that searching is the wrong move tomorrow, and nobody being at the keyboard to answer a question is
# not evidence that asking was wrong. Recording either would teach Mastisk to stop looking, or to stop
# asking and start guessing — the two habits the lesson mechanism exists to prevent.
_TRANSIENT_TOOLS = {"web_search", "fetch_url", "research", "ask_user"}


def _step_text(call: ToolCall) -> str:
    if call.name == "shell":
        return f"shell: {call.arguments.get('command', '')}"
    if call.name == "applescript":
        return "applescript: " + " ".join(str(call.arguments.get("script", "")).split())[:200]
    return f"{call.name}: {json.dumps(call.arguments, ensure_ascii=False)[:200]}"


def learn_skill(brain: Brain, task: str, calls: list[ToolCall], results_ok: list[bool]) -> tuple[str, str] | None:
    steps = [(c, ok) for c, ok in zip(calls, results_ok, strict=True) if c.name not in _SKIP_TOOLS]
    if not steps or not all(ok for _, ok in steps) or len(steps) > 8:
        return None
    lines = "\n".join(f"{i}. {_step_text(c)}" for i, (c, _) in enumerate(steps, 1))
    content = f"Skill — task: {task.strip()[:300]}\nSteps that worked:\n{lines}"
    meta: dict[str, Any] = {"task": task[:500], "steps": [{"tool": c.name, "args": c.arguments} for c, _ in steps]}
    mem, action = brain.remember(content, Kind.PROCEDURAL, source="skill", meta=meta)
    mem.meta["successes"] = int(mem.meta.get("successes", 0)) + 1
    mem.importance = min(1.0, 0.5 + 0.05 * mem.meta["successes"])
    brain.update(mem)
    return mem.id, action


def learn_lesson(brain: Brain, task: str, call: ToolCall, error: str) -> tuple[str, str] | None:
    """Remember a tool call that was tried and failed, so the next similar task is warned off it."""
    if call.name in _SKIP_TOOLS or call.name in _TRANSIENT_TOOLS or not error.strip():
        return None
    content = (f"Lesson — task: {task.strip()[:300]}\n"
               f"Did NOT work: {_step_text(call)}\n"
               f"Error: {' '.join(error.split())[:300]}")
    meta: dict[str, Any] = {"task": task[:500], "failed": True, "tool": call.name,
                            "args": call.arguments, "error": error[:500]}
    mem, action = brain.remember(content, Kind.PROCEDURAL, source="lesson", meta=meta)
    mem.meta["failures"] = int(mem.meta.get("failures", 0)) + 1
    # A repeated failure matters more than a one-off, but never outranks a skill that works.
    mem.importance = min(0.45, 0.25 + 0.05 * mem.meta["failures"])
    brain.update(mem)
    return mem.id, action


def split_hints(hints: list[Recall]) -> tuple[list[Recall], list[Recall]]:
    """Separate skills that worked from lessons about what did not."""
    worked = [r for r in hints if not r.memory.meta.get("failed")]
    avoid = [r for r in hints if r.memory.meta.get("failed")]
    return worked, avoid


def skill_hints(brain: Brain, query: str, min_similarity: float, k: int = 2) -> list[Recall]:
    """Skills whose *task* (not their steps) matches the request. Retrieval counts as use only if offered."""
    res = brain.recall(query, k=k * 4, kinds=[Kind.PROCEDURAL], min_relevance=0.2, use_hot_fast_path=False,
                       reinforce=False)
    if not res.items:
        return []
    tasks = [str(r.memory.meta.get("task") or r.memory.content) for r in res.items]
    q = brain.embedder.embed_query(query)
    sims = brain.embedder.embed_documents(tasks) @ q
    ranked = sorted(((float(s), r) for s, r in zip(sims, res.items, strict=True) if s >= min_similarity),
                    key=lambda x: -x[0])
    # Reserve a slot for a lesson: otherwise k good skills always crowd out the one warning that matters.
    skills = [(s, r) for s, r in ranked if not r.memory.meta.get("failed")][:k]
    lessons = [(s, r) for s, r in ranked if r.memory.meta.get("failed")][:max(1, k // 2)]
    hits = skills + lessons
    for s, r in hits:
        r.relevance = s
        brain.reinforce(r.memory.id)
    return [r for _, r in hits]
