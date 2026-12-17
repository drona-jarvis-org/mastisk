"""Procedural memory: what worked, and what did not.

A **skill** is learned when the *task* succeeds — which is not the same as every tool returning 0, and the
gap between the two is what procedural memory filled up with. "What is 2 plus 2?" was filed as the skill
`echo "2 + 2"`: exit code 0, nothing computed, the answer supplied by the model while the step took the
credit. "what is the hugging face url? ask me if you dont know" was filed as `web_search` then `ask_user`,
learned from a turn where nobody was at the keyboard to answer. Both come back later as the way to do it.

So three things are asked beyond the exit code: the answer must not be an admission of failure, a step
whose entire output was already inside the command that ran it is dropped, and `ask_user` is never part
of a skill — asking is what you do when you have no procedure, so filing it teaches the opposite of one.
Re-solving the same kind of task rehearses the skill (activation and success count go up); unused skills
fade like any other memory.

A **lesson** is the other half: a tool call that was really attempted and really failed. Without it the
model repeats the same wrong move every time the task comes round — it once sent a shell command to the
AppleScript tool three turns running, then told the user it was incapable of opening an app it can open.
Both live in procedural memory and both come back through :func:`skill_hints`; ``meta["failed"]`` tells
them apart, and the prompt shows lessons as things to avoid.
"""

from __future__ import annotations

import json
import re
from typing import Any

from mastisk.llm.base import ToolCall
from mastisk.memory import Brain, Kind, Recall

_SKIP_TOOLS = {"remember", "recall", "forget"}

# Asking is the absence of a procedure, so it cannot be a step in one. It is already excluded from
# lessons for the mirror reason: nobody answering is not evidence that asking was wrong.
_NOT_A_SKILL_STEP = {"ask_user"}

# First person plus a verb of failure. Deliberately narrow — "I don't recommend sudo here" and "you
# can't use that flag" are ordinary answers and must not read as giving up.
_FAILED = (r"i(?:\s+|'m\s+|\u2019m\s+)"
           r"(?:do\s+not|don'?t|cannot|can'?t|could\s+not|couldn'?t|was\s+not\s+able|wasn'?t\s+able|"
           r"am\s+not\s+able|not\s+able|am\s+unable|was\s+unable|unable|failed)")
_GAVE_UP = re.compile(
    rf"\b{_FAILED}\s*(?:to\s+)?"
    r"(?:know|find|confirm|determine|complete|do|get|retrieve|access|open|run|answer|help|tell|have)\b"
    r"|\bno (?:results|answer|information|matches)\b"
    r"|\b(?:could not|unable to) (?:find|confirm|determine|complete|answer)\b", re.I)


def gave_up(answer: str) -> bool:
    """True when the answer itself says the task was not done.

    The one signal available locally that separates "the tools ran" from "the thing got done". The
    asymmetry runs the other way from most checks here: a false positive costs one skill that will
    be learned again next time it is used, a false negative is a wrong procedure remembered as the
    right one. So this errs towards not filing.
    """
    stripped = answer.strip()
    return not stripped or stripped == "(no answer)" or bool(_GAVE_UP.search(answer))


# Deliberately exempt: when the task *was* to print something, echoing it is the whole job, and
# `echo mastisk-ok` is a correct skill for "print a test message in the terminal". Without this the
# rule below throws away the one case where a bare echo is the right answer.
_ASKED_TO_PRINT = re.compile(r"\b(?:print|echo|say|display|output)\b", re.I)


def _taught_nothing(call: ToolCall, output: str, task: str) -> bool:
    """A step whose whole output was already inside the command that ran it.

    `echo "2 + 2"` exits 0 and prints `2 + 2`. Nothing was computed and nothing discovered — the
    answer came from the model while the step took the credit. Filed as a skill it teaches that
    arithmetic is done by echoing the question back, which is what "What is 2 plus 2?" became in
    procedural memory.

    Narrow on purpose. It is shell-only, it ignores a silent command (`open -a Safari` says nothing
    and works), and it steps aside when printing is what was asked for.
    """
    if call.name != "shell" or _ASKED_TO_PRINT.search(task):
        return False
    body = "\n".join(ln for ln in output.splitlines() if not ln.startswith("exit_code=")).strip()
    if not body or body == "(no output)":
        return False  # silence is normal and often correct: `open -a Safari` says nothing and works
    return body in str(call.arguments.get("command", ""))


def _collapse_repeats(steps: list[tuple[ToolCall, str]]) -> list[tuple[ToolCall, str]]:
    """The model stutters — `system_info{"topic": "cpu"}` twice in a row. The skill should not
    teach the stutter."""
    out: list[tuple[ToolCall, str]] = []
    for call, text in steps:
        if out and out[-1][0].name == call.name and out[-1][0].arguments == call.arguments:
            continue
        out.append((call, text))
    return out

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


def learn_skill(brain: Brain, task: str, calls: list[ToolCall], results_ok: list[bool],
                outputs: list[str], answer: str) -> tuple[str, str] | None:
    """File the steps as a repeatable procedure, if the task actually got done."""
    if gave_up(answer):
        return None
    if not all(results_ok):
        return None  # a turn that had to recover is a lesson, not yet a procedure
    steps = [(c, out) for c, out in zip(calls, outputs, strict=True)
             if c.name not in _SKIP_TOOLS and c.name not in _NOT_A_SKILL_STEP
             and not _taught_nothing(c, out, task)]
    steps = _collapse_repeats(steps)
    if not steps or len(steps) > 8:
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
