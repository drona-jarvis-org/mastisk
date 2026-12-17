"""Telling it that it was wrong.

Asked for a battery cycle count it answered "1,380". The real figure was 295, and the tool it had
called — `pmset -g batt` — cannot report a cycle count under any flag. Told that was wrong, the
model's instinct is to apologise and reword the same invention: nothing about being contradicted
changes where the answer is coming from, and "that's wrong" is short enough to route like small
talk, straight back to the fast model with no tools at all.

So a correction is not treated as another message. It retracts what the contradicted turn wrote
into memory, forces the turn off the no-tool path, and says plainly that the next answer has to come
from a tool rather than from the same empty hand.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, judged, tool_call

from mastisk.agent import Agent
from mastisk.agent.loop import is_correction
from mastisk.memory import Kind
from mastisk.tools import build_registry


def make_agent(cfg, brain, script):
    llm = FakeLLM(script)
    return Agent(cfg, brain, llm, build_registry(include_web=False, include_mac=False),
                 confirm=lambda *a: True), llm


@pytest.mark.parametrize("msg", [
    "that's wrong", "thats wrong", "that is wrong", "its wrong", "it's wrong",
    "no, that's not right", "this is incorrect", "you are wrong", "you're wrong",
    "you made that up", "that answer is false", "wrong answer", "that's completely wrong",
    "that is not what I asked", "you hallucinated that",
])
def test_these_are_corrections(msg):
    assert is_correction(msg)


@pytest.mark.parametrize("msg", [
    "what is wrong with my disk?",          # a question about something being wrong
    "I ran the wrong command, sorry",       # the user was wrong, not the answer
    "that's right",                         # the opposite
    "is that correct?",                     # asking, not telling
    "show me the wrong permissions",
    "fix the incorrect timestamps in this file",
])
def test_these_are_not_corrections(msg):
    assert not is_correction(msg)


def test_a_correction_retracts_what_the_last_turn_stored(cfg, brain):
    """The episode is the loud half. "Outcome: the cycle count is 1,380" is filed as something that
    happened, so on the retry it comes back as a memory to stay consistent with — and the correction
    ends up arguing with the model's own notes."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="uname"), "It is Darwin.", judged(),
        tool_call("shell", command="uname -v"), "It is actually XNU.", judged()])
    agent.run("what kernel is this")
    wrong = [m.id for m in brain.memories(kind=Kind.EPISODIC)]
    assert len(wrong) == 1

    agent.run("that's wrong")
    assert wrong[0] not in [m.id for m in brain.memories(kind=Kind.EPISODIC)], \
        "the contradicted episode must not survive to be recalled on the retry"


def test_a_correction_forces_a_tool_and_says_why(cfg, brain):
    """Bare "that's wrong" routes like small talk — to the fast model with no tools, which is the
    exact path that produced the wrong answer."""
    agent, llm = make_agent(cfg, brain, [
        tool_call("shell", command="uname"), "It is Darwin.", judged(),
        tool_call("shell", command="uname -v"), "It is actually XNU.", judged()])
    agent.run("what kernel is this")
    res = agent.run("that is wrong")
    assert res.decision.fast_answer is False
    assert "research" in res.tools_offered, "the escape hatch has to be on the table"
    sent = "\n".join(str(m.get("content", "")) for c in llm.calls for m in c["messages"])
    assert "told you your last answer was wrong" in sent
    assert res.steps, "it must go and look rather than reword"


def test_the_first_message_is_never_a_correction(cfg, brain):
    """With no previous answer there is nothing to be wrong. Without this guard, "you are wrong
    about needing sudo here" — a remark inside a first question — retracts memories from a turn that
    never happened."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"), "It is Darwin.", judged()])
    res = agent.run("you are wrong that this needs sudo — what kernel is this?")
    assert res.learned_skill == "new", "the turn must behave completely normally"


def test_a_rehearsed_skill_survives_a_correction(cfg, brain):
    """Only a skill this turn created is taken back. "rehearsed" means an older skill matched and had
    its count bumped; deleting that would throw away a procedure that has worked for weeks because
    one answer built on it happened to be wrong."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="uname"), "It is Darwin.", judged(),
        tool_call("shell", command="uname"), "It is Darwin.", judged(),
        tool_call("shell", command="uname -v"), "It is actually XNU.", judged()])
    agent.run("what kernel is this")
    skill = next(m.id for m in brain.memories(kind=Kind.PROCEDURAL) if not m.meta.get("failed"))
    assert agent.run("what kernel is this").learned_skill == "rehearsed"

    agent.run("that's wrong")
    assert skill in [m.id for m in brain.memories(kind=Kind.PROCEDURAL)]
