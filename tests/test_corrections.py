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
from conftest import FakeLaya, FakeLLM, judged, tool_call

from mastisk.agent import Agent
from mastisk.agent.decision import Decider, said_wrong
from mastisk.agent.router import Route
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
    assert said_wrong(msg)


@pytest.mark.parametrize("msg", [
    "what is wrong with my disk?",          # a question about something being wrong
    "I ran the wrong command, sorry",       # the user was wrong, not the answer
    "that's right",                         # the opposite
    "is that correct?",                     # asking, not telling
    "show me the wrong permissions",
    "fix the incorrect timestamps in this file",
])
def test_these_are_not_corrections(msg):
    assert not said_wrong(msg)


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


# ------------------------------------------------------- the half the words were never going to get
# `said_wrong` knows the spellings someone wrote down. Laya reads the sentence, so it reaches
# "nope not right" and "you are mistaken" without either being enumerated anywhere.
ROUTE = Route(tools=[], scores={}, keyword_hits=[], confident=False)


def make_decider(cfg, answers=None, p=None):
    if answers is None:
        answers = {"intent": {"choice": "task", "confidence": 0.8}, "difficulty": {"score": 1.2},
                   "needs_action": {"noul": 0.9}, "needs_web": {"noul": 0.1},
                   "primary_tool": {"choice": "system_info"}}
    if p is not None:
        answers = {**answers, "is_correction": {"noul": p}}
    laya = FakeLaya(answers)
    return Decider(cfg, build_registry(include_web=False, include_mac=False), laya_agent=laya), laya


def test_the_words_settle_it_without_waking_laya(cfg):
    """A phrasing the regex knows costs nothing — no forward pass is needed to confirm it."""
    d, laya = make_decider(cfg, p=0.01)
    corr = d.correction("that's wrong")
    assert corr.yes and corr.source == "words" and laya.calls == 0


def test_laya_catches_what_the_words_never_enumerated(cfg):
    d, _ = make_decider(cfg, p=0.77)
    assert not said_wrong("nope not right")          # the regex has no idea
    corr = d.correction("nope not right")
    assert corr.yes and corr.source == "laya" and corr.confidence == 0.77


def test_an_unconvinced_laya_retracts_nothing(cfg):
    """Below the line nothing happens, which is the right default: a false positive hard-deletes."""
    d, _ = make_decider(cfg, p=0.3)
    corr = d.correction("delete the wrong skills you filed")
    assert not corr.yes and corr.source == "laya"


def test_small_talk_is_never_a_correction_and_never_costs_a_pass(cfg):
    d, laya = make_decider(cfg, p=0.99)
    corr = d.correction("thanks")
    assert not corr.yes and corr.source == "small_talk" and laya.calls == 0


def test_a_turn_asks_laya_once(cfg):
    """The correction check runs before recall and `decide` after it. Both land on `ask_laya`, and
    a second forward pass for the same sentence would be pure waste."""
    d, laya = make_decider(cfg, p=0.1)
    d.correction("how much disk space is left")
    d.decide("how much disk space is left", ROUTE)
    assert laya.calls == 1


def test_a_different_question_is_not_served_the_last_answer(cfg):
    d, laya = make_decider(cfg, p=0.1)
    d.correction("how much disk space is left")
    d.correction("what kernel is this")
    assert laya.calls == 2


def test_no_laya_leaves_the_words_in_charge(cfg):
    """With the decision model off, the fast path is all there is — it must still work."""
    cfg.decision.enabled = False
    d = Decider(cfg, build_registry(include_web=False, include_mac=False))
    assert d.correction("that's wrong").yes
    assert not d.correction("nope not right").yes


def test_the_retraction_is_counted_before_the_list_is_emptied(cfg, brain):
    """`_retract_last_turn` clears `_last_stored`, so reading its length afterwards reported
    "retracted 0" on every correction there has ever been — true in the tests, which checked the
    brain, and wrong on screen, which is the only place the user ever sees it."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="uname"), "It is Darwin.", judged(),
        tool_call("shell", command="uname -v"), "It is actually XNU.", judged()])
    seen: list[dict] = []
    agent.on_event = lambda kind, data: seen.append(data) if kind == "corrected" else None

    agent.run("what kernel is this")
    before = {m.id for m in brain.memories()}
    agent.run("that's wrong")
    # Set difference, not a count: the retry files memories of its own, so the totals say nothing.
    gone = before - {m.id for m in brain.memories()}
    assert len(gone) == 2, "the episode and the skill learned from it should both go"
    assert seen and seen[0]["retracted"] == len(gone), f"said {seen and seen[0]} but {len(gone)} went"
    assert seen[0]["how"] == "words"
