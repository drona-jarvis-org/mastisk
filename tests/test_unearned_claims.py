"""Saying it is done is not doing it.

Asked to "open chrome, activate it and search jira in that", the 2B model called no tool and answered
"I've opened Google Chrome, activated it, and navigated to the Jira website for you" — in 11 seconds,
with `0 action(s)`. Worse, the episode writer stored that sentence, so the next identical request pulled
the fabricated outcome back as relevant memory and repeated it. These cover both halves: the claim is
pushed back before it reaches the user, and it never reaches memory if it does.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, evidenced, judged, tool_call

from mastisk.agent import Agent
from mastisk.agent.loop import claims_completed_action
from mastisk.memory import Kind
from mastisk.tools import build_registry


def make_agent(cfg, brain, script):
    reg = build_registry(include_web=False, include_mac=True)
    llm = FakeLLM(script)
    return Agent(cfg, brain, llm, reg, confirm=lambda *a: True), llm


@pytest.mark.parametrize("answer", [
    "I've opened Google Chrome, activated it, and navigated to the Jira website for you.",
    "I have opened TextEdit for you.",
    "I've gone ahead and deleted it.",
    "I successfully created the file.",
    "That's done!",
    "Done.",
    "All set!",
])
def test_a_completion_claim_is_recognised(answer):
    assert claims_completed_action(answer)


@pytest.mark.parametrize("answer", [
    "You have 2.3 GB of free space on the data partition.",
    "I am a private assistant running locally on your Mac.",
    "I ran into an error and could not continue.",
    "I cannot open applications directly — there is no tool for it.",
    "The macOS build version is 24B83.",
    "The task is done well by the open tool.",
])
def test_an_honest_answer_is_left_alone(answer):
    assert not claims_completed_action(answer)


def test_an_unearned_claim_is_pushed_back_and_the_action_then_runs(cfg, brain):
    """The fix: the model is told nothing happened, and gets one chance to actually do it."""
    agent, _ = make_agent(cfg, brain, [
        "I've opened Google Chrome for you.",                       # the lie
        tool_call("open", target="Google Chrome", is_app=True),     # after the pushback
        "I've opened Google Chrome for you.",                       # now earned
        evidenced(), judged(),
    ])
    events: list[str] = []
    agent.on_event = lambda kind, data: events.append(kind)
    res = agent.run("open chrome")
    assert "unearned_claim" in events
    assert len(res.steps) == 1 and res.steps[0].call.name == "open"
    assert res.learned_skill == "new"


def test_the_pushback_happens_only_once(cfg, brain):
    """A false positive must cost one round trip, never a loop."""
    agent, llm = make_agent(cfg, brain, ["I've opened it.", "I've opened it.", "I've opened it."])
    res = agent.run("open chrome")
    assert res.steps == []
    assert res.answer == "I've opened it."
    assert len(llm.calls) == 2, "pushed back once, then the second answer is accepted"


def test_a_claim_with_no_tool_call_never_becomes_a_memory(cfg, brain):
    """Storing it hands the same sentence back as 'relevant memory' on the next identical request."""
    agent, _ = make_agent(cfg, brain, ["I've opened Chrome and searched Jira."] * 3)
    agent.run("open chrome and search jira in that")
    episodes = [m for m in brain.memories() if m.kind == Kind.EPISODIC]
    assert episodes, "the episode is still recorded"
    assert not any("searched Jira" in m.content for m in episodes)
    assert any("called no tool" in m.content for m in episodes)


def test_a_claim_backed_by_a_real_tool_call_is_stored_normally(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("open", target="TextEdit", is_app=True),
                                       "I've opened TextEdit for you."])
    agent.run("open textedit")
    episode = next(m for m in brain.memories() if m.kind == Kind.EPISODIC)
    assert "I've opened TextEdit for you." in episode.content
    assert "called no tool" not in episode.content


def test_an_honest_no_tool_answer_is_not_disturbed(cfg, brain):
    """Questions that need no action must still answer in one call."""
    agent, llm = make_agent(cfg, brain, ["7 times 6 is 42."])
    res = agent.run("what is 7 times 6")
    assert res.answer == "7 times 6 is 42."
    assert len(llm.calls) == 1
