"""Guessing is not knowing.

The model has no "I do not know" state. Asked what `git ls-files --topological-order` does — a flag it
had invented minutes earlier, which does not exist — it wrote a confident paragraph explaining it.
Asked what the `uv` package manager is, it answered "pip". Asked for the newest macOS it searched,
found Tahoe 26, and still led with "as of my knowledge cutoff ... macOS Sequoia", leaving the correct
retrieved answer as a footnote.

Nothing in a transformer measures whether it knows, so these cover the two symptoms that *are*
detectable: a self-declared staleness hedge, and a claim about a command or version with no memory
behind it and no tool call to check.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, tool_call

from mastisk.agent import Agent
from mastisk.agent.loop import asserts_tech_fact, claims_stale_knowledge
from mastisk.memory import Kind
from mastisk.tools import build_registry


def make_agent(cfg, brain, script, web=True):
    reg = build_registry(include_web=web, include_mac=True)
    llm = FakeLLM(script)
    return Agent(cfg, brain, llm, reg, confirm=lambda *a: True), llm


# --------------------------------------------------------------------------- detectors
@pytest.mark.parametrize("answer", [
    "The latest version of macOS as of my knowledge cutoff (December 2026) is macOS Sequoia.",
    "As of my last update, the newest release is 14.7.",
    "Based on my training data cutoff, Sonoma is current.",
])
def test_a_staleness_hedge_is_recognised(answer):
    assert claims_stale_knowledge(answer)


@pytest.mark.parametrize("answer", [
    "The uv python pin command is used to pin a Python package version in your dependencies.",
    "The --topological-order flag sorts the files by dependency order.",
    "macOS Sequoia (15.0) was released in September 2024.",
    "This is version 26 of the operating system.",
])
def test_a_claim_about_a_command_or_version_is_recognised(answer):
    assert asserts_tech_fact(answer)


@pytest.mark.parametrize("answer", [
    "The result of 9 times 9 is 81.",            # reasoning it may legitimately do
    "Your Mac has 10 GB of free space.",         # grounded in a tool result
    "There are 42 files in that directory.",
    "Hello! How can I help?",
    "I do not know — shall I look it up?",
])
def test_an_ordinary_answer_is_left_alone(answer):
    assert not claims_stale_knowledge(answer) and not asserts_tech_fact(answer)


# --------------------------------------------------------------------------- behaviour
def test_a_guess_about_a_command_is_pushed_back_to_research(cfg, brain):
    """Memory is empty, no tool ran: the answer is a guess and must not ship as fact."""
    agent, llm = make_agent(cfg, brain, [
        "The uv python pin command pins a Python package version in your dependencies.",  # the guess
        tool_call("research", question="what does uv python pin do"),
        "It writes the chosen Python version to a .python-version file.",
    ])
    res = agent.run("what does uv python pin do?")
    assert [s.call.name for s in res.steps] == ["research"], "it must look it up, not guess"
    assert "python-version" in res.answer


def test_a_staleness_hedge_is_pushed_back_even_with_memory(cfg, brain):
    """The hedge alone is enough — the model is telling us its answer may be wrong."""
    brain.remember("macOS release names and versions", Kind.SEMANTIC, importance=0.9)
    agent, llm = make_agent(cfg, brain, [
        "As of my knowledge cutoff, the latest macOS is Sequoia 15.0.",
        tool_call("web_search", query="latest macOS version"),
        "The latest macOS is Tahoe, version 26.",
    ])
    res = agent.run("what is the newest macOS?")
    assert [s.call.name for s in res.steps] == ["web_search"]
    assert "Tahoe" in res.answer and "knowledge cutoff" not in res.answer


def test_a_grounded_answer_is_not_disturbed(cfg, brain):
    """With a real memory behind it, a command claim is knowledge, not a guess."""
    brain.remember("macOS how-to — show battery percentage: `pmset -g batt`",
                   Kind.SEMANTIC, importance=0.9, tags=["how-to"])
    agent, llm = make_agent(cfg, brain, ["The pmset -g batt command shows the battery percentage."])
    res = agent.run("macOS how-to — show battery percentage: `pmset -g batt`")
    assert res.steps == [], "a grounded answer needs no tool call"
    assert "pmset" in res.answer


def test_the_pushback_fires_only_once(cfg, brain):
    """A model that keeps hedging is not looped on: one round trip, then its answer stands."""
    agent, llm = make_agent(cfg, brain, [
        "As of my knowledge cutoff, it is version 1.0.",
        "As of my knowledge cutoff, it is still version 1.0.",
    ])
    res = agent.run("what version is it?")
    assert "version 1.0" in res.answer, "the second answer is accepted rather than looping"


def test_web_results_are_declared_to_outrank_training(cfg, brain, monkeypatch):
    """Retrieval is useless if what it returns loses to the weights, which is what happened."""
    class FakeDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=None):
            return [{"title": "macOS Tahoe", "href": "https://example.com",
                     "body": "macOS Tahoe (version 26) is the current release."}]

    monkeypatch.setitem(__import__("sys").modules, "ddgs", type("M", (), {"DDGS": FakeDDGS}))
    cfg.web.enabled = True  # the shared fixture turns it off; this test is about a real web result
    agent, llm = make_agent(cfg, brain, [
        tool_call("web_search", query="latest macOS"),
        "The latest macOS is Tahoe 26.",
    ])
    agent.run("what is the latest macOS?")
    nudges = [m for c in llm.calls for m in c["messages"]
              if m.get("role") == "user" and "came from the web just now" in str(m.get("content", ""))]
    assert nudges, "the model must be told the results outrank what it remembers"


# ------------------------------------------------------- grounding is not similarity
def test_an_episode_of_another_question_is_not_grounding(cfg, brain):
    """The failure this guard was supposed to stop, which it caused instead.

    Asked what `uv tool dir` does, recall returned two episodes of an earlier `uv python pin`
    conversation at 2.10 and 2.09 — over the threshold — so the loop concluded it knew and let a
    fabricated answer through with no tool call. The mistake compounds: every question researched
    leaves episodes that later look like grounding for the next question nearby.
    """
    brain.remember("User asked: what does the command 'uv python pin' do? Actions: answered",
                   Kind.EPISODIC, importance=0.9)
    brain.remember("macOS how-to — `uv python pin` writes a .python-version file",
                   Kind.SEMANTIC, importance=0.9, tags=["how-to"])
    agent, _ = make_agent(cfg, brain, [
        "The uv tool dir command lists all the tools installed in your project directory.",
        tool_call("research", question="what does uv tool dir do"),
        "It shows the path to the uv tools directory.",
    ])
    res = agent.run("what does the command 'uv tool dir' do?")
    assert [s.call.name for s in res.steps] == ["research"], "a neighbouring memory is not knowledge"
    assert "path" in res.answer


def test_the_matching_fact_still_grounds_its_own_question(cfg, brain):
    """The other half: having actually learned something, it must not look it up again."""
    brain.remember("macOS how-to — `uv python pin` writes a .python-version file",
                   Kind.SEMANTIC, importance=0.9, tags=["how-to"])
    agent, _ = make_agent(cfg, brain, [
        "The uv python pin command writes a .python-version file.",
    ])
    res = agent.run("what does the command 'uv python pin' do?")
    assert res.steps == [], "what it has genuinely learned needs no second lookup"


def test_an_episode_alone_never_grounds_however_high_it_scores(cfg, brain):
    from mastisk.agent.loop import is_grounded

    class _M:
        def __init__(self, content, kind):
            self.content, self.kind = content, kind

    class _R:
        def __init__(self, content, kind, score):
            self.memory, self.score = _M(content, kind), score

    episode = [_R("User asked: what does uv tool dir do? Actions: answered", Kind.EPISODIC, 9.9)]
    assert not is_grounded(episode, "what does uv tool dir do?", 2.0)
