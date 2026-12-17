"""Learning from failure and from the web.

Mastisk already learned what worked and what it was told. These cover the two gaps that let it tell the
user "I'm unable to open applications" while holding a working `open` tool: it never recorded that its
*own* last attempt failed, and it had no way to look up what it did not know.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, tool_call

from mastisk.agent import Agent
from mastisk.agent.prompts import format_skills
from mastisk.agent.skills import skill_hints, split_hints
from mastisk.memory import Kind
from mastisk.tools import ToolContext, build_registry
from mastisk.tools.learning import RESEARCH


def make_agent(cfg, brain, script, confirm=None):
    reg = build_registry(include_web=False, include_mac=False)
    llm = FakeLLM(script)
    return Agent(cfg, brain, llm, reg, confirm=confirm or (lambda *a: True)), llm


# ------------------------------------------------------------------------------------ lessons
def test_a_failed_tool_call_is_remembered_as_a_lesson(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="definitely-not-a-command"),
                                       "That command does not exist."])
    res = agent.run("open chrome")
    assert res.steps[0].result.ok is False
    assert res.lessons == ["shell"]
    lessons = [m for m in brain.memories() if m.meta.get("failed")]
    assert len(lessons) == 1
    assert lessons[0].kind == Kind.PROCEDURAL
    assert "definitely-not-a-command" in lessons[0].content
    assert lessons[0].meta["tool"] == "shell"


def test_a_declined_tool_call_is_not_a_lesson(cfg, brain):
    """The user saying no is their choice, not proof the approach is wrong. Asking again is correct."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="rm -rf /tmp/whatever"), "You said no."],
                          confirm=lambda *a: False)
    res = agent.run("delete that folder")
    assert res.steps[0].result.ok is False
    assert res.lessons == []
    assert not [m for m in brain.memories() if m.meta.get("failed")]


def test_a_failed_search_is_not_a_lesson(cfg, brain):
    """An empty web today is not evidence that searching is the wrong move tomorrow."""
    reg = build_registry(include_web=True, include_mac=False)
    cfg.web.enabled = False  # every network tool now fails, for an environmental reason
    llm = FakeLLM([tool_call("web_search", query="anything"), "The web is off."])
    agent = Agent(cfg, brain, llm, reg, confirm=lambda *a: True)
    res = agent.run("look something up")
    assert res.steps[0].result.ok is False
    assert res.lessons == []
    assert not [m for m in brain.memories() if m.meta.get("failed")]


def test_a_successful_turn_leaves_no_lesson(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="echo fine"), "It printed fine."])
    res = agent.run("print fine")
    assert res.lessons == []
    assert res.learned_skill == "new"


def test_a_repeated_failure_strengthens_the_lesson(cfg, brain):
    for _ in range(2):
        agent, _ = make_agent(cfg, brain, [tool_call("shell", command="definitely-not-a-command"), "No."])
        agent.run("open chrome")
    lessons = [m for m in brain.memories() if m.meta.get("failed")]
    assert len(lessons) == 1  # rehearsed, not duplicated
    assert lessons[0].meta["failures"] == 2
    assert lessons[0].importance <= 0.45  # a lesson never outranks a skill that works


def test_the_lesson_comes_back_as_a_warning_on_a_similar_task(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="definitely-not-a-command"), "No."])
    agent.run("open chrome")
    hints = skill_hints(brain, "open chrome", min_similarity=0.2)
    worked, avoid = split_hints(hints)
    assert avoid, "the failed attempt should be offered back on the same task"
    block = format_skills(hints)
    assert "FAILED" in block and "do not repeat" in block
    assert "definitely-not-a-command" in block


# ------------------------------------------------------------------------------------ research
@pytest.fixture
def ctx(cfg, brain):
    cfg.web.enabled = True
    return ToolContext(cfg=cfg, brain=brain, session_id="t", confirm=lambda *a: True,
                       llm=FakeLLM(["Run `open -a 'Google Chrome'` in Terminal."]))


def _no_results(question, ctx, n):
    return ""


def _results(question, ctx, n):
    return "- How to open an app on macOS: use the open command with -a."


def test_research_distills_the_web_and_keeps_what_it_learned(ctx, monkeypatch):
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    res = RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx)
    assert res.ok
    assert "open -a 'Google Chrome'" in res.output
    assert res.meta["action"] == "new"
    saved = [m for m in ctx.brain.memories() if "how-to" in m.tags]
    assert len(saved) == 1
    assert saved[0].kind == Kind.SEMANTIC
    assert "open -a" in saved[0].content
    # the web is often wrong (it once offered `lsall`): a lead, never fact, until something runs it
    assert "unverified" in saved[0].tags
    assert saved[0].meta["verified"] is False
    assert "UNVERIFIED" in saved[0].content


def test_what_research_learns_is_recalled_without_searching_again(ctx, monkeypatch):
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx)
    hit = ctx.brain.recall("how do I open an app from the terminal", k=3)
    assert any("open -a" in r.memory.content for r in hit.items)


def test_research_refuses_rather_than_inventing_an_answer(ctx, monkeypatch):
    """The distiller says UNKNOWN when the results do not answer it; that must not be stored as fact."""
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    ctx.llm = FakeLLM(["UNKNOWN"])
    res = RESEARCH.handler({"question": "something nobody has written about"}, ctx)
    assert res.ok is False
    assert not [m for m in ctx.brain.memories() if "how-to" in m.tags]


def test_research_reports_an_empty_web_rather_than_guessing(ctx, monkeypatch):
    monkeypatch.setattr("mastisk.tools.learning._search", _no_results)
    assert RESEARCH.handler({"question": "anything"}, ctx).ok is False


def test_research_is_off_when_the_web_is_off(ctx):
    ctx.cfg.web.enabled = False
    res = RESEARCH.handler({"question": "anything"}, ctx)
    assert res.ok is False and "disabled" in res.output


def test_an_unverified_web_answer_is_outranked_by_a_skill_that_worked(cfg, brain, ctx, monkeypatch):
    """Both answer 'how do I open an app'. The one that has actually run must win."""
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx)
    web = next(m for m in ctx.brain.memories() if "unverified" in m.tags)

    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="echo opened"), "Opened it."])
    agent.run("open an app from the terminal on macOS")
    skill = next(m for m in brain.memories() if m.kind == Kind.PROCEDURAL and not m.meta.get("failed"))
    assert skill.importance > web.importance


def test_research_taints_the_session_so_actions_still_need_a_yes():
    """Web text must never teach a command and then have it run unattended."""
    assert RESEARCH.taints is True


# ------------------------------------------------------------------------- misrouted tool calls
@pytest.mark.parametrize("script,expected_tool", [
    ("open -a 'Google Chrome'", "open"),
    ("sw_vers", "system_info"),
    ("pbpaste", "clipboard_get"),
    ("ls -la ~/Documents", "shell"),
])
def test_a_shell_command_sent_to_applescript_names_the_right_tool(script, expected_tool):
    """osascript answers this with '6:9: syntax error', which taught the model nothing."""
    from mastisk.tools.mac import APPLESCRIPT

    err = APPLESCRIPT.check({"script": script})
    assert err and f"`{expected_tool}` tool" in err


@pytest.mark.parametrize("script", [
    'tell application "Music" to pause',
    "set volume output volume 30",
    'display dialog "hi"',
    'tell application "System Events" to get name of first process',
])
def test_real_applescript_is_left_alone(script):
    from mastisk.tools.mac import APPLESCRIPT

    assert APPLESCRIPT.check({"script": script}) is None


def test_a_misrouted_call_fails_before_the_user_is_asked_to_approve_it(cfg, brain):
    """The guard runs ahead of the safety gate: no prompt for a call that cannot work anyway."""
    reg = build_registry(include_web=False, include_mac=True)
    asked: list[str] = []
    llm = FakeLLM([tool_call("applescript", script="open -a 'Google Chrome'"), "I used the open tool."])
    agent = Agent(cfg, brain, llm, reg, confirm=lambda tool, *a: asked.append(tool) or True)
    res = agent.run("open chrome")
    assert asked == [], "a call that cannot work must not cost the user a confirmation"
    assert res.steps[0].result.ok is False
    assert "`open` tool" in res.steps[0].result.output


def test_a_misrouted_call_is_learned_as_a_lesson(cfg, brain):
    """Unlike a decline, this is a real failure — so next time it is shown as a move to avoid."""
    reg = build_registry(include_web=False, include_mac=True)
    llm = FakeLLM([tool_call("applescript", script="open -a 'Google Chrome'"), "Used open instead."])
    res = Agent(cfg, brain, llm, reg, confirm=lambda *a: True).run("open chrome")
    assert res.lessons == ["applescript"]
    lesson = next(m for m in brain.memories() if m.meta.get("failed"))
    assert lesson.meta["tool"] == "applescript"
    assert "FAILED" in format_skills(skill_hints(brain, "open chrome", min_similarity=0.2))


# ------------------------------------------------------------------------- flaky search
def test_an_empty_search_is_retried_before_being_believed(ctx, monkeypatch):
    """DuckDuckGo rate-limits intermittently: the same query came back empty, then worked seconds later.

    Believing the first miss is what sent the model off inventing a git flag that does not exist.
    """
    import mastisk.tools.learning as learning

    calls: list[str] = []

    class FlakyDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=None):
            calls.append(query)
            if len(calls) == 1:
                return []  # rate-limited
            return [{"title": "How to find the largest blobs", "href": "https://example.com",
                     "body": "use git rev-list --objects --all with cat-file --batch-check"}]

    monkeypatch.setattr(learning, "time", type("T", (), {"sleep": staticmethod(lambda s: None)}))
    monkeypatch.setitem(__import__("sys").modules, "ddgs", type("M", (), {"DDGS": FlakyDDGS}))

    out = learning._search("git largest blobs", ctx, 3)
    assert len(calls) == 2, "the first empty result must not be taken as fact"
    assert "rev-list" in out


def test_a_genuinely_empty_web_is_still_reported_as_empty(ctx, monkeypatch):
    import mastisk.tools.learning as learning

    calls: list[str] = []

    class EmptyDDGS:
        def __init__(self, timeout=None):
            pass

        def text(self, query, max_results=None):
            calls.append(query)
            return []

    monkeypatch.setattr(learning, "time", type("T", (), {"sleep": staticmethod(lambda s: None)}))
    monkeypatch.setitem(__import__("sys").modules, "ddgs", type("M", (), {"DDGS": EmptyDDGS}))

    assert learning._search("nothing at all", ctx, 3) == ""
    assert len(calls) == 2, "retried once, then believed"
