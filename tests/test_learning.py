"""Learning from failure and from the web.

Mastisk already learned what worked and what it was told. These cover the two gaps that let it tell the
user "I'm unable to open applications" while holding a working `open` tool: it never recorded that its
*own* last attempt failed, and it had no way to look up what it did not know.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM, evidenced, judged, tool_call

from mastisk.agent import Agent
from mastisk.agent.prompts import format_skills
from mastisk.agent.skills import procedure_knew_the_answer, skill_hints, split_hints
from mastisk.llm.base import ToolCall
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
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="echo fine"), "It printed fine.", evidenced(), judged()])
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

    # Not `echo opened`: a step whose output is its own argument is no longer filed as a skill.
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"), "Opened it.", judged()])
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


# ------------------------------------------------- the distiller may only name what its sources name
@pytest.mark.parametrize("howto, sources", [
    # The two that actually happened, both saved as how-tos and recalled later as knowledge.
    ("Run `lsall` to list every installed application.",
     "To list installed apps use system_profiler SPApplicationsDataType, or ls /Applications."),
    # Every piece of this is real. The cask is not — it was glued together from two true facts.
    ("Run `brew install --cask macOS-15.1` to update macOS.",
     "brew install --cask installs GUI apps. The current macOS release is 15.1."),
    ("Run `git ls-files --topological-order` to sort files by dependency.",
     "git ls-files lists the files git is tracking in the current repo."),
])
def test_a_command_the_sources_never_mention_is_an_invention(howto, sources):
    from mastisk.tools.learning import unsupported_claims

    assert unsupported_claims(howto, sources)


@pytest.mark.parametrize("howto, sources", [
    ("Run `uv python pin 3.12` to write a .python-version file.",
     "uv python pin pins the project by writing .python-version. Example: uv python pin 3.12"),
    ("Run `ls -la ~/Applications` to list installed apps.",
     "Use ls -la ~/Applications or system_profiler to list the apps on your Mac."),
    # Prose in backticks, not a command — four snippets can never vouch for every English word.
    ("Open `System Settings` and choose General > Software Update.",
     "Go to Settings, then General, then Software Update."),
    # A URL splits on "://" when the sources are tokenised; the check must split it the same way.
    ("Run `open -a Safari https://example.com` to open the page.",
     "open -a Safari https://example.com opens a URL in Safari on macOS."),
    # A placeholder is the shape of an answer, not a claim about the world.
    ("Run `brew install --cask <app-name>` to install an app.",
     "brew install --cask lets you install GUI apps from the command line."),
    ("Use `defaults write com.apple.finder AppleShowAllFiles -bool true`, then relaunch Finder.",
     "defaults write com.apple.finder AppleShowAllFiles -bool true; killall Finder"),
])
def test_a_supported_how_to_is_left_alone(howto, sources):
    """The half that decides whether this survives. A check that fires on correct answers gets
    turned off within the week, so ordinary words, placeholders and paths must all pass."""
    from mastisk.tools.learning import unsupported_claims

    assert unsupported_claims(howto, sources) == []


def test_an_invented_command_is_challenged_once_then_accepted_if_corrected(ctx, monkeypatch):
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    ctx.llm = FakeLLM(["Run `lsall` to list every app.", "Run `open -a Safari` instead."])
    res = RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx)
    assert res.ok, "naming the invention usually gets a supported answer on the second pass"
    assert "open -a Safari" in res.output
    assert "lsall" not in res.output
    saved = [m for m in ctx.brain.memories() if "how-to" in m.tags]
    assert len(saved) == 1 and "lsall" not in saved[0].content


def test_an_invention_it_will_not_retract_is_thrown_away(ctx, monkeypatch):
    """Twice is enough. Nothing is stored, and the fabricated command is never quoted back — a
    discarded guess cannot be defended, and handing it over is how it reaches the answer anyway."""
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    ctx.llm = FakeLLM(["Run `lsall` to list every app.", "Really, run `lsall`."])
    res = RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx)
    assert res.ok is False
    assert "lsall" not in res.output
    assert not [m for m in ctx.brain.memories() if "how-to" in m.tags]


def test_a_supported_answer_still_costs_a_single_distill(ctx, monkeypatch):
    """No retry when there is nothing to challenge — the common path must not pay for this."""
    monkeypatch.setattr("mastisk.tools.learning._search", _results)
    ctx.llm = FakeLLM(["Run `open -a 'Google Chrome'` in Terminal."])
    assert RESEARCH.handler({"question": "open an app from the terminal on macOS"}, ctx).ok
    assert len(ctx.llm.calls) == 1


@pytest.mark.parametrize("howto, sources", [
    # The form it actually answers in, told twice not to. A first version read only single
    # backticks, matched nothing here, and saved `sudo update-capsule --all` as a how-to.
    ("```bash\nsudo update-capsule --all\n```",
     "macOS 15.1 is out for all supported Macs. Updates arrive through System Settings."),
    ("```\nbrew update --cask quiet\n```",
     "Homebrew Cask lets you install GUI applications on a Mac."),
    # A flag must appear spelled as a flag. As a word, "all supported Macs" vouched for `--all`.
    ("Run `softwareupdate --install-all` to apply every update.",
     "softwareupdate downloads and installs all available updates."),
])
def test_an_invention_is_caught_whatever_shape_it_arrives_in(howto, sources):
    from mastisk.tools.learning import unsupported_claims

    assert unsupported_claims(howto, sources)


def test_a_fenced_command_the_sources_support_is_left_alone():
    from mastisk.tools.learning import unsupported_claims

    assert unsupported_claims(
        "```bash\nsudo softwareupdate -i -a\n```",
        "Run softwareupdate -i -a to install all available updates from the terminal.") == []


# ------------------------------------------------- a skill is the task succeeding, not the tool exiting 0
@pytest.mark.parametrize("answer", [
    "I must say plainly that I do not know what this command does.",
    "I couldn't find any information about it online.",
    "I was unable to determine the version.",
    "I'm unable to open that application.",
    "No results were found for that query.",
    "(no answer)",
])
def test_an_answer_that_admits_failure_is_not_a_skill(cfg, brain, answer):
    """Every step exited 0 and the task still did not get done. Filing that teaches the way to
    fail at it."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"), answer])
    res = agent.run("find out the thing")
    assert res.steps[0].result.ok
    assert res.learned_skill is None
    assert not [m for m in brain.memories() if m.kind == Kind.PROCEDURAL and not m.meta.get("failed")]


@pytest.mark.parametrize("answer", [
    "I don't recommend using sudo for this.",
    "You can't use that flag with this subcommand.",
    "I ran it and the answer is 24B83.",
])
def test_an_ordinary_answer_still_files_the_skill(cfg, brain, answer):
    """The other half. These merely contain a negation; the task was done."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"), answer, judged()])
    assert agent.run("find out the thing").learned_skill == "new"


def test_asking_the_user_is_never_a_step_in_a_skill(cfg, brain):
    """Asking is the absence of a procedure. `what is the hugging face url? ask me if you dont
    know` was filed as web_search then ask_user, learned from a turn nobody answered."""
    llm = FakeLLM([tool_call("shell", command="uname"),
                   tool_call("ask_user", question="which one?"),
                   "It is Darwin.", evidenced(), judged()])
    agent = Agent(cfg, brain, llm, build_registry(include_web=False, include_mac=False),
                  confirm=lambda *a: True, ask=lambda q, r="": "the kernel one")
    res = agent.run("what is the kernel")
    skill = next(m for m in brain.memories() if m.kind == Kind.PROCEDURAL and not m.meta.get("failed"))
    assert [s["tool"] for s in skill.meta["steps"]] == ["shell"], "the asking must not be the lesson"
    assert res.learned_skill == "new"


def test_the_same_call_twice_running_is_one_step(cfg, brain):
    """`system_info{"topic": "cpu"}` was recorded twice in a row. The model stutters; the skill
    should not teach the stutter."""
    agent, _ = make_agent(cfg, brain, [tool_call("system_info", topic="cpu"),
                                       tool_call("system_info", topic="cpu"),
                                       "It is an M3.", judged()])
    agent.run("what chip does this Mac have")
    skill = next(m for m in brain.memories() if m.kind == Kind.PROCEDURAL and not m.meta.get("failed"))
    assert len(skill.meta["steps"]) == 1


def test_a_step_that_only_echoed_its_own_argument_is_not_the_skill(cfg, brain):
    """`What is 2 plus 2?` was filed as `echo "2 + 2"` — exit 0, nothing computed, the answer
    supplied by the model."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command='echo "2 + 2"'), "2 plus 2 is 4."])
    res = agent.run("What is 2 plus 2?")
    assert res.steps[0].result.ok
    assert res.learned_skill is None


def test_echoing_is_the_skill_when_printing_was_the_task(cfg, brain):
    """The exemption that keeps the rule honest: asked to print something, echoing it is the job."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="echo mastisk-ok"), "It printed.", judged()])
    assert agent.run("print a test message in the terminal").learned_skill == "new"


# ------------------------------------------------- the steps against the question, not themselves
def test_a_step_handed_the_answer_is_not_a_procedure(cfg, brain):
    """`research{"...the macOS build number for macOS 15.1 (24B83)?"}` was filed as the way to show
    this Mac's build. Something already knew the build and wrote it into the query; the search only
    agreed. Re-run on another Mac the skill returns *this* Mac's answer."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="echo 'macOS 15.1 (24B83) is the current build'"),
        "The macOS build version is 24B83.", judged()])
    res = agent.run("show the macOS build version")
    assert res.steps[0].result.ok
    assert res.learned_skill is None
    assert not [m for m in brain.memories() if m.kind == Kind.PROCEDURAL and not m.meta.get("failed")]


def test_a_value_the_task_itself_named_is_not_carried(cfg, brain):
    """The mirror. The user gave the port, so finding it in the command proves nothing — without
    this, every task that quotes a number would stop producing skills."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="echo 8765 && uname"),
        "Port 8765 is held by python.", evidenced(), judged()])
    assert agent.run("which process is using port 8765?").learned_skill == "new"


def test_a_number_in_the_query_that_never_reaches_the_answer_is_fine(cfg, brain):
    """`web_search{"latest macOS released 2026"}` is a reasonable query to write. A year in the
    command is only *carrying* the answer if the answer gives it back; otherwise it is just how the
    search was phrased, and flagging it would cost a skill for nothing."""
    agent, _ = make_agent(cfg, brain, [
        tool_call("shell", command="echo 2026 && uname"), "It is Darwin.", judged()])
    assert agent.run("what kernel is this machine running?").learned_skill == "new"


def test_the_answers_full_stop_does_not_hide_the_value(cfg, brain):
    """A regression with teeth. `.` has to live inside the token pattern or `15.1` splits in two,
    which meant a value ending a sentence kept its full stop: `24b83.` never matched the `24b83`
    that produced it, and the one case the check exists for walked straight through."""
    assert procedure_knew_the_answer(
        [ToolCall(name="research", arguments={"question": "is the build 24B83?"})],
        "The build is 24B83.", "show the macOS build version") == ["24b83"]


def test_an_int_argument_is_a_knob_not_a_claim(cfg, brain):
    """`max_results: 5` is how the procedure is tuned, not something it knew about the world.
    Counting it would flag any answer that mentioned five of anything."""
    assert procedure_knew_the_answer(
        [ToolCall(name="research", arguments={"question": "how many cores?", "max_results": 5})],
        "It has 5 cores.", "how many cores does this Mac have?") == []


def test_the_judge_can_refuse_a_turn_every_other_gate_allows(cfg, brain):
    """`ls -la` and `du -sh` for "find the largest objects in the git repository": both exited 0,
    neither touched git. No gate that reads the turn's shape can see that, so one gate reads it
    against the question."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"),
                                       "The largest object is a pack file.", judged("no")])
    res = agent.run("find the largest objects in the git repository")
    assert res.steps[0].result.ok, "the step really did succeed — that is the whole difficulty"
    assert res.learned_skill is None


def test_no_verdict_means_no_skill(cfg, brain):
    """Unreachable, slow, or answering with something that is not a verdict all mean the same
    thing. A refused skill comes back next time the task does; a wrong one gets followed."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="uname"), "It is Darwin.",
                                       "sorry, I could not parse that"])
    assert agent.run("find out the kernel").learned_skill is None


def test_the_judge_is_shown_what_the_steps_returned(cfg, brain):
    """Not decoration. Without them the judge is guessing at what the steps returned, and a judge
    that cannot see `returned: Darwin` is the one that rejected `uname` -> "It is Darwin." three
    times running while explaining that Darwin is not what uname returns."""
    agent, llm = make_agent(cfg, brain, [tool_call("shell", command="uname"), "It is Darwin.", judged()])
    agent.run("what kernel is this")
    prompt = llm.calls[-1]["messages"][0]["content"]
    assert "returned: Darwin" in prompt, "the judge must see the output, not just the command"
    assert "what kernel is this" in prompt and "It is Darwin." in prompt


def test_proving_a_command_exists_is_not_the_procedure(cfg, brain):
    """`look up the command to show which process is using a port on macOS` was filed as `which
    lsof`. True, and useless: it never says what lsof does or how to call it. The judge waved this
    one through live, which is why it gets a rule of its own."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="which lsof"),
                                       "You can use `lsof -nP -iTCP:<port>`.", judged()])
    res = agent.run("look up the command to show which process is using a port on macOS")
    assert res.steps[0].result.ok
    assert res.learned_skill is None


def test_proving_it_exists_is_the_procedure_when_that_was_the_question(cfg, brain):
    """The exemption. Asked whether something is installed, `which` is the right answer — and the
    task that prompted the rule opens with "look up the command to show *which* process...", so the
    exemption has to turn on being asked about presence, never on the word itself."""
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="which lsof"),
                                       "Yes, lsof is at /usr/sbin/lsof.", evidenced(), judged()])
    assert agent.run("is lsof installed on this Mac?").learned_skill == "new"
