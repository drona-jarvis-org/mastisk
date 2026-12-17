"""What the user can see while a turn runs.

The step between the question and the tool call used to be invisible, and the command that actually
ran on the machine was printed truncated to 120 characters — which cuts the end off every pipeline,
and the end of a pipeline is where the damage would be.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM

from mastisk.agent import Agent
from mastisk.cli import _call_text, _event_printer, console
from mastisk.llm.base import LLMResponse, extract_thinking, strip_thinking
from mastisk.tools import build_registry


def make_agent(cfg, brain, script):
    llm = FakeLLM(script)
    return Agent(cfg, brain, llm, build_registry(include_web=False, include_mac=False),
                 confirm=lambda *a: True), llm


# ------------------------------------------------------------------- the model's own reasoning
def test_thinking_is_kept_not_only_stripped():
    """`strip_thinking` was right to take it out of the answer — it is not an answer. Taking it out
    and throwing it away are different things."""
    text = "<think>uname is the right call here.</think>It is Darwin."
    assert strip_thinking(text) == "It is Darwin."
    assert extract_thinking(text) == "uname is the right call here."


def test_half_a_thought_is_not_shown():
    """An unterminated block means the output was cut off mid-thought, and half a thought presented
    as a whole one is worse than none."""
    assert extract_thinking("<think>I should probably") == ""


def test_several_thoughts_are_all_kept():
    assert extract_thinking("<think>one</think>x<think>two</think>") == "one\ntwo"


def test_the_agent_reports_what_it_said_to_itself(cfg, brain):
    seen: list[str] = []
    agent, _ = make_agent(cfg, brain, [
        LLMResponse(content="It is Darwin.", thinking="The kernel name comes from uname.")])
    agent.on_event = lambda kind, data: seen.append(kind) if kind == "thinking" else None
    agent.run("what kernel is this")
    assert seen == ["thinking"]


def test_no_thinking_no_event(cfg, brain):
    """Thinking is off by default, so the common case must stay silent rather than print "(none)"."""
    seen: list[str] = []
    agent, _ = make_agent(cfg, brain, ["It is Darwin."])
    agent.on_event = lambda kind, data: seen.append(kind)
    agent.run("what kernel is this")
    assert "thinking" not in seen


# ------------------------------------------------------------------- the command that actually ran
def test_a_shell_command_is_never_truncated():
    long = "du -sh /Users/x/* | sort -h | tail -20 | awk '{print $2}' | xargs -I{} echo {}"
    assert _call_text("shell", {"command": long}, full=False) == long
    assert _call_text("shell", {"command": long}, full=True) == long


def test_a_script_is_shown_whole_only_when_asked(cfg, brain):
    script = "tell application \"Finder\"\n" + "  -- padding\n" * 60 + "end tell"
    assert _call_text("applescript", {"script": script}, full=True) == script
    assert len(_call_text("applescript", {"script": script}, full=False)) <= 200


# ------------------------------------------------------------------- what reaches the screen
def render(kind: str, data: dict, *, verbose: bool) -> str:
    with console.capture() as cap:
        _event_printer(verbose)(kind, data)
    return cap.get()


def test_a_refused_step_is_never_silent():
    """Without this the answer that follows reads as though it simply chose not to bother."""
    out = render("tool_end", {"name": "shell", "ok": False, "output": "", "decision": "declined"},
                 verbose=False)
    assert "declined" in out


def test_quiet_mode_stays_quiet_about_ordinary_output():
    out = render("tool_end", {"name": "shell", "ok": True, "output": "Darwin", "decision": "allow",
                              "ms": 12.0}, verbose=False)
    assert out.strip() == ""


@pytest.mark.parametrize("kind,data,expected", [
    ("thinking", {"text": "uname will do it"}, "uname"),
    ("corrected", {"retracted": 2}, "retracted 2"),
    ("ungrounded_claim", {"answer": "The build is 24B83.", "why": "no memory, no tool"}, "nothing to go on"),
    ("tool_end", {"name": "shell", "ok": True, "output": "Darwin", "decision": "allow", "ms": 12.0}, "12 ms"),
])
def test_verbose_shows_every_stage(kind, data, expected):
    assert expected in render(kind, data, verbose=True)


def test_a_long_output_is_shown_far_enough_to_be_useful():
    """Six lines was the old limit, which cut off `ls -la` on any real directory."""
    out = render("tool_end", {"name": "shell", "ok": True, "output": "\n".join(f"line{i}" for i in range(30)),
                              "decision": "allow", "ms": 1.0}, verbose=True)
    assert "line29" in out
