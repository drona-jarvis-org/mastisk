"""Asking the person.

Mastisk could act, look things up and remember. It could not say "I need something only you know".
Told to "open chrome and search jira in that" it opened Chrome, then — with no idea *which* Jira —
web-searched "jira atlassian net link" and returned a tutorial about Chrome extensions. These cover the
question round trip, the fact that an answer is kept so it is asked once, and that an unattended caller
gets a clean refusal instead of a hung turn.
"""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import pytest
from conftest import FakeLLM, evidenced, tool_call

from mastisk.agent import Agent
from mastisk.client import DaemonClient
from mastisk.daemon import Daemon, Session
from mastisk.memory import Kind
from mastisk.runtime import Runtime
from mastisk.server import load_token, make_handler
from mastisk.tools import ToolContext, build_registry
from mastisk.tools.base import no_one_to_ask
from mastisk.tools.interaction import ASK_USER


def _ctx(cfg, brain, ask):
    return ToolContext(cfg=cfg, brain=brain, session_id="t", confirm=lambda *a: True, ask=ask)


def test_the_answer_comes_back_and_is_kept(cfg, brain):
    asked: list[tuple[str, str]] = []

    def ask(question, reason=""):
        asked.append((question, reason))
        return "https://example.atlassian.net"

    res = ASK_USER.handler({"question": "Which Jira do you use?", "reason": "to open it"},
                           _ctx(cfg, brain, ask))
    assert res.ok and res.meta["answer"] == "https://example.atlassian.net"
    assert asked == [("Which Jira do you use?", "to open it")]
    kept = [m for m in brain.memories() if "from-user" in m.tags]
    assert len(kept) == 1
    assert "example.atlassian.net" in kept[0].content
    assert kept[0].kind == Kind.SEMANTIC
    assert kept[0].pinned, "what the user told us must not decay"


def test_asking_once_is_the_point(cfg, brain):
    """The stored answer is recalled, so the same need does not produce a second question."""
    ASK_USER.handler({"question": "Which Jira do you use?"},
                     _ctx(cfg, brain, lambda q, r="": "https://example.atlassian.net"))
    hit = brain.recall("which jira does the user use", k=3)
    assert any("example.atlassian.net" in r.memory.content for r in hit.items)


def test_remember_false_answers_without_storing(cfg, brain):
    res = ASK_USER.handler({"question": "Which file did you mean?", "remember": False},
                           _ctx(cfg, brain, lambda q, r="": "the second one"))
    assert res.ok and res.output.startswith("the second one")
    assert not [m for m in brain.memories() if "from-user" in m.tags]


def test_nobody_to_ask_fails_instead_of_guessing(cfg, brain):
    """An unattended API client has no terminal. The turn must not hang, and must not invent an answer."""
    res = ASK_USER.handler({"question": "Which Jira?"}, _ctx(cfg, brain, no_one_to_ask))
    assert res.ok is False
    assert res.meta["answered"] is False
    assert "do not guess" in res.output


def test_an_empty_answer_is_not_stored(cfg, brain):
    res = ASK_USER.handler({"question": "Which Jira?"}, _ctx(cfg, brain, lambda q, r="": "   "))
    assert res.ok is False
    assert not [m for m in brain.memories() if "from-user" in m.tags]


def test_the_agent_asks_rather_than_guessing(cfg, brain):
    """End to end through the agent: the question reaches the callback and the answer reaches the model."""
    reg = build_registry(include_web=False, include_mac=True)
    llm = FakeLLM([tool_call("ask_user", question="Which Jira do you use?"),
                   "Opening https://example.atlassian.net for you."])
    agent = Agent(cfg, brain, llm, reg, confirm=lambda *a: True,
                  ask=lambda q, r="": "https://example.atlassian.net")
    res = agent.run("open jira")
    assert res.steps[0].call.name == "ask_user"
    assert res.steps[0].result.ok
    assert "example.atlassian.net" in res.steps[0].result.output


def test_an_unanswered_question_is_not_a_lesson(cfg, brain):
    """Nobody at the keyboard is not evidence that asking was wrong — the opposite of what we want taught."""
    reg = build_registry(include_web=False, include_mac=True)
    llm = FakeLLM([tool_call("ask_user", question="Which Jira?"), "I need the URL from you."])
    agent = Agent(cfg, brain, llm, reg, confirm=lambda *a: True, ask=no_one_to_ask)
    res = agent.run("open jira")
    assert res.steps[0].result.ok is False
    assert res.lessons == []
    assert not [m for m in brain.memories() if m.meta.get("failed")]


# ------------------------------------------------------------------ not twice, and not deaf
def test_the_same_question_is_never_asked_twice(cfg, brain):
    """Answered once, the model asked the identical question again, and again, until ^C."""
    prompts: list[str] = []
    ctx = _ctx(cfg, brain, lambda q, r="": prompts.append(q) or "https://huggingface.co")

    first = ASK_USER.handler({"question": "What is the Hugging Face URL?"}, ctx)
    second = ASK_USER.handler({"question": "What is the Hugging Face URL?"}, ctx)

    assert first.ok and second.ok is False
    assert second.meta["repeat"] is True
    assert "already asked" in second.output and "huggingface.co" in second.output
    assert len(prompts) == 1, "the user must be prompted once, whatever the model does"


def test_a_repeat_is_matched_on_wording_not_bytes(cfg, brain):
    ctx = _ctx(cfg, brain, lambda q, r="": "https://huggingface.co")
    ASK_USER.handler({"question": "What is the Hugging Face URL?"}, ctx)
    again = ASK_USER.handler({"question": "  what is   the hugging face url  "}, ctx)
    assert again.meta.get("repeat") is True


def test_each_turn_starts_with_a_clean_slate(cfg, brain):
    """A question answered yesterday may be worth asking again; one answered this turn is not."""
    reg = build_registry(include_web=False, include_mac=True)
    prompts: list[str] = []
    llm = FakeLLM([tool_call("ask_user", question="Which one?"), "Thanks.", evidenced(),
                   tool_call("ask_user", question="Which one?"), "Thanks.", evidenced()])
    agent = Agent(cfg, brain, llm, reg, confirm=lambda *a: True,
                  ask=lambda q, r="": prompts.append(q) or "the first")
    agent.run("do the thing")
    agent.run("do the thing again")
    assert len(prompts) == 2


@pytest.mark.parametrize("reply", [
    "check on internet and learn",
    "look it up",
    "you find it out",
    "google it",
    "find out yourself",
])
def test_being_told_to_go_and_look_is_not_an_answer(cfg, brain, reply):
    """"check on internet and learn" is an instruction, not a URL. It must send it to research."""
    res = ASK_USER.handler({"question": "What is the Hugging Face URL?"}, _ctx(cfg, brain, lambda q, r="": reply))
    assert res.ok is True
    assert res.meta["redirect"] is True
    assert "research" in res.output and "Do not ask them again" in res.output
    assert not [m for m in brain.memories() if "from-user" in m.tags], "an instruction is not a fact"


def test_a_redirection_still_blocks_a_repeat(cfg, brain):
    ctx = _ctx(cfg, brain, lambda q, r="": "check on internet and learn")
    ASK_USER.handler({"question": "What is the Hugging Face URL?"}, ctx)
    again = ASK_USER.handler({"question": "What is the Hugging Face URL?"}, ctx)
    assert again.meta.get("repeat") is True


def test_an_unanswered_question_is_not_asked_again_either(cfg, brain):
    """The loop that forced a ^C: no answer was recorded, so the model could re-ask forever."""
    prompts: list[str] = []
    ctx = _ctx(cfg, brain, lambda q, r="": prompts.append(q) or "")

    first = ASK_USER.handler({"question": "What is the Hugging Face login URL?"}, ctx)
    second = ASK_USER.handler({"question": "What is the Hugging Face login URL?"}, ctx)

    assert first.ok is False and first.meta.get("repeat") is None
    assert second.meta["repeat"] is True
    assert "did not answer" in second.output
    assert len(prompts) == 1, "one prompt per question per turn, answered or not"


def test_a_real_answer_is_still_stored(cfg, brain):
    """The redirect check must not swallow ordinary answers that happen to mention finding things."""
    res = ASK_USER.handler({"question": "Where are your invoices?"},
                           _ctx(cfg, brain, lambda q, r="": "in the Documents folder"))
    assert res.ok and res.meta.get("redirect") is None
    assert [m for m in brain.memories() if "from-user" in m.tags]


# ------------------------------------------------------------------ the daemon round trip
def test_a_question_survives_the_process_boundary(cfg, brain):
    """The daemon has no terminal: the question has to reach whichever client asked, and come back."""
    s = Session("rid-ask")
    seen: list[dict] = []

    def client() -> None:
        ev = s.events.get(timeout=2.0)
        seen.append(ev)
        s.answer(ev["data"]["id"], "https://example.atlassian.net")

    t = threading.Thread(target=client, daemon=True)
    t.start()
    assert s.ask("Which Jira do you use?", "to open it") == "https://example.atlassian.net"
    t.join(timeout=2.0)
    assert seen[0]["kind"] == "ask"
    assert seen[0]["data"]["question"] == "Which Jira do you use?"
    assert seen[0]["data"]["reason"] == "to open it"


def test_an_unanswered_question_times_out_empty(cfg, brain):
    assert Session("rid-slow", confirm_timeout_s=0.1).ask("Which Jira?") == ""


def test_a_disconnected_client_releases_a_waiting_question(cfg, brain):
    s = Session("rid-gone", confirm_timeout_s=30.0)
    got: list[str] = []
    t = threading.Thread(target=lambda: got.append(s.ask("Which Jira?")), daemon=True)
    t.start()
    assert s.events.get(timeout=2.0)["kind"] == "ask"
    s.abandon()
    t.join(timeout=2.0)
    assert got == [""]


def test_ask_user_over_the_real_api(cfg, brain):
    """Full path: agent -> daemon -> HTTP -> client prompt -> HTTP -> agent."""
    cfg.ensure_dirs()
    reg = build_registry(include_web=False, include_mac=False)
    llm = FakeLLM([tool_call("ask_user", question="Which Jira do you use?"), "Got it."])
    rt = Runtime(cfg, brain, llm, reg, Agent(cfg, brain, llm, reg, confirm=lambda *a: False))
    daemon = Daemon(rt)
    token = load_token(cfg.home)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(daemon, token))
    httpd.daemon_threads = True
    cfg.daemon.port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        asked: list[str] = []
        payload = DaemonClient(cfg).ask(
            "open jira", answer=lambda q, r="": asked.append(q) or "https://example.atlassian.net")
        assert asked == ["Which Jira do you use?"]
        assert "example.atlassian.net" in payload["steps"][0]["output"]
    finally:
        httpd.shutdown()
        httpd.server_close()
