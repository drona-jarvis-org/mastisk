from __future__ import annotations

import pytest
from conftest import FakeLaya, FakeLLM, judged, tool_call

from mastisk.agent import Agent
from mastisk.agent.decision import Decider
from mastisk.agent.router import ToolRouter
from mastisk.llm.base import extract_json
from mastisk.memory import Kind
from mastisk.tools import build_registry


def make_agent(cfg, brain, script, confirm=None, laya=None, native=True):
    reg = build_registry(include_web=False, include_mac=False)
    llm = FakeLLM(script, native_tools=native)
    agent = Agent(cfg, brain, llm, reg, confirm=confirm or (lambda *a: False))
    if laya is not None:
        agent.decider = Decider(cfg, reg, laya_agent=laya)
    return agent, llm


def test_tool_loop_runs_command_and_learns(cfg, brain):
    agent, llm = make_agent(cfg, brain, [tool_call("shell", command="echo mastisk-ok"), "It printed mastisk-ok.", judged()])
    res = agent.run("print a test message in the terminal")
    assert res.steps[0].result.ok and "mastisk-ok" in res.steps[0].result.output
    assert res.answer == "It printed mastisk-ok."
    assert any(m.kind == Kind.EPISODIC for m in brain.memories())
    assert res.learned_skill == "new"
    # Same task again: the skill is offered as a hint and rehearsed.
    agent2, llm2 = make_agent(cfg, brain, [tool_call("shell", command="echo mastisk-ok"), "done", judged()])
    res2 = agent2.run("print a test message in the terminal")
    assert res2.skills and res2.learned_skill == "rehearsed"
    assert "Skills that solved similar tasks" in llm2.calls[0]["messages"][0]["content"]


def test_dangerous_command_denied_and_declined(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="sudo rm -rf /tmp/x"), "Blocked."])
    res = agent.run("clean up tmp with sudo")
    assert res.steps[0].result.meta["decision"] == "deny"
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="touch ~/x && rm ~/x"), "ok"])
    res = agent.run("make and delete a file")
    assert res.steps[0].result.meta["decision"] == "declined"
    assert res.learned_skill is None


def test_json_protocol_fallback(cfg, brain):
    script = [{"action": "tool", "tool": "shell", "args": {"command": "echo hi"}}, {"action": "answer", "answer": "hi!"}]
    agent, llm = make_agent(cfg, brain, script, native=False)
    res = agent.run("say hi via the shell")
    assert agent.tool_mode == "json"
    assert res.steps and res.answer == "hi!"


def test_loop_guard_and_step_limit(cfg, brain):
    cfg.agent.max_steps = 4
    agent, _ = make_agent(cfg, brain, [tool_call("shell", command="echo x")] * 4 + ["summary"])
    res = agent.run("loop forever")
    assert res.answer == "summary"
    assert "already ran exactly this" in res.steps[-1].result.output


def test_laya_fast_path_uses_small_model(cfg, brain):
    cfg.decision.enabled = True
    laya = FakeLaya({"intent": {"choice": "chat", "confidence": 0.9}, "difficulty": {"score": 0.6},
                     "needs_action": {"noul": 0.1}, "needs_web": {"noul": 0.05}, "primary_tool": {"choice": "recall"}})
    agent, llm = make_agent(cfg, brain, ["Paris."], laya=laya)
    res = agent.run("what is the capital of France")
    assert laya.calls == 1 and res.decision.source == "laya" and res.decision.fast_answer
    assert llm.calls[0]["model"] == cfg.llm.fast_model and llm.calls[0]["tools"] is None
    assert res.answer == "Paris."


def test_laya_task_routes_tools_to_main_model(cfg, brain):
    cfg.decision.enabled = True
    laya = FakeLaya({"intent": {"choice": "task", "confidence": 0.8}, "difficulty": {"score": 1.2},
                     "needs_action": {"noul": 0.9}, "needs_web": {"noul": 0.1},
                     "primary_tool": {"choice": "system_info"}})
    agent, llm = make_agent(cfg, brain, ["Battery is fine."], laya=laya)
    res = agent.run("how is my battery doing")
    names = [t["function"]["name"] for t in llm.calls[0]["tools"]]
    assert "system_info" in names and "shell" in names
    assert llm.calls[0]["model"] is None  # main model
    assert not res.decision.fast_answer


def test_laya_low_confidence_falls_back_to_router(cfg, brain):
    cfg.decision.enabled = True
    laya = FakeLaya({"intent": {"choice": "chat", "confidence": 0.2}, "difficulty": {"score": 0.5},
                     "needs_action": {"noul": 0.5}, "needs_web": {"noul": 0.5}, "primary_tool": {"choice": "shell"}})
    agent, _ = make_agent(cfg, brain, ["ok"], laya=laya)
    res = agent.run("hmm do the thing")
    assert res.decision.source == "router"


def test_small_talk_skips_laya(cfg, brain):
    cfg.decision.enabled = True
    laya = FakeLaya({})
    agent, llm = make_agent(cfg, brain, ["Hello!"], laya=laya)
    res = agent.run("hi")
    assert laya.calls == 0 and res.decision.source == "small_talk"


def test_router_keyword_rules(cfg, brain):
    reg = build_registry(include_web=True, include_mac=True)
    r = ToolRouter(reg, brain.embedder, 7)
    route = r.route("what's the latest news about Apple today")
    assert "web_search" in route.tools and route.confident
    assert "remember" in r.route("remember that I use zsh").tools


def test_remember_tool(cfg, brain):
    agent, _ = make_agent(cfg, brain, [tool_call("remember", fact="The user's name is Batman", category="fact"),
                                       "Noted."])
    agent.run("remember that my name is Batman")
    assert any("Batman" in m.content for m in brain.memories(kind=Kind.SEMANTIC))


@pytest.mark.parametrize("text,expected", [
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Sure! {"action": "answer", "answer": "x {y}"} hope that helps', {"action": "answer", "answer": "x {y}"}),
    ('<think>hmm</think>{"b": [1,2]}', {"b": [1, 2]}),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected
