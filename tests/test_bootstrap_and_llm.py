from __future__ import annotations

import json

import httpx

from mastisk.config import LLMConfig
from mastisk.knowledge import bootstrap, is_bootstrapped
from mastisk.knowledge.bootstrap import howto_memories
from mastisk.llm.base import ToolsUnsupportedError
from mastisk.llm.ollama import OllamaClient
from mastisk.memory import Kind


def test_bootstrap_idempotent(brain):
    counts = bootstrap(brain, [("shell", "Run a shell command")], discover_commands=False)
    assert counts["howto"] == len(howto_memories()) > 100
    assert is_bootstrapped(brain)
    assert bootstrap(brain, [], discover_commands=False) == {"skipped": 1}
    res = brain.recall("how do I check battery percentage", use_hot_fast_path=False)
    assert any("pmset" in r.memory.content for r in res.items)
    assert all(m.pinned for m in brain.memories(kind=Kind.CORE))


def _client(handler) -> OllamaClient:
    return OllamaClient(LLMConfig(), transport=httpx.MockTransport(handler))


def test_ollama_cpu_options_and_tool_calls():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "<think>x</think>",
                                                     "tool_calls": [{"function": {"name": "shell",
                                                                                  "arguments": {"command": "ls"}}}]}})

    resp = _client(handler).chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    assert seen["options"]["num_gpu"] == 0 and seen["model"] == "qwen3.5:2b-q4_K_M"
    assert resp.tool_calls[0].name == "shell" and resp.content == ""


def test_ollama_tools_unsupported():
    def handler(req):
        return httpx.Response(400, json={"error": "registry.ollama.ai/library/x does not support tools"})

    try:
        _client(handler).chat([{"role": "user", "content": "hi"}], tools=[{}])
        raise AssertionError("expected ToolsUnsupportedError")
    except ToolsUnsupportedError:
        pass


def test_ollama_think_flag_retry():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "model does not support thinking"})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert _client(handler).chat([{"role": "user", "content": "hi"}]).content == "ok"
    assert len(calls) == 2
