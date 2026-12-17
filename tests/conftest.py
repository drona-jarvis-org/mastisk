from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mastisk.config import Config
from mastisk.embed import HashingEmbedder
from mastisk.llm.base import LLMResponse, ToolCall
from mastisk.memory import Brain


class Clock:
    def __init__(self, t: float = 1_700_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


class FakeLLM:
    """Scripted LLM. Each item is an LLMResponse, a dict (JSON content), or a str."""

    def __init__(self, script: list[Any] | None = None, healthy: bool = True, native_tools: bool = True):
        self.script = list(script or [])
        self.calls: list[dict[str, Any]] = []
        self.model = "fake-main"
        self.healthy = healthy
        self.native_tools = native_tools

    def chat(self, messages, tools=None, json_schema=None, model=None, temperature=None, keep_alive=None):
        from mastisk.llm.base import ToolsUnsupportedError

        self.calls.append({"messages": messages, "tools": tools, "json_schema": json_schema, "model": model})
        if tools and not self.native_tools:
            raise ToolsUnsupportedError("does not support tools")
        item = self.script.pop(0) if self.script else "done"
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, dict):
            return LLMResponse(content=json.dumps(item))
        return LLMResponse(content=str(item))

    def health(self):
        return self.healthy, "fake"

    def has_model(self, name):
        return True


class FakeNLI:
    """Rule-based stand-in: 'not'/'never' flips polarity → contradiction; identical text → same."""

    def relation(self, old: str, new: str):
        o, n = old.lower(), new.lower()
        if o == n:
            return "same", 0.99
        neg = lambda s: (" not " in f" {s} ") or ("never" in s) or ("n't" in s)  # noqa: E731
        if neg(o) != neg(n):
            return "contradiction", 0.95
        return "unrelated", 0.6


class FakeLaya:
    def __init__(self, answers: dict[str, Any]):
        self.answers = answers
        self.calls = 0

    def predict(self, state, questions):
        self.calls += 1
        return {"answers": self.answers}


def tool_call(name: str, **args) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[ToolCall(name=name, arguments=args)])


def judged(verdict: str = "yes") -> dict[str, str]:
    """The skill judge's verdict, as the last scripted reply of a turn that ran tools.

    Every turn whose steps reach the filing gates ends with one call asking the model whether those
    steps are how you do that task, so a script that files a skill has to say what it said.
    Spelling it out in each test is the point: the verdict is a gate, and a gate nobody can see in
    the test that depends on it is a gate that quietly stops working.
    """
    return {"verdict": verdict, "reason": "test"}


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config(home=tmp_path / "mastisk")
    c.embed.provider = "hash"
    c.rerank.enabled = False
    c.nli.enabled = False
    c.decision.enabled = False
    c.memory.seed = 7
    c.web.enabled = False
    return c


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def brain(cfg: Config, clock: Clock) -> Brain:
    b = Brain(cfg, HashingEmbedder(cfg.embed.dim), clock=clock)
    yield b
    b.close()


def evidenced(verdict: str = "yes") -> dict[str, str]:
    """The evidence judge's verdict, as the scripted reply right after an answer that ran tools.

    `produced_evidence` only screens — it asks whether any word of the question turns up in any
    output, which a lie passes as easily as an answer. When it says yes the model is asked to
    confirm, so a turn that runs a tool and answers now spends one call here, BEFORE the skill
    judge's `judged()`. Both are gates, and a gate nobody can see in the test that depends on it is
    a gate that quietly stops working.
    """
    return {"verdict": verdict, "reason": "test"}
