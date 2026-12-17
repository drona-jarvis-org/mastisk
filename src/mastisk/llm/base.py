"""Provider-neutral LLM interface.

Messages use one internal shape regardless of backend::

    {"role": "system" | "user" | "assistant" | "tool",
     "content": str,
     "tool_calls": list[ToolCall]   # assistant only, optional
     "tool_call_id": str,           # tool only
     "name": str}                   # tool only

Each client converts this to its wire format.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """Any failure talking to the model server."""


class ToolsUnsupportedError(LLMError):
    """The model has no native tool-calling template; switch to the JSON protocol."""


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    # The model's reasoning, kept rather than binned. `strip_thinking` has always taken it out of
    # the answer, which is right — it is not an answer — but taking it out and throwing it away are
    # different things, and the one place it is genuinely wanted is someone watching the agent work.
    thinking: str = ""


class LLM(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        json_schema: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float | None = None,
        keep_alive: str | None = None,
    ) -> LLMResponse: ...

    def health(self) -> tuple[bool, str]: ...

    def has_model(self, name: str) -> bool: ...


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_BODY = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def extract_thinking(text: str) -> str:
    """The reasoning `strip_thinking` is about to remove.

    Only closed blocks. An unterminated `<think>` means the output was cut off mid-thought, and half
    a thought shown as if it were the whole one is worse than showing none.
    """
    return "\n".join(m.strip() for m in _THINK_BODY.findall(text or "")).strip()


def strip_thinking(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    # An unterminated <think> block (truncated output) carries no answer.
    if "<think>" in text.lower():
        text = text[: text.lower().index("<think>")]
    return text.strip()


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction from model output (fenced, bare, or embedded in prose)."""
    text = strip_thinking(text)
    if not text:
        raise ValueError("empty model output")
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        # Scan for the first balanced {...} or [...] block.
        for opener, closer in (("{", "}"), ("[", "]")):
            start = cand.find(opener)
            while start != -1:
                depth, in_str, esc = 0, False, False
                for i in range(start, len(cand)):
                    ch = cand[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == opener:
                        depth += 1
                    elif ch == closer:
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(cand[start : i + 1])
                            except json.JSONDecodeError:
                                break
                start = cand.find(opener, start + 1)
    raise ValueError(f"no JSON found in model output: {text[:200]!r}")


def normalize_arguments(args: Any) -> dict[str, Any]:
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        if not args.strip():
            return {}
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            return {"value": args}
    return {}
