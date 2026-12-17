"""Tools that let the model consciously use its own memory."""

from __future__ import annotations

from typing import Any

from mastisk.memory.models import Kind
from mastisk.safety import Risk
from mastisk.tools.base import Tool, ToolContext, ToolResult


def _remember(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.brain is None:
        return ToolResult(False, "memory unavailable")
    mem, action = ctx.brain.remember(args["fact"], Kind.SEMANTIC, source="user_explicit",
                                     tags=[args.get("category") or "fact"])
    verb = {"new": "Stored", "rehearsed": "Already knew this; strengthened", "revived": "Recalled an old memory"}
    return ToolResult(True, f"{verb[action]}: {mem.content} (id {mem.id[:8]})")


REMEMBER = Tool(
    name="remember",
    description="Save a durable fact or preference about the user or their machine to long-term memory.",
    parameters={"type": "object", "properties": {
        "fact": {"type": "string", "description": "One self-contained sentence"},
        "category": {"type": "string", "enum": ["preference", "fact", "person", "project", "lesson"]},
    }, "required": ["fact"]},
    handler=_remember,
    risk=Risk.READ,
    examples=["remember that I prefer", "note that my project is", "don't forget", "keep in mind"],
)


def _recall(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.brain is None:
        return ToolResult(False, "memory unavailable")
    res = ctx.brain.recall(args["query"], k=int(args.get("k") or 6))
    if not res.items:
        return ToolResult(True, "Nothing relevant in memory.")
    lines = [f"- [{r.memory.kind.value}, {r.memory.age_text()}] {r.memory.content[:400]}" for r in res.items]
    return ToolResult(True, "\n".join(lines), {"tier": res.tier})


RECALL = Tool(
    name="recall",
    description="Search long-term memory (past conversations, learned facts, skills, Mac knowledge).",
    parameters={"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
                "required": ["query"]},
    handler=_recall,
    risk=Risk.READ,
    examples=["what do you remember about", "did I tell you", "what did we do last time", "what do you know about me"],
)


def _forget(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if ctx.brain is None:
        return ToolResult(False, "memory unavailable")
    res = ctx.brain.recall(args["query"], k=3, reinforce=False)
    if not res.items:
        return ToolResult(True, "Nothing matching to forget.")
    target = res.items[0].memory
    if target.pinned:
        return ToolResult(False, "That memory is pinned core knowledge; unpin it with the CLI first.")
    ctx.brain.forget(target.id, hard=True)
    return ToolResult(True, f"Forgot: {target.content[:200]}")


FORGET = Tool(
    name="forget",
    description="Permanently delete the memory that best matches the query (user request only).",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    handler=_forget,
    risk=Risk.WRITE,
    examples=["forget that", "delete what you know about", "stop remembering"],
    describe=lambda a: f"permanently forget the memory best matching: {a.get('query')!r}",
)

TOOLS = [REMEMBER, RECALL, FORGET]
