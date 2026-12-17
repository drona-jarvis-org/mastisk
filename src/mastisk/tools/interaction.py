"""Asking the person.

Mastisk could already act, look things up and remember. What it could not do was say "I need to know
something only you know". Asked to "open chrome and search jira in that" it opened Chrome, then — having
no idea *which* Jira — web-searched "jira atlassian net link" and handed back a tutorial about Chrome
extensions. The missing step was not knowledge or honesty. It was a question.

The answer is stored, so the question is asked once and never again. Order matters: memory first, then
the tools, then `research` for anything the web can settle, and this only for what the person alone
knows — their Jira URL, which of two projects they meant, their preference between two ways of doing it.

Two things a question must never do. It must never be asked twice: told "What is the Hugging Face URL?"
and answered, the model put the identical question again, and again, until the user killed it with ^C.
And an answer is not always data — "check on internet and learn" is an instruction to go and find out,
not the URL. Both are handled here rather than hoped for in the prompt, because the 2B model does not
reliably notice either.
"""

from __future__ import annotations

import re
from typing import Any

from mastisk.memory.models import Kind
from mastisk.safety import Risk
from mastisk.tools.base import Tool, ToolContext, ToolResult

# "check on internet and learn", "look it up", "you find out" — a redirection, not an answer.
_REDIRECT = re.compile(
    r"\b(check|look|search|find|google|see)\b[^.]{0,24}\b(internet|web|online|it up|yourself|out)\b"
    r"|\byou (find|figure|work) (it|that) out\b"
    r"|\b(research|google) it\b"
    r"|\bi don'?t know\b.{0,20}\b(find|look|check|search)\b", re.I)


def _key(question: str) -> str:
    return " ".join(question.lower().split()).rstrip("?")


def _ask_user(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    question = str(args["question"]).strip()
    reason = str(args.get("reason") or "").strip()
    if not question:
        return ToolResult(False, "ask_user needs a question.")

    prior = ctx.asked.get(_key(question))
    if prior is not None:
        # Asking again is never the right move: either act on what they said or tell them you are stuck.
        if prior:
            detail = f"The user said: {prior!r}. Do not ask again — act on that answer"
        else:
            detail = "They did not answer. Do not ask again"
        return ToolResult(False, f"You already asked this. {detail}, or say plainly what is blocking you.",
                          {"answered": False, "repeat": True})

    try:
        answer = (ctx.ask(question, reason) or "").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if not answer:
        # Recorded even though it is empty: an unanswered question re-asked is the loop that made the
        # user kill the process with ^C. One prompt per question per turn, answered or not.
        ctx.asked[_key(question)] = ""
        return ToolResult(False, "No answer — there is nobody to ask right now. Tell the user what you "
                                 "need from them and stop; do not guess it.",
                          {"answered": False})

    ctx.asked[_key(question)] = answer
    if _REDIRECT.search(answer):
        # They have told you to go and find it. Storing this as a fact would be storing an instruction.
        return ToolResult(True, f"The user did not give you the value — they told you to find it out "
                                f"yourself: {answer!r}. Do not ask them again. Call `research` or "
                                f"`web_search` now, then carry on with the task.",
                          {"answered": False, "redirect": True, "answer": answer})

    stored = ""
    if ctx.brain is not None and args.get("remember", True):
        mem, _ = ctx.brain.remember(f"{question} — {answer}", Kind.SEMANTIC, source="ask_user",
                                    tags=["from-user"], pinned=True)
        stored = f" [remembered as {mem.id[:8]}; you will not need to ask again]"
    return ToolResult(True, f"{answer}{stored}", {"answered": True, "answer": answer})


ASK_USER = Tool(
    name="ask_user",
    description=("Ask the user for something only they can tell you — a URL, a name, which of two things "
                 "they meant, a preference. Use it instead of guessing, and instead of searching the web "
                 "for something personal to them. The answer is remembered, so you only ask once."),
    parameters={"type": "object", "properties": {
        "question": {"type": "string", "description": "One short, direct question"},
        "reason": {"type": "string", "description": "Why you need it, in a few words"},
        "remember": {"type": "boolean", "description": "Keep the answer for next time (default true)"},
    }, "required": ["question"]},
    handler=_ask_user,
    risk=Risk.READ,
    always_available=True,  # the model must always be able to reach for it
    examples=["which jira do you use", "what is your work email", "which project did you mean",
              "i need to know your", "what url should i use"],
    describe=lambda a: f"ask you: {a.get('question', '')}",
)

TOOLS = [ASK_USER]
