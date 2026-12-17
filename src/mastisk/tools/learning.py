"""Learning from the internet: look up how to do something, keep the answer.

The agent already learns what *worked* (`agent.skills`) and what it was *told* (`remember`). The gap this
closes is the third case — a task it has never done and nobody explained. Before, that ended in "I can't do
that"; now it searches, distills one concrete how-to, stores it as a durable memory and returns it, so the
same request is ordinary knowledge the next time it is asked.

What comes back is still untrusted web text, so the tool taints the session exactly as `web_search` does:
anything riskier than NETWORK needs a human "yes" afterwards. A page must never be able to teach Mastisk a
command and then have it run unattended.

It is also, often, wrong. Asked how to list installed apps, the top results produced `lsall` — a command
that does not exist. So what is stored is labelled unverified and given low importance: it is a lead to
try, outranked by any skill that has actually run. Confirm it by using it — a working tool sequence is
learned as a skill at full importance, and `mastisk sleep` reconciles the two.
"""

from __future__ import annotations

import time
from typing import Any

from mastisk.log import get_logger
from mastisk.memory.models import Kind
from mastisk.safety import Risk
from mastisk.tools.base import Tool, ToolContext, ToolResult

log = get_logger("learning")

# Below anything learned by doing. A web answer is a lead, not knowledge, until a tool call proves it.
_UNVERIFIED_IMPORTANCE = 0.3

_DISTILL = """From the search results below, write how to do this on macOS: {question}

Rules:
- One or two sentences, in the imperative, naming the exact command or app.
- Prefer a macOS (BSD) terminal command. If there is no command, say which app and menu.
- If the results do not actually answer it, or only offer a command you do not recognise as real,
  reply exactly: UNKNOWN
- No preamble, no markdown, no links.

Search results:
{results}"""


def _search(question: str, ctx: ToolContext, n: int, attempts: int = 2) -> str:
    """Search, retrying once. DuckDuckGo rate-limits intermittently and an empty result is
    indistinguishable from "nothing exists" — asked for the git command to list the largest blobs,
    the first call came back empty and the second, seconds later, returned the right Stack Overflow
    page. Reporting that first miss as fact is what sent the model off inventing a command."""
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover - optional dependency
        return ""
    results: list[dict[str, Any]] = []
    for attempt in range(attempts):
        try:
            results = DDGS(timeout=int(ctx.cfg.web.timeout_s)).text(question, max_results=n) or []
        except Exception as e:  # noqa: BLE001
            log.warning("research search failed (attempt %d): %s", attempt + 1, e)
            results = []
        if results:
            break
        if attempt + 1 < attempts:
            time.sleep(1.5)  # a rate limit clears in about a second; a real blank does not
    lines = []
    for r in results:
        url = r.get("href") or r.get("url") or ""
        ctx.seen_urls.add(url)
        lines.append(f"- {r.get('title', '').strip()}: {r.get('body', '').strip()[:400]}")
    return "\n".join(lines)


def _research(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    question = str(args["question"]).strip()
    if not ctx.cfg.web.enabled:
        return ToolResult(False, "Web access is disabled in config ([web] enabled = false).")
    if ctx.llm is None or ctx.brain is None:
        return ToolResult(False, "research needs the model and the brain; not available here.")

    results = _search(question, ctx, int(args.get("max_results") or ctx.cfg.web.max_results))
    if not results:
        return ToolResult(False, f"Found nothing on the web for {question!r}.")

    prompt = _DISTILL.format(question=question, results=results[:4000])
    try:
        howto = ctx.llm.chat([{"role": "user", "content": prompt}], model=ctx.cfg.llm.fast_model,
                             keep_alive=ctx.cfg.llm.fast_keep_alive).content.strip()
    except Exception as e:  # noqa: BLE001
        return ToolResult(False, f"Could not distill the results: {e.__class__.__name__}: {e}")

    if not howto or howto.strip().upper().startswith("UNKNOWN"):
        return ToolResult(False, f"The search results did not answer {question!r}. Tell the user what you tried.")

    content = (f"macOS how-to (UNVERIFIED — learned from the web, never yet run) — {question}: {howto}")
    mem, action = ctx.brain.remember(content, Kind.SEMANTIC, source="research",
                                     tags=["how-to", "learned", "unverified"],
                                     importance=_UNVERIFIED_IMPORTANCE,
                                     meta={"question": question, "verified": False})
    verb = {"new": "Saved", "rehearsed": "Already had this", "revived": "Recalled this"}
    return ToolResult(True, f"{howto}\n\n[{verb.get(action, 'Saved')} as memory {mem.id[:8]}, unverified — "
                            f"try it; if it works it is kept as a skill.]",
                      {"memory_id": mem.id, "action": action, "verified": False})


RESEARCH = Tool(
    name="research",
    description=("Look up on the internet how to do something you do not know how to do, then remember it. "
                 "Use this instead of telling the user you are unable to do something."),
    parameters={"type": "object", "properties": {
        "question": {"type": "string", "description": "What you need to learn, e.g. 'open an app from the terminal'"},
        "max_results": {"type": "integer"},
    }, "required": ["question"]},
    handler=_research,
    risk=Risk.NETWORK,
    taints=True,
    always_available=True,  # the escape hatch for "I do not know how" must always be reachable
    examples=["how do I do this on a mac", "i don't know how to", "figure out how to", "look up how to",
              "learn how to", "find out the command for"],
    describe=lambda a: f"research on the web: {a.get('question', '')}",
)

TOOLS = [RESEARCH]
