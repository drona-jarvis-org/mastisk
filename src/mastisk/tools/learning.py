"""Learning from the internet: look up how to do something, keep the answer.

The agent already learns what *worked* (`agent.skills`) and what it was *told* (`remember`). The gap this
closes is the third case — a task it has never done and nobody explained. Before, that ended in "I can't do
that"; now it searches, distills one concrete how-to, stores it as a durable memory and returns it, so the
same request is ordinary knowledge the next time it is asked.

What comes back is still untrusted web text, so the tool taints the session exactly as `web_search` does:
anything riskier than NETWORK needs a human "yes" afterwards. A page must never be able to teach Mastisk a
command and then have it run unattended.

It is also, often, wrong, in two separate ways that need separate answers. The sources themselves can be
wrong or out of date — nothing here can fix that, so what is stored is labelled unverified and given low
importance: a lead to try, outranked by any skill that has actually run. Confirm it by using it; a working
tool sequence is learned as a skill at full importance, and `mastisk sleep` reconciles the two.

The second way is the distiller's own invention, and that *can* be fixed. It is the 0.8b model working from
four truncated snippets, and it fills the gaps plausibly: `lsall`, for listing installed apps, exists
nowhere but in its output, and `brew install --cask macOS-15.1` is three true facts glued into a cask that
has never existed. Both were saved as how-tos and came back later looking like knowledge. So a how-to may
now only name what its sources name — see `unsupported_claims`. That does not make the answer right, but it
stops this tool adding mistakes of its own on top of the web's.
"""

from __future__ import annotations

import re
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
- Put the command in backticks, copied from the results as it appears there. Do not tidy it,
  complete it, or join parts of two commands into one.
- Never name a file, package, cask, flag or version the results do not name. If you need one they
  do not give, that is UNKNOWN, not something to fill in.
- Prefer a macOS (BSD) terminal command. If there is no command, say which app and menu.
- If the results do not actually answer it, or only offer a command you do not recognise as real,
  reply exactly: UNKNOWN
- No preamble, no links, no code fences.

Search results:
{results}"""

_NOT_IN_SOURCES = """

Your answer named {bad}, which appears nowhere in the results above — so you invented it, and an
invented command is worse than no answer. Write it again using only what the results actually say,
or reply exactly: UNKNOWN"""


# It is told not to use markdown and it does anyway, so both forms are read. A first version
# handled only single backticks; the model answered in a ```bash fence, nothing matched, and
# `sudo update-capsule --all` — invented whole — was saved as a how-to.
_FENCED = re.compile(r"```[a-z]*\n(.*?)```", re.S)
_INLINE = re.compile(r"(?<!`)`([^`\n]{1,200})`(?!`)")
_LONG_FLAG = re.compile(r"(?<![\w-])(--[a-z][\w-]{1,30})")
# `$ ls`, `sudo rm`: the first word is not the command being claimed.
_NOT_THE_COMMAND = frozenset({"$", "#", ">", "sudo", "then", "and", "&&", "|", ";"})
_WORD = re.compile(r"[a-z0-9][\w.+-]*")
# `<app>`, `{path}`, `FILENAME`, "your-file.txt" — the model is told to show the shape, not a fact.
# No re.I here, deliberately: with it, [A-Z] matches lowercase and every command name in the
# language counts as a placeholder — which is how `lsall` sailed through the first version of this.
_PLACEHOLDER = re.compile(r"^[<{\[(]|^[A-Z][A-Z0-9_]+$|^(?:[Yy]our|[Mm]y|[Tt]he)\b")
# A token carrying a specific name, version or flag, as opposed to an ordinary English word.
_SPECIFIC = re.compile(r"[\d._-]")
# Only a lowercase word is treated as the name of a binary. The model backticks `System Settings`
# too, and checking that against four snippets would fire on half the correct answers.
_BINARYISH = re.compile(r"^[a-z][\w./-]*$")


def _command_lines(howto: str) -> list[str]:
    """Every line the how-to presents as something to type — fenced or in backticks."""
    lines = [ln.strip() for block in _FENCED.findall(howto) for ln in block.splitlines() if ln.strip()]
    lines += [s.strip() for s in _INLINE.findall(_FENCED.sub(" ", howto)) if s.strip()]
    return lines


def unsupported_claims(howto: str, sources: str) -> list[str]:
    """What the how-to states as fact that appears nowhere in what it actually read.

    Checked: the name of the binary, every long flag, and every argument carrying a digit, dot,
    hyphen or underscore. Not checked: ordinary words. `Safari` in a correct answer must not trip
    this, and a check that fires on correct answers would be turned off within the week.

    A flag must appear in the sources spelled as a flag. Matching it as a word is no test at all:
    `--all` was waved through by the phrase "all supported Macs", in a sentence about nothing of
    the kind.
    """
    low = sources.lower()
    have = set(_WORD.findall(low))
    missing: list[str] = []
    seen: set[str] = set()

    def check(raw: str) -> None:
        tok = raw.strip("\'\"()[],.;:").lstrip("-")
        if len(tok) < 2 or _PLACEHOLDER.match(tok) or tok.lower() in seen:
            return
        seen.add(tok.lower())
        # Split the candidate the same way the sources were split, or a URL fails for the "://"
        # alone. `macOS-15.1` stays one piece, because that is exactly the invention being caught.
        pieces = _WORD.findall(tok.lower())
        if pieces and not all(p in have for p in pieces):
            missing.append(raw)

    for line in _command_lines(howto):
        words = [w for w in line.split() if w not in _NOT_THE_COMMAND]
        if words and _BINARYISH.match(words[0]):
            check(words[0].rsplit("/", 1)[-1])  # /usr/bin/open is `open`
        for w in words[1:]:
            if _SPECIFIC.search(w):
                check(w)
    for flag in _LONG_FLAG.findall(howto):
        if flag.lower() not in low and flag not in missing:
            missing.append(flag)
    return missing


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

    sources = results[:4000]
    prompt = _DISTILL.format(question=question, results=sources)

    def distill(text: str) -> str:
        return ctx.llm.chat([{"role": "user", "content": text}], model=ctx.cfg.llm.fast_model,
                            keep_alive=ctx.cfg.llm.fast_keep_alive).content.strip()

    try:
        howto = distill(prompt)
        invented = unsupported_claims(howto, sources) if howto else []
        if invented:
            # Named once, it will usually drop it. The retry is the 0.8b model on text already in
            # memory, so it costs about a second — far less than a fabricated how-to costs later.
            log.info("research distiller named %s; the sources do not. Retrying.", invented)
            howto = distill(prompt + _NOT_IN_SOURCES.format(bad=", ".join(f"`{t}`" for t in invented)))
            invented = unsupported_claims(howto, sources) if howto else []
    except Exception as e:  # noqa: BLE001
        return ToolResult(False, f"Could not distill the results: {e.__class__.__name__}: {e}")

    if not howto or howto.strip().upper().startswith("UNKNOWN"):
        return ToolResult(False, f"The search results did not answer {question!r}. Tell the user what you tried.")
    if invented:
        # The invention is deliberately not quoted back. A discarded guess cannot be defended, and
        # handing the agent the exact fabricated command is how it ends up in the answer anyway.
        log.warning("research discarded a how-to for %r: invented %s", question, invented)
        return ToolResult(False, f"Found results for {question!r}, but could not write a how-to from them "
                                 f"without inventing a command, so I threw it away. Tell the user what you "
                                 f"searched and that you could not confirm an answer.")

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
