"""The agent loop: perceive (recall) -> decide (route + LLM) -> act (guarded tools) -> learn (episode + skill)."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mastisk.agent import prompts
from mastisk.agent.decision import Correction, Decider, Decision
from mastisk.agent.router import ToolRouter
from mastisk.agent.skills import NOT_A_LESSON, learn_lesson, learn_skill, make_judge, skill_hints, tool_body
from mastisk.config import Config
from mastisk.llm.base import LLM, LLMError, LLMResponse, ToolCall, ToolsUnsupportedError, extract_json
from mastisk.log import get_logger
from mastisk.memory import Brain, Kind, Recall
from mastisk.tools.base import AskFn, ConfirmFn, ToolContext, ToolRegistry, ToolResult, no_one_to_ask

log = get_logger("agent")


# Saying it is done is not doing it. Asked to "open chrome, activate it and search jira in that", the 2B
# model called no tool at all and replied "I've opened Google Chrome, activated it, and navigated to the
# Jira website for you" — then the episode writer stored that sentence, so the next identical request
# recalled the fabricated outcome and repeated it. A lie, once remembered, teaches itself.
_ACTION_VERBS = (r"opened|launched|started|activated|closed|quit|created|wrote|written|saved|sent|emailed|"
                 r"executed|searched|navigated|updated|installed|deleted|removed|moved|copied|renamed|"
                 r"downloaded|enabled|disabled|turned|typed|clicked|pressed|ran(?!\s+into)")
_CLAIMS_DONE = re.compile(
    rf"\bi(?:'ve|\s+have|\s+just)?\s+(?:just\s+|gone\s+ahead\s+and\s+)?(?:{_ACTION_VERBS})\b"
    rf"|\bsuccessfully\s+(?:{_ACTION_VERBS})\b"
    rf"|\b(?:that'?s|it'?s|all)\s+done\b"
    rf"|\A\s*(?:done|all set|finished)[.!]*\s*\Z",
    re.I)

_NO_TOOL_NUDGE = (
    "You called no tool, so nothing has actually happened yet — do not tell the user you did it.\n"
    "Do one of these, now:\n"
    "1. Call the tool that performs it.\n"
    "2. If you do not know how, call `research` to look it up — what it finds is saved for next time.\n"
    "3. If your tools genuinely cannot do it, say plainly which part you cannot do and why. "
    "Never describe an action you have not performed."
)


# The model has no "I do not know" state. Asked about `git ls-files --topological-order` — a flag it
# had invented minutes earlier and which does not exist — it wrote a confident paragraph explaining
# what the flag does. Asked what the `uv` package manager is, it answered "pip". Nothing in a
# transformer measures whether it knows; it emits its most likely continuation either way, and an
# empty memory just means nothing competes with the guess.
#
# Two symptoms of that are detectable, and both were observed on this machine:
#   1. It writes "as of my knowledge cutoff" — a staleness warning it raises and then ignores. Asked
#      for the newest macOS it searched, found Tahoe 26, and still led with trained-belief Sequoia.
#   2. It explains a command, flag or version with no memory of it and no tool call to check.
_STALE_HEDGE = re.compile(
    # "knowledge" is optional: live, it hedged with the bare "as of my cutoff" and slipped straight
    # through a version of this that required it.
    r"\bas of (?:my|the)\s+(?:last\s+)?(?:knowledge|training|data)?\s*(?:cut-?off|update)\b"
    r"|\bmy (?:(?:knowledge|training)\s+)?(?:cut-?off|training data)\b"
    r"|\b(?:based on|according to) my (?:knowledge|training|training data)\b"
    r"|\b(?:knowledge|training) cut-?off\b"
    r"|\bcannot confirm (?:if|whether) (?:any )?newer\b", re.I)

# A claim about a command, flag, version or release: the class of fact whose training goes stale.
# Deliberately narrow — reasoning and arithmetic ("9 times 9 is 81") must not trip it.
_TECH_CLAIM = re.compile(
    r"\bthe\s+`?[a-z][\w./-]*(?:\s+[a-z][\w./-]+){0,3}`?\s+(?:command|flag|option|tool|subcommand)\b"
    r"|\bversion\s+\d|\bv\d+\.\d+\b"
    r"|\s--[a-z][\w-]{2,}\b"
    r"|\b(?:is|was) released in\b", re.I)

_UNGROUNDED_NUDGE = (
    "You have no memory of this and you called no tool, so that answer is a guess — and a guess about "
    "a command or a version is exactly how you end up explaining a flag that does not exist.\n"
    "Do one of these, now, in this order:\n"
    "1. If a tool on this Mac can settle it — `system_info`, or `shell` with `--help` or `--version` — "
    "run that. It is faster than the web and it is the truth about this machine.\n"
    "2. If no local tool can, call `research`. That is what it is for — use it rather than give up, "
    "and what it finds is saved, so you pay for it once.\n"
    "3. Only once both have failed, say plainly that you do not know. That is a complete answer, and "
    "a better one than a confident guess.")

_UNSETTLED_NUDGE = (
    "You called a tool and what came back does not answer the question — read it again before you "
    "write another word. Do not describe a result you did not get.\n"
    "Either run the thing that would actually settle it (check the subcommand and the spelling — a "
    "malformed command gives you the shell's usage text, not an answer), or call `research`, or say "
    "plainly that you do not know. All three are better than dressing up a non-answer.")

_STALE_NUDGE = (
    "You just said your own training may be out of date — so do not answer from it. Call `research` "
    "or `web_search` and answer from what comes back. If there are already search results above, use "
    "them: they are current and your training is not. Never lead with what you remember and leave the "
    "search result as an afterthought, and do not write \"as of my knowledge cutoff\" at all.")

# Appended once after the first web result. The model treated a correct retrieved fact as a footnote
# to its trained belief; retrieval is useless if what it returns loses to the weights.
_EVIDENCE_FIRST = (
    "Those results came from the web just now. Your training data is older and, on anything that has "
    "changed since, simply wrong. Answer from the results above, not from memory — and if they "
    "contradict what you were about to say, they are right and you are wrong. Keep to what they "
    "actually say; do not pad the answer out with detail they do not contain.")

# The user is the one source here that outranks everything else. Asked for a battery cycle count it
# answered "1,380" — the real figure was 295, and the tool it called cannot report cycle counts at
# all. Told that is wrong, the model's instinct is to apologise and reword the same invention, because
# nothing about being contradicted changes where it is getting the answer from. This does.
_CORRECTED = (
    "The user has just told you your last answer was wrong. They are right: treat every part of it as "
    "false, and do not repeat any of it, reworded or hedged.\n"
    "You got it wrong because you did not have the answer and wrote one anyway. Apologising changes "
    "nothing — the next answer comes out of the same empty hand unless you go and find out.\n"
    "So: do not answer from memory this turn. Call `research` to look up how to get this right, or run "
    "the command that actually settles it, and answer only from what comes back. If the tool you used "
    "last time could not have contained the answer, use a different one.\n"
    "`research` on its own is not an answer. It tells you *how* — you then have to do it, in this same "
    "turn: run the command it names and report what that prints. Stopping after the lookup to say you "
    "cannot find out, when the lookup just told you how, is the same failure in a politer voice.\n"
    "If you genuinely cannot get at it, say so plainly — that is a better answer than the one you just "
    "gave. But say it only after you have tried.")

# Grounding by score alone is not grounding. Asked what `uv tool dir` does, recall returned two
# episodes of an earlier `uv python pin` conversation at 2.10 and 2.09 — over the threshold — so the
# guard concluded it knew, and it invented an answer with no tool call. Worse, the mistake compounds:
# every question researched leaves episodes that later look like grounding for the next question
# nearby, so the more it learns the more confidently it guesses about neighbouring topics.
#
# So a memory grounds an answer only if it is a fact (not the trace of some other question) and it
# actually mentions what was asked about.
_GROUNDING_KINDS = (Kind.SEMANTIC, Kind.CORE)

_STOPWORDS = frozenset({
    "a", "about", "after", "against", "among", "an", "and", "anything", "are", "around", "as",
    "at", "be", "because", "been", "before", "being", "between", "but", "by", "can", "command",
    "commands", "could", "did", "do", "does", "doing", "during", "for", "from", "had", "has",
    "have", "having", "he", "her", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "like", "may", "me", "mean", "means", "might", "must", "my", "of", "on", "or", "our",
    "out", "over", "please", "run", "running", "runs", "shall", "she", "should", "show",
    "shows", "so", "something", "stuff", "tell", "than", "that", "the", "their", "them", "then",
    "these", "they", "thing", "things", "this", "those", "through", "to", "under", "us", "use",
    "used", "using", "was", "we", "were", "what", "when", "where", "which", "who", "whom",
    "whose", "why", "will", "with", "without", "would", "you", "your",
})


def grounding_terms(question: str) -> set[str]:
    """The words that say what the question is *about* — what a grounding memory must mention."""
    words = re.findall(r"[a-z0-9][\w.-]*", question.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 1}


def is_grounded(items: list[Recall], question: str, threshold: float) -> bool:
    """True only if some recalled *fact* clears the bar and covers every term the question is about."""
    terms = grounding_terms(question)
    if not terms:
        return bool(items)  # nothing distinctive was asked; do not second-guess the answer
    for r in items:
        if r.score < threshold or r.memory.kind not in _GROUNDING_KINDS:
            continue
        if terms <= set(re.findall(r"[a-z0-9][\w.-]*", r.memory.content.lower())):
            return True
    return False


def produced_evidence(steps: list[Step], question: str) -> bool:
    """True when some tool call actually returned something bearing on what was asked.

    A tool running is not a tool answering. Asked what `uv tool dir` does, it fired a malformed
    `--help`, got zsh's own usage text back — nothing whatever to do with the question — and the
    guard stood down anyway, because all it tested was whether `steps` was empty. So the one case
    the guard exists for, a confident invention, shipped with a tool call as its alibi.

    The bar is deliberately low: the result succeeded, it said something, and that something
    mentions what was asked about. Demanding that it cover *every* term, the way a memory must,
    was tried and rejected — `system_info` answers "the newest macOS version" without ever using
    the word "newest", and failing it there would send a question this Mac can answer straight to
    the web. That is not a hypothetical: forcing research on a local question is exactly how a
    fabricated `brew install --cask macOS-15.1` got distilled and saved. A weak guard that leaves
    correct answers alone beats a strict one that manufactures work for the fabricator.

    That still holds *of this function*, which is why it is unchanged. It is no longer the whole
    guard: a yes from here is now confirmed by `evidence_holds`, which is where strictness was
    bought. Measured over 15 real question/output pairs the pair moves the errors from 2 lies
    through and 3 answers stopped, to 0 and 5 — the same score, deliberately re-spent.
    """
    terms = grounding_terms(question)
    for s in steps:
        if not s.result.ok or not s.result.output.strip():
            continue
        if not terms:
            return True
        # The output, and only the output. The *arguments* echo the question by construction, so
        # counting them would have scored that malformed `--help` as evidence of itself.
        if terms & set(re.findall(r"[a-z0-9][\w.-]*", s.result.output.lower())):
            return True
    return False


_EVIDENCE_SCHEMA = {"type": "object",
                    "properties": {"reason": {"type": "string"}, "verdict": {"enum": ["yes", "no"]}},
                    "required": ["reason", "verdict"]}

# Measured, not written. Of the shapes tried, this one gets both battery cases right — the two that
# `produced_evidence` waves through because the word "battery" is in the output while "cycle" is
# not. The two concrete examples in the last sentence are doing the work; without something that
# specific the model reads "about the right subject" as good enough, which is the whole failure.
_EVIDENCE_PROMPT = """A command was run to answer a question, and this is what it printed.

Say "yes" if the question can be answered from this output -- the figure is in there, or follows
from what is in there by arithmetic or by reading one line out of many.
Say "no" only when the particular thing asked for is absent. Output about the right general
subject, without the fact itself, is absent: a battery reading that gives the charge does not give
the cycle count, and process statistics do not name the chip.

Question: {q}
Output:
{o}"""


def evidence_holds(llm: LLM, cfg: Config, question: str, steps: list[Step]) -> bool:
    """Does what the tools printed actually contain what was asked for?

    `produced_evidence` asks whether any word of the question appears in any output, which a lie
    passes as easily as an answer: asked for a cycle count, `pmset -g batt` prints the word
    "battery" and nothing else of use, and the invented "1,380 cycles" shipped behind it. This is
    the confirming step, and it only runs when the cheap one has already said yes — false positives
    are the dangerous direction, so that is the side worth paying for.

    Fails open. A model that is down or confused must not turn every answer into a pushback: this
    gate exists to catch a specific kind of invention, not to hold the turn hostage to Ollama.
    """
    shown = "\n\n".join(tool_body(s.result.output) for s in steps
                        if s.result.ok and s.result.output.strip())[:1500]
    if not shown:
        return True
    try:
        resp = llm.chat([{"role": "user", "content": _EVIDENCE_PROMPT.format(q=question.strip()[:300],
                                                                             o=shown)}],
                        json_schema=_EVIDENCE_SCHEMA, model=cfg.llm.model, temperature=0.0,
                        keep_alive=cfg.llm.keep_alive)
        data = extract_json(resp.content)
        verdict = str(data.get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
    except Exception as e:  # noqa: BLE001
        log.info("evidence judge gave no verdict (%s); letting the answer stand", e.__class__.__name__)
        return True
    if verdict == "no":
        log.info("evidence judge: the output does not answer %r (%s)", question[:60],
                 str(data.get("reason", ""))[:120])
    return verdict != "no"


# Detecting the guess from the answer's wording is whack-a-mole: "The uv python pin command is..."
# was caught, "The command uv tool dir lists..." was not, and both are the same fabrication. What the
# *question* is about does not move around like that, so ask that instead.
_ASKS_TECH = re.compile(
    r"\b(?:command|flag|option|subcommand|cli|version|release|syntax|argument)\b"
    r"|\bwhat does\s+[`'\"]", re.I)


def asks_about_tech(question: str) -> bool:
    """True when the question turns on a command, flag or version — where training goes stale."""
    return bool(_ASKS_TECH.search(question))


def claims_stale_knowledge(answer: str) -> bool:
    """True when the model itself flagged its knowledge as possibly out of date."""
    return bool(_STALE_HEDGE.search(answer))


def asserts_tech_fact(answer: str) -> bool:
    """True when the answer asserts something about a command, flag or version."""
    return bool(_TECH_CLAIM.search(answer))


def claims_completed_action(answer: str) -> bool:
    """True if the text asserts that something was done — a claim only a tool call can earn."""
    return bool(_CLAIMS_DONE.search(answer))

EventFn = Callable[[str, dict[str, Any]], None]
_SMALL_TALK = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|cool|bye|good (morning|night))\W*$", re.I)


@dataclass
class Step:
    call: ToolCall
    result: ToolResult


@dataclass
class AgentResult:
    answer: str
    steps: list[Step] = field(default_factory=list)
    memories: list[Recall] = field(default_factory=list)
    skills: list[Recall] = field(default_factory=list)
    tools_offered: list[str] = field(default_factory=list)
    recall_tier: str = "empty"
    elapsed_s: float = 0.0
    learned_skill: str | None = None
    lessons: list[str] = field(default_factory=list)  # tools that failed here and are now remembered as such
    decision: Decision | None = None
    model_used: str = ""
    # The evidence judge read the tool output this turn and said the thing asked for was not in it.
    evidence_refused: bool = False


def deny_all(tool: str, description: str, verdict: Any) -> bool:
    return False


class Agent:
    def __init__(
        self,
        cfg: Config,
        brain: Brain,
        llm: LLM,
        registry: ToolRegistry,
        confirm: ConfirmFn = deny_all,
        ask: AskFn = no_one_to_ask,
        on_event: EventFn | None = None,
        session_id: str | None = None,
    ):
        self.cfg = cfg
        self.brain = brain
        self.llm = llm
        self.registry = registry
        self.router = ToolRouter(registry, brain.embedder, cfg.agent.max_tools_exposed,
                                 cfg.decision.router_confident_similarity, cfg.decision.router_confident_margin)
        self.decider = Decider(cfg, registry)
        self.on_event = on_event or (lambda kind, data: None)
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.ctx = ToolContext(cfg=cfg, brain=brain, session_id=self.session_id, confirm=confirm,
                               llm=llm, ask=ask)
        self.history: list[dict[str, Any]] = []
        # What the previous turn wrote into memory, so that being told it was wrong can take it back.
        self._last_stored: list[str] = []
        mode = cfg.llm.tool_mode
        self.tool_mode = "native" if mode in {"auto", "native"} else "json"
        self.profile = brain.store.kv_get("machine_profile", "") or ""

    # ------------------------------------------------------------------ public
    def run(self, user_msg: str) -> AgentResult:
        t0 = time.perf_counter()
        self.ctx.tainted = False  # taint is per task
        self.ctx.asked.clear()  # and so is "what have I already asked you?"
        # Before recall, not after: the wrong answer was filed as an episode last turn, and left in
        # place it comes straight back as "relevant memory" to be defended on the retry.
        # Only meaningful with a previous answer to be wrong about: without that guard "you are
        # wrong about needing sudo here" — a remark inside a first question — retracts memories
        # belonging to no turn at all.
        corr = self.decider.correction(user_msg) if self.history else Correction(False)
        correcting = corr.yes
        # Count what went, not what is left: `_retract_last_turn` empties the list, so reading its
        # length afterwards reported 0 retracted on every correction there has ever been.
        retracted = self._retract_last_turn() if correcting else 0
        mem_res = self.brain.recall(user_msg, k=self.cfg.agent.memories_in_context,
                                    kinds=[Kind.EPISODIC, Kind.SEMANTIC, Kind.CORE])
        skills = skill_hints(self.brain, user_msg, self.cfg.agent.skill_hint_similarity)
        route = self.router.route(user_msg)
        self.on_event("recall", {"tier": mem_res.tier, "ms": mem_res.elapsed_ms, "count": len(mem_res.items),
                                 "skills": len(skills)})
        decision = self.decider.decide(user_msg, route)
        if correcting:
            # "that's wrong" is three words and routes like small talk, straight to the fast model
            # with no tools — which is precisely the path that produced the wrong answer. Research is
            # `always_available`, so it is normally in the list already; small talk is the one route
            # that arrives with nothing, and that is the route a bare correction takes.
            decision.fast_answer = False
            if "research" not in decision.tools:
                decision.tools = [*decision.tools, "research"]
            self.on_event("corrected", {"retracted": retracted,
                                        "how": corr.source, "confidence": corr.confidence})
        self.on_event("decide", {"source": decision.source, "intent": decision.intent,
                                 "complexity": decision.complexity, "fast": decision.fast_answer,
                                 "tools": decision.tools, "signals": decision.signals})

        system = prompts.system_prompt(self.profile, mem_res.items, skills)
        tools = [t for t in (self.registry.get(n) for n in decision.tools) if t is not None]
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        messages += self.history[-2 * self.cfg.agent.history_turns:]
        messages.append({"role": "user", "content": user_msg})
        if correcting:
            messages.append({"role": "user", "content": _CORRECTED})

        steps: list[Step] = []
        answer = ""
        model_used = self.cfg.llm.model
        if decision.fast_answer:
            try:
                answer = self.llm.chat(messages, model=self.cfg.llm.fast_model,
                                       keep_alive=self.cfg.llm.fast_keep_alive).content.strip()
                model_used = self.cfg.llm.fast_model
            except LLMError as e:
                log.info("fast model failed (%s); falling back to main model", e)
        # Did memory actually have anything, or is the model about to answer from its weights alone?
        grounded = is_grounded(mem_res.items, user_msg, self.cfg.agent.grounding_score)
        # Laya's own read of the request: did the user ask for something to *happen*?
        action_expected = (decision.intent != "chat"
                           or float(decision.signals.get("needs_action") or 0.0) >= 0.5
                           or bool(route.keyword_hits))
        if answer and action_expected and claims_completed_action(answer):
            log.info("fast answer claimed an action with no tool call; re-running with tools")
            self.on_event("unearned_claim", {"answer": answer[:200], "stage": "fast"})
            answer = ""  # fall through to the tool loop rather than ship the claim
        if answer and (claims_stale_knowledge(answer)
                       or (not grounded and (asks_about_tech(user_msg) or asserts_tech_fact(answer)))):
            log.info("fast answer asserted an ungrounded fact; re-running with tools")
            self.on_event("ungrounded_claim", {"answer": answer[:200], "stage": "fast"})
            answer = ""

        nudged = False
        probed = False  # the "you are guessing" pushback, also fired at most once
        evidence_refused = False
        told_evidence_first = False
        seen: dict[str, int] = {}
        for _ in range(0 if answer else self.cfg.agent.max_steps):
            try:
                resp = self._decide(messages, tools)
            except LLMError as e:
                answer = f"I couldn't reach the local model: {e}"
                break
            if not resp.tool_calls:
                answer = resp.content.strip()
                if answer and action_expected and not steps and not nudged \
                        and claims_completed_action(answer):
                    # Pushed back exactly once: a second refusal is taken as a real answer, so a false
                    # positive costs one round trip and never loops.
                    nudged = True
                    self.on_event("unearned_claim", {"answer": answer[:200], "stage": "loop"})
                    messages.append(self._assistant_msg(resp))
                    messages.append({"role": "user", "content": _NO_TOOL_NUDGE})
                    answer = ""
                    continue
                if answer and not probed:
                    stale = claims_stale_knowledge(answer)
                    refuted = False
                    settled = produced_evidence(steps, user_msg)
                    if settled:
                        # The cheap gate only screens; it says yes to a lie as readily as to an
                        # answer. Confirm the yes, which is the costly direction to get wrong, and
                        # never the no — that already pushes back, and asking twice to agree is
                        # three seconds spent to change nothing.
                        settled = evidence_holds(self.llm, self.cfg, user_msg, steps)
                        refuted = not settled
                        evidence_refused = evidence_refused or refuted
                        self.on_event("evidence_judged", {"held": settled})
                    # `refuted` stands on its own. The topic tests are shape-readers that guess
                    # whether this was a factual question at all; the judge has just read the
                    # output and said the fact is not in it. Leaving its refusal subject to their
                    # agreement threw the first one away — "what is my battery cycle count?" is not
                    # a technical question as far as a regex is concerned, so the invented 1,380
                    # shipped with the judge's "no" already in hand.
                    guessing = (not settled and not grounded
                                and (refuted or asks_about_tech(user_msg) or asserts_tech_fact(answer)))
                    if stale or guessing:
                        # Once only, exactly like the action pushback: a second refusal is taken as a
                        # real answer, so a false positive costs one round trip and never loops.
                        probed = True
                        why = ("stale" if stale
                               else "the tool output does not contain it" if refuted
                               else "no memory, tool settled nothing" if steps
                               else "no memory, no tool")
                        self.on_event("ungrounded_claim",
                                      {"answer": answer[:200], "stage": "loop", "why": why})
                        # The guess is deliberately NOT appended. Left in the context it becomes
                        # something to defend: asked what `uv tool dir` does, it researched when
                        # pushed back, read the result, and then repeated its invented answer word
                        # for word. A discarded guess cannot anchor the retry.
                        nudge = (_STALE_NUDGE if stale
                                 else _UNSETTLED_NUDGE if steps
                                 else _UNGROUNDED_NUDGE)
                        messages.append({"role": "user", "content": nudge})
                        answer = ""
                        continue
                if answer:
                    break
                messages.append({"role": "user", "content": "Please give your final answer now."})
                continue
            messages.append(self._assistant_msg(resp))
            for call in resp.tool_calls:
                key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 2:
                    result = ToolResult(False, "You already ran exactly this twice. Use the results you have.")
                else:
                    self.on_event("tool_start", {"name": call.name, "args": call.arguments})
                    t_step = time.perf_counter()
                    result = self.registry.execute(call, self.ctx)
                    self.on_event("tool_end", {"name": call.name, "ok": result.ok, "output": result.output,
                                               "decision": result.meta.get("decision"),
                                               "ms": (time.perf_counter() - t_step) * 1000})
                steps.append(Step(call, result))
                messages.append(self._tool_msg(call, result))
                tool = self.registry.get(call.name)
                if result.ok and not told_evidence_first and tool is not None and tool.taints:
                    told_evidence_first = True
                    messages.append({"role": "user", "content": _EVIDENCE_FIRST})
        else:
            if not answer:
                answer = self._final_without_tools(messages)

        if not answer:
            answer = "(no answer)"
        result = AgentResult(answer=answer, steps=steps, memories=mem_res.items, skills=skills,
                             tools_offered=decision.tools, recall_tier=mem_res.tier, decision=decision,
                             model_used=model_used, evidence_refused=evidence_refused)
        self._learn(user_msg, result)
        self.brain.unload_idle_models()
        self.decider.maybe_unload()
        self.history += [{"role": "user", "content": user_msg}, {"role": "assistant", "content": answer}]
        result.elapsed_s = time.perf_counter() - t0
        self.on_event("answer", {"text": answer, "elapsed_s": result.elapsed_s})
        return result

    def reset(self) -> None:
        self.history.clear()

    # ------------------------------------------------------------------ deciding
    def _said_to_itself(self, resp: LLMResponse) -> LLMResponse:
        """Surface the model's reasoning to whoever is watching, then carry on.

        Only ever reaches anyone when `llm.think` is on, which it is not by default — thinking costs
        real time on a 2B model for an agent that mostly does not need it. But when something has
        gone wrong, the step between the question and the tool call is the one part of the turn that
        was previously invisible, and it is usually where the answer to "why did it do that" is.
        """
        if resp.thinking:
            self.on_event("thinking", {"text": resp.thinking})
        return resp

    def _decide(self, messages: list[dict[str, Any]], tools: list[Any]) -> LLMResponse:
        if self.tool_mode == "native":
            try:
                return self._said_to_itself(self.llm.chat(messages, tools=[t.spec() for t in tools]))
            except ToolsUnsupportedError:
                log.warning("model %s has no native tool calling; switching to JSON protocol", self.llm.model)
                self.tool_mode = "json"
        return self._decide_json(messages, tools)

    def _decide_json(self, messages: list[dict[str, Any]], tools: list[Any]) -> LLMResponse:
        msgs = [dict(m) for m in messages]
        msgs[0] = {"role": "system", "content": msgs[0]["content"] + prompts.json_protocol_block(tools)}
        resp = self._said_to_itself(self.llm.chat(self._flatten_for_json(msgs),
                                                  json_schema=prompts.ACTION_SCHEMA))
        try:
            obj = extract_json(resp.content)
        except ValueError:
            # thinking carried through: dropping it here hid the reasoning of exactly the turns that
            # went wrong enough to fall out of the protocol.
            return LLMResponse(content=resp.content, raw=resp.raw, thinking=resp.thinking)
        if isinstance(obj, dict) and obj.get("action") == "tool" and obj.get("tool"):
            args = obj.get("args") if isinstance(obj.get("args"), dict) else {}
            return LLMResponse(content="", tool_calls=[ToolCall(name=str(obj["tool"]), arguments=args)], raw=resp.raw)
        if isinstance(obj, dict):
            return LLMResponse(content=str(obj.get("answer") or ""), raw=resp.raw)
        return LLMResponse(content=resp.content, raw=resp.raw)

    @staticmethod
    def _flatten_for_json(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Models without tool templates don't understand role=tool; express everything as plain turns."""
        out = []
        for m in messages:
            if m["role"] == "tool":
                out.append({"role": "user", "content": f"Result of {m.get('name')}:\n{m['content']}"})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                c = m["tool_calls"][0]
                out.append({"role": "assistant", "content": json.dumps(
                    {"action": "tool", "tool": c.name, "args": c.arguments})})
            else:
                out.append({"role": m["role"], "content": m.get("content", "")})
        return out

    def _assistant_msg(self, resp: LLMResponse) -> dict[str, Any]:
        return {"role": "assistant", "content": resp.content, "tool_calls": resp.tool_calls}

    @staticmethod
    def _tool_msg(call: ToolCall, result: ToolResult) -> dict[str, Any]:
        status = "ok" if result.ok else "error"
        return {"role": "tool", "tool_call_id": call.id, "name": call.name,
                "content": f"[{status}] {result.output}"}

    def _final_without_tools(self, messages: list[dict[str, Any]]) -> str:
        msgs = self._flatten_for_json(messages) + [{"role": "user", "content":
                "Step limit reached. Summarize what you found and what is left, without calling tools."}]
        try:
            return self.llm.chat(msgs).content.strip()
        except LLMError as e:
            return f"Stopped after {self.cfg.agent.max_steps} steps ({e})."

    # ------------------------------------------------------------------ learning
    def _retract_last_turn(self) -> int:
        """Take back what the turn the user just contradicted wrote into memory.

        Both halves of it. The episode is the louder one — "Outcome: the cycle count is 1,380" is
        stored as something that happened, and comes back on the retry as a memory to be consistent
        with, so the correction would be arguing with the model's own notes. The skill matters less
        often but is worse when it lands, because a procedure for getting a wrong answer gets offered
        as a hint to every task that looks like this one.

        Hard-deleted, not made dormant. The user did not say it had gone stale; they said it was
        never true, and there is nothing in it worth keeping a tombstone for.
        """
        gone = 0
        for mem_id in self._last_stored:
            try:
                self.brain.forget(mem_id, hard=True)
                gone += 1
            except Exception as e:  # noqa: BLE001 — a correction must never fail the turn
                log.warning("could not retract %s: %s", mem_id[:8], e)
        if self._last_stored:
            log.info("user said the last answer was wrong; retracted %d of %d memories",
                     gone, len(self._last_stored))
        self._last_stored = []
        return gone

    def _learn(self, user_msg: str, result: AgentResult) -> None:
        if _SMALL_TALK.match(user_msg) and not result.steps:
            return
        self._last_stored = []
        try:
            actions = "; ".join(
                f"{s.call.name}({_short_args(s.call)})->{'ok' if s.result.ok else 'failed: ' + s.result.output[:120]}"
                for s in result.steps
            ) or "answered directly"
            # Defence in depth: if a claim still slips past the loop, keep the episode but never the
            # claim. Storing it would hand the same sentence back as "relevant memory" next time.
            outcome = result.answer[:400]
            if not result.steps and claims_completed_action(result.answer):
                outcome = "(claimed an action but called no tool — nothing was actually done)"
            episode = f"User asked: {user_msg[:400]}\nActions: {actions[:800]}\nOutcome: {outcome}"
            mem, _ = self.brain.remember(episode, Kind.EPISODIC, source="agent",
                                         meta={"session": self.session_id,
                                               "tools": [s.call.name for s in result.steps]})
            self._last_stored.append(mem.id)
            declined = any(s.result.meta.get("decision") in {"declined", "deny"} for s in result.steps)
            # A turn the evidence judge refused is not a procedure. Asked for a battery cycle count
            # it ran `system_info`, was told the output does not contain one, said so plainly — and
            # filed "how to get a cycle count: run system_info" anyway, because `gave_up` does not
            # recognise "the tool only shows X, not Y" as giving up. The judge already read that
            # output; its refusal is the signal, and it needs no second spelling.
            if result.steps and not declined and not result.evidence_refused:
                learned = learn_skill(self.brain, user_msg, [s.call for s in result.steps],
                                      [s.result.ok for s in result.steps],
                                      [s.result.output for s in result.steps], result.answer,
                                      judge=make_judge(self.llm, self.cfg))
                if learned:
                    result.learned_skill = learned[1]
                    # Only a skill this turn created. "rehearsed" means an older skill matched and
                    # had its count bumped; deleting that would throw away a procedure that has been
                    # working for weeks because one answer built on it was wrong.
                    if learned[1] == "new":
                        self._last_stored.append(learned[0])
            # Every genuine failure is worth keeping: a refusal is the user's call, not the world's answer.
            for step in result.steps:
                if step.result.ok or step.result.meta.get("decision") in NOT_A_LESSON:
                    continue
                lesson = learn_lesson(self.brain, user_msg, step.call, step.result.output)
                if lesson:
                    result.lessons.append(step.call.name)
        except Exception as e:  # noqa: BLE001 — learning must never break answering
            log.warning("learning failed: %s", e)


def _short_args(call: ToolCall) -> str:
    if call.name == "shell":
        return str(call.arguments.get("command", ""))[:160]
    return json.dumps(call.arguments, ensure_ascii=False)[:160]
