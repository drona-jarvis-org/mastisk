"""The decision model: Laya (convaiinnovations/laya), a non-autoregressive System-1 decision model.

Laya reads a state and answers typed questions (choice / score / yes-no) with probabilities in ONE forward pass,
without generating text. Mastisk asks it, for every request:

    intent         choice   chat | task | memory | web
    difficulty     score    trivial .. hard
    needs_action   yes/no   must something be done or inspected on the computer?
    needs_web      yes/no   does it need current information from the internet?
    primary_tool   choice   which single tool fits best?
    is_correction  yes/no   is the user rejecting the answer we just gave?

and turns the answers into: which tools to expose, whether the tiny fast Qwen can answer alone
(simple chat) or the 2B main Qwen must run the tool loop, and whether this turn is a retry of one
the user has just thrown out. Small talk is caught by a regex before Laya; if Laya is not installed
or not confident, the embedding router decides instead.

One forward pass serves the whole turn. `run` asks about a correction before recall and `decide`
asks about tools after it, so `ask_laya` keeps the answers for the request it last saw.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

from mastisk.agent.router import Route
from mastisk.config import Config
from mastisk.embed.lazy import LazyModel
from mastisk.log import get_logger
from mastisk.tools.base import ToolRegistry

log = get_logger("decision")

SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|yo|thanks|thank you|thx|ok|okay|cool|great|nice|bye|good (morning|night|evening)|"
    r"how are you|who are you|what can you do)\W*$", re.I)

_INTENTS = {
    "chat": "conversation, greeting, opinion, explanation or general knowledge; nothing to do on the computer",
    "task": "do or check something on this Mac: run a command, files, folders, apps, settings, system status",
    "memory": "asks what the assistant remembers, or tells it to remember or forget something",
    "web": "needs current information from the internet: news, prices, weather, latest versions, a website",
}
_DIFFICULTY = [
    "trivial: a lookup or one-liner",
    "easy: short answer, no reasoning",
    "moderate: several steps",
    "hard: long multi-step reasoning or specialist knowledge",
]

# The two sentences after the question are what make it usable. Without them the model answers 0.92
# to "what time is it?"; with them the same question scores 0.04 and no ordinary request in the
# measured set crosses the line at all. Earlier wordings that tried to spell out the exclusions as
# separate rules ("say no if ...") scored far worse than stating what a rejection *is*.
_IS_CORRECTION = (
    "The user is replying to the assistant's previous answer. Is this reply a rejection of that "
    "answer -- the user saying it is wrong, false, invented or not what they asked for? A new "
    "question, or the user admitting their own mistake, is not a rejection.")

# "that's wrong", "thats not right", "you made that up". Deliberately narrow: it must name the answer
# as wrong, so "what is wrong with my disk?" and "I ran the wrong command" do not trip it.
_SUBJ = r"(?:that|this|it|you|answer|the answer)"
# `['’]?re` is not decoration. "you're wrong" has no space after "you", so a copula that knows only
# `'s` and ` are ` leaves the commonest phrasing of the lot unmatched — as it did, until a test said so.
_COPULA = r"(?:['’]?s|['’]?re|\s+(?:is|are|was|were))?"
_CORRECTION = re.compile(
    rf"\b{_SUBJ}{_COPULA}\s+(?:completely\s+|totally\s+|just\s+|all\s+|still\s+)?"
    r"(?:wrong|incorrect|false|made\s+up|fabricated|rubbish|nonsense|a\s+lie|hallucinat\w*)\b"
    rf"|\b{_SUBJ}{_COPULA}\s+not\s+(?:right|correct|true|accurate)\b"
    r"|\b(?:wrong|incorrect|false)\s+answer\b"
    r"|\byou\s+(?:made\s+(?:that|it|this)\s+up|lied)\b"
    r"|\bthat\s+(?:is|was)\s+not\s+what\s+i\s+asked\b", re.I)


def said_wrong(message: str) -> bool:
    """The user called the answer wrong in so many words.

    Certain when it fires and free to run, but it only knows the spellings written down here: it
    misses `thats wring`, `nope not right` and `galat hai` alike. It is the fast path, not the test.
    """
    return bool(_CORRECTION.search(message))


@dataclass
class Correction:
    """Whether this message throws out the last answer, and what decided that."""

    yes: bool
    source: str = "none"  # "words" | "laya" | "small_talk" | "none"
    confidence: float = 0.0


@dataclass
class Decision:
    intent: str
    tools: list[str]
    complexity: str
    source: str  # "small_talk" | "laya" | "router"
    fast_answer: bool = False
    confidence: float = 0.0
    signals: dict[str, Any] = field(default_factory=dict)


def _load_laya(cfg: Config) -> Any:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import laya  # optional dependency: pip install "mastisk-brain[decision]"

    kwargs: dict[str, Any] = {"device": cfg.decision.device, "vegaml": False}  # pin the classic ModernBERT encoder
    if cfg.decision.subfolder:
        kwargs["subfolder"] = cfg.decision.subfolder
    return laya.load(cfg.decision.model, **kwargs)


class Decider:
    def __init__(self, cfg: Config, registry: ToolRegistry, laya_agent: Any | None = None):
        self.cfg = cfg
        self.registry = registry
        if laya_agent is not None:
            self._laya: LazyModel[Any] | None = LazyModel("laya", lambda: laya_agent, 1e12)
        elif cfg.decision.enabled:
            self._laya = LazyModel("Laya decision model", lambda: _load_laya(cfg), cfg.decision.idle_unload_s)
        else:
            self._laya = None
        tools = [t for t in registry.all() if t.name not in {"forget"}]
        self._questions = {
            "intent": {"type": "choice", "instructions": "What does `request` ask the assistant to do?",
                       "criteria": _INTENTS},
            "difficulty": {"type": "score", "instructions": "How hard is `request` for a small language model?",
                           "criteria": _DIFFICULTY},
            "needs_action": {"type": "noul",
                             "instructions": "Must something be done, run or inspected on the user's computer "
                                             "to answer `request`?"},
            "needs_web": {"type": "noul",
                          "instructions": "Does answering `request` need current information from the internet?"},
            "primary_tool": {"type": "choice", "instructions": "Which single tool best fits `request`?",
                             "criteria": {t.name: t.description.split(".")[0] for t in tools}},
            "is_correction": {"type": "noul", "instructions": _IS_CORRECTION},
        }
        self._last: tuple[str, dict[str, Any] | None] | None = None

    @property
    def available(self) -> bool:
        return self._laya is not None and self._laya.failed is None

    def ask_laya(self, query: str) -> dict[str, Any] | None:
        """Every answer Laya has about this request, computed once.

        Two callers want them at different moments of the same turn — the correction check before
        recall, `decide` after it — and the model is deterministic, so the second caller is served
        the first one's forward pass. A failure is remembered too, so a turn never retries it twice.
        """
        if self._last is not None and self._last[0] == query:
            return self._last[1]
        answers = self._predict(query)
        self._last = (query, answers)
        return answers

    def _predict(self, query: str) -> dict[str, Any] | None:
        if self._laya is None:
            return None
        agent = self._laya.get()
        if agent is None:
            return None
        try:
            out = agent.predict({"request": query[:2000]}, self._questions)
            return out.get("answers", {})
        except Exception as e:  # noqa: BLE001
            log.warning("Laya prediction failed: %s", e)
            return None

    def correction(self, query: str) -> Correction:
        """Is the user throwing out the answer we just gave?

        The words first — free, certain, and no model needed. Laya only when the words do not say
        it, which is most of the time: measured over 28 phrasings the regex alone gets 17, Laya
        alone 23, and the two together 24. The threshold sits where the false positives stop rather
        than where the score peaks, because the two mistakes are not equal — a missed correction
        costs the user one repeat, while a false one hard-deletes memories they never disowned.

        Still missed: bad typos (`thats wring`) and other languages (`galat hai`, which the
        multilingual Laya checkpoint would likely catch — see `decision.subfolder`).
        """
        if said_wrong(query):
            return Correction(True, "words", 1.0)
        if SMALL_TALK.match(query):  # "ok", "thanks", "cool" — never a rejection, and never worth a pass
            return Correction(False, "small_talk")
        answers = self.ask_laya(query)
        if not answers or "is_correction" not in answers:
            return Correction(False, "none")
        p = float(answers["is_correction"].get("noul", 0.0))
        return Correction(p >= self.cfg.decision.correction_threshold, "laya", round(p, 3))

    def decide(self, query: str, route: Route) -> Decision:
        always = [t.name for t in self.registry.all() if t.always_available]
        if SMALL_TALK.match(query):
            return Decision("chat", [], "simple", "small_talk", fast_answer=self.cfg.decision.fast_answers,
                            confidence=1.0)
        answers = self.ask_laya(query)
        if not answers or "intent" not in answers:
            return Decision("task", route.tools, "complex", "router")

        intent = answers["intent"]["choice"]
        conf = float(answers["intent"].get("confidence", 0.0))
        difficulty = float(answers.get("difficulty", {}).get("score", 2.0))
        needs_action = float(answers.get("needs_action", {}).get("noul", 0.5))
        needs_web = float(answers.get("needs_web", {}).get("noul", 0.0))
        primary = answers.get("primary_tool", {}).get("choice")
        signals = {"intent": intent, "intent_conf": round(conf, 3), "difficulty": round(difficulty, 2),
                   "needs_action": round(needs_action, 3), "needs_web": round(needs_web, 3), "primary_tool": primary}
        if conf < self.cfg.decision.min_confidence:
            return Decision("task", route.tools, "complex", "router", confidence=conf, signals=signals)

        picked: list[str] = []
        if primary and self.registry.get(primary) and (intent != "chat" or needs_action >= 0.5):
            picked.append(primary)
        if intent == "web" or needs_web >= 0.5:
            picked += [n for n in ("web_search", "fetch_url") if self.registry.get(n)]
        if intent == "memory":
            picked += [n for n in ("recall", "remember", "forget") if self.registry.get(n)]
        picked += route.keyword_hits  # explicit cues (URLs, "remember", "volume"...) always count
        complexity = "complex" if difficulty >= 1.5 or needs_action >= 0.5 else "simple"
        fast = (self.cfg.decision.fast_answers and intent == "chat" and needs_action < 0.5 and needs_web < 0.5
                and difficulty < 1.5 and not route.keyword_hits)
        if fast:
            return Decision("chat", [], "simple", "laya", fast_answer=True, confidence=conf, signals=signals)
        tools = list(dict.fromkeys(always + picked + route.tools))[: self.cfg.agent.max_tools_exposed + 1]
        return Decision(intent, tools, complexity, "laya", confidence=conf, signals=signals)

    def unload(self) -> bool:
        return bool(self._laya and self._laya.unload())

    def maybe_unload(self) -> bool:
        return bool(self._laya and self._laya.maybe_unload())
