"""The decision model: Laya (convaiinnovations/laya), a non-autoregressive System-1 decision model.

Laya reads a state and answers typed questions (choice / score / yes-no) with probabilities in ONE forward pass,
without generating text. Mastisk asks it, for every request:

    intent        choice   chat | task | memory | web
    difficulty    score    trivial .. hard
    needs_action  yes/no   must something be done or inspected on the computer?
    needs_web     yes/no   does it need current information from the internet?
    primary_tool  choice   which single tool fits best?

and turns the answers into: which tools to expose, and whether the tiny fast Qwen can answer alone
(simple chat) or the 2B main Qwen must run the tool loop. Small talk is caught by a regex before Laya;
if Laya is not installed or not confident, the embedding router decides instead.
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
        }

    @property
    def available(self) -> bool:
        return self._laya is not None and self._laya.failed is None

    def ask_laya(self, query: str) -> dict[str, Any] | None:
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
