"""Fast intent router — the "decision model".

Small LLMs pick tools much more reliably from 5–7 options than from 15, and a shorter tool list shrinks the
prompt. The router chooses the subset in a few milliseconds with no LLM call: cosine similarity between the
request and each tool's description + examples, plus a handful of keyword rules for things embeddings miss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from mastisk.embed import Embedder
from mastisk.tools.base import ToolRegistry

_KEYWORD_RULES: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\b(latest|news|today|current(ly)?|price|weather|search (the )?(web|internet|online)|google|"
                r"look (it )?up|website|online|who (is|won)|release[sd]?|version of)\b", re.I), ["web_search"]),
    (re.compile(r"https?://\S+", re.I), ["fetch_url"]),
    (re.compile(r"\b(remember|don't forget|note that|keep in mind)\b", re.I), ["remember"]),
    (re.compile(r"\b(forget|delete what you know)\b", re.I), ["forget"]),
    (re.compile(r"\b(do you (remember|know)|last time|did i (tell|say)|you (said|told))\b", re.I), ["recall"]),
    (re.compile(r"\b(volume|dark mode|music|spotify|song|calendar|reminder|mail|finder window|frontmost)\b", re.I), ["applescript"]),
    (re.compile(r"\b(open|launch|start)\b", re.I), ["open"]),
    # Every branch used to require the literal word "how", so "look it up" and "I don't know the
    # command" both missed, and the model answered from the nearest half-matching memory instead.
    (re.compile(r"\b(how (do|can) i|how to|teach yourself|learn (how|it)|work out how|"
                r"figure (out how|it out)|look (it|this|that) up|look up how|"
                r"don'?t know (how|the|what)|research (it|how)|find out (how|the command|what))\b",
                re.I), ["research"]),
    (re.compile(r"\b(clipboard|copied|paste)\b", re.I), ["clipboard_get", "clipboard_set"]),
    (re.compile(r"\b(notify|notification|alert me)\b", re.I), ["notify"]),
    (re.compile(r"\b(battery|disk space|storage|ram|memory usage|cpu|ip address|wi-?fi|macos version)\b", re.I), ["system_info"]),
    (re.compile(r"\b(find|locate|where is)\b.*\b(file|document|pdf|folder|photo)s?\b", re.I), ["search_files"]),
    (re.compile(r"[~/][\w./-]+\.\w{1,6}\b"), ["read_file"]),
    (re.compile(r"\b(save|write|create)\b.*\b(file|note|script)\b", re.I), ["write_file"]),
]


@dataclass
class Route:
    tools: list[str]
    scores: dict[str, float]
    keyword_hits: list[str]
    confident: bool


class ToolRouter:
    def __init__(self, registry: ToolRegistry, embedder: Embedder, max_tools: int = 7,
                 confident_similarity: float = 0.55, confident_margin: float = 0.08):
        self.confident_similarity = confident_similarity
        self.confident_margin = confident_margin
        self.registry = registry
        self.embedder = embedder
        self.max_tools = max_tools
        tools = registry.all()
        self._names = [t.name for t in tools]
        texts = [f"{t.name.replace('_', ' ')}: {t.description} Examples: {'; '.join(t.examples)}" for t in tools]
        self._mat = embedder.embed_documents(texts) if texts else np.zeros((0, embedder.dim), dtype=np.float32)

    def route(self, query: str) -> Route:
        q = self.embedder.embed_query(query)
        sims = (self._mat @ q) if len(self._names) else np.zeros(0)
        scores = dict(zip(self._names, (float(s) for s in sims), strict=True))
        chosen: list[str] = [t.name for t in self.registry.all() if t.always_available]
        hits: list[str] = []
        for rx, names in _KEYWORD_RULES:
            if rx.search(query):
                hits += [n for n in names if n in scores]
        chosen += hits
        for name in sorted(scores, key=scores.get, reverse=True):  # type: ignore[arg-type]
            if len(dict.fromkeys(chosen)) >= self.max_tools:
                break
            chosen.append(name)
        if "fetch_url" in chosen and "web_search" not in chosen and "web_search" in scores:
            chosen.append("web_search")
        ordered = list(dict.fromkeys(chosen))
        ranked = sorted(scores.values(), reverse=True)
        top = ranked[0] if ranked else 0.0
        margin = top - (ranked[1] if len(ranked) > 1 else 0.0)
        confident = bool(hits) or (top >= self.confident_similarity and margin >= self.confident_margin)
        return Route(tools=ordered[: self.max_tools + 1], scores=scores,
                     keyword_hits=list(dict.fromkeys(hits)), confident=confident)
