"""Memory dynamics: ACT-R base-level activation, recall probability, importance, and forgetting odds.

Base-level activation (Anderson & Schooler, 1991) captures both recency and frequency::

    B = ln( sum_j  t_j ^ -d )

where t_j is the time since the j-th use and d≈0.5 is the decay rate. To keep it O(1) per memory we keep only
the k most recent use times exactly and approximate the older ones (Petrov, 2006).

Recall probability is the ACT-R retrieval sigmoid::

    P(recall) = 1 / (1 + exp(-(B - tau) / s))

Forgetting is stochastic but principled: below a recall threshold the chance of fading on each sleep grows as
recall probability falls, and shrinks quadratically with importance.
"""

from __future__ import annotations

import math
import re

from mastisk.config import MemoryConfig
from mastisk.memory.models import Memory

MIN_AGE_S = 1.0


def base_level_activation(mem: Memory, now: float, decay: float) -> float:
    exact_ages = [max(now - t, MIN_AGE_S) for t in mem.history]
    total = sum(a ** (-decay) for a in exact_ages)
    n_uses = mem.access_count + 1  # encoding counts as the first use
    k = len(exact_ages)
    if n_uses > k:
        t_n = max(now - mem.created_at, MIN_AGE_S)
        t_k = max(exact_ages) if exact_ages else MIN_AGE_S
        if t_n > t_k * 1.0001:
            total += (n_uses - k) * (t_n ** (1 - decay) - t_k ** (1 - decay)) / ((1 - decay) * (t_n - t_k))
        else:
            total += (n_uses - k) * t_n ** (-decay)
    return math.log(total) if total > 0 else float("-inf")


def recall_probability(mem: Memory, now: float, cfg: MemoryConfig) -> float:
    if mem.pinned:
        return 1.0
    a = base_level_activation(mem, now, cfg.decay)
    if a == float("-inf"):
        return 0.0
    z = (a - cfg.activation_threshold) / max(cfg.activation_noise, 1e-6)
    return 1.0 / (1.0 + math.exp(-max(min(z, 50.0), -50.0)))


def forget_probability(mem: Memory, now: float, cfg: MemoryConfig) -> float:
    """Chance this memory goes dormant during one sleep cycle."""
    if not mem.is_forgettable:
        return 0.0
    p = recall_probability(mem, now, cfg)
    if p >= cfg.forget_recall_threshold:
        return 0.0
    fade = 1.0 - p / cfg.forget_recall_threshold
    return max(0.0, min(1.0, cfg.forget_rate * (1.0 - mem.importance) ** 2 * fade))


def record_access(mem: Memory, now: float, history_size: int, extra_uses: int = 0) -> None:
    mem.access_count += 1 + extra_uses
    mem.last_access = now
    mem.history.append(now)
    if len(mem.history) > history_size:
        mem.history = mem.history[-history_size:]


_SOURCE_BASE = {
    "user": 0.5,
    "user_explicit": 0.85,
    "consolidation": 0.6,
    "agent": 0.4,
    "skill": 0.55,
    "tool": 0.3,
    "web": 0.25,
    "bootstrap": 0.35,
}
_BOOST = [
    (re.compile(r"\b(remember|don't forget|note that|keep in mind)\b", re.I), 0.25),
    (re.compile(r"\b(always|never|prefer|preference|favou?rite|i like|i hate|i use)\b", re.I), 0.15),
    (re.compile(r"\b(my|mine|i am|i'm)\b", re.I), 0.05),
    (re.compile(r"\b(error|failed|failure|exception|denied|not permitted)\b", re.I), 0.08),
    (re.compile(r"\b(deadline|birthday|meeting|appointment|due)\b", re.I), 0.1),
]


def estimate_importance(content: str, source: str) -> float:
    score = _SOURCE_BASE.get(source, 0.4)
    for rx, boost in _BOOST:
        if rx.search(content):
            score += boost
    return round(max(0.05, min(1.0, score)), 3)


_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b(sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bxox[abpr]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
]
_KEYED_SECRET = re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token)(\s*[:=]\s*)\S+")


def redact_secrets(text: str) -> str:
    """Secrets never enter long-term memory."""
    for rx in _SECRET_PATTERNS:
        text = rx.sub("[REDACTED]", text)
    return _KEYED_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", text)
