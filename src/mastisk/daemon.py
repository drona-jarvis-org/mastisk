"""Resident Mastisk process: the brain and the CPU models are loaded once and reused.

A one-shot ``mastisk ask`` pays the full load cost every time — Laya alone is 843 MB, and the embedder,
reranker and NLI models follow. :class:`~mastisk.embed.lazy.LazyModel` already knows how to unload an idle
model, but in a process that exits after one answer there is nothing to unload *into*. The daemon is that
missing process: clients talk to it over the loopback API and a question costs inference time only.

Two things the plain API (``mastisk serve``) cannot do are handled here:

* **Confirmations.** The daemon has no terminal, so a gated tool would have to be denied. Instead the
  tool blocks on a :class:`Session`, the pending question is streamed to whichever client asked, and the
  client's answer releases it. The safety gate keeps working across the process boundary.
* **Idle release.** The sweeper watches when the last *request* arrived, not when each model was last
  touched, so "nothing asked for five minutes" releases the models exactly as a user would expect.
"""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from mastisk.log import get_logger
from mastisk.runtime import Runtime

log = get_logger("daemon")


@dataclass
class Session:
    """One client request in flight: an event stream out, and confirmation answers back."""

    rid: str
    events: queue.Queue = field(default_factory=queue.Queue)
    confirm_timeout_s: float = 300.0
    _pending: dict[str, threading.Event] = field(default_factory=dict)
    _answers: dict[str, bool | str] = field(default_factory=dict)  # confirm -> bool, ask -> text
    _lock: threading.Lock = field(default_factory=threading.Lock)
    finished: bool = False

    def emit(self, kind: str, data: dict[str, Any]) -> None:
        self.events.put({"kind": kind, "data": data})

    def confirm(self, tool: str, description: str, verdict: Any) -> bool:
        """Ask the client. Blocks this tool call until it answers, or denies on timeout."""
        cid = uuid.uuid4().hex[:12]
        ev = threading.Event()
        with self._lock:
            self._pending[cid] = ev
        risk = getattr(getattr(verdict, "risk", None), "name", None) or "DENY"
        self.emit("confirm", {"id": cid, "tool": tool, "description": description,
                              "risk": risk, "reason": getattr(verdict, "reason", "")})
        if not ev.wait(self.confirm_timeout_s):
            log.warning("confirmation %s timed out; denying", cid)
            with self._lock:
                self._pending.pop(cid, None)
            return False
        with self._lock:
            return self._answers.pop(cid, False)

    def ask(self, question: str, reason: str = "") -> str:
        """Put a question to the client and block until it answers. Same round trip as `confirm`,
        but the answer is text: the user is the only source for what only the user knows."""
        qid = uuid.uuid4().hex[:12]
        ev = threading.Event()
        with self._lock:
            self._pending[qid] = ev
        self.emit("ask", {"id": qid, "question": question, "reason": reason})
        if not ev.wait(self.confirm_timeout_s):
            log.warning("question %s timed out; treating as unanswered", qid)
            with self._lock:
                self._pending.pop(qid, None)
            return ""
        with self._lock:
            got = self._answers.pop(qid, "")
        return got if isinstance(got, str) else ""

    def answer(self, cid: str, allow: bool | str) -> bool:
        with self._lock:
            ev = self._pending.pop(cid, None)
            if ev is None:
                return False
            self._answers[cid] = allow
        ev.set()
        return True

    def abandon(self) -> None:
        """Client disconnected: release every tool still waiting, as a denial."""
        with self._lock:
            pending, self._pending = self._pending, {}
            for cid, ev in pending.items():
                self._answers[cid] = False  # a denial for confirm, an empty answer for ask
                ev.set()


class Daemon:
    """Owns the Runtime, serialises agent turns, and releases models when nothing has been asked."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self.cfg = rt.cfg.daemon
        self.started_at = time.time()
        self.last_request_at = time.monotonic()
        self.requests = 0
        self.turn_lock = threading.Lock()  # one agent turn at a time
        self._sessions: dict[str, Session] = {}
        self._sessions_lock = threading.Lock()
        self._stop = threading.Event()
        self._sweeper: threading.Thread | None = None

    # ------------------------------------------------------------------ sessions
    def open_session(self, rid: str) -> Session:
        s = Session(rid, confirm_timeout_s=self.cfg.confirm_timeout_s)
        with self._sessions_lock:
            self._sessions[rid] = s
        return s

    def get_session(self, rid: str) -> Session | None:
        with self._sessions_lock:
            return self._sessions.get(rid)

    def close_session(self, rid: str) -> None:
        with self._sessions_lock:
            s = self._sessions.pop(rid, None)
        if s is not None:
            s.abandon()

    # ------------------------------------------------------------------ work
    def run_turn(self, message: str, session: Session | None) -> Any:
        """Run one agent turn, routing confirmations and events to ``session`` if there is one."""
        from mastisk.agent.loop import deny_all
        from mastisk.tools.base import no_one_to_ask

        self.last_request_at = time.monotonic()
        self.requests += 1
        with self.turn_lock:
            agent = self.rt.agent
            prev = (agent.ctx.confirm, agent.ctx.ask, agent.on_event)
            agent.ctx.confirm = session.confirm if session else deny_all
            agent.ctx.ask = session.ask if session else no_one_to_ask
            agent.on_event = session.emit if session else (lambda kind, data: None)
            try:
                return agent.run(message)
            finally:
                agent.ctx.confirm, agent.ctx.ask, agent.on_event = prev
                self.last_request_at = time.monotonic()

    # ------------------------------------------------------------------ models
    def model_state(self) -> dict[str, bool]:
        decider = getattr(self.rt.agent, "decider", None)
        laya = getattr(decider, "_laya", None)
        return {
            "laya": bool(laya and laya.loaded),
            "nli": bool(getattr(getattr(self.rt.brain, "nli", None), "loaded", False)),
            "reranker": bool(getattr(getattr(self.rt.brain, "reranker", None), "loaded", False)),
        }

    def unload_models(self) -> list[str]:
        freed = list(self.rt.brain.unload_models())
        decider = getattr(self.rt.agent, "decider", None)
        if decider is not None and getattr(decider, "unload", lambda: False)():
            freed.append("laya")
        if freed:
            log.info("released models: %s", ", ".join(freed))
        return freed

    def idle_s(self) -> float:
        return time.monotonic() - self.last_request_at

    def touch(self) -> None:
        """Count as activity. Work that is not an agent turn (a sleep cycle) still keeps the models in."""
        self.last_request_at = time.monotonic()

    def warm(self) -> dict[str, float]:
        """Load what a question would otherwise wait for, so `mastisk start` pays the cost once."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        try:
            self.rt.brain.embedder.embed_query("warm")
            timings["embedder"] = time.perf_counter() - t0
        except Exception as e:  # noqa: BLE001
            log.warning("embedder warm-up failed: %s", e)
        decider = getattr(self.rt.agent, "decider", None)
        laya = getattr(decider, "_laya", None)
        if laya is not None:
            t0 = time.perf_counter()
            if laya.get() is not None:
                timings["laya"] = time.perf_counter() - t0
        self.last_request_at = time.monotonic()
        return timings

    # ------------------------------------------------------------------ sweeper
    def start_sweeper(self) -> None:
        def loop() -> None:
            while not self._stop.wait(self.cfg.sweep_interval_s):
                if self.turn_lock.locked():
                    continue  # a turn is running: it is not idle
                if self.idle_s() >= self.cfg.idle_unload_s and any(self.model_state().values()):
                    log.info("idle for %.0fs: releasing CPU models", self.idle_s())
                    self.unload_models()

        self._sweeper = threading.Thread(target=loop, name="mastisk-sweeper", daemon=True)
        self._sweeper.start()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "pid": __import__("os").getpid(),
            "uptime_s": round(time.time() - self.started_at, 1),
            "requests": self.requests,
            "idle_s": round(self.idle_s(), 1),
            "idle_unload_s": self.cfg.idle_unload_s,
            "busy": self.turn_lock.locked(),
            "models": self.model_state(),
        }
