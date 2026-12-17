"""Local HTTP API so other agents, apps and the Mastisk CLI itself can talk to a resident brain.

Binds to 127.0.0.1 only and requires a bearer token (stored in ~/.mastisk-brain/api_token). JSON endpoints:

    POST /ask       {"message": "...", "rid": "..."}        -> {"answer", "steps", "decision"}
    GET  /events    ?rid=...&wait=25                        -> {"events": [...]}   (long-poll)
    POST /confirm   {"rid": "...", "id": "...", "allow": 1} -> {"ok": true}
    POST /answer    {"rid": "...", "id": "...", "text": "..."} -> {"ok": true}   (reply to ask_user)
    POST /recall    {"query": "...", "k": 6}                -> {"tier", "elapsed_ms", "items": [...]}
    POST /remember  {"content": "...", "kind": "semantic"}  -> {"id", "action"}
    POST /forget    {"id": "...", "hard": true}             -> {"ok", "id"}
    POST /sleep                                             -> {"summary", "errors"}  (one sleep cycle)
    POST /mode      {"mode": "strict|balanced|trusted"}     -> {"ok", "mode"}
    POST /reset                                             -> clears conversation history
    POST /unload                                            -> release CPU models now
    POST /shutdown                                          -> stop the daemon
    GET  /recent    ?n=20                                   -> {"items": [...]}
    GET  /stats                                             -> brain statistics
    GET  /info                                              -> models, device, safety mode, LLM health
    GET  /status                                            -> daemon uptime, idle time, models loaded

The interactive ``mastisk chat`` is a client too: its slash commands (/memory, /recent, /sleep, /forget,
/mode, /reset) are the endpoints above, so a chat session costs no model loading of its own.

``rid`` is optional. Supply one and the caller gets the live event stream on ``/events`` and is asked to
approve gated tool calls via ``/confirm`` — this is how the CLI keeps the safety gate working against a
daemon that has no terminal of its own. Omit it and anything needing confirmation is declined, which is
the right default for an unattended API client.
"""

from __future__ import annotations

import json
import queue
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from mastisk import __version__
from mastisk.daemon import Daemon
from mastisk.memory import Kind
from mastisk.runtime import Runtime


def load_token(home: Path) -> str:
    path = home / "api_token"
    if not path.exists():
        path.write_text(secrets.token_urlsafe(32))
        path.chmod(0o600)
    return path.read_text().strip()


def _drain(q: queue.Queue, wait_s: float, max_events: int = 50) -> list[dict[str, Any]]:
    """Block for the first event, then take whatever else is already queued."""
    out: list[dict[str, Any]] = []
    try:
        out.append(q.get(timeout=wait_s))
    except queue.Empty:
        return out
    while len(out) < max_events:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            break
    return out


def _memory_row(m: Any) -> dict[str, Any]:
    return {"id": m.id, "kind": m.kind.value, "age": m.age_text(), "importance": round(m.importance, 3),
            "uses": m.access_count, "content": m.content}


def _info(rt: Runtime) -> dict[str, Any]:
    """What `mastisk chat` needs for its banner, so the client never has to open the brain itself."""
    ok, why = rt.llm.health()
    stats = rt.brain.stats()
    return {"version": __version__, "model": rt.cfg.llm.model, "fast_model": rt.cfg.llm.fast_model,
            "device": rt.cfg.llm.device, "safety_mode": rt.cfg.safety.mode,
            "active": stats.get("active"), "llm_ok": ok, "llm_why": why}


def make_handler(daemon: Daemon, token: str, on_shutdown: Any = None) -> type[BaseHTTPRequestHandler]:
    rt = daemon.rt

    class Handler(BaseHTTPRequestHandler):
        server_version = "Mastisk/0.1"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if self.headers.get("Authorization", "") != f"Bearer {token}":
                self._send(401, {"error": "missing or bad bearer token"})
                return False
            return True

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("body too large")
            return json.loads(self.rfile.read(n) or b"{}")

        # -------------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            url = urlparse(self.path)
            if url.path == "/stats":
                self._send(200, rt.brain.stats())
            elif url.path in ("/status", "/ping"):
                self._send(200, daemon.status())
            elif url.path == "/info":
                self._send(200, _info(rt))
            elif url.path == "/recent":
                n = int((parse_qs(url.query).get("n") or ["20"])[0])
                self._send(200, {"items": [_memory_row(m) for m in rt.brain.recent(n)]})
            elif url.path == "/events":
                q = parse_qs(url.query)
                rid = (q.get("rid") or [""])[0]
                wait = min(float((q.get("wait") or ["25"])[0]), 60.0)
                session = daemon.get_session(rid)
                if session is None:
                    self._send(404, {"error": "unknown rid", "events": []})
                    return
                self._send(200, {"events": _drain(session.events, wait)})
            else:
                self._send(404, {"error": "not found"})

        # -------------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            try:
                body = self._body()
                path = urlparse(self.path).path
                if path == "/ask":
                    self._ask(body)
                elif path in ("/confirm", "/answer"):
                    # One endpoint for both round trips: "allow" for a gated tool, "text" for a question.
                    session = daemon.get_session(str(body.get("rid", "")))
                    reply = str(body["text"]) if "text" in body else bool(body.get("allow"))
                    ok = bool(session and session.answer(str(body["id"]), reply))
                    self._send(200 if ok else 404, {"ok": ok})
                elif path == "/recall":
                    r = rt.brain.recall(str(body["query"]), k=int(body.get("k", 6)),
                                        reinforce=bool(body.get("reinforce", True)))
                    self._send(200, {"tier": r.tier, "elapsed_ms": round(r.elapsed_ms, 2), "items": [
                        {"id": x.memory.id, "kind": x.memory.kind.value, "content": x.memory.content,
                         "score": round(x.score, 3), "relevance": round(x.relevance, 3),
                         "recall_prob": round(x.recall_prob, 3), "overshadowed": bool(x.overshadowed)}
                        for x in r.items]})
                elif path == "/remember":
                    mem, action = rt.brain.remember(str(body["content"]), Kind(body.get("kind", "semantic")),
                                                    source="api")
                    self._send(200, {"id": mem.id, "action": action})
                elif path == "/forget":
                    m = rt.brain.resolve(str(body["id"]).strip())
                    ok = bool(m and rt.brain.forget(m.id, hard=bool(body.get("hard", True))))
                    self._send(200, {"ok": ok, "id": m.id if m else None})
                elif path == "/sleep":
                    daemon.touch()
                    with daemon.turn_lock:  # a sleep cycle rewrites memory: no turn may run beside it
                        rep = rt.brain.sleep(rt.llm)
                    daemon.touch()
                    self._send(200, {"summary": rep.summary(), "errors": list(getattr(rep, "errors", []))})
                elif path == "/mode":
                    mode = str(body["mode"])
                    if mode not in ("strict", "balanced", "trusted"):
                        self._send(400, {"error": f"unknown safety mode {mode!r}"})
                    else:
                        rt.cfg.safety.mode = mode  # type: ignore[assignment]
                        self._send(200, {"ok": True, "mode": mode})
                elif path == "/think":
                    rt.cfg.llm.think = bool(body["on"])
                    self._send(200, {"ok": True, "think": rt.cfg.llm.think})
                elif path == "/reset":
                    rt.agent.reset()
                    self._send(200, {"ok": True})
                elif path == "/unload":
                    self._send(200, {"ok": True, "freed": daemon.unload_models(),
                                     "models": daemon.model_state()})
                elif path == "/shutdown":
                    self._send(200, {"ok": True})
                    daemon.stop()
                    if on_shutdown:
                        threading.Thread(target=on_shutdown, daemon=True).start()
                else:
                    self._send(404, {"error": "not found"})
            except (KeyError, ValueError, json.JSONDecodeError) as e:
                self._send(400, {"error": str(e)})

        def _ask(self, body: dict[str, Any]) -> None:
            rid = str(body.get("rid") or "")
            session = daemon.open_session(rid) if rid else None
            try:
                res = daemon.run_turn(str(body["message"]), session)
                payload = {
                    "answer": res.answer,
                    "model": res.model_used,
                    "elapsed_s": getattr(res, "elapsed_s", None),
                    "learned_skill": getattr(res, "learned_skill", None),
                    "lessons": list(getattr(res, "lessons", []) or []),
                    "decision": res.decision.__dict__ if res.decision else None,
                    "steps": [{"tool": s.call.name, "args": s.call.arguments, "ok": s.result.ok,
                               "output": s.result.output[:2000]} for s in res.steps],
                }
                if session is not None:
                    session.emit("done", {})
                self._send(200, payload)
            except Exception as e:  # noqa: BLE001  - a failed turn must not kill the daemon
                if session is not None:
                    session.emit("done", {})
                self._send(500, {"error": f"{e.__class__.__name__}: {e}"})
            finally:
                if rid:
                    daemon.close_session(rid)

    return Handler


def serve(rt: Runtime, port: int, *, resident: bool = False) -> Daemon:
    """Run the HTTP API. With ``resident`` the idle sweeper runs and models are released when quiet."""
    daemon = Daemon(rt)
    token = load_token(rt.cfg.home)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(daemon, token, on_shutdown=None))
    httpd.RequestHandlerClass = make_handler(daemon, token, on_shutdown=httpd.shutdown)
    httpd.daemon_threads = True
    if resident:
        daemon.start_sweeper()
    try:
        httpd.serve_forever()
    finally:
        daemon.stop()
        httpd.server_close()
    return daemon
