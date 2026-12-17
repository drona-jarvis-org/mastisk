"""Thin client for a resident Mastisk daemon.

Both ``mastisk ask`` and ``mastisk chat`` run on this: the interactive session's slash commands are
plain endpoint calls, so a chat REPL loads no models of its own and shares the daemon's conversation.

``/ask`` blocks for the whole turn, so the live event stream and the confirmation round-trip run on a
second connection: a poller thread reads ``/events`` while the main thread waits on the answer. When the
daemon reports a gated tool the poller prompts through ``confirm_fn`` — on the client's own terminal —
and posts the verdict back, which releases the tool waiting inside the daemon.
"""

from __future__ import annotations

import contextlib
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from mastisk.config import Config

EventFn = Callable[[str, dict[str, Any]], None]
ConfirmFn = Callable[[str, str, str, str], bool]  # (tool, description, risk, reason) -> approved?
AnswerFn = Callable[[str, str], str]  # (question, reason) -> the user's typed answer


class DaemonDown(RuntimeError):
    """No daemon is listening on the configured port."""


def read_token(home: Path) -> str:
    path = home / "api_token"
    return path.read_text().strip() if path.exists() else ""


class DaemonAuthError(RuntimeError):
    """A daemon is listening but rejected our bearer token."""


class DaemonClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.base = f"http://127.0.0.1:{cfg.daemon.port}"
        self._token = ""

    # ------------------------------------------------------------------ plumbing
    def _tok(self) -> str:
        # Read lazily and cache: the daemon writes api_token as it boots, which may be after a client
        # for it was constructed. Caching the empty string there would 401 every later request.
        if not self._token:
            self._token = read_token(self.cfg.home)
        return self._token

    def _request(self, method: str, path: str, *, timeout: float | None, **kw: Any) -> Any:
        url = f"{self.base}{path}"
        for attempt in (0, 1):
            headers = {"Authorization": f"Bearer {self._tok()}"}
            r = httpx.request(method, url, headers=headers, timeout=timeout, **kw)
            if r.status_code == 401 and attempt == 0:
                self._token = ""  # token file may have appeared or rotated; re-read once
                continue
            if r.status_code == 401:
                raise DaemonAuthError(
                    f"The daemon on 127.0.0.1:{self.cfg.daemon.port} rejected our token "
                    f"({self.cfg.home / 'api_token'}). Restart it with:  mastisk stop && mastisk start")
            r.raise_for_status()
            return r.json()
        raise AssertionError("unreachable")

    def _get(self, path: str, timeout: float | None = 10.0, **params: Any) -> Any:
        return self._request("GET", path, timeout=timeout, params=params)

    def _post(self, path: str, body: dict[str, Any] | None = None, timeout: float | None = 30.0) -> Any:
        return self._request("POST", path, timeout=timeout, json=body or {})

    # ------------------------------------------------------------------ lifecycle
    def status(self, timeout: float = 2.0) -> dict[str, Any] | None:
        """Daemon status, or None if nothing is listening."""
        try:
            return self._get("/status", timeout=timeout)
        except (httpx.TransportError, OSError):
            return None  # nothing listening

    def alive(self, timeout: float = 2.0) -> bool:
        return self.status(timeout) is not None

    def require(self) -> dict[str, Any]:
        st = self.status()
        if st is None:
            raise DaemonDown(
                f"No Mastisk daemon on 127.0.0.1:{self.cfg.daemon.port}.\n"
                "Start one with:  mastisk start"
            )
        return st

    def info(self) -> dict[str, Any]:
        """Models, device, safety mode, LLM health and memory count — the chat banner."""
        return self._get("/info")

    def unload(self) -> dict[str, Any]:
        return self._post("/unload")

    def reset(self) -> dict[str, Any]:
        return self._post("/reset")

    def shutdown(self) -> None:
        # the daemon going away mid-request is the expected outcome here
        with contextlib.suppress(httpx.HTTPError, OSError):
            self._post("/shutdown", timeout=5.0)

    # ------------------------------------------------------------------ memory
    def stats(self) -> dict[str, Any]:
        return self._get("/stats")

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        return self._get("/recent", n=n).get("items") or []

    def recall(self, query: str, k: int = 8, reinforce: bool = True) -> dict[str, Any]:
        return self._post("/recall", {"query": query, "k": k, "reinforce": reinforce})

    def set_think(self, on: bool) -> dict[str, Any]:
        return self._post("/think", {"on": on})

    def forget(self, mem_id: str, hard: bool = True) -> dict[str, Any]:
        return self._post("/forget", {"id": mem_id, "hard": hard})

    def sleep(self) -> dict[str, Any]:
        # a sleep cycle re-reads and rewrites the whole store: it takes as long as it takes
        return self._post("/sleep", timeout=None)

    def set_mode(self, mode: str) -> dict[str, Any]:
        return self._post("/mode", {"mode": mode})

    # ------------------------------------------------------------------ asking
    def ask(self, message: str, on_event: EventFn | None = None, confirm: ConfirmFn | None = None,
            timeout: float | None = None, answer: AnswerFn | None = None) -> dict[str, Any]:
        rid = uuid.uuid4().hex[:12]
        stop = threading.Event()

        def poll() -> None:
            while not stop.is_set():
                try:
                    payload = self._get("/events", timeout=35.0, rid=rid, wait=25)
                except httpx.HTTPStatusError as e:
                    if e.response.status_code == 404:
                        continue  # session not registered yet, or already finished
                    return
                except (httpx.HTTPError, OSError):
                    return
                for ev in payload.get("events", []):
                    kind, data = ev.get("kind", ""), ev.get("data") or {}
                    if kind == "done":
                        return
                    if kind == "confirm":
                        allow = bool(confirm and confirm(data.get("tool", ""), data.get("description", ""),
                                                         data.get("risk", "DENY"), data.get("reason", "")))
                        try:
                            self._post("/confirm", {"rid": rid, "id": data.get("id"), "allow": allow})
                        except (httpx.HTTPError, OSError):
                            return
                    elif kind == "ask":
                        text = answer(data.get("question", ""), data.get("reason", "")) if answer else ""
                        try:
                            self._post("/answer", {"rid": rid, "id": data.get("id"), "text": text or ""})
                        except (httpx.HTTPError, OSError):
                            return
                    elif on_event:
                        on_event(kind, data)

        poller = threading.Thread(target=poll, name="mastisk-events", daemon=True)
        poller.start()
        try:
            return self._post("/ask", {"message": message, "rid": rid}, timeout=timeout)
        finally:
            stop.set()
            poller.join(timeout=2.0)
