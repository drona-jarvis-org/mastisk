"""The loopback API as a client actually sees it: a real socket, a real bearer token, a real client.

`mastisk chat` is now a client of this API — every slash command is one of these endpoints — so the
contract each one returns is what the terminal renders. A unit test on the handler would not catch a
field the chat UI reads but the server never sends; driving DaemonClient over a live port does.
"""

from __future__ import annotations

import threading
from http.server import ThreadingHTTPServer

import httpx
import pytest
from conftest import FakeLLM, tool_call

from mastisk.agent import Agent
from mastisk.client import DaemonAuthError, DaemonClient, DaemonDown
from mastisk.daemon import Daemon
from mastisk.memory import Kind
from mastisk.runtime import Runtime
from mastisk.server import load_token, make_handler
from mastisk.tools import build_registry


@pytest.fixture
def api(cfg, brain):
    """A daemon on a real ephemeral port, with a client pointed at it."""
    cfg.ensure_dirs()
    reg = build_registry(include_web=False, include_mac=False)
    llm = FakeLLM(["ok"])
    rt = Runtime(cfg, brain, llm, reg, Agent(cfg, brain, llm, reg, confirm=lambda *a: False))
    daemon = Daemon(rt)
    token = load_token(cfg.home)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(daemon, token))
    httpd.daemon_threads = True
    cfg.daemon.port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield DaemonClient(cfg), daemon, llm
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_status_and_info_describe_the_running_brain(api):
    client, _, _ = api
    assert client.alive()
    info = client.info()
    # the chat banner reads exactly these keys
    for key in ("version", "model", "device", "safety_mode", "active", "llm_ok"):
        assert key in info, key
    assert info["llm_ok"] is True


def test_a_stale_token_is_re_read_once_before_giving_up(api):
    """The daemon writes api_token as it boots, so a client built first must not cache the miss."""
    client, _, _ = api
    client._token = "stale-from-before-the-daemon-booted"
    assert client.info()["llm_ok"] is True  # re-read the file and recovered


def test_a_wrong_token_is_not_mistaken_for_a_dead_daemon(api, monkeypatch):
    """The failure that cost an afternoon: a 401 must not look like 'nothing is listening'."""
    client, _, _ = api
    monkeypatch.setattr(client, "_tok", lambda: "not-the-token")
    with pytest.raises(DaemonAuthError):
        client.info()


def test_no_daemon_raises_daemon_down(cfg):
    cfg.daemon.port = 9  # discard: nothing serves HTTP here
    with pytest.raises(DaemonDown):
        DaemonClient(cfg).require()


def test_recall_returns_every_column_the_memory_table_prints(api, brain):
    client, _, _ = api
    brain.remember("The espresso machine needs descaling monthly.", Kind.SEMANTIC)
    res = client.recall("espresso descaling", k=5, reinforce=False)
    assert res["tier"] and "elapsed_ms" in res
    row = res["items"][0]
    for key in ("id", "kind", "content", "score", "relevance", "recall_prob", "overshadowed"):
        assert key in row, key


def test_recent_returns_every_column_the_recent_table_prints(api, brain):
    client, _, _ = api
    brain.remember("Bought a new keyboard.", Kind.EPISODIC)
    row = client.recent(5)[0]
    for key in ("id", "kind", "age", "importance", "uses", "content"):
        assert key in row, key


def test_forget_removes_a_memory_and_reports_a_miss(api, brain):
    client, _, _ = api
    mem, _ = brain.remember("A fact worth dropping.", Kind.SEMANTIC)
    assert client.forget(mem.id)["ok"] is True
    assert brain.get(mem.id) is None
    assert client.forget("deadbeef")["ok"] is False


def test_mode_changes_the_gate_and_rejects_nonsense(api):
    client, daemon, _ = api
    assert client.set_mode("strict")["mode"] == "strict"
    assert daemon.rt.cfg.safety.mode == "strict"  # the gate reads this on every tool call
    with pytest.raises(httpx.HTTPStatusError):
        client.set_mode("yolo")
    assert daemon.rt.cfg.safety.mode == "strict"


def test_ask_streams_events_and_round_trips_a_confirmation(api, tmp_path):
    """The whole point of the daemon: a gated tool asks the client's terminal and obeys the answer.

    `rm` is WRITE risk, so `balanced` mode must stop and ask — and the asking happens in a process with
    no terminal, over two HTTP connections, before the file is allowed to go.
    """
    client, _, llm = api
    sentinel = tmp_path / "sentinel"
    sentinel.write_text("delete me")
    llm.script = [tool_call("shell", command=f"rm -f {sentinel}"), "Deleted it."]
    asked: list[tuple[str, str]] = []
    events: list[str] = []

    payload = client.ask("delete the sentinel", on_event=lambda k, d: events.append(k),
                         confirm=lambda tool, desc, risk, reason: asked.append((tool, risk)) or True)
    assert payload["answer"] == "Deleted it."
    assert asked == [("shell", "WRITE")]
    assert payload["steps"][0]["ok"] is True
    assert not sentinel.exists()
    assert "tool_start" in events


def test_a_denied_tool_does_not_run(api, tmp_path):
    client, _, llm = api
    sentinel = tmp_path / "keep-me"
    sentinel.write_text("still here")
    llm.script = [tool_call("shell", command=f"rm -f {sentinel}"), "I was not allowed to."]
    payload = client.ask("delete the sentinel", confirm=lambda *a: False)
    assert payload["steps"][0]["ok"] is False
    assert payload["steps"][0].get("output", "").startswith("The user declined")
    assert sentinel.read_text() == "still here"
    assert payload["answer"] == "I was not allowed to."


def test_without_an_rid_a_gated_tool_is_declined(api, tmp_path):
    """An unattended API client has no terminal to ask: the gate must refuse, not auto-approve."""
    client, _, llm = api
    sentinel = tmp_path / "unattended"
    sentinel.write_text("still here")
    llm.script = [tool_call("shell", command=f"rm -f {sentinel}"), "I could not."]
    payload = client._post("/ask", {"message": "delete it"}, timeout=30.0)  # no rid
    assert payload["steps"][0]["ok"] is False
    assert sentinel.read_text() == "still here"


def test_reset_clears_the_shared_conversation(api):
    """ask and chat share one history in the daemon, so /reset has to reach it."""
    client, daemon, llm = api
    llm.script = ["first", "second"]
    client.ask("hello")
    assert daemon.rt.agent.history
    client.reset()
    assert not daemon.rt.agent.history


def test_unload_reports_what_it_released_and_status_agrees(api):
    client, _, _ = api
    freed = client.unload()["freed"]
    assert isinstance(freed, list)
    assert not any(client.status()["models"].values())
