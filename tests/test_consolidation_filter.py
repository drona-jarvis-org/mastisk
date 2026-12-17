"""A reading is not knowledge.

The consolidation prompt already forbids transient details, but the 0.8B model that distils clusters
ignored it: one "how much space do I have?" became the durable fact "Your machine has 8.7 GB of free
space", wrong within the hour and recalled as fact thereafter. These pin the filter that catches it —
and, just as important, the capacity facts it must never touch, since the difference is the qualifier
("free", "used") and not the number.
"""

from __future__ import annotations

import pytest
from conftest import FakeLLM

from mastisk.memory import Kind
from mastisk.memory.consolidation import is_volatile


@pytest.mark.parametrize("fact", [
    "Your machine has 8.7 GB of free space on the /System/Volumes/Data partition.",
    "Free space on the data partition is 5.7 GB.",
    "The battery is at 82 percent.",
    "Battery charge remaining: 41%.",
    "CPU load average is 1.24 over the last minute.",
    "Memory usage is around 11 GB.",
    "The disk is 73% full.",
    "Your IP address is 192.168.1.42.",
    "The machine has been up for 3 days.",
    "It is now 16:45.",
    "Today is 7 December 2026.",
])
def test_readings_that_change_on_their_own_are_dropped(fact):
    assert is_volatile(fact)


@pytest.mark.parametrize("fact", [
    # installed capacity is durable: the number alone must never be the trigger
    "You are running macOS 15.1 (version 24B83) on an Apple M3 chip with 16 GB of RAM.",
    "This Mac has a 512 GB SSD.",
    "The user has 3 active side projects.",
    # and nothing without a reading at all
    "I am a private assistant running locally on your Mac.",
    "The user prefers ripgrep over grep.",
    "The user is currently working on the mastisk project.",
    "The user declined the use of bc for calculating 7 times 6.",
    "To open an app from the terminal, use open -a with the app name.",
])
def test_durable_facts_survive(fact):
    assert not is_volatile(fact)


def test_sleep_drops_a_volatile_fact_and_keeps_a_durable_one(cfg, brain, clock):
    """End to end: the distiller offers both, only one is stored, and the report says so."""
    for i in range(3):
        brain.remember(f"User asked: how much space do I have? Actions: shell(df -h)->ok ({i})", Kind.EPISODIC)
    clock.advance(cfg.memory.consolidation_min_age_h * 3600 + 60)

    llm = FakeLLM([{"facts": [
        {"text": "Your machine has 8.7 GB of free space on the /System/Volumes/Data partition.",
         "importance": 0.6},
        {"text": "The user checks free disk space from the terminal with df -h.", "importance": 0.6},
    ]}] * 8)
    rep = brain.sleep(llm)

    assert rep.facts_dropped == 1
    stored = [m.content for m in brain.memories() if m.kind == Kind.SEMANTIC]
    assert any("df -h" in c for c in stored), "the habit is durable and must be kept"
    assert not any("8.7 GB" in c for c in stored), "the reading must not be stored"
    assert "dropped=1" in rep.summary()
