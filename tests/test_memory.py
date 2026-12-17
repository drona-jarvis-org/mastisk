from __future__ import annotations

from conftest import FakeLLM, FakeNLI

from mastisk.embed import HashingEmbedder
from mastisk.memory import Brain, Kind, Status
from mastisk.memory.activation import (
    base_level_activation,
    forget_probability,
    recall_probability,
    redact_secrets,
)


def test_new_rehearse_and_persist(brain, cfg, clock):
    m, a = brain.remember("The user prefers dark mode everywhere", Kind.SEMANTIC)
    assert a == "new"
    m2, a2 = brain.remember("The user prefers dark mode everywhere", Kind.SEMANTIC)
    assert a2 == "rehearsed" and m2.id == m.id and m2.access_count == 1
    brain.close()
    b2 = Brain(cfg, HashingEmbedder(cfg.embed.dim), clock=clock)
    assert b2.get(m.id).access_count == 1
    assert b2.recall("dark mode").items[0].memory.id == m.id
    b2.close()


def test_hot_tier_fast_path(brain):
    brain.remember("Project falcon lives in ~/code/falcon", Kind.SEMANTIC)
    res = brain.recall("Project falcon lives in ~/code/falcon")
    assert res.tier == "hot" and res.items


def test_activation_recency_and_frequency(brain, clock):
    m, _ = brain.remember("fact A", Kind.SEMANTIC)
    a_now = base_level_activation(m, clock(), 0.5)
    clock.advance(86400 * 7)
    a_week = base_level_activation(m, clock(), 0.5)
    assert a_week < a_now
    for _ in range(5):
        brain.reinforce(m.id)
    assert base_level_activation(m, clock(), 0.5) > a_week


def test_recall_probability_drops_and_pinned_never_forgotten(brain, cfg, clock):
    m, _ = brain.remember("ephemeral thing", Kind.EPISODIC, importance=0.1)
    core, _ = brain.remember("pinned core", Kind.CORE, pinned=True)
    p0 = recall_probability(m, clock(), cfg.memory)
    clock.advance(86400 * 60)
    assert recall_probability(m, clock(), cfg.memory) < p0
    assert forget_probability(m, clock(), cfg.memory) > 0
    assert forget_probability(core, clock(), cfg.memory) == 0


def test_sleep_fades_then_purges_but_keeps_important(brain, clock):
    weak = [brain.remember(f"ran ls in folder number {i}", Kind.EPISODIC, importance=0.05)[0] for i in range(30)]
    strong, _ = brain.remember("User's daughter is named Asha", Kind.SEMANTIC, importance=1.0)
    core, _ = brain.remember("macOS how-to battery: pmset -g batt", Kind.CORE, pinned=True)
    clock.advance(86400 * 90)
    for _ in range(10):
        brain.sleep(None)
    faded = sum(1 for m in weak if brain.get(m.id) is None or brain.get(m.id).status == Status.DORMANT)
    assert faded >= 20
    assert brain.get(strong.id).status == Status.ACTIVE
    assert brain.get(core.id).status == Status.ACTIVE
    clock.advance(86400 * 40)
    rep = brain.sleep(None)
    assert rep.purged > 0
    assert sum(1 for m in weak if brain.get(m.id) is None) >= 20


def test_dormant_memory_revives_with_savings(brain, clock):
    m, _ = brain.remember("The wifi password hint is on the fridge", Kind.SEMANTIC)
    brain.set_dormant(m.id)
    assert not brain.recall("wifi password hint fridge").items
    m2, action = brain.remember("The wifi password hint is on the fridge", Kind.SEMANTIC)
    assert action == "revived" and m2.id == m.id and m2.access_count >= 4
    assert brain.recall("wifi password hint fridge").items


def test_interference_newer_overshadows_older(brain, clock):
    old, _ = brain.remember("The team standup meeting is at 10am every day", Kind.SEMANTIC, dedupe=False)
    clock.advance(3600)
    new, _ = brain.remember("The team standup meeting is at 10am every day!", Kind.SEMANTIC, dedupe=False)
    res = brain.recall("when is the team standup meeting", use_hot_fast_path=False)
    ids = [r.memory.id for r in res.items]
    assert ids[0] == new.id
    assert any(r.overshadowed for r in res.items if r.memory.id == old.id)


def test_nli_supersedes_contradicted_fact(cfg, clock):
    b = Brain(cfg, HashingEmbedder(cfg.embed.dim), clock=clock, nli=FakeNLI())
    old, _ = b.remember("The user likes coffee in the morning", Kind.SEMANTIC)
    clock.advance(60)
    new, action = b.remember("The user does not like coffee in the morning", Kind.SEMANTIC)
    assert action == "updated"
    assert b.get(old.id).status == Status.DORMANT and b.get(old.id).superseded_by == new.id
    b.close()


def test_consolidation_creates_semantic_facts(brain, clock):
    for i in range(3):
        brain.remember(f"User asked to open VS Code in ~/work/api project, attempt {i}", Kind.EPISODIC)
    clock.advance(3 * 3600)
    llm = FakeLLM([{"facts": [{"text": "The user's main project is ~/work/api and they edit it in VS Code",
                               "importance": 0.8}]}])
    rep = brain.sleep(llm)
    assert rep.facts_created == 1 and rep.clusters >= 1
    sem = list(brain.memories(kind=Kind.SEMANTIC))
    assert any("~/work/api" in m.content for m in sem)
    assert all(m.consolidated for m in brain.memories(kind=Kind.EPISODIC))


def test_reconcile_with_llm_judge(brain, clock):
    a, _ = brain.remember("The user's editor of choice is Vim for coding", Kind.SEMANTIC, dedupe=False)
    a.meta["reconciled"] = True
    brain.update(a)
    clock.advance(3600)
    brain.remember("The user's editor of choice is now VS Code for coding", Kind.SEMANTIC, dedupe=False)
    rep = brain.sleep(FakeLLM([{"relation": "update"}] * 5))
    assert rep.superseded == 1
    assert brain.get(a.id).status == Status.DORMANT


def test_secrets_are_redacted(brain):
    m, _ = brain.remember("my api_key=sk-abcdefghijklmnopqrstuvwx and password: hunter2", Kind.SEMANTIC)
    assert "hunter2" not in m.content and "sk-abc" not in m.content
    assert "[REDACTED]" in redact_secrets("token: abc123")


def test_keyword_recall_finds_exact_command(brain):
    brain.remember_many([{"content": f"Command `tool{i}` does thing number {i}", "kind": "core", "pinned": True}
                         for i in range(50)])
    brain.remember_many([{"content": "Command `pmset` controls power management settings", "kind": "core",
                          "pinned": True}])
    res = brain.recall("pmset", use_hot_fast_path=False)
    assert "pmset" in res.items[0].memory.content
