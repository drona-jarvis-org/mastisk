"""Wires the pieces together: config -> brain (+ CPU models) -> LLMs -> tools -> agent."""

from __future__ import annotations

import sys
from dataclasses import dataclass

from mastisk.agent import Agent
from mastisk.agent.loop import EventFn, deny_all
from mastisk.config import Config, load_config
from mastisk.knowledge import bootstrap, is_bootstrapped
from mastisk.llm import LLM, make_llm
from mastisk.log import setup_logging
from mastisk.memory import Brain
from mastisk.tools import ToolRegistry, build_registry
from mastisk.tools.base import AskFn, ConfirmFn, no_one_to_ask


@dataclass
class Runtime:
    cfg: Config
    brain: Brain
    llm: LLM
    registry: ToolRegistry
    agent: Agent

    @classmethod
    def create(cls, cfg: Config | None = None, confirm: ConfirmFn = deny_all, on_event: EventFn | None = None,
               verbose: bool = False, auto_bootstrap: bool = True, ask: AskFn = no_one_to_ask) -> Runtime:
        cfg = cfg or load_config()
        cfg.ensure_dirs()
        setup_logging(cfg.logs_dir, verbose)
        brain = Brain.open(cfg)
        llm = make_llm(cfg.llm)
        registry = build_registry(include_web=cfg.web.enabled, include_mac=sys.platform == "darwin")
        if auto_bootstrap and not is_bootstrapped(brain):
            bootstrap(brain, [(t.name, t.description) for t in registry.all()],
                      discover_commands=cfg.bootstrap.discover_path_commands,
                      max_commands=cfg.bootstrap.max_commands)
        agent = Agent(cfg, brain, llm, registry, confirm=confirm, ask=ask, on_event=on_event)
        return cls(cfg, brain, llm, registry, agent)

    def close(self) -> None:
        self.brain.close()
