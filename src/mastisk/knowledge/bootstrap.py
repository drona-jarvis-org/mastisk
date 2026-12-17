"""Day 0: give the brain innate knowledge of this machine, its commands, and its own abilities.

Three layers, all stored as pinned CORE memories (never forgotten):

1. Machine profile  – model, chip, RAM, macOS version, shell, installed apps, Homebrew packages.
2. How-to library   – a curated set of reliable macOS commands (knowledge/mac_commands.json).
3. Command catalog  – every command on PATH that has a man-page summary (``man -k``), so the agent knows what
                      tools exist on *this* Mac, not a generic one.
Plus self-knowledge: one memory per tool describing what the agent itself can do.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

from mastisk.log import get_logger
from mastisk.memory import Brain, Kind, Status

log = get_logger("bootstrap")

BOOTSTRAP_VERSION = "1"
IS_MAC = sys.platform == "darwin"


def _run(cmd: str, timeout: float = 20) -> str:
    try:
        p = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, text=True, timeout=timeout,
                           stdin=subprocess.DEVNULL, errors="replace")
        return p.stdout.strip()
    except (subprocess.TimeoutExpired, OSError):
        return ""


@dataclass
class MachineProfile:
    facts: dict[str, str] = field(default_factory=dict)
    apps: list[str] = field(default_factory=list)
    brew_formulae: list[str] = field(default_factory=list)
    brew_casks: list[str] = field(default_factory=list)
    dev_tools: list[str] = field(default_factory=list)

    def summary(self) -> str:
        f = self.facts
        parts = [f.get("model"), f.get("chip"), f.get("ram"), f.get("os"), f.get("arch")]
        line = ", ".join(p for p in parts if p)
        extras = f"user {f.get('user')}, shell {f.get('shell')}, home {f.get('home')}"
        return f"{line}; {extras}".strip("; ")


def discover_machine() -> MachineProfile:
    prof = MachineProfile()
    f = prof.facts
    f["user"] = os.environ.get("USER", "")
    f["home"] = str(Path.home())
    f["shell"] = Path(os.environ.get("SHELL", "/bin/zsh")).name
    f["arch"] = platform.machine()
    if IS_MAC:
        f["os"] = f"macOS {_run('sw_vers -productVersion')} ({_run('sw_vers -buildVersion')})"
        hw = _run("system_profiler SPHardwareDataType", timeout=30)
        for key, label in (("Model Name", "model"), ("Chip", "chip"), ("Processor Name", "chip"), ("Memory", "ram")):
            m = re.search(rf"{key}:\s*(.+)", hw)
            if m and label not in f:
                f[label] = m.group(1).strip() + (" RAM" if label == "ram" else "")
        if "chip" not in f:
            f["chip"] = _run("sysctl -n machdep.cpu.brand_string")
        f["cpu_cores"] = _run("sysctl -n hw.ncpu")
        f["disk"] = _run("df -h /System/Volumes/Data | tail -n 1 | awk '{print $2\" total, \"$4\" free\"}'")
        apps: set[str] = set()
        for d in ("/Applications", "/System/Applications", "/System/Applications/Utilities",
                  str(Path.home() / "Applications")):
            p = Path(d)
            if p.is_dir():
                apps |= {e.stem for e in p.iterdir() if e.suffix == ".app"}
        prof.apps = sorted(apps, key=str.lower)
    else:
        f["os"] = f"{platform.system()} {platform.release()}"
        f["chip"] = platform.processor() or platform.machine()
        try:
            mem_kb = int(re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1))  # type: ignore[union-attr]
            f["ram"] = f"{round(mem_kb / 1048576)} GB RAM"
        except (OSError, AttributeError, ValueError):
            pass
    if shutil.which("brew"):
        prof.brew_formulae = _run("brew list --formula -1", timeout=60).split()
        prof.brew_casks = _run("brew list --cask -1", timeout=60).split()
    for tool in ("git", "python3", "node", "npm", "docker", "code", "ollama", "uv", "go", "cargo", "java",
                 "xcodebuild", "kubectl", "terraform", "aws", "gcloud", "gh", "ffmpeg", "jq"):
        if shutil.which(tool):
            prof.dev_tools.append(tool)
    return prof


def _chunks(items: list[str], n: int) -> list[list[str]]:
    return [items[i : i + n] for i in range(0, len(items), n)]


def profile_memories(prof: MachineProfile) -> list[dict[str, Any]]:
    base = {"kind": Kind.CORE, "pinned": True, "source": "bootstrap", "tags": ["machine"]}
    out = [{**base, "content": f"This computer: {prof.summary()}.", "importance": 0.8}]
    f = prof.facts
    if f.get("disk"):
        out.append({**base, "content": f"Main disk at bootstrap: {f['disk']}.", "importance": 0.4})
    if f.get("cpu_cores"):
        out.append({**base, "content": f"CPU has {f['cpu_cores']} cores.", "importance": 0.3})
    for chunk in _chunks(prof.apps, 40):
        out.append({**base, "content": "Installed applications: " + ", ".join(chunk) + ".", "importance": 0.5,
                    "tags": ["machine", "apps"]})
    for chunk in _chunks(prof.brew_formulae, 60):
        out.append({**base, "content": "Homebrew command-line packages installed: " + ", ".join(chunk) + ".",
                    "importance": 0.4, "tags": ["machine", "brew"]})
    for chunk in _chunks(prof.brew_casks, 60):
        out.append({**base, "content": "Homebrew apps (casks) installed: " + ", ".join(chunk) + ".",
                    "importance": 0.4, "tags": ["machine", "brew"]})
    if prof.dev_tools:
        out.append({**base, "content": "Developer tools available: " + ", ".join(prof.dev_tools) + ".",
                    "importance": 0.5, "tags": ["machine", "dev"]})
    return out


def howto_memories() -> list[dict[str, Any]]:
    data = json.loads(resources.files("mastisk.knowledge").joinpath("mac_commands.json").read_text())
    out = []
    for entry in data:
        task, cmd = entry[0], entry[1]
        note = f" ({entry[2]})" if len(entry) > 2 else ""
        out.append({"kind": Kind.CORE, "pinned": True, "source": "bootstrap", "importance": 0.6,
                    "tags": ["howto"], "content": f"macOS how-to — {task}: `{cmd}`{note}"})
    return out


_MAN_LINE = re.compile(r"^(?P<names>[^-]+?)\s+-\s+(?P<desc>.+)$")


def path_commands() -> set[str]:
    names: set[str] = set()
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = Path(d)
        if not p.is_dir():
            continue
        try:
            for e in p.iterdir():
                if os.access(e, os.X_OK) and not e.is_dir():
                    names.add(e.name)
        except OSError:
            continue
    return names


def catalog_memories(max_commands: int) -> list[dict[str, Any]]:
    on_path = path_commands()
    if not on_path:
        return []
    raw = _run("man -k . 2>/dev/null", timeout=90)
    described: dict[str, str] = {}
    for line in raw.splitlines():
        m = _MAN_LINE.match(line.strip())
        if not m:
            continue
        desc = m.group("desc").strip()
        for name in re.split(r",\s*", m.group("names")):
            name = re.sub(r"\(.*?\)", "", name).strip()
            if name in on_path and name not in described:
                described[name] = desc
    items = sorted(described.items())[:max_commands]
    return [{"kind": Kind.CORE, "pinned": True, "source": "bootstrap", "importance": 0.25, "tags": ["command"],
             "content": f"Command `{name}` is available on this Mac: {desc}"} for name, desc in items]


def self_knowledge(tool_descriptions: list[tuple[str, str]]) -> list[dict[str, Any]]:
    return [{"kind": Kind.CORE, "pinned": True, "source": "bootstrap", "importance": 0.5, "tags": ["self"],
             "content": f"I (Mastisk) have a `{name}` tool: {desc}"} for name, desc in tool_descriptions]


def is_bootstrapped(brain: Brain) -> bool:
    return brain.store.kv_get("bootstrap_version") == BOOTSTRAP_VERSION


def bootstrap(
    brain: Brain,
    tool_descriptions: list[tuple[str, str]],
    discover_commands: bool = True,
    max_commands: int = 2500,
    refresh: bool = False,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, int]:
    if refresh:
        old = [m.id for m in brain.memories(status=None, kind=Kind.CORE) if m.source == "bootstrap"]
        brain.hard_delete(old)
    elif is_bootstrapped(brain):
        return {"skipped": 1}
    prof = discover_machine()
    brain.store.kv_set("machine_profile", prof.summary())
    brain.store.kv_set("machine_facts", json.dumps(prof.facts))
    groups = {
        "machine": profile_memories(prof),
        "howto": howto_memories(),
        "self": self_knowledge(tool_descriptions),
        "commands": catalog_memories(max_commands) if discover_commands else [],
    }
    counts: dict[str, int] = {}
    for name, items in groups.items():
        cb = (lambda done, total, n=name: progress(n, done, total)) if progress else None
        counts[name] = brain.remember_many(items, progress=cb) if items else 0
    brain.store.kv_set("bootstrap_version", BOOTSTRAP_VERSION)
    log.info("bootstrap complete: %s (active core=%d)", counts,
             sum(1 for _ in brain.memories(Status.ACTIVE, Kind.CORE)))
    return counts
