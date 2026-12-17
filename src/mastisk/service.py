"""macOS LaunchAgent: the brain sleeps every night (consolidate, reconcile, forget) without the user doing anything."""

from __future__ import annotations

import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

LABEL = "com.mastisk-brain.sleep"


def plist_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def mastisk_executable() -> str:
    exe = shutil.which("mastisk")
    return exe or f"{sys.executable} -m mastisk"


def build_plist(hour: int, minute: int, logs_dir: Path) -> dict:
    exe = mastisk_executable().split()
    return {
        "Label": LABEL,
        "ProgramArguments": [*exe, "sleep", "--quiet"],
        "StartCalendarInterval": {"Hour": hour, "Minute": minute},
        "StandardOutPath": str(logs_dir / "sleep.out.log"),
        "StandardErrorPath": str(logs_dir / "sleep.err.log"),
        "ProcessType": "Background",
        "LowPriorityIO": True,
        "Nice": 10,
    }


def install(hour: int, minute: int, logs_dir: Path) -> Path:
    if sys.platform != "darwin":
        raise RuntimeError("LaunchAgents are macOS-only; on Linux add `mastisk sleep` to cron instead")
    path = plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["launchctl", "unload", str(path)], capture_output=True)
    with path.open("wb") as f:
        plistlib.dump(build_plist(hour, minute, logs_dir), f)
    subprocess.run(["launchctl", "load", str(path)], check=True, capture_output=True)
    return path


def uninstall() -> bool:
    path = plist_path()
    if not path.exists():
        return False
    subprocess.run(["launchctl", "unload", str(path)], capture_output=True)
    path.unlink()
    return True


def status() -> str:
    if not plist_path().exists():
        return "not installed"
    out = subprocess.run(["launchctl", "list"], capture_output=True, text=True).stdout
    return "installed and loaded" if LABEL in out else "installed (not loaded)"
