"""Shell, filesystem and system-information tools."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from mastisk.safety import Risk, Verdict, classify_command, classify_path_read, classify_path_write
from mastisk.tools.base import Tool, ToolContext, ToolResult

IS_MAC = sys.platform == "darwin"


def default_shell() -> str:
    for sh in ("/bin/zsh", "/bin/bash", "/bin/sh"):
        if Path(sh).exists():
            return sh
    return "sh"


def run_command(command: str, timeout: float, cwd: str | None = None) -> tuple[int, str]:
    env = {**os.environ, "PAGER": "cat", "GIT_PAGER": "cat", "TERM": "dumb", "NO_COLOR": "1",
           "HOMEBREW_NO_AUTO_UPDATE": "1", "HOMEBREW_NO_ENV_HINTS": "1"}
    try:
        p = subprocess.run(
            [default_shell(), "-c", command], capture_output=True, text=True, timeout=timeout,
            cwd=cwd or str(Path.home()), stdin=subprocess.DEVNULL, env=env, errors="replace",
        )
    except subprocess.TimeoutExpired as e:
        out = (e.stdout or "") if isinstance(e.stdout, str) else ""
        return 124, f"{out}\n[timed out after {timeout:.0f}s]"
    except FileNotFoundError as e:
        return 127, str(e)
    out = p.stdout
    if p.stderr.strip():
        out += ("\n" if out else "") + "[stderr]\n" + p.stderr
    return p.returncode, out


# ----------------------------------------------------------------------------------------- shell
def _shell_assess(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    s = ctx.cfg.safety
    return classify_command(args["command"], set(s.extra_safe_commands), s.extra_denied_patterns)


def _shell(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    timeout = float(min(args.get("timeout") or ctx.cfg.safety.shell_timeout_s, 600))
    cwd = args.get("cwd") or ctx.cwd
    if cwd:
        cwd = str(Path(cwd).expanduser())
    rc, out = run_command(args["command"], timeout, cwd)
    return ToolResult(rc == 0, f"exit_code={rc}\n{out.strip() or '(no output)'}", {"exit_code": rc})


SHELL = Tool(
    name="shell",
    description=("Run a shell command on this Mac (zsh) and return its output. Use standard macOS commands. "
                 "Prefer read-only commands; never use sudo."),
    parameters={"type": "object", "properties": {
        "command": {"type": "string", "description": "The command line to run"},
        "cwd": {"type": "string", "description": "Working directory (default: home)"},
        "timeout": {"type": "integer", "description": "Seconds before the command is killed"},
    }, "required": ["command"]},
    handler=_shell,
    risk=_shell_assess,
    examples=["run a terminal command", "check disk usage", "list running processes", "git status of my repo",
              "how much memory is used", "kill a process", "install with brew"],
    always_available=True,
    describe=lambda a: f"$ {a.get('command')}" + (f"   (in {a['cwd']})" if a.get("cwd") else ""),
)


# ----------------------------------------------------------------------------------------- files
def _read_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = Path(args["path"]).expanduser()
    if not p.exists():
        return ToolResult(False, f"No such file: {p}")
    if p.is_dir():
        return ToolResult(False, f"{p} is a directory; use list_dir")
    max_bytes = int(args.get("max_bytes") or 60_000)
    data = p.read_bytes()[:max_bytes]
    if b"\x00" in data[:4096]:
        return ToolResult(False, f"{p} looks binary ({p.stat().st_size} bytes); not shown")
    text = data.decode("utf-8", errors="replace")
    more = p.stat().st_size > max_bytes
    return ToolResult(True, text + (f"\n[... file continues; {p.stat().st_size} bytes total]" if more else ""))


READ_FILE = Tool(
    name="read_file",
    description="Read a text file and return its contents.",
    parameters={"type": "object", "properties": {
        "path": {"type": "string", "description": "File path; ~ allowed"},
        "max_bytes": {"type": "integer", "description": "Maximum bytes to read (default 60000)"},
    }, "required": ["path"]},
    handler=_read_file,
    risk=lambda a, c: classify_path_read(a["path"]),
    examples=["read this file", "show me the contents of config", "what does my zshrc say"],
)


def _list_dir(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = Path(args.get("path") or "~").expanduser()
    if not p.is_dir():
        return ToolResult(False, f"Not a directory: {p}")
    hidden = bool(args.get("show_hidden"))
    rows = []
    try:
        entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
    except PermissionError:
        return ToolResult(False, f"Permission denied: {p} (grant Full Disk Access to your terminal if needed)")
    for e in entries:
        if not hidden and e.name.startswith("."):
            continue
        try:
            size = "" if e.is_dir() else _human_size(e.stat().st_size)
        except OSError:
            size = "?"
        rows.append(f"{'d' if e.is_dir() else '-'} {size:>8}  {e.name}{'/' if e.is_dir() else ''}")
        if len(rows) >= 300:
            rows.append("... (truncated at 300 entries)")
            break
    return ToolResult(True, f"{p}\n" + ("\n".join(rows) or "(empty)"))


def _human_size(n: float) -> str:
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}P"


LIST_DIR = Tool(
    name="list_dir",
    description="List files and folders in a directory with sizes.",
    parameters={"type": "object", "properties": {
        "path": {"type": "string", "description": "Directory (default: home)"},
        "show_hidden": {"type": "boolean"},
    }, "required": []},
    handler=_list_dir,
    risk=lambda a, c: classify_path_read(a.get("path") or "~"),
    examples=["what's in my Downloads folder", "list files on the Desktop", "show folder contents"],
)


def _write_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = Path(args["path"]).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.get("append") else "w"
    with p.open(mode, encoding="utf-8") as f:
        f.write(args["content"])
    return ToolResult(True, f"{'Appended' if mode == 'a' else 'Wrote'} {len(args['content'])} chars to {p}")


WRITE_FILE = Tool(
    name="write_file",
    description="Create or overwrite a text file (or append to it).",
    parameters={"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}, "append": {"type": "boolean"},
    }, "required": ["path", "content"]},
    handler=_write_file,
    risk=lambda a, c: classify_path_write(a["path"]),
    examples=["save this to a file", "create a note file", "write a script to disk", "append to my todo file"],
    describe=lambda a: f"{'append to' if a.get('append') else 'write'} {a.get('path')} ({len(a.get('content', ''))} chars)",
)


def _search_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    query = args["query"]
    where = str(Path(args.get("folder") or "~").expanduser())
    limit = int(args.get("limit") or 30)
    if IS_MAC and shutil.which("mdfind"):
        flag = "-name" if args.get("by_name", True) else ""
        cmd = ["mdfind", "-onlyin", where] + ([flag] if flag else []) + [query]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.splitlines()
        except subprocess.TimeoutExpired:
            out = []
        return ToolResult(True, "\n".join(out[:limit]) or "No matches (Spotlight).",
                          {"count": len(out)})
    q = query.lower()
    hits: list[str] = []
    for root, dirs, files in os.walk(where):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"node_modules", "Library", ".git"}]
        for name in files + dirs:
            if q in name.lower():
                hits.append(os.path.join(root, name))
                if len(hits) >= limit:
                    return ToolResult(True, "\n".join(hits))
    return ToolResult(True, "\n".join(hits) or "No matches.")


SEARCH_FILES = Tool(
    name="search_files",
    description="Find files on this Mac by name (or by content with by_name=false) using Spotlight.",
    parameters={"type": "object", "properties": {
        "query": {"type": "string"}, "folder": {"type": "string", "description": "Search root (default: home)"},
        "by_name": {"type": "boolean"}, "limit": {"type": "integer"},
    }, "required": ["query"]},
    handler=_search_files,
    risk=Risk.READ,
    examples=["find my resume pdf", "where is the file called budget", "locate documents mentioning invoice"],
)


# ----------------------------------------------------------------------------------------- system info
_MAC_INFO = {
    "overview": "sw_vers; uname -m; sysctl -n machdep.cpu.brand_string; echo \"RAM: $(( $(sysctl -n hw.memsize) / 1073741824 )) GB\"; uptime",
    "battery": "pmset -g batt",
    "disk": "df -h / /System/Volumes/Data 2>/dev/null",
    "memory": "memory_pressure | tail -n 1; vm_stat | head -n 10",
    "cpu": "top -l 1 -n 8 -o cpu -stats pid,command,cpu,mem | tail -n 12",
    "network": "networksetup -listallhardwareports | head -n 20; ipconfig getifaddr en0 || true; scutil --dns | grep nameserver | sort -u | head -n 4",
    "processes": "ps -Ao pid,pcpu,pmem,comm -r | head -n 15",
    "apps": "ls /Applications | sed 's/\\.app$//' | head -n 200",
    "displays": "system_profiler SPDisplaysDataType | grep -E 'Resolution|Display Type|:$' | head -n 20",
}
_LINUX_INFO = {
    "overview": "uname -a; uptime", "battery": "cat /sys/class/power_supply/BAT*/capacity 2>/dev/null || echo n/a",
    "disk": "df -h /", "memory": "free -h", "cpu": "top -b -n 1 | head -n 15", "network": "ip -brief addr",
    "processes": "ps aux --sort=-%cpu | head -n 15", "apps": "ls /usr/share/applications | head -n 100",
    "displays": "echo n/a",
}


def _system_info(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    topic = args.get("topic") or "overview"
    cmd = (_MAC_INFO if IS_MAC else _LINUX_INFO)[topic]
    rc, out = run_command(cmd, 30)
    return ToolResult(rc == 0 or bool(out.strip()), out.strip() or "(no output)")


SYSTEM_INFO = Tool(
    name="system_info",
    description="Get live facts about this Mac: overview, battery, disk, memory, cpu, network, processes, apps, displays.",
    parameters={"type": "object", "properties": {
        "topic": {"type": "string", "enum": list(_MAC_INFO)},
    }, "required": ["topic"]},
    handler=_system_info,
    risk=Risk.READ,
    examples=["how much battery is left", "how much free disk space", "what's using my CPU", "my IP address",
              "how much RAM do I have", "which apps are installed", "macOS version"],
)

TOOLS = [SHELL, READ_FILE, LIST_DIR, WRITE_FILE, SEARCH_FILES, SYSTEM_INFO]
