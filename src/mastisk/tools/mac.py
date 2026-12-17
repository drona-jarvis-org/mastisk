"""macOS-native tools: open things, AppleScript, notifications, clipboard."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Any

from mastisk.safety import Risk, Verdict
from mastisk.tools.base import Tool, ToolContext, ToolResult

IS_MAC = sys.platform == "darwin"


def _osascript(script: str, timeout: float = 30) -> tuple[int, str]:
    p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout + (("\n" + p.stderr) if p.stderr.strip() else "")).strip()


def _as_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _mac_only(fn):
    def wrapper(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        if not IS_MAC:
            return ToolResult(False, "This tool only works on macOS.")
        return fn(args, ctx)
    return wrapper


@_mac_only
def _open(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    target, app = args["target"], args.get("app")
    cmd = ["open", "-a", app, target] if app else (["open", "-a", target] if args.get("is_app") else ["open", target])
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    return ToolResult(p.returncode == 0, (p.stdout + p.stderr).strip() or f"Opened {target}")


OPEN = Tool(
    name="open",
    description="Open an application, file, folder or URL on the Mac (like double-clicking it).",
    parameters={"type": "object", "properties": {
        "target": {"type": "string", "description": "App name, path or URL"},
        "is_app": {"type": "boolean", "description": "true if target is an application name"},
        "app": {"type": "string", "description": "Open target with this application"},
    }, "required": ["target"]},
    handler=_open,
    risk=Risk.ACTION,
    examples=["open Safari", "launch Spotify", "open this folder in Finder", "open a website in the browser"],
)

# AppleScript has no bare commands, so a script starting with one of these is a shell command that the
# model has handed to the wrong tool. osascript answers that with "6:9: syntax error", which taught the
# model nothing — it tried AppleScript again, then told the user it could not open an app it can open.
_SHELL_NOT_APPLESCRIPT = re.compile(
    r"^\s*(?:sudo\s+)?(open|ls|cd|cat|echo|grep|awk|sed|rm|cp|mv|mkdir|touch|which|pwd|df|du|ps|kill|"
    r"curl|wget|defaults|osascript|say|pbcopy|pbpaste|system_profiler|sw_vers|networksetup)\b", re.I)

_BETTER_TOOL = {"open": "open", "say": "say via applescript's 'say' keyword", "pbcopy": "clipboard_set",
                "pbpaste": "clipboard_get", "system_profiler": "system_info", "sw_vers": "system_info"}


def _applescript_check(args: dict[str, Any]) -> str | None:
    m = _SHELL_NOT_APPLESCRIPT.match(str(args.get("script", "")))
    if not m:
        return None
    cmd = m.group(1).lower()
    better = _BETTER_TOOL.get(cmd, "shell")
    hint = (" — for example target='Google Chrome', is_app=true to launch an app"
            if better == "open" else "")
    return f"`{cmd}` is a shell command, not AppleScript. Use the `{better}` tool instead{hint}."


_DANGEROUS_AS = re.compile(r"do shell script|administrator privileges|keystroke|key code|System Events.*(delete|click)|"
                           r"empty (the )?trash|delete every|password", re.I | re.S)


def _applescript_assess(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    if _DANGEROUS_AS.search(args["script"]):
        return Verdict(Risk.DANGEROUS, "AppleScript that runs shell code, types keys, or deletes")
    return Verdict(Risk.WRITE, "AppleScript can control any app")


@_mac_only
def _applescript(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    rc, out = _osascript(args["script"], timeout=60)
    return ToolResult(rc == 0, out or "(done)")


APPLESCRIPT = Tool(
    name="applescript",
    description=("Run AppleScript to control Mac apps (Music, Finder, Mail, Calendar, System Events, volume, "
                 "dark mode). Example: 'set volume output volume 30'. This is AppleScript, NOT the shell: "
                 "to launch an app or open a file or URL use the `open` tool, not this one."),
    parameters={"type": "object", "properties": {"script": {"type": "string"}}, "required": ["script"]},
    handler=_applescript,
    risk=_applescript_assess,
    check=_applescript_check,
    examples=["set the volume to 30 percent", "toggle dark mode", "pause music", "what song is playing",
              "get the frontmost app", "create a calendar event"],
    describe=lambda a: "AppleScript:\n" + a.get("script", ""),
)


@_mac_only
def _notify(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    script = f"display notification {_as_str(args['message'])} with title {_as_str(args.get('title') or 'Mastisk')}"
    rc, out = _osascript(script)
    return ToolResult(rc == 0, out or "Notification shown")


NOTIFY = Tool(
    name="notify",
    description="Show a macOS notification banner.",
    parameters={"type": "object", "properties": {"message": {"type": "string"}, "title": {"type": "string"}},
                "required": ["message"]},
    handler=_notify,
    risk=Risk.ACTION,
    examples=["notify me when done", "show a notification", "alert me"],
)


@_mac_only
def _clipboard_get(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=10)
    return ToolResult(True, p.stdout or "(clipboard is empty)")


@_mac_only
def _clipboard_set(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    subprocess.run(["pbcopy"], input=args["text"], text=True, timeout=10, check=True)
    return ToolResult(True, f"Copied {len(args['text'])} chars to the clipboard")


CLIPBOARD_GET = Tool(
    name="clipboard_get", description="Read the current clipboard text.",
    parameters={"type": "object", "properties": {}, "required": []},
    handler=_clipboard_get, risk=Risk.SENSITIVE,
    examples=["what's in my clipboard", "summarize what I copied", "use the copied text"],
)
CLIPBOARD_SET = Tool(
    name="clipboard_set", description="Put text on the clipboard.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    handler=_clipboard_set, risk=Risk.ACTION,
    examples=["copy this to my clipboard", "put the result on the clipboard"],
)

TOOLS = [OPEN, APPLESCRIPT, NOTIFY, CLIPBOARD_GET, CLIPBOARD_SET]
