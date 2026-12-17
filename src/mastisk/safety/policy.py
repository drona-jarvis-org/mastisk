"""Safety policy: what the agent may do on its own, what needs a human "yes", and what is never allowed.

Every tool call is assigned a Risk. The safety mode maps risk to a Decision:

    risk        strict    balanced   trusted
    READ        allow     allow      allow
    NETWORK     confirm   allow      allow
    ACTION      confirm   allow      allow      (harmless side effects: open an app, show a notification)
    SENSITIVE   confirm   confirm    allow      (clipboard, private addresses, unknown URLs after web reads)
    WRITE       confirm   confirm    allow      (changes files or state)
    DANGEROUS   confirm   confirm    confirm    (system-wide or hard-to-undo)

Taint: once untrusted web content has entered the conversation, anything above NETWORK requires confirmation
in every mode — a web page must never be able to drive actions on the machine (prompt injection).
DENY patterns are refused regardless of mode or confirmation.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path


class Risk(IntEnum):
    READ = 0
    NETWORK = 1
    ACTION = 2
    SENSITIVE = 3
    WRITE = 4
    DANGEROUS = 5


class Decision(StrEnum):
    ALLOW = "allow"
    CONFIRM = "confirm"
    DENY = "deny"


@dataclass(frozen=True)
class Verdict:
    risk: Risk | None  # None = denied outright
    reason: str

    @property
    def denied(self) -> bool:
        return self.risk is None


_AUTO_MAX = {"strict": Risk.READ, "balanced": Risk.ACTION, "trusted": Risk.WRITE}


def decide(verdict: Verdict, mode: str, tainted: bool) -> Decision:
    if verdict.denied:
        return Decision.DENY
    assert verdict.risk is not None
    if tainted and verdict.risk > Risk.NETWORK:
        return Decision.CONFIRM
    return Decision.ALLOW if verdict.risk <= _AUTO_MAX.get(mode, Risk.ACTION) else Decision.CONFIRM


# ---------------------------------------------------------------------------------------------- shell commands
DENY_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r":\(\)\s*\{.*\};\s*:"), "fork bomb"),
    (re.compile(r"\bmkfs(\.\w+)?\b"), "formats a filesystem"),
    (re.compile(r"\bdd\b[^\n]*\bof=/dev/"), "writes raw to a disk device"),
    (re.compile(r">\s*/dev/r?disk\d"), "writes raw to a disk device"),
    (re.compile(r"\bdiskutil\s+(erase\w*|zeroDisk|secureErase|partitionDisk|reformat|apfs\s+delete\w*)", re.I), "erases a disk"),
    (re.compile(r"\bcsrutil\b"), "changes System Integrity Protection"),
    (re.compile(r"\bnvram\b"), "changes firmware variables"),
    (re.compile(r"\bspctl\s+--master-disable"), "disables Gatekeeper"),
    (re.compile(r"\bsecurity\s+(dump-keychain|find-(generic|internet)-password|export|delete-keychain)"), "reads or destroys keychain secrets"),
    (re.compile(r"\b(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z|da|k)?sh\b"), "pipes a download straight into a shell"),
    (re.compile(r"\bchmod\s+(-\w+\s+)*-?R?\s*777\s+/(\s|$)"), "opens permissions on the whole disk"),
    (re.compile(r"\bchown\s+-R\b[^\n]*\s/(\s|$)"), "changes ownership of the whole disk"),
    (re.compile(r"\blaunchctl\s+(bootout|unload)\s+system"), "unloads system services"),
    (re.compile(r"(^|[;&|]\s*)sudo\b"), "needs an admin password; run it yourself"),
    (re.compile(r"\bhistory\s+-c\b|\brm\b[^\n]*\.(zsh|bash)_history"), "erases shell history"),
]

_PROTECTED_RM_TARGETS = {
    "/", "/*", "~", "~/", "~/*", "$HOME", "$HOME/", "$HOME/*", "/System", "/Users", "/Library",
    "/Applications", "/usr", "/bin", "/sbin", "/etc", "/var", "/private", "..", ".", "*",
}

READ_COMMANDS = {
    "ls", "pwd", "cat", "head", "tail", "less", "more", "wc", "grep", "egrep", "fgrep", "rg", "ag", "du", "df",
    "ps", "uptime", "whoami", "id", "groups", "date", "cal", "echo", "printf", "which", "whereis", "type", "whatis",
    "apropos", "man", "sw_vers", "system_profiler", "uname", "hostname", "vm_stat", "sysctl", "mdfind", "mdls",
    "file", "stat", "tree", "env", "printenv", "locale", "sort", "uniq", "cut", "tr", "awk", "jq", "yq", "column",
    "diff", "cmp", "md5", "shasum", "sha256sum", "base64", "lsof", "ifconfig", "ipconfig", "netstat", "route",
    "ping", "traceroute", "dig", "nslookup", "host", "scutil", "pmset", "ioreg", "top", "nproc", "free", "basename",
    "dirname", "realpath", "readlink", "seq", "true", "false", "test", "[", "xargs", "tput", "sleep", "time",
    "nl", "fold", "fmt", "paste", "join", "comm", "strings", "otool", "lipo", "codesign", "plutil", "xcode-select",
    "xcrun", "swift", "python3", "python", "node", "ruby", "perl", "pip", "pip3", "npm", "go", "cargo", "java",
    "osascript", "defaults", "brew", "git", "networksetup", "diskutil", "launchctl", "tmutil", "softwareupdate",
    "airport", "say", "pbpaste", "screencapture", "open", "find", "sed", "sips", "textutil", "mdutil", "log",
    "kill", "killall", "pkill", "caffeinate", "shortcuts", "afplay", "tee", "touch", "mkdir", "cp", "mv", "rm",
    "rmdir", "ln", "chmod", "chown", "zip", "unzip", "tar", "gzip", "gunzip", "curl", "wget", "ssh", "scp", "rsync",
}

# Subcommand-sensitive tools: (command, read-only subcommand regex). Anything else is WRITE.
_READ_SUBCOMMANDS: dict[str, re.Pattern[str]] = {
    "git": re.compile(r"^(status|log|diff|show|branch|remote|tag|config\s+(--get|-l|--list)|rev-parse|ls-files|blame|describe|shortlog|reflog|stash\s+list)\b"),
    "brew": re.compile(r"^(list|ls|info|search|outdated|deps|uses|config|doctor|--prefix|--version|leaves|desc|home)\b"),
    "defaults": re.compile(r"^(read|read-type|domains|find|export\s+\S+\s+-)\b"),
    "diskutil": re.compile(r"^(list|info|apfs\s+list|activity)\b"),
    "networksetup": re.compile(r"^-(get|list|print)"),
    "launchctl": re.compile(r"^(list|print|blame|dumpstate|version)\b"),
    "tmutil": re.compile(r"^(status|listbackups|latestbackup|destinationinfo|isexcluded|machinedirectory)\b"),
    "softwareupdate": re.compile(r"^(-l|--list|--history)\b"),
    "pmset": re.compile(r"^-g\b"),
    "sysctl": re.compile(r"^(?!.*(=|-w\b))(-n\b|-a\b|[a-z]+\.)"),
    "log": re.compile(r"^(show|stream)\b"),
    "mdutil": re.compile(r"^-s\b"),
    "pip": re.compile(r"^(list|show|freeze|check|--version)\b"),
    "pip3": re.compile(r"^(list|show|freeze|check|--version)\b"),
    "npm": re.compile(r"^(ls|list|view|outdated|config\s+get|--version|-v)\b"),
    "codesign": re.compile(r"^(-d|--display|-v|--verify)\b"),
    "plutil": re.compile(r"^(-p|-lint|-help)\b"),
    "shortcuts": re.compile(r"^(list|view)\b"),
    "xcode-select": re.compile(r"^(-p|--print-path|-v|--version)\b"),
}

# Commands that are ACTION (harmless side effect) rather than WRITE.
_ACTION_COMMANDS = {"open", "say", "afplay", "caffeinate", "screencapture", "touch", "mkdir"}
_NETWORK_COMMANDS = {"ping", "traceroute", "dig", "nslookup", "host"}
_DANGEROUS_COMMANDS = {"kill", "killall", "pkill", "shutdown", "reboot", "halt", "chown", "ssh", "scp", "rsync",
                       "softwareupdate", "launchctl", "diskutil", "tmutil", "mdutil"}
_INTERPRETERS = {"python", "python3", "node", "ruby", "perl", "swift", "osascript", "go", "cargo", "java", "sh",
                 "bash", "zsh", "eval", "exec", "source", "."}


def _segments(command: str) -> tuple[list[list[str]], list[str]]:
    """Split into simple commands and collect redirection targets."""
    lex = shlex.shlex(command, posix=True, punctuation_chars=";&|<>")
    lex.whitespace_split = True
    tokens = list(lex)
    segs: list[list[str]] = [[]]
    redirects: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in {";", "&", "&&", "|", "||", ";;", "|&"}:
            segs.append([])
        elif t in {">", ">>", ">|", "&>", "&>>"}:
            if i + 1 < len(tokens):
                redirects.append(tokens[i + 1])
                i += 1
        elif t in {"<", "<<", "<<<"}:
            i += 1  # skip input source
        elif re.fullmatch(r"\d?>&?\d?", t):
            pass
        else:
            segs[-1].append(t)
        i += 1
    return [s for s in segs if s], redirects


def classify_command(command: str, extra_safe: set[str] | None = None, extra_deny: list[str] | None = None) -> Verdict:
    cmd = command.strip()
    if not cmd:
        return Verdict(None, "empty command")
    for rx, why in DENY_PATTERNS:
        if rx.search(cmd):
            return Verdict(None, why)
    for pat in extra_deny or []:
        if re.search(pat, cmd):
            return Verdict(None, f"matches denied pattern {pat!r}")
    try:
        segs, redirects = _segments(cmd)
    except ValueError as e:
        return Verdict(Risk.WRITE, f"could not parse command ({e})")

    risk, reasons = Risk.READ, []

    def bump(r: Risk, why: str) -> None:
        nonlocal risk
        if r > risk:
            risk = r
        reasons.append(why)

    if "$(" in cmd or "`" in cmd:
        bump(Risk.WRITE, "uses command substitution")
    for target in redirects:
        if target not in {"/dev/null", "/dev/stdout", "/dev/stderr"}:
            bump(Risk.WRITE, f"writes to {target}")

    for seg in segs:
        while seg and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", seg[0]):
            seg = seg[1:]  # VAR=value prefixes
        if not seg:
            continue
        name = Path(seg[0]).name
        rest = " ".join(seg[1:])
        if name == "rm":
            flags = "".join(a for a in seg[1:] if a.startswith("-"))
            targets = [a for a in seg[1:] if not a.startswith("-")]
            if ("r" in flags.lower()) and any(t.rstrip("/") in _PROTECTED_RM_TARGETS or t in _PROTECTED_RM_TARGETS for t in targets):
                return Verdict(None, "recursive delete of a protected location")
            bump(Risk.DANGEROUS if "r" in flags.lower() else Risk.WRITE, "deletes files")
        elif extra_safe and name in extra_safe:
            continue
        elif name in _READ_SUBCOMMANDS:
            if not _READ_SUBCOMMANDS[name].search(rest):
                bump(Risk.DANGEROUS if name in _DANGEROUS_COMMANDS else Risk.WRITE, f"`{name} {rest[:30]}` changes state")
        elif name in _DANGEROUS_COMMANDS:
            bump(Risk.DANGEROUS, f"`{name}` affects running system or remote hosts")
        elif name in _INTERPRETERS:
            bump(Risk.WRITE, f"runs arbitrary {name} code")
        elif name in {"curl", "wget"}:
            writes = any(a in {"-o", "-O", "--output", "--remote-name", "-T", "--upload-file", "-d", "--data", "-F", "-X"} or a.startswith(("-o", "--data")) for a in seg[1:])
            bump(Risk.WRITE if writes or name == "wget" else Risk.NETWORK, f"`{name}` network transfer")
        elif name == "find":
            if any(a in {"-delete", "-exec", "-execdir", "-ok", "-okdir"} for a in seg[1:]):
                bump(Risk.WRITE, "find with -delete/-exec")
        elif name == "sed":
            if any(a == "-i" or a.startswith("-i") for a in seg[1:]):
                bump(Risk.WRITE, "edits files in place")
        elif name in _ACTION_COMMANDS:
            bump(Risk.ACTION, f"`{name}` has a harmless side effect")
        elif name in _NETWORK_COMMANDS:
            bump(Risk.NETWORK, f"`{name}` uses the network")
        elif name in {"cp", "mv", "ln", "chmod", "tee", "zip", "unzip", "tar", "gzip", "gunzip", "rmdir", "pbcopy"}:
            bump(Risk.WRITE, f"`{name}` modifies files")
        elif name in READ_COMMANDS:
            continue
        else:
            bump(Risk.WRITE, f"`{name}` is not on the read-only list")
    return Verdict(risk, "; ".join(dict.fromkeys(reasons)) or "read-only")


# ---------------------------------------------------------------------------------------------- paths
_SECRET_PATH_PARTS = (
    "/.ssh/", "/.aws/", "/.gnupg/", "/.kube/", "/.docker/config.json", "/Library/Keychains/",
    "/.config/gh/hosts.yml", "/.netrc", "/.npmrc", "/.pypirc", "/Library/Cookies/",
    "/Library/Application Support/Google/Chrome/", "/Library/Safari/",
)
_SECRET_NAMES = re.compile(r"(^|/)(id_(rsa|ed25519|ecdsa|dsa)(\.pub)?|\.env(\..*)?|.*\.(pem|key|p12|pfx|keychain-db))$")
_SYSTEM_WRITE_ROOTS = ("/System", "/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/lib", "/etc", "/private/etc", "/Library/Apple")


def classify_path_read(path: str) -> Verdict:
    p = str(Path(path).expanduser().resolve()) + ("/" if Path(path).expanduser().is_dir() else "")
    if any(part in p for part in _SECRET_PATH_PARTS) or _SECRET_NAMES.search(p.rstrip("/")):
        return Verdict(None, "credential/secret file; the agent never reads these")
    return Verdict(Risk.READ, "read file")


def classify_path_write(path: str) -> Verdict:
    p = str(Path(path).expanduser().resolve())
    if p.startswith(_SYSTEM_WRITE_ROOTS):
        return Verdict(None, "system location")
    if any(part in p + "/" for part in _SECRET_PATH_PARTS) or _SECRET_NAMES.search(p):
        return Verdict(None, "credential/secret file")
    return Verdict(Risk.WRITE, f"writes {p}")
