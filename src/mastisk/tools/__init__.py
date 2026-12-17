from __future__ import annotations

from mastisk.tools import interaction, learning, mac, memory_tools, system, web
from mastisk.tools.base import Tool, ToolContext, ToolRegistry, ToolResult


def build_registry(include_web: bool = True, include_mac: bool = True) -> ToolRegistry:
    reg = ToolRegistry()
    for t in system.TOOLS + memory_tools.TOOLS + interaction.TOOLS:
        reg.register(t)
    if include_mac:
        for t in mac.TOOLS:
            reg.register(t)
    if include_web:
        for t in web.TOOLS + learning.TOOLS:  # research needs the web
            reg.register(t)
    return reg


__all__ = ["Tool", "ToolContext", "ToolRegistry", "ToolResult", "build_registry"]
