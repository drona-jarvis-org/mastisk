"""Internet tools. Everything they return is marked untrusted and taints the session (see safety.policy)."""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx

from mastisk.safety import Risk, Verdict
from mastisk.tools.base import Tool, ToolContext, ToolResult

_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) Mastisk/0.1 (+local agent)"


def _web_search(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if not ctx.cfg.web.enabled:
        return ToolResult(False, "Web access is disabled in config ([web] enabled = false).")
    n = int(args.get("max_results") or ctx.cfg.web.max_results)
    try:
        from ddgs import DDGS
    except ImportError:  # pragma: no cover
        return ToolResult(False, "Web search needs the 'ddgs' package: pip install ddgs")
    # Retried like research's search: DuckDuckGo rate-limits intermittently, and reporting that first
    # empty result as fact is what sends the model back to its stale training with a hedge.
    results: list[dict[str, Any]] = []
    err: Exception | None = None
    for attempt in range(3):
        try:
            results = DDGS(timeout=int(ctx.cfg.web.timeout_s)).text(args["query"], max_results=n) or []
            err = None
        except Exception as e:  # noqa: BLE001
            err, results = e, []
        if results:
            break
        if attempt < 2:
            time.sleep(1.5 * (attempt + 1))
    if err is not None and not results:
        return ToolResult(False, f"Search failed: {err}")
    if not results:
        return ToolResult(False, "No results after three tries. Say you could not find it — do not "
                                 "fall back on your training and do not guess.")
    lines = []
    for i, r in enumerate(results, 1):
        url = r.get("href") or r.get("url") or ""
        ctx.seen_urls.add(url)
        lines.append(f"[{i}] {r.get('title', '').strip()}\n    {url}\n    {r.get('body', '').strip()[:300]}")
    return ToolResult(True, "\n".join(lines) or "No results.", {"count": len(results)})


WEB_SEARCH = Tool(
    name="web_search",
    description="Search the internet. Use for current events, documentation, prices, or anything not on this Mac.",
    parameters={"type": "object", "properties": {
        "query": {"type": "string"}, "max_results": {"type": "integer"},
    }, "required": ["query"]},
    handler=_web_search,
    risk=Risk.NETWORK,
    taints=True,
    examples=["search the web", "latest news about", "look up online", "what is the current price of",
              "google this", "find documentation for", "today's weather"],
)


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head", "nav", "footer", "form", "iframe"}
    _BLOCK = {"p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article", "pre"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t\r\f\v]+", " ", raw)
        return re.sub(r"\n\s*\n+", "\n\n", raw).strip()


def html_to_text(html: str) -> tuple[str, str]:
    p = _TextExtractor()
    p.feed(html)
    return p.title.strip(), p.text()


def _is_private_host(host: str) -> bool:
    if host in {"localhost", ""} or host.endswith(".local"):
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return True
    return False


def _fetch_assess(args: dict[str, Any], ctx: ToolContext) -> Verdict:
    url = args["url"]
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return Verdict(None, "only http(s) URLs can be fetched")
    if _is_private_host(parsed.hostname or ""):
        return Verdict(Risk.SENSITIVE, "URL points at this machine or the local network")
    if ctx.tainted and url not in ctx.seen_urls:
        # After reading untrusted content, a new URL could be an exfiltration attempt (data in the query string).
        return Verdict(Risk.SENSITIVE, "new URL requested after reading untrusted web content")
    return Verdict(Risk.NETWORK, "fetch public web page")


def _fetch_url(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if not ctx.cfg.web.enabled:
        return ToolResult(False, "Web access is disabled in config.")
    try:
        r = httpx.get(args["url"], headers={"User-Agent": _UA}, timeout=ctx.cfg.web.timeout_s, follow_redirects=True)
    except httpx.HTTPError as e:
        return ToolResult(False, f"Fetch failed: {e}")
    ctype = r.headers.get("content-type", "")
    if r.status_code >= 400:
        return ToolResult(False, f"HTTP {r.status_code} for {args['url']}")
    if "html" in ctype:
        title, text = html_to_text(r.text)
    elif ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
        title, text = "", r.text
    else:
        return ToolResult(False, f"Unsupported content type: {ctype}")
    text = text[: ctx.cfg.web.fetch_max_chars]
    return ToolResult(True, f"{title}\n{r.url}\n\n{text}".strip())


FETCH_URL = Tool(
    name="fetch_url",
    description="Download a web page and return its readable text.",
    parameters={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
    handler=_fetch_url,
    risk=_fetch_assess,
    taints=True,
    examples=["read this article", "open this link and summarize", "what does this page say"],
)

TOOLS = [WEB_SEARCH, FETCH_URL]
