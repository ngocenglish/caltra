"""
Web Search & Page Fetch tools (`web_search`, `web_fetch`) with strict SSRF protection.
Rejects private/loopback/link-local targets so agents cannot probe internal services.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from harness.tools.base import SandboxViolationError, ToolRegistry


def validate_public_url(url: str) -> str:
    """Validate URL scheme (`http`/`https`) and block loopback, private, and link-local addresses."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise SandboxViolationError(f"Unsupported URL scheme: {parsed.scheme or '(none)'}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SandboxViolationError("URL is missing a hostname.")
    if host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal", ".localhost")):
        raise SandboxViolationError(f"Blocked internal/local hostname: {host}")

    def _check_ip(ip_str: str) -> None:
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_reserved
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
        ):
            raise SandboxViolationError(f"Blocked non-public IP address: {ip_str}")

    try:
        _check_ip(host)
    except ValueError:
        # Not an IP literal; verify resolved addresses if DNS is available
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0]
                if "%" in addr:
                    addr = addr.split("%", 1)[0]
                _check_ip(addr)
        except socket.gaierror:
            pass

    return cleaned


class _VisibleTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style", "noscript", "svg") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            text = data.strip()
            if text:
                self.parts.append(text)


def _html_to_text(raw_html: str) -> str:
    parser = _VisibleTextExtractor()
    parser.feed(raw_html)
    joined = "\n".join(parser.parts)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _parse_ddg_results(raw_html: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    link_matches = re.finditer(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        raw_html,
        re.IGNORECASE | re.DOTALL,
    )
    snip_matches = list(
        re.finditer(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
            raw_html,
            re.IGNORECASE | re.DOTALL,
        )
    )
    for idx, m in enumerate(link_matches):
        href = unquote(m.group(1))
        if "uddg=" in href:
            qs = parse_qs(urlparse(href).query)
            if qs.get("uddg"):
                href = qs["uddg"][0]
        title = re.sub(r"<[^>]+>", "", m.group(2)).strip()
        snippet = ""
        if idx < len(snip_matches):
            raw_s = snip_matches[idx].group(1) or snip_matches[idx].group(2) or ""
            snippet = re.sub(r"<[^>]+>", "", raw_s).strip()
        results.append({"title": title, "url": href, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def register_web_tools(registry: ToolRegistry) -> None:
    """Register SSRF-guarded `web_fetch` and `web_search` documentation tools."""

    async def _web_fetch(args: dict[str, Any]) -> str:
        url = str(args["url"])
        max_chars = max(500, min(40_000, int(args.get("max_chars", 12_000))))
        try:
            safe_url = validate_public_url(url)
        except SandboxViolationError as exc:
            return f"SSRF_BLOCKED: {exc}"

        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(safe_url, headers={"User-Agent": "Caltra-Harness/0.5"})
            if resp.status_code >= 400:
                return f"HTTP {resp.status_code} fetching {safe_url}"
            ct = resp.headers.get("content-type", "").lower()
            text = _html_to_text(resp.text) if "html" in ct else resp.text
            return text[:max_chars] or "(empty response)"
        except Exception as exc:  # noqa: BLE001
            return f"WEB_FETCH_ERROR: {exc}"

    registry.register(
        name="web_fetch",
        description="Fetch a public documentation webpage or text endpoint (blocks localhost & private IPs).",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL to fetch"},
                "max_chars": {"type": "integer", "description": "Maximum characters to return (default 12000)"},
            },
            "required": ["url"],
        },
        handler=_web_fetch,
    )

    async def _web_search(args: dict[str, Any]) -> str:
        query = str(args["query"]).strip()
        max_results = max(1, min(10, int(args.get("max_results", 5))))
        if not query:
            return "Search query must not be empty."
        try:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                resp = await client.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": query},
                    headers={"User-Agent": "Caltra-Harness/0.5"},
                )
            if resp.status_code >= 400:
                return f"HTTP {resp.status_code} searching DuckDuckGo"
            hits = _parse_ddg_results(resp.text, max_results)
            if not hits:
                return "No search results found."
            return "\n\n".join(
                f"{i}. {h['title']}\n   URL: {h['url']}\n   {h['snippet']}"
                for i, h in enumerate(hits, start=1)
            )
        except Exception as exc:  # noqa: BLE001
            return f"WEB_SEARCH_ERROR: {exc}"

    registry.register(
        name="web_search",
        description="Search public web documentation and technical references for a query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "max_results": {"type": "integer", "description": "Maximum results (default 5)"},
            },
            "required": ["query"],
        },
        handler=_web_search,
    )
