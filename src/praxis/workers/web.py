"""Isolated public-web read-only sandbox (web_readonly) with SSRF guard & zero local access.

Breaks the Lethal Trifecta by physically withholding all local privacy data (00-Me,
PersonalWiki, PersonalLog, target repos) from the web-research worker.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable
from html.parser import HTMLParser
from typing import Any, cast
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx

from praxis.errors import SandboxError

_BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})
_WHITESPACE_RE = re.compile(r"\s+")
_MAX_REDIRECTS = 3
_MAX_FETCH_BYTES = 2 * 1024 * 1024  # 2 MiB hard streaming cap against OOM/zip bombs
_ALLOWED_CONTENT_TYPE_PREFIXES = (
    "text/",
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/javascript",
    "application/rss+xml",
    "application/atom+xml",
)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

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
                self._chunks.append(text)

    def get_text(self) -> str:
        return _WHITESPACE_RE.sub(" ", " ".join(self._chunks)).strip()


class _DDGResultParser(HTMLParser):
    """Minimal stdlib parser for DuckDuckGo HTML search result links and snippets."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title_link = False
        self._in_snippet = False
        self._cur_title: list[str] = []
        self._cur_url = ""
        self._cur_snippet: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls_str = attr_map.get("class") or ""
        if tag == "a" and "result__a" in cls_str:
            self._in_title_link = True
            self._cur_title = []
            href = attr_map.get("href") or ""
            # Unwrap DuckDuckGo uddg redirect parameter when present
            parsed = urlparse(href)
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                self._cur_url = unquote(qs["uddg"][0])
            else:
                self._cur_url = href
        elif "result__snippet" in cls_str:
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
            title = _WHITESPACE_RE.sub(" ", "".join(self._cur_title)).strip()
            if title and self._cur_url:
                self.results.append({"title": title, "url": self._cur_url, "snippet": ""})
        elif self._in_snippet and tag in ("a", "div", "span"):
            self._in_snippet = False
            snippet = _WHITESPACE_RE.sub(" ", "".join(self._cur_snippet)).strip()
            if self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)


def _is_disallowed_ip(ip_str: str) -> bool:
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and _is_disallowed_ip(str(addr.ipv4_mapped)):
            return True
        if addr.sixtofour is not None and _is_disallowed_ip(str(addr.sixtofour)):
            return True
        if addr.teredo is not None:
            for teredo_ip in addr.teredo:
                if _is_disallowed_ip(str(teredo_ip)):
                    return True
    return (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_url(
    url: str,
    *,
    resolver: Callable[[str], list[str]] | None = None,
) -> str:
    """Validate URL is public http/https and does not resolve to private/loopback IPs (SSRF)."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise SandboxError(f"Disallowed URL scheme in web_readonly: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise SandboxError(f"URL missing hostname: {cleaned!r}")
    if host in _BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        raise SandboxError(f"Access to internal hostname {host!r} is forbidden (SSRF guard).")

    # Direct IP literal check
    try:
        if _is_disallowed_ip(host):
            raise SandboxError(f"Access to non-public IP {host!r} is forbidden (SSRF guard).")
        return cleaned
    except ValueError:
        pass

    # DNS resolution check
    resolved_ips: list[str]
    if resolver is not None:
        resolved_ips = resolver(host)
    else:
        try:
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            infos = socket.getaddrinfo(host, port)
            resolved_ips = [str(info[4][0]) for info in infos]
        except OSError as exc:
            raise SandboxError(f"Failed to resolve hostname {host!r}: {exc}") from exc

    if not resolved_ips:
        raise SandboxError(f"Hostname {host!r} resolved to no IP addresses.")
    for ip_str in resolved_ips:
        if _is_disallowed_ip(ip_str):
            raise SandboxError(
                f"Hostname {host!r} resolved to non-public IP {ip_str!r} (SSRF guard)."
            )
    return cleaned


def extract_clean_text(html_body: str, *, max_chars: int = 12_000) -> str:
    parser = _TextExtractor()
    parser.feed(html_body)
    text = parser.get_text()
    if len(text) > max_chars:
        return text[:max_chars] + f"\n\n[...truncated at {max_chars} chars...]"
    return text


class WebReadonlySandbox:
    """Public-web-only read-only tool sandbox (zero local file/Wiki/Log access)."""

    def __init__(
        self,
        *,
        timeout_sec: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        self.timeout_sec = timeout_sec
        self._transport = transport
        self._dns_resolver = dns_resolver

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "搜索公开网页，返回标题、URL 与摘要列表（仅公开只读检索）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "搜索关键词"},
                            "max_results": {
                                "type": "integer",
                                "description": "最多返回结果数（1-8），默认 5",
                                "default": 5,
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_url",
                    "description": "只读抓取公开 http/https 网页正文文本（拦截内网 IP，防 SSRF）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "完整 http/https URL"},
                            "max_chars": {
                                "type": "integer",
                                "description": "返回最大字符数，默认 10000",
                                "default": 10000,
                            },
                        },
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    def _client(self) -> httpx.AsyncClient:
        headers = {
            "User-Agent": "Praxis-WebResearcher/0.1 (+readonly)",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        return httpx.AsyncClient(
            timeout=self.timeout_sec,
            headers=headers,
            follow_redirects=False,
            trust_env=False,
            transport=self._transport,
        )

    async def web_search(self, query: str, *, max_results: int = 5) -> str:
        cleaned = query.strip()
        if not cleaned:
            return "[Tool Error] query must not be empty."
        limit = max(1, min(8, max_results))

        tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
        if tavily_key:
            return await self._search_tavily(cleaned, limit=limit, api_key=tavily_key)

        brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
        if brave_key:
            return await self._search_brave(cleaned, limit=limit, api_key=brave_key)

        return await self._search_ddg_html(cleaned, limit=limit)

    async def _search_tavily(self, query: str, *, limit: int, api_key: str) -> str:
        async with self._client() as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": api_key,
                    "query": query,
                    "max_results": limit,
                    "search_depth": "basic",
                },
            )
            resp.raise_for_status()
            data = cast(dict[str, Any], resp.json())
        items = cast(list[dict[str, Any]], data.get("results") or [])
        if not items:
            return "No search results found."
        return "\n".join(
            f"- {it.get('title', '(no title)')} | {it.get('url', '')}\n  "
            f"{str(it.get('content', ''))[:300]}"
            for it in items[:limit]
        )

    async def _search_brave(self, query: str, *, limit: int, api_key: str) -> str:
        async with self._client() as client:
            resp = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": query, "count": limit},
                headers={"X-Subscription-Token": api_key},
            )
            resp.raise_for_status()
            data = cast(dict[str, Any], resp.json())
        web_section = cast(dict[str, Any], data.get("web") or {})
        items = cast(list[dict[str, Any]], web_section.get("results") or [])
        if not items:
            return "No search results found."
        return "\n".join(
            f"- {it.get('title', '(no title)')} | {it.get('url', '')}\n  "
            f"{str(it.get('description', ''))[:300]}"
            for it in items[:limit]
        )

    async def _search_ddg_html(self, query: str, *, limit: int) -> str:
        async with self._client() as client:
            resp = await client.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query},
            )
            resp.raise_for_status()
            html_body = resp.text
            if resp.status_code == 202 or (
                "anomaly-modal" in html_body or "challenge-form" in html_body
            ):
                return (
                    "[Search Notice] DuckDuckGo returned an anti-bot challenge "
                    f"(HTTP {resp.status_code}). Set TAVILY_API_KEY or BRAVE_API_KEY "
                    "for reliable web search."
                )
        parser = _DDGResultParser()
        parser.feed(html_body)
        if not parser.results:
            return "No search results found."
        return "\n".join(
            f"- {r['title']} | {r['url']}\n  {r['snippet'][:300]}"
            for r in parser.results[:limit]
        )

    async def fetch_url(self, url: str, *, max_chars: int = 10_000) -> str:
        clamped_chars = max(256, min(32_000, max_chars))
        current_url = validate_public_url(url, resolver=self._dns_resolver)
        async with self._client() as client:
            for _ in range(_MAX_REDIRECTS + 1):
                async with client.stream("GET", current_url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("location")
                        if not location:
                            break
                        next_url = urljoin(current_url, location)
                        current_url = validate_public_url(next_url, resolver=self._dns_resolver)
                        continue
                    resp.raise_for_status()
                    raw_ct = resp.headers.get("content-type") or ""
                    content_type = raw_ct.split(";")[0].strip().lower()
                    if content_type and not content_type.startswith(_ALLOWED_CONTENT_TYPE_PREFIXES):
                        raise SandboxError(
                            f"Disallowed binary/non-text Content-Type {content_type!r} "
                            f"in web_readonly."
                        )
                    collected = bytearray()
                    truncated_bytes = False
                    async for chunk in resp.aiter_bytes(chunk_size=65_536):
                        remaining = _MAX_FETCH_BYTES - len(collected)
                        if remaining <= 0:
                            truncated_bytes = True
                            break
                        if len(chunk) > remaining:
                            collected.extend(chunk[:remaining])
                            truncated_bytes = True
                            break
                        collected.extend(chunk)
                    raw_text = collected.decode("utf-8", errors="replace")
                    if "html" in content_type or "<html" in raw_text[:500].lower():
                        body = extract_clean_text(raw_text, max_chars=clamped_chars)
                    else:
                        body = raw_text[:clamped_chars]
                    if truncated_bytes:
                        body += "\n\n[...response stream capped at 2 MiB...]"
                    return f"[Source URL: {current_url}]\n{body}"
        raise SandboxError(f"Too many redirects fetching {url!r}.")

    async def execute_tool(self, name: str, arguments_json: str) -> str:
        try:
            raw_parsed: object = json.loads(arguments_json) if arguments_json.strip() else {}
            if not isinstance(raw_parsed, dict):
                return "[Tool Error] Arguments must be a JSON object."
            args = cast(dict[str, Any], raw_parsed)
        except ValueError as exc:
            return f"[Tool Error] Invalid JSON arguments: {exc}"

        try:
            if name == "web_search":
                query = str(args.get("query") or "")
                max_results = int(args.get("max_results", 5) or 5)
                return await self.web_search(query, max_results=max_results)
            if name == "fetch_url":
                url = str(args.get("url") or "")
                max_chars = int(args.get("max_chars", 10_000) or 10_000)
                return await self.fetch_url(url, max_chars=max_chars)
        except (SandboxError, httpx.HTTPError, TypeError, ValueError) as exc:
            return f"[Tool Error] {exc}"

        return f"[Tool Error] Disallowed or unknown tool in web_readonly sandbox: {name}"
