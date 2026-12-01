"""Shared HTTP client factory, retry/rate-limit helpers, Lucene escaping, and text normalization."""

from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Any, Mapping, Optional

import httpx

DEFAULT_TIMEOUT_SECONDS = 3.5
RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
MAX_RETRIES = 2
MAX_LABEL_TEXT_CHARS = 600

BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
}

_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_WHITESPACE_RE = re.compile(r"\s+")


def create_http_client(
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    transport: Optional[httpx.AsyncBaseTransport] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> httpx.AsyncClient:
    """Create a shared async HTTP client with browser-compatible headers and strict timeout."""
    merged_headers = dict(BROWSER_HEADERS)
    if headers:
        merged_headers.update(headers)

    return httpx.AsyncClient(
        headers=merged_headers,
        timeout=httpx.Timeout(timeout, connect=min(2.0, timeout)),
        follow_redirects=True,
        http2=False,
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        transport=transport,
    )


async def request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    params: Optional[Mapping[str, Any]] = None,
    headers: Optional[Mapping[str, str]] = None,
    timeout: Optional[float] = None,
    max_retries: int = MAX_RETRIES,
    base_delay: float = 0.15,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> httpx.Response:
    """Execute an HTTP request with exponential backoff on 429/502/503/504 and transient errors."""
    last_exc: Optional[BaseException] = None
    last_response: Optional[httpx.Response] = None

    for attempt in range(max_retries + 1):
        try:
            if semaphore is not None:
                async with semaphore:
                    response = await client.request(
                        method,
                        url,
                        params=params,
                        headers=headers,
                        timeout=timeout,
                    )
            else:
                response = await client.request(
                    method,
                    url,
                    params=params,
                    headers=headers,
                    timeout=timeout,
                )

            if response.status_code not in RETRYABLE_STATUS_CODES:
                return response

            last_response = response
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                await asyncio.sleep(delay)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as exc:
            last_exc = exc
            if attempt < max_retries:
                delay = base_delay * (2**attempt)
                await asyncio.sleep(delay)
            else:
                raise

    if last_response is not None:
        return last_response
    assert last_exc is not None
    raise last_exc


def sanitize_lucene_term(query: str) -> str:
    """Escape/strip Lucene special syntax characters from a user search term."""
    cleaned = _LUCENE_SPECIAL_RE.sub(" ", query or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def parse_date_to_iso(value: Any, *, dayfirst: bool = False) -> Optional[str]:
    """Normalize diverse openFDA date strings (`MM/DD/YYYY`, `YYYYMMDD`, ISO) to `YYYY-MM-DD`."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    iso_prefix = re.match(r"^(\d{4}-\d{2}-\d{2})", text)
    if iso_prefix:
        candidate = iso_prefix.group(1)
        try:
            datetime.strptime(candidate, "%Y-%m-%d")
            return candidate
        except ValueError:
            pass

    if re.match(r"^\d{8}$", text):
        try:
            dt = datetime.strptime(text, "%Y%m%d")
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            return None

    formats = (
        ["%d/%m/%Y", "%m/%d/%Y", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y"]
        if dayfirst
        else ["%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%B %d, %Y", "%b %d, %Y"]
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return None


def truncate_cleanly(text: Optional[str], max_chars: int = MAX_LABEL_TEXT_CHARS) -> Optional[str]:
    """Collapse whitespace and truncate long clinical text cleanly on a word boundary."""
    if text is None:
        return None
    normalized = _WHITESPACE_RE.sub(" ", str(text)).strip()
    if not normalized:
        return None
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]

    cutoff = max_chars - 3
    truncated = normalized[:cutoff]
    last_space = truncated.rfind(" ")
    if last_space > int(cutoff * 0.6):
        truncated = truncated[:last_space]
    return truncated.rstrip(" ,;:-") + "..."


def join_and_truncate(
    raw_value: Any,
    max_chars: int = MAX_LABEL_TEXT_CHARS,
) -> Optional[str]:
    """Join a string or list of strings from openFDA and cleanly truncate to `max_chars`."""
    if raw_value is None:
        return None
    if isinstance(raw_value, list):
        parts = [str(item).strip() for item in raw_value if item is not None and str(item).strip()]
        if not parts:
            return None
        combined = " ".join(parts)
    else:
        combined = str(raw_value).strip()
        if not combined:
            return None
    return truncate_cleanly(combined, max_chars=max_chars)


def dedupe_str_list(values: Any) -> list[str]:
    """Normalize a string or list of strings into a deduplicated list preserving order."""
    if values is None:
        return []
    raw_items = values if isinstance(values, list) else [values]
    seen_lower: set[str] = set()
    result: list[str] = []
    for item in raw_items:
        cleaned = _WHITESPACE_RE.sub(" ", str(item)).strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            result.append(cleaned)
    return result
