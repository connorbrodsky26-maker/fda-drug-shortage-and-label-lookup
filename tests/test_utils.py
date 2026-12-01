"""Offline unit tests for shared HTTP retry, Lucene escaping, date parsing, and truncation utilities."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from src.utils import (
    create_http_client,
    dedupe_str_list,
    join_and_truncate,
    parse_date_to_iso,
    request_with_retry,
    sanitize_lucene_term,
    truncate_cleanly,
)


class TestSanitizeAndFormatting:
    def test_sanitize_lucene_term_strips_special_syntax(self) -> None:
        raw = 'Adderall: (XR)+ [20mg] && "abuse"~1* ?/\\^!'
        assert sanitize_lucene_term(raw) == "Adderall XR 20mg abuse 1"
        assert sanitize_lucene_term("+++***???") == ""

    def test_parse_date_to_iso_handles_openfda_formats(self) -> None:
        assert parse_date_to_iso("11/18/2026") == "2026-11-18"
        assert parse_date_to_iso("20260915") == "2026-09-15"
        assert parse_date_to_iso("2026-06-04T12:00:00Z") == "2026-06-04"
        assert parse_date_to_iso("June 4, 2026") == "2026-06-04"
        assert parse_date_to_iso("18/11/2026", dayfirst=True) == "2026-11-18"
        assert parse_date_to_iso(None) is None
        assert parse_date_to_iso("") is None
        assert parse_date_to_iso("not-a-date") is None
        assert parse_date_to_iso("20269999") is None

    def test_truncate_cleanly_respects_word_boundary_and_limit(self) -> None:
        long_text = " ".join(["clinical"] * 120)
        truncated = truncate_cleanly(long_text, max_chars=600)
        assert truncated is not None
        assert len(truncated) <= 600
        assert truncated.endswith("...")
        assert truncate_cleanly("short text", max_chars=600) == "short text"
        assert truncate_cleanly("   ", max_chars=600) is None
        assert truncate_cleanly(None) is None
        assert truncate_cleanly("abcdef", max_chars=3) == "abc"

    def test_join_and_truncate_and_dedupe(self) -> None:
        joined = join_and_truncate(["First paragraph.", "Second paragraph."], max_chars=600)
        assert joined == "First paragraph. Second paragraph."
        assert join_and_truncate([], max_chars=600) is None
        assert join_and_truncate("single string", max_chars=600) == "single string"
        assert dedupe_str_list(["ADDERALL", "adderall", "  Adderall XR ", ""]) == [
            "ADDERALL",
            "Adderall XR",
        ]
        assert dedupe_str_list(None) == []


class TestHttpRetry:
    async def test_request_with_retry_recovers_from_429_and_503(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            if attempts["count"] == 1:
                return httpx.Response(429, json={"error": "rate limit"})
            if attempts["count"] == 2:
                return httpx.Response(503, json={"error": "unavailable"})
            return httpx.Response(200, json={"ok": True})

        sem = asyncio.Semaphore(2)
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            resp = await request_with_retry(
                client,
                "GET",
                "https://api.fda.gov/drug/shortages.json",
                max_retries=2,
                base_delay=0.01,
                semaphore=sem,
            )
        assert resp.status_code == 200
        assert attempts["count"] == 3

    async def test_request_with_retry_returns_last_retryable_response(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "still down"})

        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            resp = await request_with_retry(
                client,
                "GET",
                "https://api.fda.gov/drug/label.json",
                max_retries=1,
                base_delay=0.01,
            )
        assert resp.status_code == 503

    async def test_request_with_retry_raises_after_timeout_exhaustion(self) -> None:
        attempts = {"count": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            attempts["count"] += 1
            raise httpx.ReadTimeout("simulated timeout")

        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ReadTimeout):
                await request_with_retry(
                    client,
                    "GET",
                    "https://api.fda.gov/drug/label.json",
                    max_retries=1,
                    base_delay=0.01,
                )
        assert attempts["count"] == 2
