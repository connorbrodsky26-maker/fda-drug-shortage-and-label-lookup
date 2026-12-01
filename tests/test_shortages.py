"""Offline unit tests for openFDA Drug Shortages connector (`src/sources/shortages.py`)."""

from __future__ import annotations

import httpx
import pytest

from src.models import ActorInput
from src.sources.shortages import OpenFDAShortagesSource, build_shortages_search_query
from src.utils import create_http_client
from tests.conftest import load_json_fixture


class TestShortagesQueryBuilder:
    def test_escapes_lucene_special_characters(self) -> None:
        expr = build_shortages_search_query('Adderall: (XR)+ [20mg] "test"*?', shortage_status="all")
        assert 'generic_name:"Adderall XR 20mg test"' in expr
        assert 'brand_name:"Adderall XR 20mg test"' in expr
        assert 'openfda.brand_name:"Adderall XR 20mg test"' in expr
        assert 'openfda.substance_name:"Adderall XR 20mg test"' in expr
        assert "status:" not in expr

    def test_appends_status_filter_when_current_or_resolved(self) -> None:
        expr_current = build_shortages_search_query("amoxicillin", shortage_status="Current")
        assert expr_current.endswith('AND status:"Current"')

        expr_resolved = build_shortages_search_query("albuterol", shortage_status="Resolved")
        assert expr_resolved.endswith('AND status:"Resolved"')

    def test_returns_empty_string_when_no_searchable_tokens(self) -> None:
        assert build_shortages_search_query("+++***???") == ""


class TestOpenFDAShortagesSource:
    async def test_parses_all_shortage_records_and_normalizes_fields(self) -> None:
        fixture = load_json_fixture("fda_shortages.json")

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/drug/shortages.json"
            assert "generic_name" in request.url.params["search"]
            return httpx.Response(200, json=fixture)

        source = OpenFDAShortagesSource()
        inp = ActorInput(drug_query="amoxicillin", mode="shortages_only", shortage_status="all")
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(inp, client)

        assert diag.source == "FDA_SHORTAGES"
        assert diag.status == "ok"
        assert diag.records_fetched == 4
        assert len(records) == 4
        assert all(r.record_type == "SHORTAGE" for r in records)

        amox = next(r for r in records if "Amoxicillin" in r.generic_name)
        assert amox.shortage_status == "Current"
        assert amox.brand_names == ["AMOXIL"]
        assert amox.manufacturer == "Sandoz Inc."
        assert amox.therapeutic_category == ["Anti-Infective", "Pediatric"]
        assert amox.dosage_form == "Powder, For Suspension"
        assert amox.updated_date == "2026-11-10"
        assert "Shortage of an active ingredient" in amox.summary
        assert len(amox.summary) <= 600

    async def test_filters_by_current_and_resolved_shortage_status(self) -> None:
        fixture = load_json_fixture("fda_shortages.json")
        seen_searches: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_searches.append(request.url.params["search"])
            return httpx.Response(200, json=fixture)

        source = OpenFDAShortagesSource()
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            current_records, diag_cur = await source.fetch(
                ActorInput(drug_query="amoxicillin", shortage_status="Current"),
                client,
            )
            resolved_records, diag_res = await source.fetch(
                ActorInput(drug_query="albuterol", shortage_status="Resolved"),
                client,
            )

        assert diag_cur.status == "ok"
        assert len(current_records) == 2
        assert all(r.shortage_status == "Current" for r in current_records)
        assert 'AND status:"Current"' in seen_searches[0]

        assert diag_res.status == "ok"
        assert len(resolved_records) == 1
        assert resolved_records[0].shortage_status == "Resolved"
        assert 'AND status:"Resolved"' in seen_searches[1]

    async def test_http_404_handled_gracefully_as_empty_status(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
            )

        source = OpenFDAShortagesSource()
        inp = ActorInput(drug_query="amoxicillin")
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(inp, client)

        assert records == []
        assert diag.status == "empty"
        assert diag.records_fetched == 0
        assert diag.error_detail is None

    async def test_openfda_not_found_payload_handled_as_empty(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"error": {"code": "NOT_FOUND", "message": "No matches"}},
            )

        source = OpenFDAShortagesSource()
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(ActorInput(drug_query="nonexistentdrug"), client)

        assert records == []
        assert diag.status == "empty"
        assert diag.error_detail is None

    async def test_handles_timeout_403_500_invalid_json_and_unsanitized_empty(self) -> None:
        source = OpenFDAShortagesSource()

        # Pure punctuation query -> empty before HTTP
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="+++???"), client)
            assert recs == []
            assert diag.status == "empty"

        # Timeout -> degraded
        def timeout_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with create_http_client(transport=httpx.MockTransport(timeout_handler)) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert recs == []
            assert diag.status == "degraded"

        # 403 -> degraded
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(403, text="Forbidden"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "degraded"

        # 500 -> error
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(500, text="Server Error"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "error"

        # Invalid JSON -> error
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="{bad-json"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "error"
