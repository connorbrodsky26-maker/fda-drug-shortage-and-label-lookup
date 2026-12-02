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

    async def test_group_by_manufacturer_consolidates_identical_ndc_presentations(self) -> None:
        payload = {
            "meta": {"last_updated": "2026-12-02"},
            "results": [
                {
                    "generic_name": "Amphetamine Mixed Salts Tablet",
                    "company_name": "Teva Pharmaceuticals USA, Inc.",
                    "dosage_form": "Tablet",
                    "status": "Current",
                    "availability": "Available",
                    "package_ndc": f"57844-10{i}-01",
                    "presentation": f"Adderall, Tablet, {5 * (i + 1)} mg (NDC 57844-10{i}-01)",
                    "update_date": f"11/1{i}/2026",
                    "therapeutic_category": ["Psychiatry"],
                    "openfda": {
                        "brand_name": ["ADDERALL"],
                        "route": ["ORAL"],
                        "spl_set_id": ["f22635fe-821d-4cde-aa12-419f8b53db81"],
                    },
                }
                for i in range(4)
            ]
            + [
                {
                    "generic_name": "Amphetamine Mixed Salts Tablet",
                    "company_name": "Teva Pharmaceuticals USA, Inc.",
                    "dosage_form": "Tablet",
                    "status": "Current",
                    "availability": "Unavailable",
                    "package_ndc": "57844-199-01",
                    "presentation": "Adderall, Tablet, 30 mg (NDC 57844-199-01)",
                    "update_date": "11/20/2026",
                    "therapeutic_category": ["Psychiatry"],
                    "openfda": {
                        "brand_name": ["ADDERALL"],
                        "route": ["ORAL"],
                        "spl_set_id": ["f22635fe-821d-4cde-aa12-419f8b53db81"],
                    },
                }
            ],
        }

        source = OpenFDAShortagesSource()
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
        ) as client:
            grouped, diag_grouped = await source.fetch(
                ActorInput(drug_query="Adderall", group_by_manufacturer=True), client
            )
            ungrouped, diag_ungrouped = await source.fetch(
                ActorInput(drug_query="Adderall", group_by_manufacturer=False), client
            )

        # 4 Available Teva NDCs consolidate into 1; 1 Unavailable Teva NDC stays separate -> 2 total
        assert diag_grouped.status == "ok"
        assert diag_grouped.dataset_last_updated == "2026-12-02"
        assert len(grouped) == 2
        avail_group = next(r for r in grouped if r.raw_metadata.get("availability") == "Available")
        assert avail_group.raw_metadata["presentation_count"] == 4
        assert len(avail_group.raw_metadata["package_ndcs"]) == 4
        assert len(avail_group.raw_metadata["presentations"]) == 4
        assert "+3 more presentations" in avail_group.summary

        # Ungrouped returns all 5 individual NDC records
        assert diag_ungrouped.status == "ok"
        assert len(ungrouped) == 5

    async def test_shortage_source_url_and_dailymed_url_enrichment(self) -> None:
        fixture = load_json_fixture("fda_shortages.json")
        source = OpenFDAShortagesSource()
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=fixture))
        ) as client:
            records, diag = await source.fetch(ActorInput(drug_query="Adderall"), client)

        assert diag.dataset_last_updated == "2026-12-02"
        adderall = next(r for r in records if "ADDERALL" in r.brand_names)
        assert adderall.source_url is not None
        assert "dsp_ActiveIngredientDetails.cfm?AI=" in adderall.source_url
        assert adderall.source_url.endswith("&st=c")
        assert adderall.route == ["ORAL"]
        assert adderall.raw_metadata["dailymed_url"] == (
            "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm"
            "?setid=7e8d9c0a-1111-4222-9333-444455556666"
        )

        albuterol = next(r for r in records if "Albuterol" in r.generic_name)
        assert albuterol.source_url is not None
        assert albuterol.source_url.endswith("&st=r")
        assert "dailymed_url" not in albuterol.raw_metadata

    async def test_404_zero_result_probes_meta_last_updated(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "search" in request.url.params:
                return httpx.Response(
                    404,
                    json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
                )
            # Lightweight ?limit=1 freshness probe
            return httpx.Response(
                200,
                json={"meta": {"last_updated": "2026-12-02"}, "results": []},
            )

        source = OpenFDAShortagesSource()
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)

        assert records == []
        assert diag.status == "empty"
        assert diag.dataset_last_updated == "2026-12-02"
