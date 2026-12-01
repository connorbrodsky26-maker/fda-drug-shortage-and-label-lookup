"""Offline unit tests for openFDA Drug Labeling connector (`src/sources/labels.py`)."""

from __future__ import annotations

import httpx

from src.models import ActorInput
from src.sources.labels import OpenFDALabelsSource, build_labels_search_query
from src.utils import MAX_LABEL_TEXT_CHARS, create_http_client
from tests.conftest import load_json_fixture


class TestLabelsQueryBuilder:
    def test_escapes_lucene_special_characters(self) -> None:
        expr = build_labels_search_query('Amoxicillin (500mg)+: "oral"*')
        assert 'openfda.brand_name:"Amoxicillin 500mg oral"' in expr
        assert 'openfda.generic_name:"Amoxicillin 500mg oral"' in expr
        assert 'openfda.substance_name:"Amoxicillin 500mg oral"' in expr

    def test_returns_empty_string_when_query_is_only_special_chars(self) -> None:
        assert build_labels_search_query("()[]{}:*?!") == ""


class TestOpenFDALabelsSource:
    async def test_extracts_boxed_warning_indications_warnings_with_600_char_truncation(
        self,
    ) -> None:
        fixture = load_json_fixture("fda_labels.json")

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/drug/label.json"
            assert request.url.params["sort"] == "effective_time:desc"
            return httpx.Response(200, json=fixture)

        source = OpenFDALabelsSource()
        inp = ActorInput(drug_query="Adderall", mode="labels_only")
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(inp, client)

        assert diag.source == "FDA_LABELS"
        assert diag.status == "ok"
        assert diag.records_fetched == 3
        assert len(records) == 3
        assert all(r.record_type == "LABEL" for r in records)

        adderall = next(r for r in records if "ADDERALL XR" in r.brand_names)
        assert adderall.manufacturer == "Takeda Pharmaceuticals America, Inc."
        assert adderall.shortage_status is None
        assert adderall.updated_date == "2026-09-15"
        assert adderall.boxed_warning is not None
        assert "ABUSE, MISUSE, AND ADDICTION" in adderall.boxed_warning
        assert len(adderall.boxed_warning) <= MAX_LABEL_TEXT_CHARS
        assert adderall.boxed_warning.endswith("...")
        assert adderall.indications_and_usage is not None
        assert len(adderall.indications_and_usage) <= MAX_LABEL_TEXT_CHARS
        assert adderall.warnings is not None
        assert "Cardiac Disease" in adderall.warnings
        assert len(adderall.warnings) <= MAX_LABEL_TEXT_CHARS
        assert adderall.summary.startswith("[BOXED WARNING]")
        assert adderall.raw_metadata["has_boxed_warning"] is True
        assert adderall.source_url == (
            "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm"
            "?setid=11111111-2222-3333-4444-555555555555"
        )

        # Amoxicillin label uses `warnings` directly and has no boxed warning
        amox = next(r for r in records if r.generic_name == "AMOXICILLIN")
        assert amox.boxed_warning is None
        assert amox.indications_and_usage is not None
        assert len(amox.indications_and_usage) <= MAX_LABEL_TEXT_CHARS
        assert amox.warnings is not None
        assert "Anaphylactic Reactions" in amox.warnings
        assert len(amox.warnings) <= MAX_LABEL_TEXT_CHARS
        assert amox.raw_metadata["has_boxed_warning"] is False

    async def test_http_404_handled_gracefully_as_empty_status(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                404,
                json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
            )

        source = OpenFDALabelsSource()
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(ActorInput(drug_query="unknowncompound"), client)

        assert records == []
        assert diag.status == "empty"
        assert diag.records_fetched == 0
        assert diag.error_detail is None

    async def test_handles_not_found_payload_timeout_403_500_invalid_json(self) -> None:
        source = OpenFDALabelsSource()

        # Pure punctuation -> empty
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="***???"), client)
            assert recs == []
            assert diag.status == "empty"

        # 200 NOT_FOUND -> empty
        async with create_http_client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"error": {"code": "NOT_FOUND"}})
            )
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "empty"

        # Timeout -> degraded
        def timeout_handler(req: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out")

        async with create_http_client(transport=httpx.MockTransport(timeout_handler)) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "degraded"

        # 403 -> degraded
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(403, text="Forbidden"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "degraded"

        # 500 -> error
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(500, text="Error"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "error"

        # Invalid JSON -> error
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, text="not-json"))
        ) as client:
            recs, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)
            assert diag.status == "error"
