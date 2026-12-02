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

    async def test_dosage_form_parsed_cleanly_without_route_overwrite(self) -> None:
        fixture = load_json_fixture("fda_labels.json")
        source = OpenFDALabelsSource()
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=fixture))
        ) as client:
            records, diag = await source.fetch(ActorInput(drug_query="Adderall"), client)

        assert diag.dataset_last_updated == "2026-12-02"
        adderall = next(r for r in records if "ADDERALL XR" in r.brand_names)
        assert adderall.dosage_form == "Extended-Release Capsule"
        assert adderall.route == ["ORAL"]
        assert adderall.raw_metadata["route"] == ["ORAL"]
        assert adderall.raw_metadata["is_innovator"] is True
        assert adderall.raw_metadata["is_repackager"] is False

        amox = next(r for r in records if r.generic_name == "AMOXICILLIN")
        assert amox.dosage_form == "Capsule"
        assert amox.route == ["ORAL"]

        albuterol = next(r for r in records if r.generic_name == "ALBUTEROL SULFATE")
        assert albuterol.dosage_form == "Inhalation Aerosol"
        assert albuterol.route == ["RESPIRATORY (INHALATION)"]

        # When dosage_forms_and_strengths is absent, route must NOT overwrite dosage_form
        no_dfs_payload = {
            "meta": {"last_updated": "2026-12-02"},
            "results": [
                {
                    "id": "spl-no-dfs",
                    "set_id": "set-no-dfs",
                    "effective_time": "20261101",
                    "openfda": {
                        "brand_name": ["TESTDRUG"],
                        "generic_name": ["TESTDRUG"],
                        "manufacturer_name": ["Primary Pharma Inc."],
                        "route": ["ORAL"],
                    },
                    "indications_and_usage": ["Indicated for testing."],
                }
            ],
        }
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=no_dfs_payload))
        ) as client:
            no_dfs_recs, _ = await source.fetch(ActorInput(drug_query="testdrug"), client)

        assert len(no_dfs_recs) == 1
        assert no_dfs_recs[0].dosage_form is None
        assert no_dfs_recs[0].route == ["ORAL"]

    async def test_repackager_detection_and_near_identical_label_deduplication(self) -> None:
        payload = {
            "meta": {"last_updated": "2026-12-02"},
            "results": [
                {
                    "id": "spl-rep-1",
                    "set_id": "set-rep-1",
                    "effective_time": "20261125",
                    "openfda": {
                        "brand_name": ["AMOXICILLIN"],
                        "generic_name": ["AMOXICILLIN"],
                        "manufacturer_name": ["REMEDYREPACK INC."],
                        "application_number": ["ANDA064076"],
                        "route": ["ORAL"],
                    },
                    "dosage_forms_and_strengths": ["3 DOSAGE FORMS AND STRENGTHS Capsules: 500 mg"],
                    "indications_and_usage": ["Treatment of bacterial infections."],
                },
                {
                    "id": "spl-rep-2",
                    "set_id": "set-rep-2",
                    "effective_time": "20261010",
                    "openfda": {
                        "brand_name": ["AMOXICILLIN"],
                        "generic_name": ["AMOXICILLIN"],
                        "manufacturer_name": ["REMEDYREPACK INC."],
                        "application_number": ["ANDA064076"],
                        "route": ["ORAL"],
                    },
                    "dosage_forms_and_strengths": ["3 DOSAGE FORMS AND STRENGTHS Capsules: 250 mg"],
                    "indications_and_usage": ["Treatment of bacterial infections."],
                },
                {
                    "id": "spl-repack-text",
                    "set_id": "set-repack-text",
                    "effective_time": "20261120",
                    "openfda": {
                        "brand_name": ["AMOXICILLIN"],
                        "generic_name": ["AMOXICILLIN"],
                        "manufacturer_name": ["Generic Distributor LLC"],
                        "application_number": ["NDA050760"],
                        "route": ["ORAL"],
                    },
                    "dosage_forms_and_strengths": ["3 DOSAGE FORMS AND STRENGTHS Capsules: 500 mg"],
                    "package_label_principal_display_panel": ["Repackaged by Generic Distributor LLC"],
                    "indications_and_usage": ["Treatment of bacterial infections."],
                },
            ],
        }

        source = OpenFDALabelsSource()
        async with create_http_client(
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=payload))
        ) as client:
            records, diag = await source.fetch(ActorInput(drug_query="amoxicillin"), client)

        assert diag.status == "ok"
        # Two REMEDYREPACK Amoxicillin Capsule labels deduplicate to 1 (+ 1 Generic Distributor = 2)
        assert len(records) == 2
        remedy = next(r for r in records if "REMEDYREPACK" in r.manufacturer)
        assert remedy.updated_date == "2026-11-25"
        assert remedy.raw_metadata["is_repackager"] is True
        assert remedy.raw_metadata["is_innovator"] is False

        dist = next(r for r in records if "Generic Distributor" in r.manufacturer)
        assert dist.raw_metadata["is_repackager"] is True
        assert dist.raw_metadata["is_innovator"] is False

    async def test_labels_404_probes_meta_last_updated(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if "search" in request.url.params:
                return httpx.Response(
                    404,
                    json={"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
                )
            return httpx.Response(
                200,
                json={"meta": {"last_updated": "2026-12-02"}, "results": []},
            )

        source = OpenFDALabelsSource()
        async with create_http_client(transport=httpx.MockTransport(handler)) as client:
            records, diag = await source.fetch(ActorInput(drug_query="nonexistentcompound"), client)

        assert records == []
        assert diag.status == "empty"
        assert diag.dataset_last_updated == "2026-12-02"
