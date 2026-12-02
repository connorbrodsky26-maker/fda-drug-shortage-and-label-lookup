"""Offline unit tests for Pydantic v2 models and validators."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.models import (
    ActorInput,
    DrugIntelligenceRecord,
    RunSummary,
    SourceDiagnostic,
    make_uid,
)


class TestActorInput:
    def test_defaults_and_normalization(self) -> None:
        inp = ActorInput(drug_query="  amoxicillin  ")
        assert inp.drug_query == "amoxicillin"
        assert inp.mode == "both"
        assert inp.shortage_status == "all"
        assert inp.limit == 10
        assert inp.group_by_manufacturer is True

    def test_group_by_manufacturer_override_and_input_schema_example(self) -> None:
        import json
        from pathlib import Path

        inp = ActorInput(drug_query="Adderall", group_by_manufacturer=False)
        assert inp.group_by_manufacturer is False

        schema_path = Path(__file__).resolve().parent.parent / ".actor" / "input_schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        assert schema["properties"]["drug_query"]["example"] == "Adderall"
        assert schema["properties"]["group_by_manufacturer"]["default"] is True

    def test_case_insensitive_mode_and_shortage_status(self) -> None:
        inp = ActorInput(
            drug_query="Adderall",
            mode="SHORTAGES_ONLY",  # type: ignore[arg-type]
            shortage_status="current",  # type: ignore[arg-type]
            limit=25,
        )
        assert inp.mode == "shortages_only"
        assert inp.shortage_status == "Current"
        assert inp.limit == 25

        inp_resolved = ActorInput(
            drug_query="albuterol",
            mode="  ",  # type: ignore[arg-type]
            shortage_status="RESOLVED",  # type: ignore[arg-type]
        )
        assert inp_resolved.mode == "both"
        assert inp_resolved.shortage_status == "Resolved"

    def test_extra_fields_ignored(self) -> None:
        inp = ActorInput.model_validate({"drug_query": "semaglutide", "unknown_extra": 123})
        assert inp.drug_query == "semaglutide"

    @pytest.mark.parametrize("bad_query", [None, "", "   "])
    def test_blank_or_missing_drug_query_raises(self, bad_query: object) -> None:
        with pytest.raises(ValidationError):
            ActorInput.model_validate({"drug_query": bad_query})

    def test_limit_bounds_enforced(self) -> None:
        with pytest.raises(ValidationError):
            ActorInput(drug_query="amoxicillin", limit=0)
        with pytest.raises(ValidationError):
            ActorInput(drug_query="amoxicillin", limit=51)

    def test_invalid_mode_or_status_raises(self) -> None:
        with pytest.raises(ValidationError):
            ActorInput.model_validate({"drug_query": "amoxicillin", "mode": "invalid"})
        with pytest.raises(ValidationError):
            ActorInput.model_validate({"drug_query": "amoxicillin", "shortage_status": "Pending"})


class TestDrugIntelligenceRecord:
    def test_auto_generates_deterministic_uid(self) -> None:
        rec1 = DrugIntelligenceRecord(
            record_type="SHORTAGE",
            generic_name="Amoxicillin",
            manufacturer="Sandoz Inc.",
            shortage_status="Current",
            dosage_form="Capsule",
            summary="Current shortage",
            updated_date="2026-11-10",
        )
        rec2 = DrugIntelligenceRecord(
            record_type="SHORTAGE",
            generic_name="Amoxicillin",
            manufacturer="Sandoz Inc.",
            shortage_status="Current",
            dosage_form="Capsule",
            summary="Current shortage",
            updated_date="2026-11-10",
        )
        assert len(rec1.uid) == 16
        assert rec1.uid == rec2.uid
        assert make_uid("SHORTAGE", "abc") == make_uid("shortage", " ABC ")

    def test_updated_date_validation(self) -> None:
        rec = DrugIntelligenceRecord(
            record_type="LABEL",
            generic_name="Amoxicillin",
            summary="FDA label",
            updated_date="",
        )
        assert rec.updated_date is None

        with pytest.raises(ValidationError):
            DrugIntelligenceRecord(
                record_type="LABEL",
                generic_name="Amoxicillin",
                summary="FDA label",
                updated_date="11/10/2026",
            )

    def test_run_summary_model(self) -> None:
        summary = RunSummary(
            drug_query="amoxicillin",
            mode="both",
            shortage_status="all",
            total_candidates=5,
            records_returned=5,
            records_charged=5,
            dataset_last_updated={"FDA_SHORTAGES": "2026-12-02", "FDA_LABELS": "2026-12-02"},
            diagnostics=[
                SourceDiagnostic(
                    source="FDA_LABELS",
                    status="ok",
                    latency_ms=120.5,
                    records_fetched=5,
                    dataset_last_updated="2026-12-02",
                )
            ],
        )
        dumped = summary.model_dump()
        assert dumped["drug_query"] == "amoxicillin"
        assert dumped["dataset_last_updated"]["FDA_SHORTAGES"] == "2026-12-02"
        assert dumped["diagnostics"][0]["source"] == "FDA_LABELS"
        assert dumped["diagnostics"][0]["dataset_last_updated"] == "2026-12-02"
