"""Offline unit tests for rapidfuzz ranking, priority boosting, and deduplication."""

from __future__ import annotations

from datetime import date

from src.models import DrugIntelligenceRecord
from src.scoring import (
    compute_composite_score,
    compute_priority_score,
    compute_recency_score,
    compute_relevance_score,
    deduplicate_and_rank,
)


def _make_record(
    *,
    uid: str,
    record_type: str = "SHORTAGE",
    generic_name: str = "Amoxicillin",
    brand_names: list[str] | None = None,
    shortage_status: str | None = None,
    boxed_warning: str | None = None,
    updated_date: str | None = "2026-11-01",
    summary: str = "Amoxicillin drug record",
) -> DrugIntelligenceRecord:
    return DrugIntelligenceRecord(
        uid=uid,
        record_type=record_type,  # type: ignore[arg-type]
        generic_name=generic_name,
        brand_names=brand_names or [],
        manufacturer="Test Pharma",
        shortage_status=shortage_status,
        boxed_warning=boxed_warning,
        summary=summary,
        updated_date=updated_date,
    )


class TestScoringAndRanking:
    def test_prioritizes_current_shortage_and_boxed_warning_above_resolved_and_plain_label(
        self,
    ) -> None:
        ref = date(2026, 12, 1)
        current_shortage = _make_record(
            uid="cur-1",
            record_type="SHORTAGE",
            generic_name="Adderall",
            brand_names=["ADDERALL"],
            shortage_status="Current",
            updated_date="2026-11-15",
        )
        boxed_label = _make_record(
            uid="box-1",
            record_type="LABEL",
            generic_name="Adderall",
            brand_names=["ADDERALL XR"],
            boxed_warning="WARNING: ABUSE, MISUSE, AND ADDICTION",
            updated_date="2026-11-15",
        )
        resolved_shortage = _make_record(
            uid="res-1",
            record_type="SHORTAGE",
            generic_name="Adderall",
            brand_names=["ADDERALL"],
            shortage_status="Resolved",
            updated_date="2026-11-15",
        )
        plain_label = _make_record(
            uid="lbl-1",
            record_type="LABEL",
            generic_name="Adderall",
            brand_names=["ADDERALL"],
            boxed_warning=None,
            updated_date="2026-11-15",
        )

        ranked = deduplicate_and_rank(
            [plain_label, resolved_shortage, boxed_label, current_shortage],
            query="Adderall",
            limit=10,
            reference_date=ref,
        )

        assert [r.uid for r in ranked] == ["cur-1", "box-1", "res-1", "lbl-1"]
        assert all(r.relevance_score >= 90.0 for r in ranked)

    def test_filters_unrelated_noise_records(self) -> None:
        match = _make_record(uid="m-1", generic_name="Amoxicillin", shortage_status="Current")
        unrelated = _make_record(
            uid="noise-1",
            generic_name="Dexmedetomidine Hydrochloride",
            brand_names=["PRECEDEX"],
            shortage_status="Current",
            summary="Anesthesia intravenous injection",
        )
        ranked = deduplicate_and_rank([unrelated, match], query="amoxicillin", limit=10)
        assert [r.uid for r in ranked] == ["m-1"]

    def test_deduplicates_by_uid_and_slices_to_limit(self) -> None:
        dup_low = _make_record(uid="same-uid", generic_name="Amoxicillin", shortage_status="Resolved")
        dup_high = _make_record(uid="same-uid", generic_name="Amoxicillin", shortage_status="Current")
        other = _make_record(uid="other-uid", generic_name="Amoxicillin", shortage_status="Resolved")

        ranked = deduplicate_and_rank([dup_low, dup_high, other], query="amoxicillin", limit=1)
        assert len(ranked) == 1
        assert ranked[0].uid == "same-uid"
        assert ranked[0].shortage_status == "Current"

    def test_priority_recency_and_composite_edge_cases(self) -> None:
        ref = date(2026, 12, 1)
        tbd = _make_record(uid="tbd", record_type="SHORTAGE", shortage_status="To Be Discontinued")
        unknown = _make_record(uid="unk", record_type="SHORTAGE", shortage_status="Other")
        assert compute_priority_score(tbd) == 70.0
        assert compute_priority_score(unknown) == 35.0
        assert compute_recency_score(None, reference_date=ref) == 20.0
        assert compute_recency_score("2026-11-25", reference_date=ref) == 100.0
        assert compute_recency_score("2015-01-01", reference_date=ref) == 0.0
        assert 0.0 < compute_recency_score("2025-01-01", reference_date=ref) < 100.0
        assert compute_relevance_score(tbd, None) == 100.0
        assert compute_composite_score(tbd, reference_date=ref) > 0.0
