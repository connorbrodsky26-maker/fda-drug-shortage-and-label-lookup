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

    def test_current_shortage_priority_differentiates_availability(self) -> None:
        ref = date(2026, 12, 1)
        unavail = _make_record(
            uid="s-unavail",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        ).model_copy(update={"raw_metadata": {"availability": "Unavailable"}})
        backorder = _make_record(
            uid="s-backorder",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        ).model_copy(update={"raw_metadata": {"availability": "On Backorder"}})
        limited = _make_record(
            uid="s-limited",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        ).model_copy(update={"raw_metadata": {"availability": "Limited Availability"}})
        allocation = _make_record(
            uid="s-alloc",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        ).model_copy(update={"raw_metadata": {"availability": "Allocation"}})
        unspecified = _make_record(
            uid="s-unspec",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        )
        available = _make_record(
            uid="s-avail",
            generic_name="Adderall",
            shortage_status="Current",
            updated_date="2026-11-20",
        ).model_copy(update={"raw_metadata": {"availability": "Available"}})

        assert compute_priority_score(unavail) == 100.0
        assert compute_priority_score(backorder) == 100.0
        assert compute_priority_score(limited) == 92.0
        assert compute_priority_score(allocation) == 92.0
        assert compute_priority_score(unspecified) == 85.0
        assert compute_priority_score(available) == 72.0

        ranked = deduplicate_and_rank(
            [available, unspecified, limited, unavail],
            query="Adderall",
            limit=10,
            mode="shortages_only",
            reference_date=ref,
        )
        assert [r.uid for r in ranked] == ["s-unavail", "s-limited", "s-unspec", "s-avail"]

    def test_repackager_penalized_and_nda_innovator_boosted(self) -> None:
        ref = date(2026, 12, 1)
        nda_label = DrugIntelligenceRecord(
            uid="lbl-nda",
            record_type="LABEL",
            generic_name="Amoxicillin",
            manufacturer="GlaxoSmithKline LLC",
            dosage_form="Capsule",
            summary="Innovator NDA label",
            updated_date="2026-11-01",
            raw_metadata={"application_number": ["NDA050760"], "is_innovator": True, "is_repackager": False},
        )
        anda_label = DrugIntelligenceRecord(
            uid="lbl-anda",
            record_type="LABEL",
            generic_name="Amoxicillin",
            manufacturer="Sandoz Inc.",
            dosage_form="Capsule",
            summary="Primary ANDA generic label",
            updated_date="2026-11-01",
            raw_metadata={"application_number": ["ANDA064076"], "is_innovator": False, "is_repackager": False},
        )
        repack_label = DrugIntelligenceRecord(
            uid="lbl-repack",
            record_type="LABEL",
            generic_name="Amoxicillin",
            manufacturer="REMEDYREPACK INC.",
            dosage_form="Capsule",
            summary="Repackager label",
            updated_date="2026-11-28",
            raw_metadata={"application_number": ["ANDA064076"], "is_innovator": False, "is_repackager": True},
        )
        repack_boxed = DrugIntelligenceRecord(
            uid="lbl-repack-box",
            record_type="LABEL",
            generic_name="Adderall",
            manufacturer="A-S Medication Solutions",
            dosage_form="Tablet",
            boxed_warning="WARNING: ABUSE",
            summary="Repackager boxed label",
            updated_date="2026-11-28",
            raw_metadata={"is_repackager": True},
        )
        nda_boxed = DrugIntelligenceRecord(
            uid="lbl-nda-box",
            record_type="LABEL",
            generic_name="Adderall",
            manufacturer="Takeda Pharmaceuticals America, Inc.",
            dosage_form="Extended-Release Capsule",
            boxed_warning="WARNING: ABUSE",
            summary="NDA boxed label",
            updated_date="2026-11-01",
            raw_metadata={"application_number": ["NDA021303"], "is_innovator": True, "is_repackager": False},
        )

        assert compute_priority_score(nda_label) > compute_priority_score(anda_label) > compute_priority_score(repack_label)
        assert compute_priority_score(nda_boxed) > compute_priority_score(repack_boxed)

        ranked = deduplicate_and_rank(
            [repack_label, anda_label, nda_label],
            query="Amoxicillin",
            limit=10,
            mode="labels_only",
            reference_date=ref,
        )
        assert [r.uid for r in ranked] == ["lbl-nda", "lbl-anda", "lbl-repack"]

    def test_deduplicates_near_identical_labels_in_ranking(self) -> None:
        dup1 = DrugIntelligenceRecord(
            uid="repack-1",
            record_type="LABEL",
            generic_name="Amoxicillin",
            manufacturer="Redpharm Drug",
            dosage_form="Capsule",
            summary="Amoxicillin capsule repack 1",
            updated_date="2026-09-01",
        )
        dup2 = DrugIntelligenceRecord(
            uid="repack-2",
            record_type="LABEL",
            generic_name="Amoxicillin",
            manufacturer="Redpharm Drug",
            dosage_form="Capsule",
            summary="Amoxicillin capsule repack 2",
            updated_date="2026-11-15",
        )
        ranked = deduplicate_and_rank([dup1, dup2], query="Amoxicillin", limit=10, mode="labels_only")
        assert len(ranked) == 1
        assert ranked[0].uid == "repack-2"

    def test_mode_both_reserves_label_slots_preventing_shortage_starvation(self) -> None:
        ref = date(2026, 12, 1)
        shortages = [
            _make_record(
                uid=f"s-{i}",
                record_type="SHORTAGE",
                generic_name="Adderall",
                brand_names=["ADDERALL"],
                shortage_status="Current",
                updated_date="2026-11-25",
            ).model_copy(update={"raw_metadata": {"availability": "Unavailable"}})
            for i in range(6)
        ]
        labels = [
            DrugIntelligenceRecord(
                uid="lbl-box",
                record_type="LABEL",
                generic_name="Adderall",
                brand_names=["ADDERALL XR"],
                manufacturer="Takeda Pharmaceuticals America, Inc.",
                dosage_form="Extended-Release Capsule",
                boxed_warning="WARNING: ABUSE, MISUSE, AND ADDICTION",
                summary="[BOXED WARNING] Adderall XR",
                updated_date="2026-11-10",
                raw_metadata={"application_number": ["NDA021303"], "is_innovator": True, "is_repackager": False},
            ),
            DrugIntelligenceRecord(
                uid="lbl-plain",
                record_type="LABEL",
                generic_name="Adderall",
                brand_names=["ADDERALL"],
                manufacturer="Teva Pharmaceuticals USA, Inc.",
                dosage_form="Tablet",
                summary="Adderall tablet label",
                updated_date="2026-11-10",
                raw_metadata={"application_number": ["ANDA040422"], "is_innovator": False, "is_repackager": False},
            ),
        ]

        # With limit=5 in mode="both", at least 2 label slots are reserved
        ranked_both = deduplicate_and_rank(
            shortages + labels,
            query="Adderall",
            limit=5,
            mode="both",
            reference_date=ref,
        )
        assert len(ranked_both) == 5
        label_uids = [r.uid for r in ranked_both if r.record_type == "LABEL"]
        assert len(label_uids) == 2
        assert "lbl-box" in label_uids

        # With limit=3 in mode="both", at least 1 label slot (the boxed warning label) is reserved
        ranked_small = deduplicate_and_rank(
            shortages + labels,
            query="Adderall",
            limit=3,
            mode="both",
            reference_date=ref,
        )
        assert len(ranked_small) == 3
        assert any(r.uid == "lbl-box" for r in ranked_small)

        # In mode="shortages_only", labels are not force-reserved
        ranked_s_only = deduplicate_and_rank(
            shortages + labels,
            query="Adderall",
            limit=3,
            mode="shortages_only",
            reference_date=ref,
        )
        assert all(r.record_type == "SHORTAGE" for r in ranked_s_only)
