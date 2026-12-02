"""Relevance ranking, deduplication, and shortage/boxed-warning priority scoring."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional

from rapidfuzz import fuzz

from src.models import DrugIntelligenceRecord
from src.sources.labels import is_primary_innovator_label, is_repackager_label

MIN_QUERY_RELEVANCE_SCORE = 25.0

RELEVANCE_WEIGHT = 0.55
PRIORITY_WEIGHT = 0.30
RECENCY_WEIGHT = 0.15

_RECENCY_HORIZON_DAYS = 1825.0  # 5 years
_WORD_RE = re.compile(r"[a-z0-9]+")

_UNAVAILABLE_KEYWORDS = ("unavailable", "backorder", "back order", "out of stock")
_LIMITED_KEYWORDS = ("limited", "allocation", "intermittent", "short supply")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def compute_relevance_score(record: DrugIntelligenceRecord, query: Optional[str]) -> float:
    """Compute a 0.0–100.0 relevance score using rapidfuzz token-set similarity."""
    if not query or not query.strip():
        return 100.0

    q_norm = query.strip().lower()
    generic = (record.generic_name or "").lower()
    brands = " ".join(record.brand_names).lower()
    manufacturer = (record.manufacturer or "").lower()
    summary = (record.summary or "").lower()
    combined = f"{generic} {brands} {manufacturer} {summary}".strip()

    if not combined:
        return 0.0

    generic_score = float(fuzz.token_set_ratio(q_norm, generic)) if generic else 0.0
    brand_score = float(fuzz.token_set_ratio(q_norm, brands)) if brands else 0.0
    manufacturer_score = float(fuzz.token_set_ratio(q_norm, manufacturer)) if manufacturer else 0.0
    summary_score = float(fuzz.token_set_ratio(q_norm, summary)) if summary else 0.0
    combined_score = float(fuzz.token_set_ratio(q_norm, combined))

    # Guard against token_set_ratio character-level inflation on unrelated text:
    q_tokens = [t for t in _tokenize(q_norm) if len(t) >= 2]
    doc_tokens = _tokenize(combined)
    if q_tokens and doc_tokens:
        token_matches = [
            max(float(fuzz.ratio(qt, dt)) for dt in doc_tokens)
            for qt in q_tokens
        ]
        avg_token_sim = sum(token_matches) / len(token_matches)
        best_token_sim = max(token_matches)
        if best_token_sim < 62.0:
            return round(min(avg_token_sim * 0.4, 24.0), 2)

    raw_best = max(
        generic_score,
        brand_score,
        manufacturer_score * 0.88,
        summary_score * 0.85,
        combined_score * 0.92,
    )
    clamped = max(0.0, min(100.0, raw_best))
    return round(clamped, 2)


def _resolve_label_origin_flags(record: DrugIntelligenceRecord) -> tuple[bool, bool]:
    """Return `(is_innovator, is_repackager)` for a LABEL record."""
    meta = record.raw_metadata
    if "is_repackager" in meta:
        repackager = bool(meta["is_repackager"])
    else:
        openfda_proxy = {"product_type": meta.get("product_type") or []}
        repackager = is_repackager_label(record.manufacturer, openfda_proxy, {})

    if repackager:
        return False, True

    if "is_innovator" in meta:
        innovator = bool(meta["is_innovator"])
    else:
        openfda_proxy = {"application_number": meta.get("application_number") or []}
        innovator = is_primary_innovator_label(openfda_proxy, repackager=False)

    return innovator, False


def compute_priority_score(record: DrugIntelligenceRecord) -> float:
    """Differentiate true shortage bottlenecks, primary NDA/BLA labels, and repackagers.

    Current shortages are differentiated by `raw_metadata.get("availability")`:
    - Unavailable / On Backorder: 100.0
    - Limited Availability / Allocation: 92.0
    - Unspecified Current shortage: 85.0
    - Available under a Current shortage: 72.0

    Label records boost primary NDA/BLA innovator labels and penalize repackagers/relabelers.
    """
    if record.record_type == "SHORTAGE":
        status = (record.shortage_status or "").strip().lower()
        if status == "current":
            availability = str(record.raw_metadata.get("availability") or "").strip().lower()
            if any(kw in availability for kw in _UNAVAILABLE_KEYWORDS):
                return 100.0
            if any(kw in availability for kw in _LIMITED_KEYWORDS):
                return 92.0
            if not availability:
                return 85.0
            if "available" in availability:
                return 72.0
            return 85.0
        if status == "to be discontinued":
            return 70.0
        if status == "resolved":
            return 45.0
        return 35.0

    # LABEL record
    innovator, repackager = _resolve_label_origin_flags(record)
    if record.boxed_warning:
        if repackager:
            return 58.0
        if innovator:
            return 84.0
        return 78.0

    if repackager:
        return 20.0
    if innovator:
        return 50.0
    return 40.0


def compute_recency_score(
    updated_date: Optional[str],
    *,
    reference_date: Optional[date] = None,
) -> float:
    """Map ISO updated_date age onto a 0.0–100.0 recency boost score."""
    if not updated_date:
        return 20.0

    try:
        rec_dt = datetime.strptime(updated_date, "%Y-%m-%d").date()
    except ValueError:
        return 20.0

    ref = reference_date or date.today()
    days_old = (ref - rec_dt).days
    if days_old <= 30:
        return 100.0
    if days_old >= _RECENCY_HORIZON_DAYS:
        return 0.0

    score = 100.0 * (1.0 - (days_old - 30.0) / (_RECENCY_HORIZON_DAYS - 30.0))
    return round(max(0.0, min(100.0, score)), 2)


def compute_composite_score(
    record: DrugIntelligenceRecord,
    *,
    reference_date: Optional[date] = None,
) -> float:
    """Compute weighted composite score: 55% relevance + 30% clinical priority + 15% recency."""
    priority = compute_priority_score(record)
    recency = compute_recency_score(record.updated_date, reference_date=reference_date)
    composite = (
        RELEVANCE_WEIGHT * float(record.relevance_score)
        + PRIORITY_WEIGHT * priority
        + RECENCY_WEIGHT * recency
    )
    return round(composite, 4)


def _dedupe_near_identical_labels(
    records: list[DrugIntelligenceRecord],
) -> list[DrugIntelligenceRecord]:
    """Deduplicate near-identical LABEL records sharing `(manufacturer, generic_name, dosage_form)`."""
    non_labels: list[DrugIntelligenceRecord] = []
    label_buckets: dict[tuple[str, str, str, bool], DrugIntelligenceRecord] = {}

    for rec in records:
        if rec.record_type != "LABEL":
            non_labels.append(rec)
            continue
        sig = (
            rec.manufacturer.strip().lower(),
            rec.generic_name.strip().lower(),
            (rec.dosage_form or "").strip().lower(),
            bool(rec.boxed_warning),
        )
        existing = label_buckets.get(sig)
        if existing is None or (
            compute_priority_score(rec),
            rec.updated_date or "",
            len(rec.raw_metadata),
        ) > (
            compute_priority_score(existing),
            existing.updated_date or "",
            len(existing.raw_metadata),
        ):
            label_buckets[sig] = rec

    return non_labels + list(label_buckets.values())


def deduplicate_and_rank(
    records: list[DrugIntelligenceRecord],
    *,
    query: Optional[str] = None,
    limit: int = 10,
    mode: str = "both",
    min_relevance: float = MIN_QUERY_RELEVANCE_SCORE,
    reference_date: Optional[date] = None,
) -> list[DrugIntelligenceRecord]:
    """Deduplicate, score with rapidfuzz, balance shortages & labels in `mode='both'`, and slice."""
    deduped: dict[str, DrugIntelligenceRecord] = {}
    for rec in records:
        existing = deduped.get(rec.uid)
        if existing is None:
            deduped[rec.uid] = rec
            continue
        if (compute_priority_score(rec), len(rec.raw_metadata)) > (
            compute_priority_score(existing),
            len(existing.raw_metadata),
        ):
            deduped[rec.uid] = rec

    cleaned_records = _dedupe_near_identical_labels(list(deduped.values()))

    scored: list[tuple[float, float, DrugIntelligenceRecord]] = []
    has_query = bool(query and query.strip())

    for rec in cleaned_records:
        rel = compute_relevance_score(rec, query)
        if has_query and rel < min_relevance:
            continue
        updated = rec.model_copy(update={"relevance_score": rel})
        priority = compute_priority_score(updated)
        composite = compute_composite_score(updated, reference_date=reference_date)
        scored.append((composite, priority, updated))

    scored.sort(
        key=lambda triple: (
            triple[0],
            triple[1],
            triple[2].updated_date or "",
            triple[2].uid,
        ),
        reverse=True,
    )

    cap = max(0, limit)
    top_k = list(scored[:cap])

    # In mode="both", reserve 1-2 slots for top LABEL records when both types exist
    if mode == "both" and cap >= 2:
        has_shortages = any(r.record_type == "SHORTAGE" for _, _, r in scored)
        label_pool = [entry for entry in scored if entry[2].record_type == "LABEL"]
        if has_shortages and label_pool:
            reserved_labels = min(len(label_pool), 2 if cap >= 4 else 1)
            labels_in_top = sum(1 for _, _, r in top_k if r.record_type == "LABEL")
            if labels_in_top < reserved_labels:
                needed = reserved_labels - labels_in_top
                top_uids = {r.uid for _, _, r in top_k}
                extra_labels = [
                    entry for entry in label_pool if entry[2].uid not in top_uids
                ][:needed]
                # Replace lowest-ranked SHORTAGE slots from the tail while preserving order
                for extra in extra_labels:
                    for idx in range(len(top_k) - 1, -1, -1):
                        if top_k[idx][2].record_type == "SHORTAGE":
                            top_k.pop(idx)
                            break
                    top_k.append(extra)

    return [rec for _, _, rec in top_k[:cap]]
