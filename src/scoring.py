"""Relevance ranking, deduplication, and shortage/boxed-warning priority scoring."""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Optional

from rapidfuzz import fuzz

from src.models import DrugIntelligenceRecord

MIN_QUERY_RELEVANCE_SCORE = 25.0

RELEVANCE_WEIGHT = 0.55
PRIORITY_WEIGHT = 0.30
RECENCY_WEIGHT = 0.15

_RECENCY_HORIZON_DAYS = 1825.0  # 5 years
_WORD_RE = re.compile(r"[a-z0-9]+")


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


def compute_priority_score(record: DrugIntelligenceRecord) -> float:
    """Prioritize active ('Current') drug shortages and labels carrying a boxed warning."""
    if record.record_type == "SHORTAGE":
        status = (record.shortage_status or "").strip().lower()
        if status == "current":
            return 100.0
        if status == "to be discontinued":
            return 70.0
        if status == "resolved":
            return 45.0
        return 35.0

    # LABEL record
    if record.boxed_warning:
        return 90.0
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


def deduplicate_and_rank(
    records: list[DrugIntelligenceRecord],
    *,
    query: Optional[str] = None,
    limit: int = 10,
    min_relevance: float = MIN_QUERY_RELEVANCE_SCORE,
    reference_date: Optional[date] = None,
) -> list[DrugIntelligenceRecord]:
    """Deduplicate by `uid`, score with rapidfuzz, prioritize shortages/boxed warnings, and slice."""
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

    scored: list[tuple[float, float, DrugIntelligenceRecord]] = []
    has_query = bool(query and query.strip())

    for rec in deduped.values():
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

    return [rec for _, _, rec in scored[: max(0, limit)]]
