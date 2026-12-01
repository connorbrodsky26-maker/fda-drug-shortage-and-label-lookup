"""openFDA Drug Shortages API connector (`https://api.fda.gov/drug/shortages.json`)."""

from __future__ import annotations

import os
import time
from typing import Any, Optional

import httpx

from src.models import (
    ActorInput,
    DrugIntelligenceRecord,
    SourceDiagnostic,
    make_uid,
)
from src.sources.base import BaseDrugSource
from src.utils import (
    MAX_LABEL_TEXT_CHARS,
    dedupe_str_list,
    parse_date_to_iso,
    request_with_retry,
    sanitize_lucene_term,
    truncate_cleanly,
)

OPENFDA_DEFAULT_BASE_URL = "https://api.fda.gov"
FDA_SHORTAGES_PORTAL_URL = "https://www.accessdata.fda.gov/scripts/drugshortages/default.cfm"


def build_shortages_search_query(drug_query: str, shortage_status: str = "all") -> str:
    """Construct a properly escaped openFDA Lucene `search` query for drug shortages."""
    term = sanitize_lucene_term(drug_query)
    if not term:
        return ""

    quoted = f'"{term}"'
    text_clause = (
        f"(generic_name:{quoted} OR "
        f"brand_name:{quoted} OR "
        f"openfda.brand_name:{quoted} OR "
        f"openfda.substance_name:{quoted})"
    )

    normalized_status = (shortage_status or "all").strip()
    if normalized_status.lower() in {"current", "resolved"}:
        canonical = "Current" if normalized_status.lower() == "current" else "Resolved"
        return f'{text_clause} AND status:"{canonical}"'
    return text_clause


def _normalize_shortage_status(raw_status: Any) -> Optional[str]:
    if raw_status is None:
        return None
    cleaned = str(raw_status).strip()
    if not cleaned:
        return None
    lowered = cleaned.lower()
    if lowered == "current":
        return "Current"
    if lowered == "resolved":
        return "Resolved"
    if lowered == "to be discontinued":
        return "To Be Discontinued"
    return cleaned


def _parse_shortage_record(item: dict[str, Any]) -> Optional[DrugIntelligenceRecord]:
    openfda = item.get("openfda") if isinstance(item.get("openfda"), dict) else {}

    generic_candidates = [
        item.get("generic_name"),
        *(openfda.get("generic_name") or []),
        *(openfda.get("substance_name") or []),
    ]
    generic_name = next(
        (str(val).strip() for val in generic_candidates if val is not None and str(val).strip()),
        "",
    )
    if not generic_name:
        return None

    brand_raw: list[Any] = []
    if item.get("brand_name") is not None:
        if isinstance(item["brand_name"], list):
            brand_raw.extend(item["brand_name"])
        else:
            brand_raw.append(item["brand_name"])
    if isinstance(openfda.get("brand_name"), list):
        brand_raw.extend(openfda["brand_name"])
    brand_names = dedupe_str_list(brand_raw)

    manufacturer_candidates = [
        item.get("company_name"),
        *(openfda.get("manufacturer_name") or []),
    ]
    manufacturer = next(
        (
            str(val).strip()
            for val in manufacturer_candidates
            if val is not None and str(val).strip()
        ),
        "Unknown",
    )

    status = _normalize_shortage_status(item.get("status"))
    therapeutic_category = dedupe_str_list(item.get("therapeutic_category"))

    dosage_form_raw = item.get("dosage_form")
    dosage_form = str(dosage_form_raw).strip() if dosage_form_raw else None
    if not dosage_form:
        routes = dedupe_str_list(openfda.get("route"))
        dosage_form = routes[0] if routes else None

    updated_date = parse_date_to_iso(item.get("update_date")) or parse_date_to_iso(
        item.get("initial_posting_date")
    )

    summary_parts: list[str] = []
    if status:
        summary_parts.append(f"Status: {status}")
    if item.get("availability"):
        summary_parts.append(f"Availability: {str(item['availability']).strip()}")
    if item.get("presentation"):
        summary_parts.append(f"Presentation: {str(item['presentation']).strip()}")
    if item.get("shortage_reason"):
        summary_parts.append(f"Reason: {str(item['shortage_reason']).strip()}")
    if item.get("related_info"):
        summary_parts.append(f"Notes: {str(item['related_info']).strip()}")

    summary = (
        truncate_cleanly(" | ".join(summary_parts), max_chars=MAX_LABEL_TEXT_CHARS)
        or f"FDA drug shortage listing for {generic_name}."
    )

    package_ndc = str(item.get("package_ndc") or "").strip()
    identifier = (
        package_ndc
        if package_ndc
        else f"{generic_name}|{manufacturer}|{dosage_form or ''}|{status or ''}"
    )

    raw_metadata: dict[str, Any] = {
        "package_ndc": package_ndc or None,
        "availability": item.get("availability"),
        "update_type": item.get("update_type"),
        "initial_posting_date": parse_date_to_iso(item.get("initial_posting_date")),
        "shortage_reason": item.get("shortage_reason"),
        "contact_info": item.get("contact_info"),
        "route": dedupe_str_list(openfda.get("route")) or None,
        "spl_set_id": (openfda.get("spl_set_id") or [None])[0]
        if isinstance(openfda.get("spl_set_id"), list)
        else None,
    }
    raw_metadata = {k: v for k, v in raw_metadata.items() if v not in (None, "", [])}

    return DrugIntelligenceRecord(
        uid=make_uid("SHORTAGE", identifier),
        record_type="SHORTAGE",
        generic_name=generic_name,
        brand_names=brand_names,
        manufacturer=manufacturer,
        shortage_status=status,
        therapeutic_category=therapeutic_category,
        dosage_form=dosage_form,
        boxed_warning=None,
        indications_and_usage=None,
        warnings=None,
        summary=summary,
        updated_date=updated_date,
        source_url=FDA_SHORTAGES_PORTAL_URL,
        raw_metadata=raw_metadata,
    )


class OpenFDAShortagesSource(BaseDrugSource):
    """Async openFDA Drug Shortages API connector."""

    source_key = "shortages"
    source_label = "FDA_SHORTAGES"

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (
            base_url
            or os.environ.get("FDA_DRUG_LOOKUP_BASE_URL")
            or OPENFDA_DEFAULT_BASE_URL
        ).rstrip("/")

    async def fetch(
        self,
        actor_input: ActorInput,
        client: httpx.AsyncClient,
    ) -> tuple[list[DrugIntelligenceRecord], SourceDiagnostic]:
        started = time.perf_counter()

        search_expr = build_shortages_search_query(
            actor_input.drug_query,
            shortage_status=actor_input.shortage_status,
        )
        if not search_expr:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="empty",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail="Query contained no searchable tokens after Lucene sanitization.",
            )

        url = f"{self.base_url}/drug/shortages.json"
        params = {
            "search": search_expr,
            "limit": min(max(actor_input.limit * 2, 25), 100),
        }

        try:
            resp = await request_with_retry(client, "GET", url, params=params)
        except httpx.TimeoutException as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="degraded",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail=f"shortages timeout ({exc})",
            )
        except httpx.HTTPError as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail=f"shortages HTTP error ({exc})",
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        if resp.status_code == 404:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="empty",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=None,
            )

        if resp.status_code == 403:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="degraded",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail="shortages HTTP 403 Forbidden",
            )

        if resp.status_code >= 400:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=f"shortages HTTP {resp.status_code}",
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=f"shortages invalid JSON ({exc})",
            )

        if isinstance(payload, dict) and "error" in payload:
            err_code = str(payload["error"].get("code", ""))
            if err_code.upper() == "NOT_FOUND":
                return [], SourceDiagnostic(
                    source=self.source_label,
                    status="empty",
                    latency_ms=latency_ms,
                    records_fetched=0,
                    error_detail=None,
                )
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=f"shortages API error {payload['error']}",
            )

        results = payload.get("results", []) if isinstance(payload, dict) else []
        deduped: dict[str, DrugIntelligenceRecord] = {}
        target_status = actor_input.shortage_status

        for raw_item in results:
            if not isinstance(raw_item, dict):
                continue
            rec = _parse_shortage_record(raw_item)
            if rec is None:
                continue
            if target_status != "all":
                if (rec.shortage_status or "").lower() != target_status.lower():
                    continue
            deduped.setdefault(rec.uid, rec)

        records = list(deduped.values())
        return records, SourceDiagnostic(
            source=self.source_label,
            status="ok" if records else "empty",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=len(records),
            error_detail=None,
        )
