"""openFDA Drug Shortages API connector (`https://api.fda.gov/drug/shortages.json`)."""

from __future__ import annotations

import os
import time
from typing import Any, Optional
from urllib.parse import quote_plus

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
FDA_SHORTAGES_DETAIL_URL = (
    "https://www.accessdata.fda.gov/scripts/drugshortages/dsp_ActiveIngredientDetails.cfm"
)
DAILYMED_SETID_URL_PREFIX = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="

_FDA_STATUS_PARAM_MAP: dict[str, str] = {
    "current": "c",
    "resolved": "r",
    "to be discontinued": "d",
    "discontinued": "d",
}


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


def build_fda_shortage_url(generic_name: str, shortage_status: Optional[str] = None) -> str:
    """Build a direct FDA Drug Shortages active-ingredient detail URL."""
    cleaned = (generic_name or "").strip()
    if not cleaned:
        return FDA_SHORTAGES_PORTAL_URL
    status_code = _FDA_STATUS_PARAM_MAP.get((shortage_status or "").strip().lower(), "c")
    return f"{FDA_SHORTAGES_DETAIL_URL}?AI={quote_plus(cleaned)}&st={status_code}"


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


def _extract_meta_last_updated(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    meta = payload.get("meta")
    if not isinstance(meta, dict):
        return None
    return parse_date_to_iso(meta.get("last_updated"))


async def _probe_dataset_last_updated(client: httpx.AsyncClient, url: str) -> Optional[str]:
    """Fetch openFDA `meta.last_updated` via a lightweight `?limit=1` probe for empty 404 runs."""
    try:
        resp = await request_with_retry(
            client,
            "GET",
            url,
            params={"limit": 1},
            timeout=1.0,
            max_retries=0,
        )
        if resp.status_code == 200:
            return _extract_meta_last_updated(resp.json())
    except (httpx.HTTPError, ValueError):
        return None
    return None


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
    routes = dedupe_str_list(openfda.get("route"))

    updated_date = parse_date_to_iso(item.get("update_date")) or parse_date_to_iso(
        item.get("initial_posting_date")
    )

    presentation = str(item.get("presentation") or "").strip() or None
    availability = str(item.get("availability") or "").strip() or None

    summary_parts: list[str] = []
    if status:
        summary_parts.append(f"Status: {status}")
    if availability:
        summary_parts.append(f"Availability: {availability}")
    if presentation:
        summary_parts.append(f"Presentation: {presentation}")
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

    spl_set_id_list = openfda.get("spl_set_id")
    spl_set_id = (
        str(spl_set_id_list[0]).strip()
        if isinstance(spl_set_id_list, list) and spl_set_id_list and spl_set_id_list[0]
        else None
    )
    dailymed_url = f"{DAILYMED_SETID_URL_PREFIX}{spl_set_id}" if spl_set_id else None

    raw_metadata: dict[str, Any] = {
        "package_ndc": package_ndc or None,
        "package_ndcs": [package_ndc] if package_ndc else None,
        "presentation": presentation,
        "presentations": [presentation] if presentation else None,
        "presentation_count": 1,
        "availability": availability,
        "update_type": item.get("update_type"),
        "initial_posting_date": parse_date_to_iso(item.get("initial_posting_date")),
        "shortage_reason": item.get("shortage_reason"),
        "related_info": item.get("related_info"),
        "contact_info": item.get("contact_info"),
        "route": routes or None,
        "spl_set_id": spl_set_id,
        "dailymed_url": dailymed_url,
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
        route=routes,
        boxed_warning=None,
        indications_and_usage=None,
        warnings=None,
        summary=summary,
        updated_date=updated_date,
        source_url=build_fda_shortage_url(generic_name, status),
        raw_metadata=raw_metadata,
    )


def group_shortage_records_by_manufacturer(
    records: list[DrugIntelligenceRecord],
) -> list[DrugIntelligenceRecord]:
    """Consolidate identical `(generic_name, manufacturer, dosage_form, shortage_status, availability)` records."""
    buckets: dict[tuple[str, str, str, str, str], list[DrugIntelligenceRecord]] = {}
    for rec in records:
        avail = str(rec.raw_metadata.get("availability") or "").strip().lower()
        key = (
            rec.generic_name.strip().lower(),
            rec.manufacturer.strip().lower(),
            (rec.dosage_form or "").strip().lower(),
            (rec.shortage_status or "").strip().lower(),
            avail,
        )
        buckets.setdefault(key, []).append(rec)

    consolidated: list[DrugIntelligenceRecord] = []
    for key, group in buckets.items():
        if len(group) == 1:
            consolidated.append(group[0])
            continue

        # Prefer the newest updated_date record as the base template
        ordered = sorted(group, key=lambda r: (r.updated_date or "", r.uid), reverse=True)
        primary = ordered[0]

        all_brands = dedupe_str_list([b for r in ordered for b in r.brand_names])
        all_categories = dedupe_str_list([c for r in ordered for c in r.therapeutic_category])
        all_routes = dedupe_str_list([rt for r in ordered for rt in r.route])

        package_ndcs = dedupe_str_list(
            [
                ndc
                for r in ordered
                for ndc in (
                    r.raw_metadata.get("package_ndcs")
                    or ([r.raw_metadata["package_ndc"]] if r.raw_metadata.get("package_ndc") else [])
                )
            ]
        )
        presentations = dedupe_str_list(
            [
                pres
                for r in ordered
                for pres in (
                    r.raw_metadata.get("presentations")
                    or ([r.raw_metadata["presentation"]] if r.raw_metadata.get("presentation") else [])
                )
            ]
        )
        count = max(len(presentations), len(package_ndcs), len(ordered))

        merged_meta = dict(primary.raw_metadata)
        if package_ndcs:
            merged_meta["package_ndcs"] = package_ndcs
            merged_meta["package_ndc"] = package_ndcs[0]
        if presentations:
            merged_meta["presentations"] = presentations
            merged_meta["presentation"] = presentations[0]
        merged_meta["presentation_count"] = count
        if all_routes:
            merged_meta["route"] = all_routes
        if "dailymed_url" not in merged_meta:
            for r in ordered:
                if r.raw_metadata.get("dailymed_url"):
                    merged_meta["dailymed_url"] = r.raw_metadata["dailymed_url"]
                    merged_meta["spl_set_id"] = r.raw_metadata.get("spl_set_id")
                    break

        summary_parts: list[str] = []
        if primary.shortage_status:
            summary_parts.append(f"Status: {primary.shortage_status}")
        if merged_meta.get("availability"):
            summary_parts.append(f"Availability: {merged_meta['availability']}")
        if presentations:
            extra = count - 1
            suffix = f" (+{extra} more presentations)" if extra > 0 else ""
            summary_parts.append(f"Presentations ({count}): {presentations[0]}{suffix}")
        elif package_ndcs:
            summary_parts.append(f"NDCs ({len(package_ndcs)}): {', '.join(package_ndcs[:3])}")
        if merged_meta.get("shortage_reason"):
            summary_parts.append(f"Reason: {merged_meta['shortage_reason']}")
        if merged_meta.get("related_info"):
            summary_parts.append(f"Notes: {merged_meta['related_info']}")

        summary = (
            truncate_cleanly(" | ".join(summary_parts), max_chars=MAX_LABEL_TEXT_CHARS)
            or primary.summary
        )

        group_uid = make_uid("SHORTAGE", "GROUP|" + "|".join(key))
        consolidated.append(
            primary.model_copy(
                update={
                    "uid": group_uid,
                    "brand_names": all_brands,
                    "therapeutic_category": all_categories,
                    "route": all_routes,
                    "summary": summary,
                    "raw_metadata": merged_meta,
                }
            )
        )

    return consolidated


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
            "limit": min(max(actor_input.limit * 4, 40), 100),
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

        if resp.status_code == 404:
            last_updated = await _probe_dataset_last_updated(client, url)
            return [], SourceDiagnostic(
                source=self.source_label,
                status="empty",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                dataset_last_updated=last_updated,
                error_detail=None,
            )

        latency_ms = round((time.perf_counter() - started) * 1000, 2)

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

        dataset_last_updated = _extract_meta_last_updated(payload)

        if isinstance(payload, dict) and "error" in payload:
            err_code = str(payload["error"].get("code", ""))
            if err_code.upper() == "NOT_FOUND":
                if not dataset_last_updated:
                    dataset_last_updated = await _probe_dataset_last_updated(client, url)
                return [], SourceDiagnostic(
                    source=self.source_label,
                    status="empty",
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    records_fetched=0,
                    dataset_last_updated=dataset_last_updated,
                    error_detail=None,
                )
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                dataset_last_updated=dataset_last_updated,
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
        if actor_input.group_by_manufacturer and records:
            records = group_shortage_records_by_manufacturer(records)

        return records, SourceDiagnostic(
            source=self.source_label,
            status="ok" if records else "empty",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=len(records),
            dataset_last_updated=dataset_last_updated,
            error_detail=None,
        )
