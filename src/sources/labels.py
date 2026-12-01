"""openFDA Drug Labeling (SPL) API connector (`https://api.fda.gov/drug/label.json`)."""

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
    join_and_truncate,
    parse_date_to_iso,
    request_with_retry,
    sanitize_lucene_term,
    truncate_cleanly,
)

OPENFDA_DEFAULT_BASE_URL = "https://api.fda.gov"
DAILYMED_SETID_URL_PREFIX = "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="


def build_labels_search_query(drug_query: str) -> str:
    """Construct a properly escaped openFDA Lucene `search` query for drug labeling."""
    term = sanitize_lucene_term(drug_query)
    if not term:
        return ""

    quoted = f'"{term}"'
    return (
        f"(openfda.brand_name:{quoted} OR "
        f"openfda.generic_name:{quoted} OR "
        f"openfda.substance_name:{quoted})"
    )


def _parse_label_record(item: dict[str, Any]) -> Optional[DrugIntelligenceRecord]:
    openfda = item.get("openfda") if isinstance(item.get("openfda"), dict) else {}

    brand_names = dedupe_str_list(openfda.get("brand_name"))
    generic_list = dedupe_str_list(openfda.get("generic_name"))
    substance_list = dedupe_str_list(openfda.get("substance_name"))

    generic_name = (
        (generic_list[0] if generic_list else "")
        or (substance_list[0] if substance_list else "")
        or (brand_names[0] if brand_names else "")
    )
    if not generic_name:
        return None

    manufacturer_list = dedupe_str_list(openfda.get("manufacturer_name"))
    manufacturer = manufacturer_list[0] if manufacturer_list else "Unknown"

    boxed_warning = join_and_truncate(
        item.get("boxed_warning"),
        max_chars=MAX_LABEL_TEXT_CHARS,
    )
    indications = join_and_truncate(
        item.get("indications_and_usage"),
        max_chars=MAX_LABEL_TEXT_CHARS,
    )
    warnings = join_and_truncate(
        item.get("warnings") or item.get("warnings_and_cautions"),
        max_chars=MAX_LABEL_TEXT_CHARS,
    )

    therapeutic_category = dedupe_str_list(
        openfda.get("pharm_class_epc") or openfda.get("pharm_class_moa")
    )

    routes = dedupe_str_list(openfda.get("route"))
    dosage_form = (
        routes[0]
        if routes
        else join_and_truncate(item.get("dosage_forms_and_strengths"), max_chars=120)
    )

    updated_date = parse_date_to_iso(item.get("effective_time"))

    summary_parts: list[str] = []
    if boxed_warning:
        summary_parts.append(f"[BOXED WARNING] {truncate_cleanly(boxed_warning, 240)}")
    if indications:
        summary_parts.append(f"Indications: {truncate_cleanly(indications, 240)}")
    elif warnings:
        summary_parts.append(f"Warnings: {truncate_cleanly(warnings, 240)}")

    summary = (
        truncate_cleanly(" | ".join(summary_parts), max_chars=MAX_LABEL_TEXT_CHARS)
        or f"FDA SPL drug label for {generic_name} ({manufacturer})."
    )

    set_id = str(item.get("set_id") or "").strip()
    spl_id = str(item.get("id") or "").strip()
    identifier = (
        set_id
        or spl_id
        or f"{generic_name}|{manufacturer}|{','.join(brand_names)}"
    )

    source_url = (
        f"{DAILYMED_SETID_URL_PREFIX}{set_id}"
        if set_id
        else "https://labels.fda.gov/"
    )

    raw_metadata: dict[str, Any] = {
        "set_id": set_id or None,
        "spl_id": spl_id or None,
        "application_number": dedupe_str_list(openfda.get("application_number")) or None,
        "product_type": dedupe_str_list(openfda.get("product_type")) or None,
        "route": routes or None,
        "has_boxed_warning": bool(boxed_warning),
    }
    raw_metadata = {k: v for k, v in raw_metadata.items() if v not in (None, "", [])}

    return DrugIntelligenceRecord(
        uid=make_uid("LABEL", identifier),
        record_type="LABEL",
        generic_name=generic_name,
        brand_names=brand_names,
        manufacturer=manufacturer,
        shortage_status=None,
        therapeutic_category=therapeutic_category,
        dosage_form=dosage_form,
        boxed_warning=boxed_warning,
        indications_and_usage=indications,
        warnings=warnings,
        summary=summary,
        updated_date=updated_date,
        source_url=source_url,
        raw_metadata=raw_metadata,
    )


class OpenFDALabelsSource(BaseDrugSource):
    """Async openFDA Drug Labeling (SPL) API connector."""

    source_key = "labels"
    source_label = "FDA_LABELS"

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

        search_expr = build_labels_search_query(actor_input.drug_query)
        if not search_expr:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="empty",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail="Query contained no searchable tokens after Lucene sanitization.",
            )

        url = f"{self.base_url}/drug/label.json"
        params = {
            "search": search_expr,
            "limit": min(max(actor_input.limit * 2, 20), 50),
            "sort": "effective_time:desc",
        }

        try:
            resp = await request_with_retry(client, "GET", url, params=params)
        except httpx.TimeoutException as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="degraded",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail=f"labels timeout ({exc})",
            )
        except httpx.HTTPError as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                records_fetched=0,
                error_detail=f"labels HTTP error ({exc})",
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
                error_detail="labels HTTP 403 Forbidden",
            )

        if resp.status_code >= 400:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=f"labels HTTP {resp.status_code}",
            )

        try:
            payload = resp.json()
        except ValueError as exc:
            return [], SourceDiagnostic(
                source=self.source_label,
                status="error",
                latency_ms=latency_ms,
                records_fetched=0,
                error_detail=f"labels invalid JSON ({exc})",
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
                error_detail=f"labels API error {payload['error']}",
            )

        results = payload.get("results", []) if isinstance(payload, dict) else []
        deduped: dict[str, DrugIntelligenceRecord] = {}
        for raw_item in results:
            if not isinstance(raw_item, dict):
                continue
            rec = _parse_label_record(raw_item)
            if rec is not None:
                deduped.setdefault(rec.uid, rec)

        records = list(deduped.values())
        return records, SourceDiagnostic(
            source=self.source_label,
            status="ok" if records else "empty",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=len(records),
            error_detail=None,
        )
