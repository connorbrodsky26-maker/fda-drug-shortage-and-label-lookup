"""openFDA Drug Labeling (SPL) API connector (`https://api.fda.gov/drug/label.json`)."""

from __future__ import annotations

import os
import re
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

_DFS_HEADING_RE = re.compile(
    r"^\s*(?:\d+\s*)?DOSAGE\s+FORMS\s+AND\s+STRENGTHS\s*[:\-–—]?\s*",
    re.IGNORECASE,
)

_CANONICAL_DOSAGE_FORMS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bextended[- ]release\s+capsules?\b", re.I), "Extended-Release Capsule"),
    (re.compile(r"\bdelayed[- ]release\s+capsules?\b", re.I), "Delayed-Release Capsule"),
    (re.compile(r"\bextended[- ]release\s+tablets?\b", re.I), "Extended-Release Tablet"),
    (re.compile(r"\bdelayed[- ]release\s+tablets?\b", re.I), "Delayed-Release Tablet"),
    (re.compile(r"\bchewable\s+tablets?\b", re.I), "Chewable Tablet"),
    (re.compile(r"\borally\s+disintegrating\s+tablets?\b", re.I), "Orally Disintegrating Tablet"),
    (re.compile(r"\bfilm[- ]coated\s+tablets?\b", re.I), "Film-Coated Tablet"),
    (re.compile(r"\b(?:powder\s+)?for\s+oral\s+suspension\b|\boral\s+suspension\b", re.I), "Oral Suspension"),
    (re.compile(r"\bpowder,?\s*for\s+suspension\b", re.I), "Powder, For Suspension"),
    (re.compile(r"\boral\s+solution\b", re.I), "Oral Solution"),
    (re.compile(r"\binhalation\s+aerosol\b", re.I), "Inhalation Aerosol"),
    (re.compile(r"\binhalation\s+solution\b", re.I), "Inhalation Solution"),
    (re.compile(r"\binhalation\s+powder\b", re.I), "Inhalation Powder"),
    (re.compile(r"\bophthalmic\s+solution\b", re.I), "Ophthalmic Solution"),
    (re.compile(r"\btopical\s+cream\b", re.I), "Topical Cream"),
    (re.compile(r"\btopical\s+gel\b", re.I), "Topical Gel"),
    (re.compile(r"\btopical\s+ointment\b", re.I), "Topical Ointment"),
    (re.compile(r"\btransdermal\s+(?:system|patch)\b", re.I), "Transdermal Patch"),
    (re.compile(r"\binjectable\s+suspension\b|\binjection\b|\binjectable\b", re.I), "Injection"),
    (re.compile(r"\bcapsules?\b", re.I), "Capsule"),
    (re.compile(r"\btablets?\b", re.I), "Tablet"),
    (re.compile(r"\bsuspension\b", re.I), "Suspension"),
    (re.compile(r"\bsolution\b", re.I), "Solution"),
    (re.compile(r"\bsyrup\b", re.I), "Syrup"),
    (re.compile(r"\bcream\b", re.I), "Cream"),
    (re.compile(r"\bointment\b", re.I), "Ointment"),
    (re.compile(r"\bgel\b", re.I), "Gel"),
    (re.compile(r"\bspray\b", re.I), "Spray"),
    (re.compile(r"\bpowder\b", re.I), "Powder"),
    (re.compile(r"\bsuppositor(?:y|ies)\b", re.I), "Suppository"),
    (re.compile(r"\blozenges?\b", re.I), "Lozenge"),
    (re.compile(r"\bdrops\b", re.I), "Drops"),
)

_REPACKAGER_KEYWORDS: tuple[str, ...] = (
    "remedyrepack",
    "a-s medication solutions",
    "redpharm",
    "bryant ranch prepack",
    "proficient rx",
    "pd-rx",
    "direct_rx",
    "direct rx",
    "nucare pharmaceuticals",
    "preferred pharmaceuticals",
    "unit dose services",
    "lake erie medical",
    "quality care products",
    "american health packaging",
    "northwind pharmaceuticals",
    "avkare",
    "aphena pharma",
    "medvantx",
    "aidarex",
    "rebel distributors",
    "physicians total care",
    "golden state medical supply",
    "mckesson packaging",
    "cardinal health",
    "clinical solutions wholesale",
    "dispensing solutions",
    "stat rx",
    "repack",
    "relabel",
    "prepack",
)

_REPACK_TEXT_RE = re.compile(r"\b(?:repackaged|relabeled|re-packaged|re-labeled)\s+by\b", re.I)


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


def _match_canonical_dosage_form(text: str) -> Optional[str]:
    for pattern, canonical in _CANONICAL_DOSAGE_FORMS:
        if pattern.search(text):
            return canonical
    return None


def extract_dosage_form_from_label(item: dict[str, Any]) -> Optional[str]:
    """Extract pharmaceutical dosage form from SPL label text without substituting `openfda.route`."""
    dfs_raw = join_and_truncate(item.get("dosage_forms_and_strengths"), max_chars=400)
    if dfs_raw:
        cleaned = _DFS_HEADING_RE.sub("", dfs_raw).strip()
        canonical = _match_canonical_dosage_form(cleaned)
        if canonical:
            return canonical
        return truncate_cleanly(cleaned, max_chars=80)

    # Secondary fallback: look for canonical dosage form keywords in SPL description / how_supplied
    for field_name in ("how_supplied", "description", "spl_product_data_elements"):
        text = join_and_truncate(item.get(field_name), max_chars=400)
        if text:
            canonical = _match_canonical_dosage_form(text)
            if canonical:
                return canonical

    return None


def is_repackager_label(
    manufacturer: str,
    openfda: dict[str, Any],
    item: dict[str, Any],
) -> bool:
    """Detect third-party repackagers/relabelers vs primary NDA/ANDA manufacturers."""
    mfr_lower = (manufacturer or "").strip().lower()
    if any(keyword in mfr_lower for keyword in _REPACKAGER_KEYWORDS):
        return True

    product_types = [pt.lower() for pt in dedupe_str_list(openfda.get("product_type"))]
    if any("bulk ingredient" in pt or "further processing" in pt for pt in product_types):
        return True

    for field_name in ("package_label_principal_display_panel", "how_supplied"):
        snippet = join_and_truncate(item.get(field_name), max_chars=600)
        if snippet and _REPACK_TEXT_RE.search(snippet):
            return True

    return False


def is_primary_innovator_label(openfda: dict[str, Any], repackager: bool) -> bool:
    """Return True for primary NDA/BLA innovator labels (excluding repackagers)."""
    if repackager:
        return False
    app_nums = dedupe_str_list(openfda.get("application_number"))
    return any(app.upper().startswith(("NDA", "BLA")) for app in app_nums)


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
    dosage_form = extract_dosage_form_from_label(item)

    repackager = is_repackager_label(manufacturer, openfda, item)
    innovator = is_primary_innovator_label(openfda, repackager)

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
        "is_innovator": innovator,
        "is_repackager": repackager,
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
        route=routes,
        boxed_warning=boxed_warning,
        indications_and_usage=indications,
        warnings=warnings,
        summary=summary,
        updated_date=updated_date,
        source_url=source_url,
        raw_metadata=raw_metadata,
    )


def _label_richness_key(rec: DrugIntelligenceRecord) -> tuple[int, int, str, int]:
    return (
        1 if rec.boxed_warning else 0,
        1 if rec.raw_metadata.get("is_innovator") else 0,
        rec.updated_date or "",
        len(rec.indications_and_usage or "") + len(rec.warnings or ""),
    )


def deduplicate_label_records(
    records: list[DrugIntelligenceRecord],
) -> list[DrugIntelligenceRecord]:
    """Deduplicate near-identical labels by `(manufacturer, generic_name, dosage_form)`."""
    by_signature: dict[tuple[str, str, str, bool], DrugIntelligenceRecord] = {}
    for rec in records:
        sig = (
            rec.manufacturer.strip().lower(),
            rec.generic_name.strip().lower(),
            (rec.dosage_form or "").strip().lower(),
            bool(rec.boxed_warning),
        )
        existing = by_signature.get(sig)
        if existing is None or _label_richness_key(rec) > _label_richness_key(existing):
            by_signature[sig] = rec
    return list(by_signature.values())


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
            "limit": min(max(actor_input.limit * 3, 30), 60),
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
                error_detail=f"labels API error {payload['error']}",
            )

        results = payload.get("results", []) if isinstance(payload, dict) else []
        deduped_by_uid: dict[str, DrugIntelligenceRecord] = {}
        for raw_item in results:
            if not isinstance(raw_item, dict):
                continue
            rec = _parse_label_record(raw_item)
            if rec is not None:
                deduped_by_uid.setdefault(rec.uid, rec)

        records = deduplicate_label_records(list(deduped_by_uid.values()))
        return records, SourceDiagnostic(
            source=self.source_label,
            status="ok" if records else "empty",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=len(records),
            dataset_last_updated=dataset_last_updated,
            error_detail=None,
        )
