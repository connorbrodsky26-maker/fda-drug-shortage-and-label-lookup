"""Strict Pydantic v2 data models and validators for fda-drug-shortage-and-label-lookup."""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

QueryMode = Literal["both", "shortages_only", "labels_only"]
ShortageStatusFilter = Literal["all", "Current", "Resolved"]
RecordType = Literal["SHORTAGE", "LABEL"]
DiagnosticStatus = Literal["ok", "empty", "degraded", "error"]

ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_SHORTAGE_STATUS_CANONICAL: dict[str, ShortageStatusFilter] = {
    "all": "all",
    "current": "Current",
    "resolved": "Resolved",
}


def make_uid(record_type: str, identifier: str) -> str:
    """Return a deterministic 16-character SHA-256 hex digest for deduplication."""
    raw = f"{record_type.strip().upper()}:{identifier.strip().upper()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ActorInput(BaseModel):
    """Validated flat input schema for the fda-drug-shortage-and-label-lookup Apify Actor."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    drug_query: str = Field(
        ...,
        min_length=1,
        description=(
            "Brand name, generic drug name, or active ingredient "
            '(e.g., "amoxicillin", "Adderall", "albuterol", "semaglutide").'
        ),
    )
    mode: QueryMode = Field(
        default="both",
        description="Which openFDA drug datasets to query concurrently.",
    )
    shortage_status: ShortageStatusFilter = Field(
        default="all",
        description="Filter drug shortage records by availability status.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum normalized records to return and bill.",
    )
    group_by_manufacturer: bool = Field(
        default=True,
        description=(
            "Group identical (generic_name, manufacturer, dosage_form, shortage_status, availability) "
            "shortage NDC presentations into one consolidated record."
        ),
    )

    @field_validator("drug_query", mode="before")
    @classmethod
    def _validate_drug_query(cls, value: Any) -> str:
        if value is None:
            raise ValueError("drug_query is required and must be a non-empty string.")
        cleaned = str(value).strip()
        if not cleaned:
            raise ValueError("drug_query must not be blank.")
        return cleaned

    @field_validator("mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            return "both"
        return str(value).strip().lower()

    @field_validator("shortage_status", mode="before")
    @classmethod
    def _normalize_shortage_status(cls, value: Any) -> str:
        if value is None or (isinstance(value, str) and not value.strip()):
            return "all"
        lowered = str(value).strip().lower()
        return _SHORTAGE_STATUS_CANONICAL.get(lowered, str(value).strip())


class DrugIntelligenceRecord(BaseModel):
    """Unified openFDA Drug Shortage or Drug Labeling record."""

    model_config = ConfigDict(str_strip_whitespace=True)

    uid: str = Field(
        default="",
        description="Deterministic SHA-256 short hash of `{record_type}:{identifier}`.",
    )
    record_type: RecordType
    generic_name: str = Field(min_length=1)
    brand_names: list[str] = Field(default_factory=list)
    manufacturer: str = Field(default="Unknown")
    shortage_status: Optional[str] = Field(default=None)
    therapeutic_category: list[str] = Field(default_factory=list)
    dosage_form: Optional[str] = Field(default=None)
    route: list[str] = Field(default_factory=list)
    boxed_warning: Optional[str] = Field(default=None)
    indications_and_usage: Optional[str] = Field(default=None)
    warnings: Optional[str] = Field(default=None)
    summary: str = Field(min_length=1)
    updated_date: Optional[str] = Field(
        default=None,
        description="Normalized YYYY-MM-DD ISO date string.",
    )
    relevance_score: float = Field(default=0.0, ge=0.0, le=100.0)
    source_url: Optional[str] = Field(default=None)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("updated_date")
    @classmethod
    def _validate_updated_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None
        if not ISO_DATE_PATTERN.match(value):
            raise ValueError(f"updated_date must be YYYY-MM-DD, got: {value!r}")
        datetime.strptime(value, "%Y-%m-%d")
        return value

    @model_validator(mode="after")
    def _ensure_uid(self) -> DrugIntelligenceRecord:
        if not self.uid:
            fallback_id = (
                f"{self.generic_name}|{self.manufacturer}|"
                f"{self.dosage_form or ''}|{self.shortage_status or ''}"
            )
            self.uid = make_uid(self.record_type, fallback_id)
        return self


class SourceDiagnostic(BaseModel):
    """Per-endpoint execution telemetry and error/degradation diagnostics."""

    source: str
    status: DiagnosticStatus
    latency_ms: float = Field(default=0.0, ge=0.0)
    records_fetched: int = Field(default=0, ge=0)
    dataset_last_updated: Optional[str] = Field(
        default=None,
        description="openFDA meta.last_updated ISO date proving dataset freshness.",
    )
    error_detail: Optional[str] = None


class RunSummary(BaseModel):
    """Compact summary written to the Actor Key-Value Store under key 'OUTPUT'."""

    drug_query: str
    mode: QueryMode
    shortage_status: ShortageStatusFilter
    total_candidates: int = 0
    records_returned: int = 0
    records_charged: int = 0
    charge_limit_reached: bool = False
    total_latency_ms: float = 0.0
    dataset_last_updated: dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Per-source openFDA meta.last_updated freshness dates.",
    )
    warnings: list[str] = Field(default_factory=list)
    diagnostics: list[SourceDiagnostic] = Field(default_factory=list)
