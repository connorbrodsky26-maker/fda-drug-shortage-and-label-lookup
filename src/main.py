"""Apify Actor orchestrator and Pay-Per-Event (PPE) engine for fda-drug-shortage-and-label-lookup."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from apify import Actor
from pydantic import ValidationError

# Support direct invocation (`python src/main.py`) in addition to `python -m src`
if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.models import ActorInput, DrugIntelligenceRecord, RunSummary, SourceDiagnostic
from src.scoring import deduplicate_and_rank
from src.sources.labels import OpenFDALabelsSource
from src.sources.shortages import OpenFDAShortagesSource
from src.utils import create_http_client

logger = logging.getLogger(__name__)

PPE_EVENT_NAME = "drug-record"
PER_SOURCE_BUDGET_SECONDS = 3.6


def _build_connectors(actor_input: ActorInput) -> list[tuple[str, Any]]:
    """Instantiate enabled openFDA connectors according to `actor_input.mode`."""
    connectors: list[tuple[str, Any]] = []
    if actor_input.mode in {"both", "shortages_only"}:
        connectors.append(("FDA_SHORTAGES", OpenFDAShortagesSource()))
    if actor_input.mode in {"both", "labels_only"}:
        connectors.append(("FDA_LABELS", OpenFDALabelsSource()))
    return connectors


async def _run_connector_with_budget(
    source_label: str,
    connector: Any,
    actor_input: ActorInput,
    client: httpx.AsyncClient,
    *,
    timeout_seconds: float = PER_SOURCE_BUDGET_SECONDS,
) -> tuple[list[DrugIntelligenceRecord], SourceDiagnostic]:
    started = time.perf_counter()
    try:
        return await asyncio.wait_for(
            connector.fetch(actor_input, client),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        return [], SourceDiagnostic(
            source=source_label,
            status="degraded",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=0,
            error_detail=f"{source_label} exceeded {timeout_seconds:.1f}s latency budget.",
        )
    except Exception as exc:  # noqa: BLE001
        return [], SourceDiagnostic(
            source=source_label,
            status="error",
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            records_fetched=0,
            error_detail=f"{source_label} unexpected error: {exc}",
        )


async def execute_drug_lookup(
    actor_input: ActorInput,
    *,
    client: Optional[httpx.AsyncClient] = None,
    per_source_timeout: float = PER_SOURCE_BUDGET_SECONDS,
) -> tuple[list[DrugIntelligenceRecord], list[SourceDiagnostic], int]:
    """Run enabled openFDA drug connectors concurrently, then deduplicate and rank results.

    Returns `(ranked_records, diagnostics, total_candidates_before_ranking)`.
    """
    connectors = _build_connectors(actor_input)
    owns_client = client is None
    http_client = client or create_http_client(timeout=min(3.5, per_source_timeout))

    try:
        raw_results = await asyncio.gather(
            *[
                _run_connector_with_budget(
                    source_label,
                    connector,
                    actor_input,
                    http_client,
                    timeout_seconds=per_source_timeout,
                )
                for source_label, connector in connectors
            ],
            return_exceptions=True,
        )
    finally:
        if owns_client:
            await http_client.aclose()

    all_records: list[DrugIntelligenceRecord] = []
    diagnostics: list[SourceDiagnostic] = []

    for (source_label, _), result in zip(connectors, raw_results):
        if isinstance(result, BaseException):
            diagnostics.append(
                SourceDiagnostic(
                    source=source_label,
                    status="error",
                    latency_ms=0.0,
                    records_fetched=0,
                    error_detail=str(result),
                )
            )
            continue
        recs, diag = result
        all_records.extend(recs)
        diagnostics.append(diag)

    ranked = deduplicate_and_rank(
        all_records,
        query=actor_input.drug_query,
        limit=actor_input.limit,
        mode=actor_input.mode,
    )
    return ranked, diagnostics, len(all_records)


def _parse_max_paid_dataset_items() -> Optional[int]:
    raw = os.environ.get("ACTOR_MAX_PAID_DATASET_ITEMS")
    if raw is None or not str(raw).strip():
        return None
    try:
        parsed = int(str(raw).strip())
        return max(0, parsed)
    except ValueError:
        return None


async def main() -> None:
    """Apify Actor main entry point."""
    started = time.perf_counter()

    async with Actor:
        raw_input = await Actor.get_input() or {}

        try:
            actor_input = ActorInput.model_validate(raw_input)
        except ValidationError as exc:
            message = f"Invalid Actor input: {exc.errors()[0].get('msg', str(exc))}"
            Actor.log.error(message)
            await Actor.fail(status_message=message)
            return

        ranked_records, diagnostics, total_candidates = await execute_drug_lookup(actor_input)

        warnings: list[str] = [
            f"{d.source} ({d.status}): {d.error_detail}"
            for d in diagnostics
            if d.status in {"degraded", "error"} and d.error_detail
        ]

        charging_manager = Actor.get_charging_manager()
        is_ppe = charging_manager.get_pricing_info().is_pay_per_event
        max_paid_items = _parse_max_paid_dataset_items()

        records_returned = 0
        records_charged = 0
        charge_limit_reached = False

        for record in ranked_records:
            if max_paid_items is not None and records_returned >= max_paid_items:
                charge_limit_reached = True
                Actor.log.info(
                    "Reached ACTOR_MAX_PAID_DATASET_ITEMS cap (%d); halting dataset push.",
                    max_paid_items,
                )
                break

            charge_result = await Actor.push_data(
                record.model_dump(),
                charged_event_name=PPE_EVENT_NAME,
            )

            if is_ppe:
                if charge_result.charged_count > 0:
                    records_returned += charge_result.charged_count
                    records_charged += charge_result.charged_count
                if charge_result.event_charge_limit_reached:
                    charge_limit_reached = True
                    Actor.log.info(
                        "Pay-Per-Event charge limit reached after %d charged records; halting.",
                        records_charged,
                    )
                    break
            else:
                records_returned += 1

            if max_paid_items is not None and records_returned >= max_paid_items:
                charge_limit_reached = True
                break

        total_latency_ms = round((time.perf_counter() - started) * 1000, 2)
        dataset_last_updated = {d.source: d.dataset_last_updated for d in diagnostics}
        summary = RunSummary(
            drug_query=actor_input.drug_query,
            mode=actor_input.mode,
            shortage_status=actor_input.shortage_status,
            total_candidates=total_candidates,
            records_returned=records_returned,
            records_charged=records_charged,
            charge_limit_reached=charge_limit_reached,
            total_latency_ms=total_latency_ms,
            dataset_last_updated=dataset_last_updated,
            warnings=warnings,
            diagnostics=diagnostics,
        )
        await Actor.set_value("OUTPUT", summary.model_dump())

        Actor.log.info(
            "fda-drug-shortage-and-label-lookup complete: returned=%d charged=%d candidates=%d latency_ms=%.1f",
            records_returned,
            records_charged,
            total_candidates,
            total_latency_ms,
        )


if __name__ == "__main__":
    asyncio.run(main())
