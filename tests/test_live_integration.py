"""Live integration tests against real public openFDA drug APIs (`@pytest.mark.live`)."""

from __future__ import annotations

import time

import pytest

from src.main import execute_drug_lookup
from src.models import ActorInput

pytestmark = pytest.mark.live


async def test_live_amoxicillin_under_4s() -> None:
    """Verify live concurrent shortages + label lookup on 'amoxicillin' completes under 4.0s."""
    inp = ActorInput(
        drug_query="amoxicillin",
        mode="both",
        shortage_status="all",
        limit=10,
    )
    started = time.perf_counter()
    records, diagnostics, _ = await execute_drug_lookup(inp)
    elapsed = time.perf_counter() - started

    diag_map = {d.source: d for d in diagnostics}
    assert elapsed < 4.0, f"Live 'amoxicillin' lookup took {elapsed:.2f}s (> 4.0s): {diag_map}"
    assert len(records) >= 1, f"Expected live openFDA records for amoxicillin: {diag_map}"
    assert diag_map["FDA_SHORTAGES"].status in {"ok", "empty"}
    assert diag_map["FDA_LABELS"].status == "ok"


async def test_live_adderall_shortage_and_boxed_warning_under_4s() -> None:
    """Verify live lookup on 'Adderall' retrieves shortage & boxed-warning label under 4.0s."""
    inp = ActorInput(
        drug_query="Adderall",
        mode="both",
        shortage_status="all",
        limit=10,
    )
    started = time.perf_counter()
    records, diagnostics, _ = await execute_drug_lookup(inp)
    elapsed = time.perf_counter() - started

    diag_map = {d.source: d for d in diagnostics}
    assert elapsed < 4.0, f"Live 'Adderall' lookup took {elapsed:.2f}s (> 4.0s): {diag_map}"
    assert len(records) >= 1, f"Expected live openFDA records for Adderall: {diag_map}"
    assert any(r.boxed_warning for r in records if r.record_type == "LABEL")
