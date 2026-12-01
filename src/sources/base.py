"""Base connector contract for openFDA drug intelligence sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from src.models import ActorInput, DrugIntelligenceRecord, SourceDiagnostic


class BaseDrugSource(ABC):
    """Abstract base class for openFDA drug data connectors."""

    source_key: str
    source_label: str

    @abstractmethod
    async def fetch(
        self,
        actor_input: ActorInput,
        client: httpx.AsyncClient,
    ) -> tuple[list[DrugIntelligenceRecord], SourceDiagnostic]:
        """Fetch and normalize drug records for the given ActorInput.

        Returns a tuple of (normalized_records, diagnostic).
        """
