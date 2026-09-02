"""Scientific Evidence Engine.

Collects, normalizes, deduplicates, and filters evidence items from specialist executions.
"""
from typing import List
from backend.app.schemas.contracts import EvidenceItem


class EvidenceEngine:
    """Processes and formats scientific evidence items."""

    def filter_and_rank_evidence(self, items: List[EvidenceItem], top_k: int = 10) -> List[EvidenceItem]:
        """Rank and return the most significant evidence items."""
        if not items:
            return []

        # Sort items with scores first (descending), then un-scored items
        scored = [it for it in items if it.score is not None]
        unscored = [it for it in items if it.score is None]

        scored.sort(key=lambda x: x.score or 0.0, reverse=True)
        combined = scored + unscored
        return combined[:top_k]
