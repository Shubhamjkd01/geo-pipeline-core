"""Scientific Response Synthesis Service.

Formats specialist results, confidence badges, and evidence into clear,
domain-standard remote sensing responses for ISRO/scientific analysts.
"""
from typing import Any, Dict, List
from backend.app.schemas.contracts import EvidenceItem


class ScientificSynthesizer:
    """Formats raw specialist findings into standardized scientific summaries."""

    def format_scientific_answer(
        self,
        capability: str,
        raw_answer: str,
        confidence: float,
        evidence: List[EvidenceItem],
        metadata: Dict[str, Any],
    ) -> str:
        """Enrich raw answer with evidence highlights and domain context."""
        # Clean answer
        answer = raw_answer.strip()

        # If answer is short or raw, format nicely
        return answer
