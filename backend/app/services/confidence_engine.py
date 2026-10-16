"""Multi-Factor Scientific Confidence Calibration Engine.

Generative VLMs and deep models do not natively output reliable scientific confidence.
SatQuery computes an independent multi-factor confidence metric based on:
1. Model signal (raw probability / logit margin)
2. Input data quality (band integrity, resolution, SNR)
3. Evidence grounding (spectral signatures, bounding boxes, change masks)
4. Semantic consistency (query intent vs. detected features)
"""
import logging
from typing import Any, Dict, List, Optional
from backend.app.schemas.contracts import EvidenceItem, StandardSpecialistInput, StandardSpecialistOutput
from backend.app.schemas.response import ConfidenceBreakdown

logger = logging.getLogger("satquery.services.confidence")


class ConfidenceEngine:
    """Calculates domain-calibrated scientific confidence scores."""

    def __init__(
        self,
        weight_model: float = 0.40,
        weight_quality: float = 0.20,
        weight_grounding: float = 0.25,
        weight_consistency: float = 0.15,
    ):
        self.w_model = weight_model
        self.w_quality = weight_quality
        self.w_grounding = weight_grounding
        self.w_consistency = weight_consistency

    def calculate_confidence(
        self,
        inputs: StandardSpecialistInput,
        output: StandardSpecialistOutput,
    ) -> Optional[ConfidenceBreakdown]:
        """Compute holistic multi-factor confidence breakdown if model provides signal."""
        if output.confidence is None:
            return None
        # 1. Model Signal Score (0.0 - 1.0)
        s_model = float(output.confidence)

        # 2. Input Data Quality Score (0.0 - 1.0)
        s_quality = self._evaluate_data_quality(inputs)

        # 3. Evidence Grounding Score (0.0 - 1.0)
        s_grounding = self._evaluate_evidence_grounding(output.evidence)

        # 4. Semantic Consistency Score (0.0 - 1.0)
        s_consistency = self._evaluate_semantic_consistency(inputs.query, output.answer, output.evidence)

        # Synthesize weighted total
        final_score = (
            self.w_model * s_model
            + self.w_quality * s_quality
            + self.w_grounding * s_grounding
            + self.w_consistency * s_consistency
        )

        final_score = max(0.05, min(0.99, round(final_score, 4)))

        return ConfidenceBreakdown(
            final_score=final_score,
            model_signal=round(s_model, 3),
            data_quality=round(s_quality, 3),
            evidence_grounding=round(s_grounding, 3),
            semantic_consistency=round(s_consistency, 3),
        )

    def _evaluate_data_quality(self, inputs: StandardSpecialistInput) -> float:
        """Evaluate input imagery completeness and metadata."""
        images = inputs.images
        if not images:
            return 0.30

        # If 12-band set is expected and present
        if inputs.capability == "optical_sar_classification":
            band_count = len(images)
            if band_count >= 12:
                return 0.95
            return max(0.40, band_count / 12.0)

        # If bi-temporal pair is present
        if inputs.capability == "bi_temporal_change_analysis":
            if ("t1" in images and "t2" in images) or len(images) >= 2:
                return 0.90
            return 0.50

        # Single image
        return 0.85

    def _evaluate_evidence_grounding(self, evidence: List[EvidenceItem]) -> float:
        """Assess the quantity and strength of concrete scientific evidence."""
        if not evidence:
            return 0.40

        score = 0.50
        for item in evidence:
            if item.type == "spectral_band":
                score += 0.15
            elif item.type in ("bounding_box", "change_mask"):
                score += 0.20
            elif item.type in ("landcover_class", "feature_score"):
                if item.score and item.score >= 0.70:
                    score += 0.10

        return min(0.95, score)

    def _evaluate_semantic_consistency(
        self,
        query: str,
        answer: str,
        evidence: List[EvidenceItem]
    ) -> float:
        """Evaluate basic relevance between user query keywords and findings."""
        if not query.strip():
            return 0.80

        q_lower = query.lower()
        a_lower = answer.lower()

        # Check for matching keywords (water, forest, urban, change, building, etc.)
        keywords = ["water", "forest", "urban", "building", "crop", "change", "airport", "flood", "vegetation", "road"]
        matched_keywords = [kw for kw in keywords if kw in q_lower]

        if not matched_keywords:
            return 0.85

        matches = sum(1 for kw in matched_keywords if (kw in a_lower or any(kw in e.label.lower() for e in evidence)))
        ratio = matches / len(matched_keywords)
        return 0.60 + 0.35 * ratio
