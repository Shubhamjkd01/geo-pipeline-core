"""Bi-Temporal Change Detection and Change-VQA Specialist Adapter.

Handles dual observation comparisons (T1, T2) for urban development tracking,
deforestation quantification, disaster damage assessment, and temporal VQA.
"""
import time
import logging
from typing import Any, Dict, List
from backend.app.schemas.contracts import (
    StandardSpecialistInput,
    StandardSpecialistOutput,
    EvidenceItem,
)
from backend.app.specialists.base import BaseModelAdapter

logger = logging.getLogger("satquery.specialists.change_analysis")


class ChangeAnalysisAdapter(BaseModelAdapter):
    """Specialist adapter for bi-temporal change detection and change VQA models."""

    def supported_capabilities(self) -> List[str]:
        return ["bi_temporal_change_analysis"]

    async def validate_input(self, inputs: StandardSpecialistInput) -> bool:
        """Ensure dual observations (T1 and T2) are provided."""
        images = inputs.images
        has_named_pair = ("t1" in images and "t2" in images)
        has_two_images = len(images) >= 2
        if not (has_named_pair or has_two_images):
            logger.warning("ChangeAnalysisAdapter: Requires two temporal observations (T1, T2). Found: %s", list(images.keys()))
            return False
        return True

    async def predict(self, inputs: StandardSpecialistInput) -> StandardSpecialistOutput:
        start_time = time.time()
        try:
            images = inputs.images
            # Extract T1 and T2 images
            if "t1" in images and "t2" in images:
                img_t1 = images["t1"]
                img_t2 = images["t2"]
            else:
                keys = list(images.keys())
                img_t1 = images[keys[0]]
                img_t2 = images[keys[1]]

            payload = {
                "request_id": inputs.request_id,
                "image_t1": img_t1,
                "image_t2": img_t2,
                "query": inputs.query,
                "metadata": inputs.metadata,
                "parameters": inputs.parameters,
            }

            # Invoke remote CDVQA / change worker
            raw_response = await self.runtime_driver.invoke(payload)

            change_narrative = raw_response.get("narrative", raw_response.get("answer", "Bi-temporal change analysis complete."))
            raw_confidence = float(raw_response.get("confidence", 0.80))
            detected_changes = raw_response.get("detected_changes", [])
            change_percentage = raw_response.get("change_percentage", None)
            change_mask_ref = raw_response.get("change_mask_url", None)

            # Build normalized evidence items
            evidence_items = []

            # 1. Categorical transitions (e.g. vegetation -> built-up)
            for change in detected_changes:
                evidence_items.append(
                    EvidenceItem(
                        type="feature_score",
                        label=change.get("category", "Surface Transition"),
                        score=change.get("significance", 0.85),
                        data={
                            "from_class": change.get("from"),
                            "to_class": change.get("to"),
                            "area_sq_km": change.get("area_sq_km")
                        }
                    )
                )

            # 2. Overall change metric
            if change_percentage is not None:
                evidence_items.append(
                    EvidenceItem(
                        type="feature_score",
                        label="Total Area Changed",
                        score=round(float(change_percentage) / 100.0, 4),
                        data={"percentage": change_percentage}
                    )
                )

            # 3. Binary change mask reference if present
            if change_mask_ref:
                evidence_items.append(
                    EvidenceItem(
                        type="change_mask",
                        label="Bi-Temporal Change Map",
                        data={"mask_url": change_mask_ref}
                    )
                )

            duration_ms = (time.time() - start_time) * 1000.0

            return StandardSpecialistOutput(
                status="success",
                model_id=self.model_id,
                model_version=self.version,
                capability=self.capability,
                answer=change_narrative,
                raw_output=raw_response,
                confidence=min(max(raw_confidence, 0.0), 1.0),
                evidence=evidence_items,
                metadata={
                    "change_percentage": change_percentage,
                    "model_architecture": self.metadata.get("architecture", "Bi-temporal Vision Model")
                },
                execution_time_ms=duration_ms
            )
        except Exception as exc:
            logger.error("ChangeAnalysisAdapter error: %s", exc)
            return self._create_fallback_output(inputs, str(exc), start_time)
