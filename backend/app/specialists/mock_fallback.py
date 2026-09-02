"""Mock Fallback Adapter for Offline Development and Safe Remote Failover.

Generates realistic remote-sensing responses when remote GPU endpoints are offline.
"""
import time
from typing import Any, Dict, List
from backend.app.schemas.contracts import (
    StandardSpecialistInput,
    StandardSpecialistOutput,
    EvidenceItem,
)
from backend.app.specialists.base import BaseModelAdapter


class MockFallbackAdapter(BaseModelAdapter):
    """Fallback specialist that produces deterministic mock remote sensing outputs."""

    def supported_capabilities(self) -> List[str]:
        return [
            "optical_sar_classification",
            "single_image_remote_sensing_vqa",
            "bi_temporal_change_analysis"
        ]

    async def validate_input(self, inputs: StandardSpecialistInput) -> bool:
        return True

    async def predict(self, inputs: StandardSpecialistInput) -> StandardSpecialistOutput:
        start_time = time.time()
        cap = inputs.capability

        if cap == "optical_sar_classification":
            evidence = [
                EvidenceItem(type="landcover_class", label="Urban fabric", score=0.88),
                EvidenceItem(type="landcover_class", label="Industrial or commercial units", score=0.74),
                EvidenceItem(type="landcover_class", label="Inland waters", score=0.62),
                EvidenceItem(type="spectral_band", label="Simulated S2/S1 12-Band Set", data={"count": 12})
            ]
            answer = "Simulated Optical+SAR analysis indicates: Urban fabric (88%), Industrial units (74%), Inland waters (62%)."
            confidence = 0.85

        elif cap == "bi_temporal_change_analysis":
            evidence = [
                EvidenceItem(type="feature_score", label="Vegetation to Urban Transition", score=0.91, data={"area_sq_km": 1.45}),
                EvidenceItem(type="feature_score", label="Total Area Changed", score=0.142, data={"percentage": 14.2})
            ]
            answer = "Bi-temporal comparison indicates ~14.2% surface alteration between T1 and T2, primarily new construction expanding into previously vegetated areas."
            confidence = 0.82

        else: # single_image_remote_sensing_vqa
            evidence = [
                EvidenceItem(type="bounding_box", label="Runway / Aircraft Structure", score=0.89, data=[120, 150, 240, 310]),
                EvidenceItem(type="feature_score", label="Commercial Airport Infrastructure", score=0.92)
            ]
            answer = f"Visual analysis of the satellite scene for '{inputs.query or 'General Scene'}': Identifies high-density transport and infrastructure with clear runway geometry and perimeter security zones."
            confidence = 0.88

        duration_ms = (time.time() - start_time) * 1000.0

        return StandardSpecialistOutput(
            status="success",
            model_id=self.model_id,
            model_version=self.version,
            capability=cap,
            answer=f"[SIMULATION FALLBACK] {answer}",
            raw_output={"mock_mode": True, "capability": cap},
            confidence=confidence,
            evidence=evidence,
            metadata={"simulation": True, "reason": "Remote GPU worker was offline or fallback was requested."},
            execution_time_ms=duration_ms
        )
