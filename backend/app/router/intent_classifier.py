"""Model-Agnostic Intent & Capability Classifier.

Identifies the required remote sensing capability from user query intent and input modalities.
Contains ZERO hardcoded model names (no BIFOLD, no GeoChat, no CDVQA references).
"""
import re
import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("satquery.router.intent")

# Standard remote sensing multi-spectral & SAR band identifiers
RS_SPECTRAL_BANDS = {
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "VH", "VV"
}


class IntentClassifier:
    """Classifies user requests into standardized capability IDs."""

    def __init__(self):
        # Keyword patterns mapped strictly to CAPABILITIES, not models
        self.patterns = {
            "optical_sar_classification": [
                r"\b(optical\s*\+\s*sar|sentinel[- ]?1|sentinel[- ]?2|sar|12\s*band|multispectral\s*classification|b02|b03|b04|vh|vv|reben|bigearthnet)\b",
                r"\b(19[- ]?class|corine|polarimetric|radar fusion)\b"
            ],
            "bi_temporal_change_analysis": [
                r"\b(change|difference|before and after|bitemporal|bi-temporal|temporal|deforestation|urban growth|flood damage|disaster damage|compared to)\b",
                r"\b(what changed|has.*changed|damage assessment|construction over time)\b"
            ],
            "single_image_remote_sensing_vqa": [
                r"\b(what|describe|identify|count|how many|detect|locate|where is|ground|bounding box|is there|caption|scene understanding|explain)\b",
                r"\b(visual question|satellite image|aerial view|spatial|terrain|land cover|land use|agriculture|forest|urban|water body)\b"
            ]
        }

    def classify(
        self,
        query: str,
        images: Dict[str, Any],
        capability_override: Optional[str] = None
    ) -> Tuple[str, float, str]:
        """Determine target capability.

        Returns:
            Tuple of (capability_id, confidence_score, rationale)
        """
        # 1. Direct explicit override
        if capability_override:
            return capability_override, 1.0, f"Explicit user override to '{capability_override}'"

        # 2. Modality-based heuristics
        upper_keys = {k.strip().upper() for k in images.keys()}

        # A) Optical + SAR Spectral Bands & Multi-Sensor Check (S1+S2, SAR+Optical, B02..VV)
        if ("S1" in upper_keys and "S2" in upper_keys) or ("SAR" in upper_keys and any(k in upper_keys for k in ["OPTICAL", "RGB", "IMAGE"])) or len(RS_SPECTRAL_BANDS.intersection(upper_keys)) >= 2 or len(images) >= 6:
            return (
                "optical_sar_classification",
                0.95,
                "Multi-spectral / Optical+SAR multi-sensor pair detected in image inputs"
            )

        # B) Explicit Dual observation temporal pair (T1/T2, before/after)
        temporal_keys = {"T1", "T2", "BEFORE", "AFTER", "PRE", "POST", "TIME1", "TIME2"}
        if len(temporal_keys.intersection(upper_keys)) >= 2 or ("T1" in upper_keys and "T2" in upper_keys):
            return (
                "bi_temporal_change_analysis",
                0.95,
                "Bi-temporal image pair (T1, T2) detected in image inputs"
            )

        # 3. Query Text Keyword Classification
        q_clean = query.lower().strip()
        if q_clean:
            # Check change patterns
            for pat in self.patterns["bi_temporal_change_analysis"]:
                if re.search(pat, q_clean):
                    return "bi_temporal_change_analysis", 0.88, "Query intent specifies change detection / temporal difference"

            # Check explicit optical-sar patterns
            for pat in self.patterns["optical_sar_classification"]:
                if re.search(pat, q_clean):
                    return "optical_sar_classification", 0.90, "Query intent specifies optical+SAR multi-band classification"

            # Check VQA patterns
            for pat in self.patterns["single_image_remote_sensing_vqa"]:
                if re.search(pat, q_clean):
                    return "single_image_remote_sensing_vqa", 0.85, "Query intent specifies visual scene question answering / VLM"

        # 4. Default fallback capability
        return "single_image_remote_sensing_vqa", 0.70, "Defaulted to single-image remote sensing scene understanding"
