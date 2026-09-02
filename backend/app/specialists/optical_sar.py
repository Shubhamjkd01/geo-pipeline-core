"""Optical + SAR Multi-Modal Land Cover Specialist Adapter (BIFOLD Baseline).

Source of Truth: Extracted from validated reBEN / BigEarthNet v2.0 benchmark pipeline.
Handles 12-band Sentinel-2 Optical (10 bands) + Sentinel-1 SAR (2 polarizations).
Output: 19 Corine Land Cover multi-label probabilities.
"""
import io
import time
import base64
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from backend.app.schemas.contracts import (
    StandardSpecialistInput,
    StandardSpecialistOutput,
    EvidenceItem,
)
from backend.app.specialists.base import BaseModelAdapter

logger = logging.getLogger("satquery.specialists.optical_sar")

# ==============================================================================
# Verified reBEN / BigEarthNet v2.0 v0.1.1 Standards (Exact Source of Truth)
# ==============================================================================

BAND_ORDER = [
    "B02", "B03", "B04", "B08", "B05", "B06",
    "B07", "B11", "B12", "B8A", "VH", "VV"
]

# BigEarthNet v2.0 / reBEN 120x120 Train Statistics (Float Precision)
MEANS = {
    "B02": 438.3720703125,
    "B03": 614.0556640625,
    "B04": 588.4096069335938,
    "B08": 2193.2919921875,
    "B05": 942.8433227539062,
    "B06": 1769.931640625,
    "B07": 2049.551513671875,
    "B11": 1568.226806640625,
    "B12": 997.7324829101562,
    "B8A": 2235.556640625,
    "VH": -19.352558135986328,
    "VV": -12.643863677978516,
}

STDS = {
    "B02": 607.02685546875,
    "B03": 603.2900390625,
    "B04": 650.05419921875,
    "B08": 1146.402099609375,
    "B05": 692.68408203125,
    "B06": 927.818115234375,
    "B07": 1058.46826171875,
    "B11": 956.126220703125,
    "B12": 725.99755859375,
    "B8A": 1133.404296875,
    "VH": 5.484964370727539,
    "VV": 5.093374252319336,
}

CLASS_NAMES = [
    "Agro-forestry areas",
    "Arable land",
    "Beaches, dunes, sands",
    "Broad-leaved forest",
    "Coastal wetlands",
    "Complex cultivation patterns",
    "Coniferous forest",
    "Industrial or commercial units",
    "Inland waters",
    "Inland wetlands",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Marine waters",
    "Mixed forest",
    "Moors, heathland and sclerophyllous vegetation",
    "Natural grassland and sparsely vegetated areas",
    "Pastures",
    "Permanent crops",
    "Transitional woodland, shrub",
    "Urban fabric",
]

TARGET_SIZE = 120


# ==============================================================================
# Verified Preprocessing & Validation Routines
# ==============================================================================

def normalize_band_name(name: str) -> str:
    """Normalize band key casing (e.g., 'b02' -> 'B02', 'b8a' -> 'B8A', 'vh' -> 'VH')."""
    upper = name.strip().upper()
    if upper == "B8A":
        return "B8A"
    return upper


def validate_band_presence(images_dict: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate that all 12 required bands are present in the input dictionary.

    Returns:
        (is_valid, missing_bands, normalized_band_dict)
    """
    normalized_dict = {}
    for key, val in images_dict.items():
        norm_key = normalize_band_name(key)
        normalized_dict[norm_key] = val

    missing = [b for b in BAND_ORDER if b not in normalized_dict]
    is_valid = (len(missing) == 0)
    return is_valid, missing, normalized_dict


def resize_array_nearest(arr: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """Resize 2D numpy band to (target_size, target_size) using nearest-neighbor interpolation."""
    if arr.shape == (target_size, target_size):
        return arr.astype(np.float32)

    # Use PIL nearest neighbor resizing
    img = Image.fromarray(arr.astype(np.float32))
    resized = img.resize((target_size, target_size), resample=Image.Resampling.NEAREST)
    return np.array(resized, dtype=np.float32)


def preprocess_12_band_arrays(band_arrays: Dict[str, np.ndarray]) -> np.ndarray:
    """Stack and normalize 12 bands in the verified reBEN order.

    Input: Dictionary of 12 2D numpy arrays.
    Output: Normalized float32 numpy tensor of shape (1, 12, 120, 120).
    """
    processed_bands = []
    for band_name in BAND_ORDER:
        raw_arr = band_arrays[band_name]
        resized = resize_array_nearest(raw_arr, TARGET_SIZE)

        if not np.isfinite(resized).all():
            raise ValueError(f"Non-finite (NaN or Inf) values found in band '{band_name}'")

        # Per-band mean subtraction and std scaling
        mean_val = MEANS[band_name]
        std_val = STDS[band_name]
        norm_band = (resized - mean_val) / std_val
        processed_bands.append(norm_band)

    # Stack into [12, 120, 120] then add batch dimension -> [1, 12, 120, 120]
    stacked = np.stack(processed_bands, axis=0).astype(np.float32)
    return np.expand_dims(stacked, axis=0)


# ==============================================================================
# OpticalSarAdapter Implementation
# ==============================================================================

class OpticalSarAdapter(BaseModelAdapter):
    """Specialist adapter for Optical + SAR land cover classification (BIFOLD)."""

    def supported_capabilities(self) -> List[str]:
        return ["optical_sar_classification"]

    async def validate_input(self, inputs: StandardSpecialistInput) -> bool:
        """Verify input imagery presence and band completeness."""
        if not inputs.images:
            logger.warning("OpticalSarAdapter: No images provided in input.")
            return False

        is_valid, missing, _ = validate_band_presence(inputs.images)
        if not is_valid:
            logger.warning("OpticalSarAdapter: Incomplete band set. Missing bands: %s", missing)
            # We return True to allow adapter.predict to generate structured diagnostic errors
            return True
        return True

    async def predict(self, inputs: StandardSpecialistInput) -> StandardSpecialistOutput:
        start_time = time.time()
        try:
            threshold = float(inputs.parameters.get("threshold", 0.50))
            top_k = int(inputs.parameters.get("top_k", 8))

            # 1. Band completeness validation
            is_valid, missing, norm_images = validate_band_presence(inputs.images)
            if not is_valid:
                duration_ms = (time.time() - start_time) * 1000.0
                return StandardSpecialistOutput(
                    status="failed",
                    model_id=self.model_id,
                    model_version=self.version,
                    capability=self.capability,
                    answer=f"Optical+SAR Input Error: Missing required bands: {', '.join(missing)}. BIFOLD requires all 12 Sentinel-2/Sentinel-1 bands.",
                    raw_output={"missing_bands": missing, "required_order": BAND_ORDER},
                    confidence=0.0,
                    evidence=[],
                    metadata={"error_type": "missing_spectral_bands", "missing": missing},
                    execution_time_ms=duration_ms,
                    error=f"Missing bands: {missing}"
                )

            # 2. Prepare payload for runtime driver
            payload = {
                "request_id": inputs.request_id,
                "images": norm_images,
                "threshold": threshold,
                "top_k": top_k,
                "metadata": inputs.metadata,
                "band_order": BAND_ORDER,
            }

            # 3. Invoke runtime driver (remote GPU worker or in-process driver)
            raw_response = await self.runtime_driver.invoke(payload)

            # 4. Extract outputs
            ranked_scores = raw_response.get("all_scores", [])
            selected_classes = raw_response.get("selected", [])

            # Format raw_response if it returned class predictions directly
            if not ranked_scores and "predictions" in raw_response:
                preds = raw_response["predictions"]
                if isinstance(preds, dict):
                    ranked_scores = sorted([(k, float(v)) for k, v in preds.items()], key=lambda x: x[1], reverse=True)
                elif isinstance(preds, list):
                    ranked_scores = sorted(
                        [(CLASS_NAMES[i], float(preds[i])) for i in range(min(len(preds), len(CLASS_NAMES)))],
                        key=lambda x: x[1],
                        reverse=True
                    )
                selected_classes = [(name, s) for name, s in ranked_scores if s >= threshold]

            # 5. Build normalized evidence items
            evidence_items = []
            for name, score in selected_classes[:top_k]:
                evidence_items.append(
                    EvidenceItem(
                        type="landcover_class",
                        label=name,
                        score=round(float(score), 4),
                        data={"threshold_applied": threshold}
                    )
                )

            # Band usage evidence
            evidence_items.append(
                EvidenceItem(
                    type="spectral_band",
                    label="Sentinel-2 + Sentinel-1 12-Band Set",
                    score=1.0,
                    data={"bands_used": BAND_ORDER, "count": len(BAND_ORDER)}
                )
            )

            # 6. Raw model certainty signal (highest probability or mean of detections)
            if selected_classes:
                top_score = float(selected_classes[0][1])
                avg_selected = sum(float(s) for _, s in selected_classes) / len(selected_classes)
                raw_confidence = round(0.5 * top_score + 0.5 * avg_selected, 3)
            elif ranked_scores:
                raw_confidence = round(float(ranked_scores[0][1]), 3)
            else:
                raw_confidence = 0.50

            # 7. Synthesize descriptive scientific answer
            if selected_classes:
                class_summary = "; ".join([f"{name} ({score:.1%})" for name, score in selected_classes[:5]])
                answer = f"Multi-sensor Optical+SAR analysis identifies dominant land-cover classes: {class_summary}."
            else:
                answer = "Optical+SAR fusion analysis completed. No land-cover classes exceeded the classification threshold."

            duration_ms = (time.time() - start_time) * 1000.0

            return StandardSpecialistOutput(
                status="success",
                model_id=self.model_id,
                model_version=self.version,
                capability=self.capability,
                answer=answer,
                raw_output=raw_response,
                confidence=min(max(raw_confidence, 0.0), 1.0),
                evidence=evidence_items,
                metadata={
                    "bands_used": BAND_ORDER,
                    "num_classes_evaluated": len(CLASS_NAMES),
                    "model_architecture": self.metadata.get("architecture", "reBEN ResNet-50 12-Band"),
                    "checkpoint": self.config.get("checkpoint", {}).get("id", "BIFOLD-BigEarthNetv2-0/resnet50-all-v0.1.1")
                },
                execution_time_ms=duration_ms
            )
        except Exception as exc:
            logger.error("OpticalSarAdapter execution error: %s", exc)
            return self._create_fallback_output(inputs, str(exc), start_time)
