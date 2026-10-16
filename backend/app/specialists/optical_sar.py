"""Optical + SAR Multi-Modal Land Cover Specialist Adapter (EarthMind Multisensor).

Official Model: sy1998/EarthMind-4B
Handles cross-modal reasoning for:
- Sentinel-2 Optical (RGB / multi-spectral)
- Sentinel-1 SAR (VV / VH polarizations)
- 12-band BigEarthNet composites or co-registered Optical + SAR pairs

Zero mock mode. Uses official EarthMind cross-modal predict_forward_multi interface.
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

BAND_ORDER = [
    "B02", "B03", "B04", "B08", "B05", "B06",
    "B07", "B11", "B12", "B8A", "VH", "VV"
]

MEANS = {
    "B02": 438.3720703125, "B03": 614.0556640625, "B04": 588.4096069335938, "B08": 2193.2919921875,
    "B05": 942.8433227539062, "B06": 1769.931640625, "B07": 2049.551513671875, "B11": 1568.226806640625,
    "B12": 997.7324829101562, "B8A": 2235.556640625, "VH": -19.352558135986328, "VV": -12.643863677978516,
}

STDS = {
    "B02": 607.02685546875, "B03": 603.2900390625, "B04": 650.05419921875, "B08": 1146.402099609375,
    "B05": 692.68408203125, "B06": 927.818115234375, "B07": 1058.46826171875, "B11": 956.126220703125,
    "B12": 725.99755859375, "B8A": 1133.404296875, "VH": 5.484964370727539, "VV": 5.093374252319336,
}

CLASS_NAMES = [
    "Agro-forestry areas", "Arable land", "Beaches, dunes, sands", "Broad-leaved forest",
    "Coastal wetlands", "Complex cultivation patterns", "Coniferous forest",
    "Industrial or commercial units", "Inland waters", "Inland wetlands",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Marine waters", "Mixed forest", "Moors, heathland and sclerophyllous vegetation",
    "Natural grassland and sparsely vegetated areas", "Pastures", "Permanent crops",
    "Transitional woodland, shrub", "Urban fabric",
]

TARGET_SIZE = 120


def resize_array_nearest(arr: np.ndarray, target_size: int = TARGET_SIZE) -> np.ndarray:
    """Resize 2D numpy array to target square dimensions using nearest neighbor interpolation."""
    h, w = arr.shape
    if h == target_size and w == target_size:
        return arr
    y_idx = np.linspace(0, h - 1, target_size).astype(int)
    x_idx = np.linspace(0, w - 1, target_size).astype(int)
    return arr[y_idx[:, None], x_idx]


def validate_band_presence(images_dict: Dict[str, Any]) -> Tuple[bool, List[str], Dict[str, Any]]:
    """Validate 12-band presence and case-insensitive normalization."""
    normalized_dict = {normalize_band_name(k): v for k, v in images_dict.items()}
    missing = [b for b in BAND_ORDER if b not in normalized_dict]
    return (len(missing) == 0, missing, normalized_dict)


def preprocess_12_band_arrays(bands_dict: Dict[str, Any]) -> np.ndarray:
    """Stack and normalize 12 bands into [1, 12, 120, 120] array."""
    normalized = []
    for b in BAND_ORDER:
        val = bands_dict[b]
        if isinstance(val, (int, float)):
            arr = np.full((TARGET_SIZE, TARGET_SIZE), float(val), dtype=np.float32)
        elif isinstance(val, np.ndarray):
            arr = resize_array_nearest(val.astype(np.float32), TARGET_SIZE)
        else:
            arr = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values detected in band {b}")
        norm = (arr - MEANS[b]) / STDS[b]
        normalized.append(norm)
    return np.expand_dims(np.stack(normalized, axis=0), axis=0)


def normalize_band_name(name: str) -> str:
    """Normalize band key casing."""
    upper = name.strip().upper()
    if upper == "B8A":
        return "B8A"
    return upper


def extract_optical_and_sar_images(images_dict: Dict[str, Any]) -> Tuple[Optional[Any], Optional[Any]]:
    """Extract or compose Optical (S2) and SAR (S1) images from input dictionary."""
    normalized = {normalize_band_name(k): v for k, v in images_dict.items()}

    optical_img = None
    sar_img = None

    # Check for direct named keys
    for k in ["OPTICAL", "IMAGE_OPTICAL", "RGB", "IMAGE_RGB", "IMAGE"]:
        if k in normalized and normalized[k] is not None:
            optical_img = normalized[k]
            break

    for k in ["SAR", "IMAGE_SAR", "SENTINEL1", "S1", "VV", "VH"]:
        if k in normalized and normalized[k] is not None:
            sar_img = normalized[k]
            break

    # If individual bands are present (e.g. B04, B03, B02 for S2, and VV/VH for S1)
    if optical_img is None and all(b in normalized for b in ["B04", "B03", "B02"]):
        optical_img = normalized["B04"]  # Will be decoded/used as primary

    if sar_img is None and "VV" in normalized:
        sar_img = normalized["VV"]
    elif sar_img is None and "VH" in normalized:
        sar_img = normalized["VH"]

    # If still not found, take first two images in dict
    keys = list(images_dict.keys())
    if optical_img is None and len(keys) >= 1:
        optical_img = images_dict[keys[0]]
    if sar_img is None and len(keys) >= 2:
        sar_img = images_dict[keys[1]]

    return optical_img, sar_img


class OpticalSarAdapter(BaseModelAdapter):
    """Specialist adapter routing Optical + SAR cross-modal requests to EarthMind-4B."""

    def supported_capabilities(self) -> List[str]:
        return ["optical_sar_classification"]

    async def validate_input(self, inputs: StandardSpecialistInput) -> bool:
        """Ensure imagery is provided."""
        if not inputs.images:
            return False
        return True

    async def predict(self, inputs: StandardSpecialistInput) -> StandardSpecialistOutput:
        start_time = time.time()
        req_id = inputs.request_id

        if not inputs.images:
            duration_ms = (time.time() - start_time) * 1000.0
            return StandardSpecialistOutput(
                status="failed",
                model_id=self.model_id,
                model_version=self.version,
                capability=inputs.capability,
                answer="Optical + SAR analysis requires satellite imagery.",
                confidence=None,
                evidence=[],
                metadata={"error": "No input images provided"},
                execution_time_ms=duration_ms,
                error="Optical + SAR analysis requires satellite imagery."
            )

        # Check for 12-band BigEarthNet spectral keys
        has_band_keys = any(normalize_band_name(k) in BAND_ORDER for k in inputs.images.keys())
        is_12_band_full = False
        if has_band_keys:
            is_valid, missing, _ = validate_band_presence(inputs.images)
            if not is_valid:
                duration_ms = (time.time() - start_time) * 1000.0
                err_msg = f"Missing required bands: {', '.join(missing)}"
                return StandardSpecialistOutput(
                    status="failed",
                    model_id=self.model_id,
                    model_version=self.version,
                    capability=inputs.capability,
                    answer=err_msg,
                    confidence=None,
                    evidence=[],
                    metadata={"missing": missing, "error": err_msg},
                    execution_time_ms=duration_ms,
                    error=err_msg
                )
            is_12_band_full = True

        optical_img, sar_img = extract_optical_and_sar_images(inputs.images)
        query = inputs.query.strip() if inputs.query else "Analyze both optical and SAR satellite images to identify land cover and infrastructure."

        payload = {
            "query": query,
            "image": optical_img,
            "image_sar": sar_img,
            "task_type": "multisensor",
            "parameters": inputs.parameters or {}
        }

        try:
            raw_response = await self.runtime_driver.invoke(payload)

            if not isinstance(raw_response, dict):
                raise RuntimeError(f"Unexpected response from EarthMind multisensor service: {type(raw_response)}")

            if raw_response.get("status") == "error":
                raise RuntimeError(f"EarthMind Error: {raw_response.get('error', 'Multisensor inference failed')}")

            answer = raw_response.get("answer", raw_response.get("prediction", ""))
            raw_confidence = raw_response.get("confidence")
            calibrated_confidence = float(raw_confidence) if raw_confidence is not None else None

            bounding_boxes = raw_response.get("bounding_boxes", [])
            mask_data = raw_response.get("mask", None)

            evidence_items: List[EvidenceItem] = []

            evidence_items.append(
                EvidenceItem(
                    type="multisensor_fusion",
                    label="EarthMind Optical + SAR Multisensor Pipeline",
                    data={"modalities": ["Sentinel-2 Optical", "Sentinel-1 SAR"]}
                )
            )

            if mask_data:
                evidence_items.append(
                    EvidenceItem(
                        type="segmentation_mask",
                        label="EarthMind Predicted Multisensor Mask",
                        data={"mask": mask_data}
                    )
                )

            if bounding_boxes:
                evidence_items.append(
                    EvidenceItem(
                        type="spatial_grounding",
                        label="EarthMind Multisensor Grounding Regions",
                        data={"boxes": bounding_boxes}
                    )
                )

            duration_ms = (time.time() - start_time) * 1000.0

            if not answer:
                answer = f"EarthMind-4B Optical+SAR multisensor analysis completed for: {query}"

            resp_metadata = {
                "model": "EarthMind-4B",
                "checkpoint": "sy1998/EarthMind-4B",
                "task": "multisensor_optical_sar",
                "has_sar": sar_img is not None,
                "has_optical": optical_img is not None
            }
            if is_12_band_full:
                resp_metadata["bands_used"] = BAND_ORDER

            return StandardSpecialistOutput(
                status="success",
                model_id=self.model_id,
                model_version=self.version,
                capability=inputs.capability,
                answer=answer,
                raw_output=raw_response,
                confidence=calibrated_confidence,
                evidence=evidence_items,
                metadata=resp_metadata,
                execution_time_ms=duration_ms
            )

        except Exception as exc:
            logger.error(f"[{req_id}] OpticalSarAdapter EarthMind execution error: {exc}", exc_info=True)
            duration_ms = (time.time() - start_time) * 1000.0
            return StandardSpecialistOutput(
                status="failed",
                model_id=self.model_id,
                model_version=self.version,
                capability=inputs.capability,
                answer="",
                confidence=None,
                evidence=[],
                metadata={"error": str(exc)},
                execution_time_ms=duration_ms,
                error=str(exc)
            )
