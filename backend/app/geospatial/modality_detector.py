"""Remote Sensing Modality and Sensor Detection Module.

Inspects GeoTIFF metadata, band descriptions, satellite tags, and filename patterns
to deterministically identify optical, SAR, or multispectral data.
Never invents modality without evidence.
"""
import re
from typing import Dict, Any, Optional, List
from backend.app.geospatial.raster_metadata import RasterMetadata

S2_SPECTRAL_BANDS = {"B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"}
S1_SAR_POLARIZATIONS = {"VV", "VH", "HH", "HV"}


def detect_modality(
    metadata: RasterMetadata,
    tags: Optional[Dict[str, Any]] = None,
    user_hint: Optional[str] = None
) -> Dict[str, Any]:
    """Detect raster modality and sensor using hierarchical evidence:
    
    1. Explicit trusted user hint / override
    2. Embedded raster band descriptions / channel tags
    3. Sensor-specific metadata in TIFF tags
    4. Filename / path patterns
    5. Fallback to band-count inference
    """
    tags = tags or {}
    tags_upper = {str(k).upper(): str(v).upper() for k, v in tags.items()}
    filename_upper = (metadata.filename or "").upper()
    path_upper = (metadata.path or "").upper()
    
    # 1. User Hint / Explicit Override
    if user_hint:
        hint_clean = user_hint.lower().strip()
        if "sar" in hint_clean or "radar" in hint_clean:
            return {
                "modality": "sar",
                "sensor": "sentinel-1" if "s1" in hint_clean or "sentinel" in hint_clean else "unknown",
                "bands": metadata.band_descriptions or ["SAR"],
                "confidence": 1.0,
                "rationale": f"Explicit user hint specified '{user_hint}'"
            }
        elif "optical" in hint_clean or "rgb" in hint_clean:
            return {
                "modality": "optical",
                "sensor": "sentinel-2" if "s2" in hint_clean or "sentinel" in hint_clean else "optical_sensor",
                "bands": metadata.band_descriptions or ["R", "G", "B"],
                "confidence": 1.0,
                "rationale": f"Explicit user hint specified '{user_hint}'"
            }
        elif "multispectral" in hint_clean:
            return {
                "modality": "multispectral",
                "sensor": "sentinel-2" if "s2" in hint_clean or "sentinel" in hint_clean else "unknown",
                "bands": metadata.band_descriptions or [],
                "confidence": 1.0,
                "rationale": f"Explicit user hint specified '{user_hint}'"
            }

    # 2. Inspect embedded band descriptions
    band_names = [b.upper().strip() for b in metadata.band_descriptions if b]
    sar_matches = [b for b in band_names if b in S1_SAR_POLARIZATIONS]
    s2_matches = [b for b in band_names if b in S2_SPECTRAL_BANDS]

    if sar_matches and not s2_matches:
        return {
            "modality": "sar",
            "sensor": "sentinel-1",
            "bands": sar_matches,
            "confidence": 0.98,
            "rationale": f"Embedded band descriptions match SAR polarizations: {sar_matches}"
        }

    if len(s2_matches) >= 3 or (len(s2_matches) >= 1 and metadata.bands == len(s2_matches)):
        return {
            "modality": "multispectral" if metadata.bands > 3 else "optical",
            "sensor": "sentinel-2",
            "bands": s2_matches,
            "confidence": 0.98,
            "rationale": f"Embedded band descriptions match Sentinel-2 bands: {s2_matches}"
        }

    # 3. Inspect TIFF metadata tags
    # Sentinel-1 specific tags
    if any("SENTINEL-1" in v or "S1A" in v or "S1B" in v for v in tags_upper.values()):
        pols = [p for p in S1_SAR_POLARIZATIONS if p in filename_upper or any(p in v for v in tags_upper.values())]
        return {
            "modality": "sar",
            "sensor": "sentinel-1",
            "bands": pols or ["SAR"],
            "confidence": 0.95,
            "rationale": "TIFF metadata tags indicate Sentinel-1 SAR acquisition"
        }

    # Sentinel-2 specific tags
    if any("SENTINEL-2" in v or "S2A" in v or "S2B" in v for v in tags_upper.values()):
        return {
            "modality": "multispectral" if metadata.bands > 3 else "optical",
            "sensor": "sentinel-2",
            "bands": metadata.band_descriptions or ["B02", "B03", "B04"],
            "confidence": 0.95,
            "rationale": "TIFF metadata tags indicate Sentinel-2 MSI acquisition"
        }

    # 4. Filename / Path Heuristics
    combined_name = f"{filename_upper} {path_upper}"
    
    # Check for SAR patterns
    if any(k in combined_name for k in ["SENTINEL1", "SENTINEL-1", "S1_", "SAR", "_VV", "_VH", "RADAR"]):
        pols = [p for p in S1_SAR_POLARIZATIONS if p in combined_name]
        return {
            "modality": "sar",
            "sensor": "sentinel-1" if any(k in combined_name for k in ["SENTINEL", "S1"]) else "unknown_sar",
            "bands": pols or ["VV"],
            "confidence": 0.90,
            "rationale": f"Filename / path indicates SAR radar data: {metadata.filename}"
        }

    # Check for Sentinel-2 / multispectral patterns
    if any(k in combined_name for k in ["SENTINEL2", "SENTINEL-2", "S2_", "MULTISPECTRAL", "MSI"]):
        s2_in_name = [b for b in S2_SPECTRAL_BANDS if b in combined_name]
        return {
            "modality": "multispectral" if metadata.bands > 3 else "optical",
            "sensor": "sentinel-2",
            "bands": s2_in_name or metadata.band_descriptions or ["B02", "B03", "B04"],
            "confidence": 0.90,
            "rationale": f"Filename / path indicates Sentinel-2 optical data: {metadata.filename}"
        }

    # 5. Band Count Fallback
    if metadata.bands == 3:
        return {
            "modality": "optical",
            "sensor": "unknown",
            "bands": ["R", "G", "B"],
            "confidence": 0.80,
            "rationale": "Standard 3-band raster inferred as RGB optical"
        }
    elif metadata.bands == 1:
        # Single band: could be grayscale optical, DEM, or single polarization
        return {
            "modality": "optical",
            "sensor": "unknown",
            "bands": ["Gray"],
            "confidence": 0.65,
            "rationale": "Single-band raster default"
        }
    elif metadata.bands >= 4:
        return {
            "modality": "multispectral",
            "sensor": "unknown",
            "bands": [f"Band_{i+1}" for i in range(metadata.bands)],
            "confidence": 0.75,
            "rationale": f"Multi-band ({metadata.bands} channels) raster inferred as multispectral"
        }

    return {
        "modality": "unknown",
        "sensor": "unknown",
        "bands": [],
        "confidence": 0.0,
        "rationale": "Unable to determine modality from metadata or filenames"
    }
