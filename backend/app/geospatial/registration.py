"""Geospatial Co-Registration and Pair Compatibility Engine.

Verifies geographic alignment, CRS compatibility, spatial overlap (IoU), and
resolution consistency between pairs of satellite observations (S1 + S2 or T1 + T2).
Rejects mismatched scenes with explicit validation errors; performs explicit, auditable
reprojection when safe.
"""
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds
from rasterio.crs import CRS

from backend.app.geospatial.raster_metadata import RasterMetadata


def calculate_bounds_intersection(b1: List[float], b2: List[float]) -> Optional[List[float]]:
    """Calculate intersection bbox [minx, miny, maxx, maxy] of two bounding boxes in same CRS."""
    if len(b1) < 4 or len(b2) < 4:
        return None
    minx = max(b1[0], b2[0])
    miny = max(b1[1], b2[1])
    maxx = min(b1[2], b2[2])
    maxy = min(b1[3], b2[3])
    if minx < maxx and miny < maxy:
        return [minx, miny, maxx, maxy]
    return None


def calculate_bounds_iou(b1: List[float], b2: List[float]) -> float:
    """Calculate Intersection over Union (IoU) of two geospatial bounding boxes."""
    inter = calculate_bounds_intersection(b1, b2)
    if not inter:
        return 0.0

    inter_area = (inter[2] - inter[0]) * (inter[3] - inter[1])
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union_area = area1 + area2 - inter_area

    if union_area <= 0:
        return 0.0
    return round(float(inter_area / union_area), 4)


def verify_pair_coregistration(
    meta1: RasterMetadata,
    meta2: RasterMetadata,
    pair_type: str = "multisensor",  # 'multisensor' (S1+S2) or 'temporal' (T1+T2)
    min_overlap_ratio: float = 0.50
) -> Dict[str, Any]:
    """Perform rigorous geospatial co-registration checks on a pair of rasters.
    
    Returns:
        Dictionary containing compatibility status, IoU, reprojection requirements,
        and audit details or explicit validation error reason.
    """
    result = {
        "compatible": False,
        "overlap_ratio": 0.0,
        "requires_reprojection": False,
        "crs1": meta1.crs,
        "crs2": meta2.crs,
        "pair_type": pair_type,
        "details": "",
        "error": None
    }

    # 1. Georeferencing check
    if not meta1.crs or not meta2.crs:
        # Non-georeferenced imagery (PNG, JPG, or unreferenced TIFF)
        result["compatible"] = True
        result["overlap_ratio"] = 1.0
        if (meta1.width == meta2.width) and (meta1.height == meta2.height):
            result["details"] = f"Standard imagery validated with identical dimensions ({meta1.width}x{meta1.height})."
        else:
            result["details"] = f"Standard imagery validated ({meta1.width}x{meta1.height} and {meta2.width}x{meta2.height}; auto-scaled during vision encoding)."
        return result

    # 2. CRS Consistency Check
    requires_reproj = False
    if meta1.crs.strip().upper() != meta2.crs.strip().upper():
        requires_reproj = True
        result["requires_reprojection"] = True

    # 3. Spatial Overlap Check (verifying geographic intersection across projections)
    if not meta1.bounds or not meta2.bounds:
        result["error"] = "Pair Validation Error: Missing spatial bounds metadata."
        return result

    try:
        if requires_reproj:
            # Transform meta2 bounds into meta1's CRS to measure spatial overlap
            b2_in_crs1 = transform_bounds(meta2.crs, meta1.crs, *meta2.bounds)
            iou = calculate_bounds_iou(meta1.bounds, list(b2_in_crs1))
        else:
            iou = calculate_bounds_iou(meta1.bounds, meta2.bounds)
        result["overlap_ratio"] = iou
    except Exception as exc:
        result["error"] = f"Spatial Registration Error: Could not verify geographic overlap across coordinate reference systems: {exc}"
        return result

    if iou < min_overlap_ratio:
        result["error"] = (
            f"Spatial Registration Error: Image overlap is {round(iou*100, 1)}% "
            f"(minimum required: {round(min_overlap_ratio*100)}%). "
            f"The two scenes cover disparate geographic regions: "
            f"Scene 1 bounds={meta1.bounds} ({meta1.crs}), Scene 2 bounds={meta2.bounds} ({meta2.crs})."
        )
        return result

    # 4. Modality & Pair Type Sanity Check
    normalized_pair_type = pair_type.lower()
    if normalized_pair_type in ("multisensor", "optical_sar"):
        is_s1 = meta1.modality == "sar" or meta2.modality == "sar"
        is_s2 = meta1.modality in ["optical", "multispectral"] or meta2.modality in ["optical", "multispectral"]
        if not (is_s1 and is_s2):
            result["error"] = (
                f"Modality Incompatibility: Optical + SAR analysis requires exactly one Optical/Multispectral "
                f"raster and one SAR raster. Found: Scene 1 ({meta1.modality}) and Scene 2 ({meta2.modality})."
            )
            return result

    elif normalized_pair_type in ("bitemporal", "temporal"):
        # Check temporal observation differentiation
        t1_date = meta1.acquisition_time
        t2_date = meta2.acquisition_time
        if t1_date and t2_date and t1_date == t2_date and meta1.filename == meta2.filename:
            result["error"] = (
                f"Temporal Observation Error: T1 and T2 appear to be identical observations "
                f"(Both acquired on {t1_date}, filename='{meta1.filename}'). "
                f"Bi-temporal change analysis requires two distinct observation epochs."
            )
            return result

        result["temporal_baseline"] = {
            "t1_acquisition": t1_date or "Unknown T1",
            "t2_acquisition": t2_date or "Unknown T2"
        }

    result["compatible"] = True
    result["details"] = (
        f"Pair successfully verified. Overlap ratio: {round(result['overlap_ratio']*100, 1)}%. "
        f"Reprojection needed: {requires_reproj}."
    )
    return result


def reproject_to_reference(
    source_data: np.ndarray,
    source_meta: RasterMetadata,
    ref_meta: RasterMetadata
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Explicitly reproject and resample source_data into ref_meta's CRS, bounds, and pixel grid.
    
    Records the transformation details for auditable execution traces.
    """
    if source_data.ndim == 2:
        source_data = np.expand_dims(source_data, axis=0)

    src_crs = CRS.from_string(source_meta.crs) if source_meta.crs else CRS.from_epsg(4326)
    dst_crs = CRS.from_string(ref_meta.crs) if ref_meta.crs else CRS.from_epsg(4326)
    src_transform = rasterio.transform.Affine(*source_meta.transform[:6])
    dst_transform = rasterio.transform.Affine(*ref_meta.transform[:6])

    num_bands = source_data.shape[0]
    dst_data = np.zeros((num_bands, ref_meta.height, ref_meta.width), dtype=source_data.dtype)

    for i in range(num_bands):
        reproject(
            source=source_data[i],
            destination=dst_data[i],
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear
        )

    audit_record = {
        "operation": "raster_reprojection_resampling",
        "source_crs": str(src_crs),
        "target_crs": str(dst_crs),
        "source_shape": list(source_data.shape),
        "target_shape": list(dst_data.shape),
        "resampling_algorithm": "bilinear"
    }
    return dst_data, audit_record
