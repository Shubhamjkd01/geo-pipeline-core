"""SatQuery Geospatial Ingestion and Scientific Processing Package."""
from backend.app.geospatial.raster_metadata import RasterMetadata
from backend.app.geospatial.geotiff_reader import GeoTiffReader, extract_acquisition_date
from backend.app.geospatial.modality_detector import detect_modality
from backend.app.geospatial.visualization import (
    create_rgb_visual_proxy,
    create_mask_overlay_proxy,
    normalize_band_to_uint8
)
from backend.app.geospatial.registration import (
    verify_pair_coregistration,
    calculate_bounds_iou,
    reproject_to_reference
)
from backend.app.geospatial.raster_preprocessor import RasterPreprocessor

__all__ = [
    "RasterMetadata",
    "GeoTiffReader",
    "detect_modality",
    "create_rgb_visual_proxy",
    "create_mask_overlay_proxy",
    "normalize_band_to_uint8",
    "verify_pair_coregistration",
    "calculate_bounds_iou",
    "reproject_to_reference",
    "RasterPreprocessor"
]
