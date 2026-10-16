"""GeoTIFF Preprocessing and Georeferenced Export Engine.

Handles translation between scientific raster structures and model payload formats.
Provides export functions for predicted binary masks to valid GeoTIFF files preserving
native CRS and affine transform matrices.
"""
import io
import os
import base64
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.crs import CRS
from rasterio.transform import Affine

from backend.app.geospatial.raster_metadata import RasterMetadata
from backend.app.geospatial.visualization import create_rgb_visual_proxy, normalize_band_to_uint8


class RasterPreprocessor:
    """Coordinates preprocessing of GeoTIFF inputs for specialist models and exports derived georeferenced outputs."""

    @staticmethod
    def prepare_model_input(
        raster_data: np.ndarray,
        metadata: RasterMetadata
    ) -> str:
        """Convert raster scientific data to high-fidelity base64 image payload accepted by VLM specialists."""
        return create_rgb_visual_proxy(raster_data, metadata, max_dim=1024)

    @staticmethod
    def export_mask_to_geotiff(
        mask_2d: np.ndarray,
        reference_metadata: RasterMetadata,
        output_path: Optional[str] = None
    ) -> bytes:
        """Export a predicted binary mask as a georeferenced GeoTIFF file.
        
        Strictly preserves:
        - Native reference CRS
        - Affine geotransform matrix
        - Raster dimensions (width, height)
        - Binary uint8 representation (0 or 255)
        """
        if mask_2d.ndim != 2:
            raise ValueError(f"Mask must be 2-dimensional (H, W), got shape {mask_2d.shape}")

        height, width = mask_2d.shape
        # Normalize mask values to 0 and 255 uint8
        binary_mask = (mask_2d > 0).astype(np.uint8) * 255

        # Build transform and CRS
        transform = Affine(*reference_metadata.transform[:6]) if len(reference_metadata.transform) >= 6 else Affine.identity()
        crs = CRS.from_string(reference_metadata.crs) if reference_metadata.crs else CRS.from_epsg(4326)

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": "uint8",
            "crs": crs,
            "transform": transform,
            "nodata": 0,
            "compress": "deflate"
        }

        if output_path:
            with rasterio.open(output_path, "w", **profile) as dst:
                dst.write(binary_mask, 1)
                dst.set_band_description(1, "Predicted Binary Segmentation Mask")
            with open(output_path, "rb") as f:
                return f.read()
        else:
            with MemoryFile() as memfile:
                with memfile.open(**profile) as dst:
                    dst.write(binary_mask, 1)
                    dst.set_band_description(1, "Predicted Binary Segmentation Mask")
                return memfile.read()
