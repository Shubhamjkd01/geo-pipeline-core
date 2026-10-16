"""Scientific GeoTIFF Ingestion and Extraction Engine.

Opens geospatial raster products using rasterio, extracts comprehensive geospatial
metadata (CRS, affine transform, spatial resolution, bounding box, acquisition timestamps),
and ensures scientific fidelity is preserved.
"""
import os
import re
from typing import Dict, Any, Optional, Tuple, Union
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.crs import CRS
from rasterio.transform import Affine

from backend.app.geospatial.raster_metadata import RasterMetadata
from backend.app.geospatial.modality_detector import detect_modality


def extract_acquisition_date(tags: Dict[str, Any], filename: str) -> Optional[str]:
    """Extract acquisition date from TIFF metadata tags or filename date patterns."""
    # 1. Look in standard TIFF tags
    candidate_keys = [
        "TIFFTAG_DATETIME", "DATETIME", "ACQUISITION_DATETIME", "ACQUISITION_TIME",
        "DATE_ACQUIRED", "PRODUCT_STOP_TIME", "PRODUCT_START_TIME", "TIMESTAMP"
    ]
    for k in candidate_keys:
        for tag_k, tag_v in tags.items():
            if k in str(tag_k).upper() and tag_v:
                val = str(tag_v).strip()
                if val:
                    # Clean up standard TIFF date format 'YYYY:MM:DD HH:MM:SS' -> 'YYYY-MM-DDTHH:MM:SS'
                    val_iso = re.sub(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", val)
                    return val_iso

    # 2. Look in filename for common EO patterns (e.g. 20230615, 2023-06-15, 2023_06_15)
    fn = os.path.basename(filename)
    match = re.search(r"\b(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)\b", fn)
    if match:
        year, month, day = match.groups()
        return f"{year}-{month}-{day}"

    return None


class GeoTiffReader:
    """Production scientific reader for GeoTIFF and geospatial raster datasets."""

    def __init__(self, file_path_or_bytes: Union[str, bytes], filename: Optional[str] = None, file_id: Optional[str] = None):
        self.filename = filename or (os.path.basename(file_path_or_bytes) if isinstance(file_path_or_bytes, str) else "uploaded_raster.tif")
        self.path = file_path_or_bytes if isinstance(file_path_or_bytes, str) else f"memory://{self.filename}"
        self._raw_bytes = file_path_or_bytes if isinstance(file_path_or_bytes, bytes) else None
        self.file_id = file_id

    def read_metadata(self, user_modality_hint: Optional[str] = None) -> RasterMetadata:
        """Extract complete geospatial metadata without loading full pixel array into memory."""
        try:
            if self._raw_bytes:
                with MemoryFile(self._raw_bytes) as memfile:
                    with memfile.open() as dataset:
                        return self._build_metadata(dataset, user_modality_hint)
            else:
                with rasterio.open(self.path) as dataset:
                    return self._build_metadata(dataset, user_modality_hint)
        except Exception as exc:
            raise ValueError(f"Invalid or unreadable GeoTIFF/TIFF file: {exc}") from exc

    def _build_metadata(self, src: rasterio.DatasetReader, user_modality_hint: Optional[str] = None) -> RasterMetadata:
        # Extract CRS string
        crs_str = None
        is_georeferenced = False
        if src.crs:
            try:
                crs_str = f"EPSG:{src.crs.to_epsg()}" if src.crs.to_epsg() else str(src.crs)
                is_georeferenced = True
            except Exception:
                crs_str = str(src.crs)
                is_georeferenced = bool(crs_str)

        # Distinguish format: GeoTIFF, TIFF, PNG, or JPEG
        drv = getattr(src, "driver", "").upper()
        if "PNG" in drv:
            format_str = "PNG"
        elif "JPEG" in drv or "JPG" in drv:
            format_str = "JPEG"
        else:
            format_str = "GeoTIFF" if is_georeferenced else "TIFF"

        # Extract Affine Transform
        transform_list = list(src.transform)[:6] if src.transform else [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

        # Extract Bounds - strictly only if georeferenced or valid bounds
        bounds_list = []
        if is_georeferenced and src.bounds:
            bounds_list = [round(float(b), 6) for b in src.bounds]
        elif src.bounds and (src.bounds.left != 0.0 or src.bounds.bottom != 0.0):
            bounds_list = [round(float(b), 6) for b in src.bounds]

        # Extract Resolution
        res = (abs(float(src.res[0])), abs(float(src.res[1]))) if src.res else (1.0, 1.0)

        # Extract Band descriptions
        band_descriptions = []
        if src.descriptions:
            band_descriptions = [str(d) for d in src.descriptions if d]
        if not band_descriptions:
            band_descriptions = [f"Band_{i}" for i in range(1, src.count + 1)]

        # Extract Tags
        tags = dict(src.tags()) if hasattr(src, "tags") else {}

        # Extract Acquisition Time
        acq_time = extract_acquisition_date(tags, self.filename)

        # Build Geospatial Extent Polygon
        extent_geom = None
        if len(bounds_list) == 4:
            minx, miny, maxx, maxy = bounds_list
            extent_geom = {
                "type": "Polygon",
                "coordinates": [[
                    [minx, miny],
                    [maxx, miny],
                    [maxx, maxy],
                    [minx, maxy],
                    [minx, miny]
                ]]
            }

        driver_name = getattr(src, "driver", "GTiff")

        meta = RasterMetadata(
            path=self.path,
            filename=self.filename,
            format=format_str,
            width=src.width,
            height=src.height,
            bands=src.count,
            dtype=str(src.dtypes[0]) if src.dtypes else "uint8",
            crs=crs_str,
            transform=transform_list,
            bounds=bounds_list,
            resolution=res,
            nodata=float(src.nodata) if src.nodata is not None else None,
            band_descriptions=band_descriptions,
            acquisition_time=acq_time,
            driver=driver_name,
            file_id=self.file_id,
            is_georeferenced=is_georeferenced,
            geospatial_extent=extent_geom
        )

        # Run Modality Detection
        mod_info = detect_modality(meta, tags=tags, user_hint=user_modality_hint)
        meta.modality = mod_info["modality"]
        meta.sensor = mod_info["sensor"]

        return meta

    def read_raster_data(self) -> Tuple[np.ndarray, RasterMetadata]:
        """Read the full multi-band raster data array (C, H, W) and metadata."""
        try:
            if self._raw_bytes:
                with MemoryFile(self._raw_bytes) as memfile:
                    with memfile.open() as src:
                        meta = self._build_metadata(src)
                        data = src.read()  # (bands, height, width)
                        return data, meta
            else:
                with rasterio.open(self.path) as src:
                    meta = self._build_metadata(src)
                    data = src.read()
                    return data, meta
        except Exception as exc:
            raise ValueError(f"Invalid or unreadable GeoTIFF/TIFF file: {exc}") from exc
