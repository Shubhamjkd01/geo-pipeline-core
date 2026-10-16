"""GeoTIFF Metadata Container and Geospatial Utility Methods.

Preserves full scientific geospatial properties (CRS, affine transform, resolution,
bounds, and acquisition timestamps) without loss.
"""
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
from pydantic import BaseModel, Field


class RasterMetadata(BaseModel):
    """Normalized metadata object describing an ingested GeoTIFF raster."""
    path: str = Field(..., description="Local filesystem path to the GeoTIFF file")
    filename: str = Field(..., description="Base filename of the raster")
    format: str = Field(default="GeoTIFF", description="Raster format, e.g. 'GeoTIFF'")
    width: int = Field(..., description="Raster width in pixels")
    height: int = Field(..., description="Raster height in pixels")
    bands: int = Field(..., description="Number of spectral/polarimetric bands")
    dtype: str = Field(..., description="Underlying numpy/GDAL data type, e.g. 'uint8', 'uint16', 'float32'")
    crs: Optional[str] = Field(default=None, description="Coordinate Reference System (EPSG or WKT string)")
    transform: List[float] = Field(default_factory=list, description="Affine geotransform matrix [a, b, c, d, e, f]")
    bounds: List[float] = Field(default_factory=list, description="Geographic bounding box [minx, miny, maxx, maxy]")
    resolution: Tuple[float, float] = Field(default=(1.0, 1.0), description="Pixel resolution (gsd_x, gsd_y) in CRS units")
    nodata: Optional[float] = Field(default=None, description="NoData pixel value if designated")
    band_descriptions: List[str] = Field(default_factory=list, description="Descriptions or band names (e.g. ['B02', 'B03', 'B04'])")
    acquisition_time: Optional[str] = Field(default=None, description="ISO-8601 acquisition timestamp if present in tags")
    modality: str = Field(default="unknown", description="Detected modality: 'optical', 'sar', 'multispectral', 'unknown'")
    sensor: str = Field(default="unknown", description="Sensor name: 'sentinel-2', 'sentinel-1', 'landsat', 'unknown'")
    driver: Optional[str] = Field(default="GTiff", description="Raster driver name, e.g. 'GTiff'")
    file_id: Optional[str] = Field(default=None, description="Unique storage file ID for immutable tracking")
    is_georeferenced: bool = Field(default=True, description="Whether raster has valid geospatial georeferencing/CRS")
    geospatial_extent: Optional[Dict[str, Any]] = Field(default=None, description="GeoJSON polygon geometry for extent")

    def pixel_to_geo(self, row: int, col: int) -> Tuple[float, float]:
        """Convert raster pixel coordinates (row, col) to geospatial coordinates (x, y)."""
        if len(self.transform) >= 6:
            a, b, c, d, e, f = self.transform[:6]
            # Standard affine: x = c + col * a + row * b, y = f + col * d + row * e
            x = c + col * a + row * b
            y = f + col * d + row * e
            return (x, y)
        return (float(col), float(row))

    def geo_to_pixel(self, x: float, y: float) -> Tuple[int, int]:
        """Convert geospatial coordinates (x, y) to raster pixel coordinates (row, col)."""
        if len(self.transform) >= 6:
            a, b, c, d, e, f = self.transform[:6]
            det = a * e - b * d
            if abs(det) > 1e-9:
                col = (e * (x - c) - b * (y - f)) / det
                row = (-d * (x - c) + a * (y - f)) / det
                return (int(round(row)), int(round(col)))
        return (int(round(y)), int(round(x)))

    def calculate_mask_area_km2(self, mask_2d: np.ndarray) -> float:
        """Calculate real physical area in square kilometers from a predicted 2D binary mask.
        
        Strictly derives area from the true spatial resolution and affine transform.
        NEVER uses arbitrary synthetic constants (e.g. '0.12 km2 per percentage point').
        """
        if mask_2d is None:
            return 0.0
        
        positive_pixels = int(np.sum(mask_2d > 0))
        if positive_pixels == 0:
            return 0.0

        res_x = abs(self.resolution[0])
        res_y = abs(self.resolution[1])
        
        # If CRS is projected (e.g. UTM meters: EPSG:326xx, EPSG:3857)
        if self.crs and ("326" in self.crs or "327" in self.crs or "3857" in self.crs or "meter" in self.crs.lower()):
            pixel_area_m2 = res_x * res_y
            total_m2 = positive_pixels * pixel_area_m2
            return round(total_m2 / 1_000_000.0, 4)
        elif self.crs and ("4326" in self.crs or "degree" in self.crs.lower()):
            # Approximate 1 degree ~ 111,320m at equator; compute at center latitude
            center_lat = (self.bounds[1] + self.bounds[3]) / 2.0 if len(self.bounds) >= 4 else 0.0
            lat_m_per_deg = 111_132.0
            lon_m_per_deg = 111_320.0 * np.cos(np.radians(center_lat))
            pixel_area_m2 = (res_x * lon_m_per_deg) * (res_y * lat_m_per_deg)
            total_m2 = positive_pixels * pixel_area_m2
            return round(total_m2 / 1_000_000.0, 4)
        else:
            # Fallback based on pixel count without inventing geographic units
            pixel_area_m2 = res_x * res_y
            return round((positive_pixels * pixel_area_m2) / 1_000_000.0, 4)

    def to_normalized_dict(self) -> Dict[str, Any]:
        """Output the strict normalized dictionary required by SatQuery specification."""
        return {
            "path": self.path,
            "filename": self.filename,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "bands": self.bands,
            "dtype": self.dtype,
            "crs": self.crs,
            "transform": self.transform,
            "bounds": self.bounds,
            "resolution": list(self.resolution),
            "nodata": self.nodata,
            "band_descriptions": self.band_descriptions,
            "acquisition_time": self.acquisition_time,
            "modality": self.modality,
            "sensor": self.sensor,
            "driver": self.driver,
            "file_id": self.file_id,
            "is_georeferenced": self.is_georeferenced
        }
