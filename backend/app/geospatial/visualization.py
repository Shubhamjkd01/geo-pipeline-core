"""Geospatial Visualization Proxy Generator.

Decouples display-only imagery from the underlying scientific raster data.
Never mutates or overwrites the original scientific GeoTIFF arrays.
"""
import io
import base64
from typing import Optional, Dict, Any, Tuple
import numpy as np
from PIL import Image

from backend.app.geospatial.raster_metadata import RasterMetadata


def normalize_band_to_uint8(band: np.ndarray, p_min: float = 2.0, p_max: float = 98.0) -> np.ndarray:
    """Normalize a 2D raster band to uint8 [0, 255] using percentile contrast stretching."""
    if band.dtype == np.uint8:
        return band
    
    # Filter out NaNs or infinite values
    valid_mask = np.isfinite(band)
    if not np.any(valid_mask):
        return np.zeros_like(band, dtype=np.uint8)

    valid_vals = band[valid_mask]
    vmin = float(np.percentile(valid_vals, p_min))
    vmax = float(np.percentile(valid_vals, p_max))

    if vmax > vmin:
        scaled = np.clip((band - vmin) / (vmax - vmin) * 255.0, 0, 255)
    else:
        scaled = np.zeros_like(band)
    return scaled.astype(np.uint8)


def build_preview_pil_image(
    raster_data: np.ndarray,
    metadata: RasterMetadata,
    max_dim: int = 1024,
    false_color: bool = False
) -> Image.Image:
    """Construct PIL Image for UI visualization.
    
    LABEL: Visualization Preview — Original TIFF preserved for analysis.
    This preview image is strictly for browser/human viewing and is never fed to ML models.
    """
    if raster_data.ndim == 2:
        raster_data = np.expand_dims(raster_data, axis=0)

    bands, height, width = raster_data.shape
    band_names = [b.upper().strip() for b in metadata.band_descriptions]

    is_sar = metadata.modality == "sar" or any(s in b for b in band_names for s in ["VV", "VH", "HH", "HV"])

    if is_sar:
        # Specialized SAR Visualization Preview (Preserving radar backscatter in original TIFF)
        # Apply display-only scaling for visual display
        sar_band = raster_data[0]
        # Check if dB conversion is appropriate (linear intensities > 0)
        if np.nanmin(sar_band) >= 0 and np.nanmax(sar_band) > 1000:
            # Display-only log stretch
            with np.errstate(divide='ignore', invalid='ignore'):
                log_band = np.where(sar_band > 0, 10.0 * np.log10(np.maximum(sar_band, 1e-4)), 0.0)
            gray = normalize_band_to_uint8(log_band, p_min=1.0, p_max=99.0)
        else:
            gray = normalize_band_to_uint8(sar_band, p_min=1.0, p_max=99.0)

        if bands >= 2:
            # Dual-polarization composite (e.g. VV, VH, VV/VH ratio)
            band2 = raster_data[1]
            gray2 = normalize_band_to_uint8(band2, p_min=1.0, p_max=99.0)
            # Create false-color radar representation for human inspection
            ratio = normalize_band_to_uint8(gray.astype(float) / (gray2.astype(float) + 1.0))
            rgb = np.stack([gray, gray2, ratio], axis=-1)
        else:
            rgb = np.stack([gray, gray, gray], axis=-1)

    elif bands >= 3:
        if false_color and "B08" in band_names and "B04" in band_names and "B03" in band_names:
            # False-color NIR composite: NIR, Red, Green
            nir_idx = band_names.index("B08")
            red_idx = band_names.index("B04")
            grn_idx = band_names.index("B03")
            r = normalize_band_to_uint8(raster_data[nir_idx])
            g = normalize_band_to_uint8(raster_data[red_idx])
            b = normalize_band_to_uint8(raster_data[grn_idx])
        elif "B04" in band_names and "B03" in band_names and "B02" in band_names:
            # True Sentinel-2 RGB
            red_idx = band_names.index("B04")
            grn_idx = band_names.index("B03")
            blu_idx = band_names.index("B02")
            r = normalize_band_to_uint8(raster_data[red_idx])
            g = normalize_band_to_uint8(raster_data[grn_idx])
            b = normalize_band_to_uint8(raster_data[blu_idx])
        else:
            # Standard first 3 bands
            r = normalize_band_to_uint8(raster_data[0])
            g = normalize_band_to_uint8(raster_data[1])
            b = normalize_band_to_uint8(raster_data[2])
        rgb = np.stack([r, g, b], axis=-1)
    else:
        # Single-band (Panchromatic / DEM / Grayscale)
        gray = normalize_band_to_uint8(raster_data[0])
        rgb = np.stack([gray, gray, gray], axis=-1)

    pil_img = Image.fromarray(rgb)
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return pil_img


def create_rgb_visual_proxy(
    raster_data: np.ndarray,
    metadata: RasterMetadata,
    max_dim: int = 1024,
    false_color: bool = False
) -> str:
    """Create a browser-ready base64 PNG visual proxy from multi-band or single-band raster data.
    
    LABEL: Visualization Preview — Original TIFF preserved for analysis.
    """
    pil_img = build_preview_pil_image(raster_data, metadata, max_dim=max_dim, false_color=false_color)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_str}"


def generate_preview_file(
    raster_data: np.ndarray,
    metadata: RasterMetadata,
    output_png_path: str,
    max_dim: int = 1024,
    false_color: bool = False
) -> str:
    """Generate a separate PNG preview file saved to disk for human UI visualization.
    
    CRITICAL: Never modifies or overwrites the original scientific GeoTIFF.
    LABEL: Visualization Preview — Original TIFF preserved for analysis.
    
    Args:
        raster_data: Raw multi-band numpy array read from original TIFF
        metadata: RasterMetadata describing the dataset
        output_png_path: Absolute destination path for the preview PNG
        max_dim: Maximum edge dimension for display proxy
        false_color: Optional NIR false-color flag
        
    Returns:
        The output_png_path where preview was saved.
    """
    import os
    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    pil_img = build_preview_pil_image(raster_data, metadata, max_dim=max_dim, false_color=false_color)
    pil_img.save(output_png_path, format="PNG", optimize=True)
    return output_png_path


def create_mask_overlay_proxy(
    base_rgb_array: np.ndarray,
    mask_2d: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 255),
    alpha: float = 0.45
) -> str:
    """Create a semi-transparent colored mask overlay atop the satellite scene."""
    if base_rgb_array.dtype != np.uint8:
        base_rgb = normalize_band_to_uint8(base_rgb_array)
    else:
        base_rgb = base_rgb_array.copy()

    if base_rgb.ndim == 2:
        base_rgb = np.stack([base_rgb, base_rgb, base_rgb], axis=-1)

    h, w = base_rgb.shape[:2]
    # Resize mask if dimensions differ slightly due to resampling
    if mask_2d.shape != (h, w):
        mask_pil = Image.fromarray((mask_2d > 0).astype(np.uint8) * 255)
        mask_pil = mask_pil.resize((w, h), Image.Resampling.NEAREST)
        mask_binary = np.array(mask_pil) > 0
    else:
        mask_binary = mask_2d > 0

    overlay = base_rgb.copy()
    overlay[mask_binary] = (
        (1.0 - alpha) * base_rgb[mask_binary] + alpha * np.array(color)
    ).astype(np.uint8)

    pil_img = Image.fromarray(overlay)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64_str}"
