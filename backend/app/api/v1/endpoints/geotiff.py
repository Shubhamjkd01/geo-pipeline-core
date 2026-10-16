"""GeoTIFF Ingestion, Validation, Storage, Preview Generation, and Analysis API.

Ensures the uploaded original GeoTIFF/TIFF is preserved untouched as the immutable
source of truth for analysis. Generates separate display-only PNG previews for the frontend.
"""
import os
import io
import base64
import logging
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, UploadFile, File, HTTPException, Response, Request, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.app.geospatial.geotiff_reader import GeoTiffReader
from backend.app.geospatial.visualization import create_rgb_visual_proxy, generate_preview_file
from backend.app.geospatial.raster_preprocessor import RasterPreprocessor
from backend.app.geospatial.raster_metadata import RasterMetadata
from backend.app.geospatial.raster_storage import RasterStorage, ALLOWED_EXTENSIONS
from backend.app.geospatial.registration import verify_pair_coregistration
from backend.app.schemas.query import SatQueryRequest
from backend.app.schemas.response import SatQueryResponse

logger = logging.getLogger("satquery.api.geotiff")
router = APIRouter()


class MaskExportRequest(BaseModel):
    """Payload to export a segmentation mask as a georeferenced GeoTIFF."""
    mask: List[List[int]]
    reference_metadata: Dict[str, Any]


class PairValidationRequest(BaseModel):
    """Payload to validate spatial compatibility between two uploaded TIFFs."""
    file_id_1: str = Field(..., description="File ID of the first raster (e.g. T1 or Optical)")
    file_id_2: str = Field(..., description="File ID of the second raster (e.g. T2 or SAR)")
    pair_type: str = Field(default="bitemporal", description="Analysis mode: 'bitemporal' or 'optical_sar'")


class AnalyzeRequest(BaseModel):
    """Payload to trigger analysis on validated GeoTIFFs."""
    mode: str = Field(default="single", description="Analysis mode: 'single', 'bitemporal', or 'optical_sar'")
    file_id: Optional[str] = Field(default=None, description="File ID for single image analysis")
    t1_file_id: Optional[str] = Field(default=None, description="T1 baseline file ID for bi-temporal analysis")
    t2_file_id: Optional[str] = Field(default=None, description="T2 target file ID for bi-temporal analysis")
    optical_file_id: Optional[str] = Field(default=None, description="Optical file ID for Optical+SAR analysis")
    sar_file_id: Optional[str] = Field(default=None, description="SAR file ID for Optical+SAR analysis")
    query: str = Field(default="Analyze geospatial features and synthesize evidence.", description="Natural language query")


# ==============================================================================
# 1. CORE UPLOAD & VALIDATION ENDPOINT
# ==============================================================================

def _process_and_save_geotiff(content: bytes, filename: str) -> Dict[str, Any]:
    """Internal helper to validate, store untouched original, generate preview, and save metadata."""
    if not RasterStorage.is_valid_extension(filename):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format for '{filename}'. Only .tif and .tiff files are accepted."
        )

    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    file_id = None
    try:
        # Store original TIFF untouched
        file_id, orig_path, sha256_hash = RasterStorage.save_original(content, filename)

        # Open and validate with Rasterio
        reader = GeoTiffReader(orig_path, filename=filename, file_id=file_id)
        data, metadata = reader.read_raster_data()

        # Generate separate PNG preview for human visualization
        preview_path = RasterStorage.get_preview_path(file_id)
        generate_preview_file(data, metadata, preview_path, max_dim=1024)

        # Save metadata
        meta_dict = metadata.to_normalized_dict()
        meta_dict["sha256"] = sha256_hash
        meta_dict["original_path"] = orig_path
        RasterStorage.save_metadata(file_id, meta_dict)

        preview_url = f"/api/v1/geotiff/preview/{file_id}"

        return {
            "file_id": file_id,
            "filename": metadata.filename,
            "format": metadata.format,
            "width": metadata.width,
            "height": metadata.height,
            "bands": metadata.bands,
            "dtype": metadata.dtype,
            "crs": metadata.crs,
            "resolution": list(metadata.resolution),
            "bounds": metadata.bounds,
            "nodata": metadata.nodata,
            "driver": metadata.driver,
            "modality": metadata.modality,
            "sensor": metadata.sensor,
            "acquisition_time": metadata.acquisition_time,
            "preview_url": preview_url,
            "validation": {
                "format_valid": True,
                "georeferenced": metadata.is_georeferenced,
                "readable": True,
                "driver": metadata.driver
            },
            "metadata": meta_dict,
            "status": "ready"
        }

    except ValueError as val_err:
        if file_id:
            RasterStorage.cleanup(file_id)
        logger.warning("Validation rejected for %s: %s", filename, val_err)
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as exc:
        if file_id:
            RasterStorage.cleanup(file_id)
        logger.error("Failed to ingest GeoTIFF %s: %s", filename, exc, exc_info=True)
        raise HTTPException(status_code=400, detail=f"Invalid or unreadable GeoTIFF/TIFF file: {str(exc)}")


@router.post("/upload")
async def upload_geotiff(file: UploadFile = File(...)):
    """Upload, validate, and preserve a satellite GeoTIFF/TIFF file."""
    filename = file.filename or "unknown.tif"
    try:
        content = await file.read()
    except Exception as read_err:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded file: {read_err}")

    return _process_and_save_geotiff(content, filename)


@router.post("/load-sample")
async def load_sample_geotiff(sample_id: str = Query("sentinel2")):
    """Load a real GeoTIFF from the bundled samples directory for instant demonstration."""
    sample_map = {
        "sentinel2": "data/geotiff_samples/Sentinel_RGB_HighRes.tif",
        "bitemporal_t1": "data/geotiff_samples/BiTemporal_T1_Baseline_PreFlood.tif",
        "bitemporal_t2": "data/geotiff_samples/BiTemporal_T2_Target_PostFlood.tif",
        "sar_vh": "data/geotiff_samples/Sentinel1_SAR_VH_Radar.tif",
        "sar_vv": "data/geotiff_samples/Sentinel1_SAR_VV_Radar.tif",
        "optical": "data/sample_RGB_geotiff.tif"
    }
    rel_path = sample_map.get(sample_id.lower())
    if not rel_path or not os.path.isfile(rel_path):
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    with open(rel_path, "rb") as f:
        content = f.read()

    filename = os.path.basename(rel_path)
    return _process_and_save_geotiff(content, filename)


# ==============================================================================
# 2. PREVIEW & METADATA RETRIEVAL
# ==============================================================================

@router.get("/preview/{file_id}")
async def get_geotiff_preview(file_id: str):
    """Retrieve the generated display-only visualization preview PNG."""
    preview_path = RasterStorage.get_preview_path(file_id)
    if not os.path.isfile(preview_path):
        raise HTTPException(status_code=404, detail=f"Preview for file_id '{file_id}' not found.")
    return FileResponse(
        preview_path,
        media_type="image/png",
        headers={"X-Visualization-Notice": "Visualization Preview - Original TIFF preserved for analysis"}
    )


@router.get("/metadata/{file_id}")
async def get_geotiff_metadata(file_id: str):
    """Retrieve stored metadata for an uploaded GeoTIFF."""
    meta = RasterStorage.get_metadata(file_id)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Metadata for file_id '{file_id}' not found.")
    return meta


# ==============================================================================
# 3. PAIR COMPATIBILITY VALIDATION
# ==============================================================================

@router.post("/validate-pair")
async def validate_raster_pair(payload: PairValidationRequest):
    """Validate spatial, CRS, and temporal compatibility between two GeoTIFFs."""
    meta1_dict = RasterStorage.get_metadata(payload.file_id_1)
    if not meta1_dict:
        raise HTTPException(status_code=404, detail=f"First raster file_id '{payload.file_id_1}' not found.")

    meta2_dict = RasterStorage.get_metadata(payload.file_id_2)
    if not meta2_dict:
        raise HTTPException(status_code=404, detail=f"Second raster file_id '{payload.file_id_2}' not found.")

    meta1 = RasterMetadata(**meta1_dict)
    meta2 = RasterMetadata(**meta2_dict)

    result = verify_pair_coregistration(meta1, meta2, pair_type=payload.pair_type)
    return {
        "pair_type": payload.pair_type,
        "compatible": result["compatible"],
        "overlap_ratio": result.get("overlap_ratio", 0.0),
        "requires_reprojection": result.get("requires_reprojection", False),
        "crs1": meta1.crs,
        "crs2": meta2.crs,
        "temporal_baseline": result.get("temporal_baseline"),
        "details": result.get("details", ""),
        "error": result.get("error")
    }


# ==============================================================================
# 4. CLEAN ANALYSIS INTERFACES (Matching Requirement Section 13)
# ==============================================================================

async def analyze_single_image(file_id: str, query: str, request: Request) -> SatQueryResponse:
    """Execute analysis for a single GeoTIFF raster using original preserved file."""
    orig_path = RasterStorage.get_original_path(file_id)
    if not orig_path:
        raise HTTPException(status_code=404, detail=f"Original TIFF for file_id '{file_id}' not found in storage.")

    orchestrator = request.app.state.orchestrator
    query_req = SatQueryRequest(
        query=query,
        capability_override="single_image_remote_sensing_vqa",
        images={"primary_raster": orig_path},
        metadata={"file_id": file_id, "source_type": "original_geotiff"}
    )
    resp = await orchestrator.execute_query(query_req)
    meta_dict = RasterStorage.get_metadata(file_id)
    if meta_dict:
        resp.metadata["primary_raster_metadata"] = meta_dict
        resp.metadata["geotiff_metadata"] = meta_dict
    return resp


async def analyze_bitemporal(t1_file_id: str, t2_file_id: str, query: str, request: Request) -> SatQueryResponse:
    """Execute bi-temporal change analysis using original preserved T1 and T2 GeoTIFFs."""
    t1_path = RasterStorage.get_original_path(t1_file_id)
    t2_path = RasterStorage.get_original_path(t2_file_id)
    if not t1_path or not t2_path:
        raise HTTPException(status_code=404, detail="One or both temporal TIFF files not found in storage.")

    # Validate compatibility before analysis
    meta1_dict = RasterStorage.get_metadata(t1_file_id)
    meta2_dict = RasterStorage.get_metadata(t2_file_id)
    if meta1_dict and meta2_dict:
        comp_check = verify_pair_coregistration(
            RasterMetadata(**meta1_dict),
            RasterMetadata(**meta2_dict),
            pair_type="bitemporal"
        )
        if not comp_check["compatible"]:
            raise HTTPException(status_code=400, detail=comp_check.get("error") or "Incompatible bi-temporal pair.")

    orchestrator = request.app.state.orchestrator
    query_req = SatQueryRequest(
        query=query,
        capability_override="bi_temporal_change_analysis",
        images={"t1": t1_path, "t2": t2_path},
        metadata={"t1_file_id": t1_file_id, "t2_file_id": t2_file_id, "source_type": "original_geotiff"}
    )
    resp = await orchestrator.execute_query(query_req)
    if meta1_dict:
        resp.metadata["primary_raster_metadata"] = meta1_dict
    if meta2_dict:
        resp.metadata["secondary_raster_metadata"] = meta2_dict
    return resp


async def analyze_optical_sar(optical_file_id: str, sar_file_id: str, query: str, request: Request) -> SatQueryResponse:
    """Execute Optical + SAR fusion analysis using original preserved GeoTIFFs."""
    opt_path = RasterStorage.get_original_path(optical_file_id)
    sar_path = RasterStorage.get_original_path(sar_file_id)
    if not opt_path or not sar_path:
        raise HTTPException(status_code=404, detail="One or both Optical/SAR TIFF files not found in storage.")

    # Validate compatibility before analysis
    meta1_dict = RasterStorage.get_metadata(optical_file_id)
    meta2_dict = RasterStorage.get_metadata(sar_file_id)
    if meta1_dict and meta2_dict:
        comp_check = verify_pair_coregistration(
            RasterMetadata(**meta1_dict),
            RasterMetadata(**meta2_dict),
            pair_type="optical_sar"
        )
        if not comp_check["compatible"]:
            raise HTTPException(status_code=400, detail=comp_check.get("error") or "Incompatible Optical + SAR pair.")

    orchestrator = request.app.state.orchestrator
    query_req = SatQueryRequest(
        query=query,
        capability_override="optical_sar_classification",
        images={"optical": opt_path, "sar": sar_path},
        metadata={"optical_file_id": optical_file_id, "sar_file_id": sar_file_id, "source_type": "original_geotiff"}
    )
    resp = await orchestrator.execute_query(query_req)
    if meta1_dict:
        resp.metadata["primary_raster_metadata"] = meta1_dict
    if meta2_dict:
        resp.metadata["secondary_raster_metadata"] = meta2_dict
    return resp


@router.post("/analyze", response_model=SatQueryResponse)
async def analyze_geotiff_pipeline(payload: AnalyzeRequest, request: Request):
    """Unified analysis endpoint routing to single, bitemporal, or optical+sar pipelines."""
    if payload.mode == "single":
        if not payload.file_id:
            raise HTTPException(status_code=400, detail="Single image mode requires 'file_id'.")
        return await analyze_single_image(payload.file_id, payload.query, request)

    elif payload.mode == "bitemporal":
        if not payload.t1_file_id or not payload.t2_file_id:
            raise HTTPException(status_code=400, detail="Bi-temporal mode requires both 't1_file_id' and 't2_file_id'.")
        return await analyze_bitemporal(payload.t1_file_id, payload.t2_file_id, payload.query, request)

    elif payload.mode == "optical_sar":
        if not payload.optical_file_id or not payload.sar_file_id:
            raise HTTPException(status_code=400, detail="Optical + SAR mode requires both 'optical_file_id' and 'sar_file_id'.")
        return await analyze_optical_sar(payload.optical_file_id, payload.sar_file_id, payload.query, request)

    else:
        raise HTTPException(status_code=400, detail=f"Unsupported analysis mode: {payload.mode}")


# ==============================================================================
# 5. LEGACY INSPECT & MASK EXPORT
# ==============================================================================

@router.post("/inspect")
async def inspect_geotiff(file: UploadFile = File(...)):
    """Inspect an uploaded GeoTIFF raster using rasterio, extract full metadata, and generate a visual proxy."""
    try:
        content = await file.read()
        reader = GeoTiffReader(content, filename=file.filename)
        data, metadata = reader.read_raster_data()
        preview_url = create_rgb_visual_proxy(data, metadata, max_dim=1024)

        return {
            "filename": metadata.filename,
            "format": metadata.format,
            "crs": metadata.crs or "Unknown CRS",
            "resolution": list(metadata.resolution),
            "bounds": metadata.bounds,
            "width": metadata.width,
            "height": metadata.height,
            "band_count": metadata.bands,
            "band_descriptions": metadata.band_descriptions,
            "modality": metadata.modality,
            "sensor": metadata.sensor,
            "acquisition_time": metadata.acquisition_time,
            "driver": metadata.driver,
            "preview_url": preview_url,
            "metadata": metadata.to_normalized_dict()
        }
    except Exception as exc:
        logger.error("Failed to inspect GeoTIFF %s: %s", file.filename, exc, exc_info=True)
        raise HTTPException(status_code=400, detail=f"GeoTIFF ingestion failed: {str(exc)}")


@router.post("/export_mask")
async def export_geotiff_mask(payload: MaskExportRequest):
    """Export a predicted 2D segmentation mask to a georeferenced GeoTIFF retaining original CRS and transform."""
    try:
        import numpy as np
        mask_arr = np.array(payload.mask, dtype=np.uint8)
        meta = RasterMetadata(**payload.reference_metadata)
        geotiff_bytes = RasterPreprocessor.export_mask_to_geotiff(mask_arr, meta)

        return Response(
            content=geotiff_bytes,
            media_type="image/tiff",
            headers={"Content-Disposition": f'attachment; filename="predicted_mask_{meta.filename}"'}
        )
    except Exception as err:
        logger.error("Mask export failed: %s", err, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Mask export failed: {str(err)}")
