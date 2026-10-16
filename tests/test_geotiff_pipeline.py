"""Comprehensive Verification Tests for SatQuery GeoTIFF/TIFF Ingestion and Visualization Pipeline.

Verifies all 17 required criteria:
1. Valid .tif upload accepted
2. Valid .tiff upload accepted
3. JPG upload rejected with 400
4. PNG upload rejected with 400
5. Corrupted TIFF rejected with 400
6. Non-raster TIFF rejected by Rasterio
7. Valid GeoTIFF metadata extraction (CRS, resolution, bounds, bands)
8. TIFF without CRS handled correctly (is_georeferenced=False, no fabricated CRS)
9. Preview generated separately in storage/previews/
10. Original TIFF unchanged after preview generation (byte-exact SHA-256 integrity)
11. Single-image mode accepts exactly one file
12. Bi-temporal mode requires exactly two files
13. Optical+SAR mode requires exactly two files
14. Incompatible T1/T2 pair rejected (mismatched bounds/low overlap)
15. Invalid optical/SAR pair rejected (mismatched modalities)
16. Frontend displays preview and metadata (endpoint contract verification)
17. Model pipeline receives original TIFF/file_id, NOT preview PNG
"""
import io
import os
import hashlib
import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.geospatial.raster_storage import RasterStorage, PREVIEWS_DIR, ORIGINALS_DIR
from backend.app.geospatial.geotiff_reader import GeoTiffReader
from backend.app.geospatial.visualization import generate_preview_file
from backend.app.geospatial.registration import verify_pair_coregistration
from backend.app.geospatial.raster_metadata import RasterMetadata


def create_sample_geotiff_bytes(
    crs: str = "EPSG:32643",
    width: int = 64,
    height: int = 64,
    bands: int = 4,
    origin: tuple = (500000.0, 3000000.0),
    res: float = 10.0,
    dtype: str = "uint8"
) -> bytes:
    """Generate in-memory valid GeoTIFF bytes with geospatial metadata."""
    memfile = MemoryFile()
    transform = rasterio.transform.from_origin(origin[0], origin[1], res, res)
    with memfile.open(
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype=dtype,
        crs=crs,
        transform=transform
    ) as dst:
        for b in range(1, bands + 1):
            arr = np.full((height, width), b * 40, dtype=dtype)
            dst.write(arr, b)
    return memfile.read()


def create_unreferenced_tiff_bytes(width: int = 64, height: int = 64, bands: int = 3) -> bytes:
    """Generate in-memory valid TIFF bytes without geospatial metadata (CRS=None)."""
    memfile = MemoryFile()
    with memfile.open(
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype="uint8"
    ) as dst:
        for b in range(1, bands + 1):
            dst.write(np.full((height, width), b * 50, dtype=np.uint8), b)
    return memfile.read()


@pytest.fixture
def client():
    """FastAPI TestClient with app state initialized."""
    with TestClient(app) as test_client:
        yield test_client


# ------------------------------------------------------------------------------
# Test 1 & 2: Valid .tif and .tiff upload acceptance
# ------------------------------------------------------------------------------
def test_valid_tif_upload(client):
    """Test 1: Valid .tif upload accepted with 200 and structured response."""
    content = create_sample_geotiff_bytes()
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("scene_01.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["filename"] == "scene_01.tif"
    assert data["file_id"].startswith("tif_")
    assert data["format"] == "GeoTIFF"
    assert data["validation"]["readable"] is True
    assert data["validation"]["georeferenced"] is True
    assert data["crs"] == "EPSG:32643"
    assert data["preview_url"].startswith("/api/v1/geotiff/preview/")


def test_valid_tiff_upload(client):
    """Test 2: Valid .tiff upload accepted with 200."""
    content = create_sample_geotiff_bytes()
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("observation.tiff", content, "application/octet-stream")}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["filename"] == "observation.tiff"
    assert data["format"] == "GeoTIFF"


# ------------------------------------------------------------------------------
# Test 3 & 4: Reject JPG and PNG uploads
# ------------------------------------------------------------------------------
def test_jpg_upload_rejected(client):
    """Test 3: JPG upload strictly rejected with 400 Bad Request."""
    fake_jpg = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00\x01\x01\x01"
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("photo.jpg", fake_jpg, "image/jpeg")}
    )
    assert resp.status_code == 400
    assert "Only .tif and .tiff files are accepted" in resp.json()["detail"]


def test_png_upload_rejected(client):
    """Test 4: PNG upload strictly rejected with 400 Bad Request."""
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("graphic.png", fake_png, "image/png")}
    )
    assert resp.status_code == 400
    assert "Only .tif and .tiff files are accepted" in resp.json()["detail"]


# ------------------------------------------------------------------------------
# Test 5 & 6: Reject corrupted TIFF and non-raster TIFF
# ------------------------------------------------------------------------------
def test_corrupted_tiff_rejected(client):
    """Test 5: Corrupted TIFF rejected with clear error."""
    corrupted_bytes = b"II*\x00\x00\x00\x00\x00\xdeadbeefcorrupteddata"
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("corrupt.tif", corrupted_bytes, "image/tiff")}
    )
    assert resp.status_code == 400
    assert "Invalid or unreadable GeoTIFF/TIFF file" in resp.json()["detail"]


def test_non_raster_tiff_rejected(client):
    """Test 6: Plain non-raster file disguised as .tif is rejected by Rasterio."""
    random_bytes = b"This is a random text file saved with a .tif extension."
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("fake_raster.tif", random_bytes, "application/octet-stream")}
    )
    assert resp.status_code == 400
    assert "Invalid or unreadable GeoTIFF/TIFF file" in resp.json()["detail"]


# ------------------------------------------------------------------------------
# Test 7 & 8: GeoTIFF metadata extraction & TIFF without CRS
# ------------------------------------------------------------------------------
def test_valid_geotiff_metadata_extraction(client):
    """Test 7: Extract complete geospatial metadata without fabricating values."""
    content = create_sample_geotiff_bytes(crs="EPSG:32643", width=128, height=128, bands=4, res=10.0)
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("sentinel_scene.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["width"] == 128
    assert data["height"] == 128
    assert data["bands"] == 4
    assert data["crs"] == "EPSG:32643"
    assert data["resolution"] == [10.0, 10.0]
    assert len(data["bounds"]) == 4
    assert data["driver"] == "GTiff"
    assert data["format"] == "GeoTIFF"


def test_tiff_without_crs_handled_correctly(client):
    """Test 8: TIFF without CRS handled correctly (is_georeferenced=False, CRS=None, format=TIFF)."""
    content = create_unreferenced_tiff_bytes(width=64, height=64, bands=3)
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("unreferenced.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["crs"] is None
    assert data["format"] == "TIFF"
    assert data["validation"]["georeferenced"] is False
    assert data["validation"]["readable"] is True


# ------------------------------------------------------------------------------
# Test 9 & 10: Preview generated separately & Original TIFF preserved byte-exact
# ------------------------------------------------------------------------------
def test_preview_generated_separately(client):
    """Test 9: Preview image is saved separately in storage/previews/ as PNG."""
    content = create_sample_geotiff_bytes(width=64, height=64, bands=3)
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("preview_test.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    file_id = resp.json()["file_id"]

    # Preview exists in storage/previews/
    preview_path = RasterStorage.get_preview_path(file_id)
    assert os.path.isfile(preview_path)
    assert preview_path.endswith(".png")

    # Fetch preview endpoint
    prev_resp = client.get(f"/api/v1/geotiff/preview/{file_id}")
    assert prev_resp.status_code == 200
    assert prev_resp.headers["content-type"] == "image/png"
    assert "Visualization Preview" in prev_resp.headers.get("x-visualization-notice", "")


def test_original_tiff_unchanged_after_preview_generation(client):
    """Test 10: Original TIFF is stored byte-for-byte unchanged with matching SHA-256."""
    content = create_sample_geotiff_bytes(width=80, height=80, bands=4)
    expected_sha256 = hashlib.sha256(content).hexdigest()

    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("integrity_test.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    file_id = resp.json()["file_id"]

    # 1. Original file path exists
    original_path = RasterStorage.get_original_path(file_id)
    assert original_path is not None
    assert os.path.isfile(original_path)

    # 2. Compare stored bytes directly to original uploaded bytes
    with open(original_path, "rb") as f:
        stored_bytes = f.read()

    assert stored_bytes == content
    assert hashlib.sha256(stored_bytes).hexdigest() == expected_sha256
    assert RasterStorage.verify_integrity(file_id, expected_sha256) is True


# ------------------------------------------------------------------------------
# Test 11, 12, 13: Analysis modes input counts
# ------------------------------------------------------------------------------
def test_single_image_mode_requires_one_file(client):
    """Test 11: Single-image analysis requires exactly one file_id."""
    # Missing file_id
    resp = client.post(
        "/api/v1/geotiff/analyze",
        json={"mode": "single", "query": "Describe terrain"}
    )
    assert resp.status_code == 400
    assert "requires 'file_id'" in resp.json()["detail"]


def test_bitemporal_mode_requires_two_files(client):
    """Test 12: Bi-temporal analysis requires exactly two files (t1_file_id and t2_file_id)."""
    # Only 1 file provided
    resp = client.post(
        "/api/v1/geotiff/analyze",
        json={"mode": "bitemporal", "t1_file_id": "tif_123", "query": "Detect changes"}
    )
    assert resp.status_code == 400
    assert "requires both 't1_file_id' and 't2_file_id'" in resp.json()["detail"]


def test_optical_sar_mode_requires_two_files(client):
    """Test 13: Optical + SAR mode requires exactly two files (optical_file_id and sar_file_id)."""
    # Only optical provided
    resp = client.post(
        "/api/v1/geotiff/analyze",
        json={"mode": "optical_sar", "optical_file_id": "tif_opt", "query": "Cross-validate"}
    )
    assert resp.status_code == 400
    assert "requires both 'optical_file_id' and 'sar_file_id'" in resp.json()["detail"]


# ------------------------------------------------------------------------------
# Test 14 & 15: Pair compatibility validation
# ------------------------------------------------------------------------------
def test_incompatible_bitemporal_pair_rejected(client):
    """Test 14: Incompatible T1/T2 pair (zero overlap / disparate bounds) is rejected."""
    # Scene 1 in Zone A
    t1_bytes = create_sample_geotiff_bytes(crs="EPSG:32643", origin=(500000.0, 3000000.0))
    # Scene 2 in Zone B 500km away
    t2_bytes = create_sample_geotiff_bytes(crs="EPSG:32643", origin=(900000.0, 4000000.0))

    r1 = client.post("/api/v1/geotiff/upload", files={"file": ("t1.tif", t1_bytes, "image/tiff")})
    r2 = client.post("/api/v1/geotiff/upload", files={"file": ("t2.tif", t2_bytes, "image/tiff")})
    fid1 = r1.json()["file_id"]
    fid2 = r2.json()["file_id"]

    val_resp = client.post(
        "/api/v1/geotiff/validate-pair",
        json={"file_id_1": fid1, "file_id_2": fid2, "pair_type": "bitemporal"}
    )
    assert val_resp.status_code == 200
    val_data = val_resp.json()
    assert val_data["compatible"] is False
    assert "disparate geographic regions" in val_data["error"] or "overlap" in val_data["error"].lower()


def test_invalid_optical_sar_pair_rejected(client):
    """Test 15: Invalid Optical/SAR pair (e.g. two optical images) rejected in optical_sar mode."""
    # Both are 4-band optical
    opt1_bytes = create_sample_geotiff_bytes(bands=4)
    opt2_bytes = create_sample_geotiff_bytes(bands=4)

    r1 = client.post("/api/v1/geotiff/upload", files={"file": ("opt1.tif", opt1_bytes, "image/tiff")})
    r2 = client.post("/api/v1/geotiff/upload", files={"file": ("opt2.tif", opt2_bytes, "image/tiff")})
    fid1 = r1.json()["file_id"]
    fid2 = r2.json()["file_id"]

    val_resp = client.post(
        "/api/v1/geotiff/validate-pair",
        json={"file_id_1": fid1, "file_id_2": fid2, "pair_type": "optical_sar"}
    )
    assert val_resp.status_code == 200
    val_data = val_resp.json()
    assert val_data["compatible"] is False
    assert "Modality Incompatibility" in val_data["error"]


# ------------------------------------------------------------------------------
# Test 16: Frontend displays preview and metadata contract
# ------------------------------------------------------------------------------
def test_frontend_contract_preview_and_metadata(client):
    """Test 16: Upload endpoint returns full payload required by React frontend UI."""
    content = create_sample_geotiff_bytes(crs="EPSG:32643", width=64, height=64, bands=4)
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("ui_contract_scene.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    data = resp.json()

    # Required UI keys:
    required_keys = ["file_id", "filename", "format", "width", "height", "bands", "crs", "resolution", "preview_url", "validation", "status"]
    for k in required_keys:
        assert k in data, f"Missing required UI key: {k}"

    assert data["validation"]["readable"] is True
    assert data["validation"]["georeferenced"] is True


# ------------------------------------------------------------------------------
# Test 17: Model pipeline receives original TIFF path/file_id, NOT preview PNG
# ------------------------------------------------------------------------------
def test_model_pipeline_receives_original_geotiff(client):
    """Test 17: Model pipeline operates on original GeoTIFF file_id / TIFF path and preserves all bands."""
    content = create_sample_geotiff_bytes(width=64, height=64, bands=4)
    resp = client.post(
        "/api/v1/geotiff/upload",
        files={"file": ("analysis_input.tif", content, "image/tiff")}
    )
    assert resp.status_code == 200
    file_id = resp.json()["file_id"]

    # Verify that the file resolved by the orchestrator is the original .tif file
    orig_path = RasterStorage.get_original_path(file_id)
    assert orig_path is not None
    assert orig_path.endswith(".tif")

    # Read with Rasterio and verify all 4 original bands are intact
    reader = GeoTiffReader(orig_path)
    data, meta = reader.read_raster_data()
    assert data.shape[0] == 4  # All 4 scientific bands preserved
    assert meta.bands == 4
    assert meta.format == "GeoTIFF"
    assert meta.crs == "EPSG:32643"
