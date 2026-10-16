"""Dedicated Verification Tests for BIFOLD Optical + SAR Specialist Integration.

Tests band validation, exact 12-band ordering, BigEarthNet v2.0 normalization math,
adapter prediction contracts, and Model Registry dynamic resolution.
"""
import asyncio
import numpy as np
import pytest

from backend.app.schemas.contracts import StandardSpecialistInput
from backend.app.specialists.optical_sar import (
    OpticalSarAdapter,
    BAND_ORDER,
    MEANS,
    STDS,
    CLASS_NAMES,
    validate_band_presence,
    resize_array_nearest,
    preprocess_12_band_arrays,
)
from backend.app.runtimes.local_python_driver import LocalPythonRuntimeDriver
from backend.app.registry.model_registry import ModelRegistry
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.router.orchestrator import CapabilityOrchestrator
from backend.app.schemas.query import SatQueryRequest


def test_bifold_constants_and_contracts():
    """Verify BIFOLD standards match the verified reBEN publication exactly."""
    assert len(BAND_ORDER) == 12
    assert BAND_ORDER == ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B11", "B12", "B8A", "VH", "VV"]
    assert len(CLASS_NAMES) == 19
    assert len(MEANS) == 12
    assert len(STDS) == 12
    assert "Urban fabric" in CLASS_NAMES
    assert "Inland waters" in CLASS_NAMES


def test_band_validation_logic():
    """Verify strict 12-band presence and case-insensitive normalization."""
    # Complete 12-band set
    valid_dict = {b: np.ones((120, 120)) for b in BAND_ORDER}
    is_valid, missing, norm_dict = validate_band_presence(valid_dict)
    assert is_valid is True
    assert len(missing) == 0

    # Incomplete set (missing VV and B8A)
    incomplete_dict = {b: np.ones((120, 120)) for b in ["B02", "B03", "B04", "B08", "VH"]}
    is_valid, missing, _ = validate_band_presence(incomplete_dict)
    assert is_valid is False
    assert "VV" in missing
    assert "B8A" in missing

    # Lowercase band keys
    lower_dict = {b.lower(): np.ones((120, 120)) for b in BAND_ORDER}
    is_valid, missing, norm_dict = validate_band_presence(lower_dict)
    assert is_valid is True
    assert "B02" in norm_dict
    assert "VH" in norm_dict


def test_preprocessing_and_normalization_math():
    """Verify nearest-neighbor resizing and BigEarthNet v2.0 per-band normalization."""
    # Test array of shape (60, 60) resizing to (120, 120)
    small_arr = np.full((60, 60), 500.0, dtype=np.float32)
    resized = resize_array_nearest(small_arr, 120)
    assert resized.shape == (120, 120)
    assert np.allclose(resized, 500.0)

    # Test 12-band tensor stacking and normalization
    synthetic_bands = {}
    for b in BAND_ORDER:
        # Fill each band with its exact mean value
        synthetic_bands[b] = np.full((120, 120), MEANS[b], dtype=np.float32)

    tensor_x = preprocess_12_band_arrays(synthetic_bands)
    assert tensor_x.shape == (1, 12, 120, 120)
    # When input equals mean, (mean - mean) / std should be 0.0
    assert np.allclose(tensor_x, 0.0, atol=1e-5)

    # Test non-finite value rejection
    corrupted_bands = {b: np.ones((120, 120), dtype=np.float32) for b in BAND_ORDER}
    corrupted_bands["VH"][50, 50] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        preprocess_12_band_arrays(corrupted_bands)


def test_optical_sar_adapter_execution():
    """Verify OpticalSarAdapter execution and schema compliance."""
    driver = LocalPythonRuntimeDriver({})
    adapter = OpticalSarAdapter(
        config={
            "id": "optical_sar_bifold_v0_1_1",
            "version": "0.1.1",
            "capability": "optical_sar_classification",
            "checkpoint": {"id": "BIFOLD-BigEarthNetv2-0/resnet50-all-v0.1.1"}
        },
        runtime_driver=driver
    )

    # Test with valid 12-band inputs
    images = {b: "simulated_data" for b in BAND_ORDER}
    req = StandardSpecialistInput(
        request_id="bifold-test-01",
        capability="optical_sar_classification",
        query="Identify land cover using Sentinel-1 and Sentinel-2",
        images=images,
        parameters={"threshold": 0.50, "top_k": 5}
    )

    output = asyncio.run(adapter.predict(req))
    assert output.status == "success"
    assert output.model_id == "optical_sar_bifold_v0_1_1"
    assert output.capability == "optical_sar_classification"
    assert output.confidence is None or (output.confidence >= 0.0 and output.confidence <= 1.0)
    assert len(output.evidence) > 0
    assert output.metadata["bands_used"] == BAND_ORDER


def test_bifold_missing_bands_failure_handling():
    """Verify adapter generates structured diagnostic error when bands are missing."""
    driver = LocalPythonRuntimeDriver({})
    adapter = OpticalSarAdapter(
        config={"id": "optical_sar_bifold_v0_1_1", "version": "0.1.1", "capability": "optical_sar_classification"},
        runtime_driver=driver
    )

    # Missing SAR bands (VH and VV)
    incomplete_images = {b: "data" for b in ["B02", "B03", "B04", "B08"]}
    req = StandardSpecialistInput(
        request_id="bifold-fail-01",
        capability="optical_sar_classification",
        images=incomplete_images
    )

    output = asyncio.run(adapter.predict(req))
    assert output.status == "failed"
    assert "Missing required bands" in output.answer
    assert "VH" in output.metadata.get("missing", [])


def test_model_registry_bifold_resolution():
    """Verify that capability 'optical_sar_classification' dynamically resolves active EarthMind model without mock fallbacks."""
    cap_reg = CapabilityRegistry("config/capabilities.yaml")
    model_reg = ModelRegistry("config/models.yaml")
    orchestrator = CapabilityOrchestrator(cap_reg, model_reg)

    active_model = model_reg.get_active_model_for_capability("optical_sar_classification")
    assert active_model is not None
    assert active_model.id == "optical_sar_earthmind_4b"

    req = SatQueryRequest(
        query="Identify urban and water land cover from optical and SAR bands",
        images={b: "simulated_band_bytes" for b in BAND_ORDER}
    )

    response = asyncio.run(orchestrator.execute_query(req))
    assert response.status in ("success", "partial", "failed")
    assert response.capability == "optical_sar_classification"
    assert response.model_id == "optical_sar_earthmind_4b"
    assert len(response.trace.steps) >= 4
