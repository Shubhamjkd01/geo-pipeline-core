"""Dedicated Verification Tests for GeoChat-7B RS-VQA Specialist Integration.

Tests VLM task detection, bounding box regex extraction and normalization,
adapter prediction contracts, and Model Registry dynamic resolution.
"""
import asyncio
import pytest

from backend.app.schemas.contracts import StandardSpecialistInput
from backend.app.specialists.rs_vqa import (
    RemoteSensingVqaAdapter,
    extract_bounding_boxes,
    detect_vlm_task_type
)
from backend.app.runtimes.local_python_driver import LocalPythonRuntimeDriver
from backend.app.registry.model_registry import ModelRegistry
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.router.orchestrator import CapabilityOrchestrator
from backend.app.schemas.query import SatQueryRequest


def test_geochat_task_detection():
    """Verify automatic VLM subtask detection from user query."""
    assert detect_vlm_task_type("Locate the airport runways in this satellite image") == "grounding"
    assert detect_vlm_task_type("Find all residential buildings") == "grounding"
    assert detect_vlm_task_type("Where is the agricultural zone?") == "grounding"
    assert detect_vlm_task_type("Describe the landscape and land cover") == "captioning"
    assert detect_vlm_task_type("Caption this satellite scene") == "captioning"
    assert detect_vlm_task_type("What is the predominant water body type?") == "vqa"
    assert detect_vlm_task_type("Is there any evidence of deforestation?") == "vqa"


def test_bounding_box_extraction_and_normalization():
    """Verify regex extraction of [ymin, xmin, ymax, xmax] coordinates normalized from 1000 to 1.0."""
    sample_text = (
        "In this satellite scene, industrial warehouses are located at [150, 200, 350, 450] "
        "and a water body is situated at [600, 750, 900, 980]."
    )
    boxes = extract_bounding_boxes(sample_text)
    assert len(boxes) == 2
    
    # Box 1
    assert boxes[0]["box_id"] == "bbox_1"
    assert boxes[0]["raw_coords_1000"] == [150, 200, 350, 450]
    assert boxes[0]["normalized_coords"]["ymin"] == 0.15
    assert boxes[0]["normalized_coords"]["xmin"] == 0.20
    assert boxes[0]["normalized_coords"]["ymax"] == 0.35
    assert boxes[0]["normalized_coords"]["xmax"] == 0.45

    # Box 2
    assert boxes[1]["box_id"] == "bbox_2"
    assert boxes[1]["normalized_coords"]["ymin"] == 0.60
    assert boxes[1]["normalized_coords"]["xmax"] == 0.98

    # Text with no coordinates
    empty_text = "The scene contains uniform dense forest without distinct manmade features."
    assert len(extract_bounding_boxes(empty_text)) == 0


def test_geochat_adapter_execution():
    """Verify RemoteSensingVqaAdapter output contracts and evidence generation."""
    driver = LocalPythonRuntimeDriver({})
    adapter = RemoteSensingVqaAdapter(
        config={
            "id": "rs_vqa_geochat_7b",
            "version": "1.0.0",
            "capability": "single_image_remote_sensing_vqa",
            "checkpoint": {"id": "MBZUAI/geochat-7b"}
        },
        runtime_driver=driver
    )

    req = StandardSpecialistInput(
        request_id="geochat-test-01",
        capability="single_image_remote_sensing_vqa",
        query="Locate the coastal water body and describe the port infrastructure",
        images={"image": "base64_encoded_satellite_image_bytes"}
    )

    output = asyncio.run(adapter.predict(req))
    assert output.status == "success"
    assert output.model_id == "rs_vqa_geochat_7b"
    assert output.capability == "single_image_remote_sensing_vqa"
    assert output.confidence >= 0.0 and output.confidence <= 1.0
    assert len(output.evidence) >= 1
    assert "MBZUAI/geochat-7b" in output.metadata["model_source"]


def test_geochat_input_validation_failures():
    """Verify adapter rejects empty queries or missing images gracefully."""
    driver = LocalPythonRuntimeDriver({})
    adapter = RemoteSensingVqaAdapter(
        config={"id": "rs_vqa_geochat_7b", "version": "1.0.0", "capability": "single_image_remote_sensing_vqa"},
        runtime_driver=driver
    )

    # Empty query
    req_no_query = StandardSpecialistInput(
        request_id="vqa-fail-01",
        capability="single_image_remote_sensing_vqa",
        query="",
        images={"image": "img_bytes"}
    )
    res = asyncio.run(adapter.predict(req_no_query))
    assert res.status == "failed"
    assert "Query cannot be empty" in res.answer

    # Missing images
    req_no_image = StandardSpecialistInput(
        request_id="vqa-fail-02",
        capability="single_image_remote_sensing_vqa",
        query="Describe this scene",
        images={}
    )
    res = asyncio.run(adapter.predict(req_no_image))
    assert res.status == "failed"
    assert "At least one satellite image" in res.answer


def test_model_registry_geochat_routing():
    """Verify that capability 'single_image_remote_sensing_vqa' dynamically routes to EarthMind-4B."""
    cap_reg = CapabilityRegistry("config/capabilities.yaml")
    model_reg = ModelRegistry("config/models.yaml")
    orchestrator = CapabilityOrchestrator(cap_reg, model_reg)

    active_model = model_reg.get_active_model_for_capability("single_image_remote_sensing_vqa")
    assert active_model is not None
    assert active_model.id == "rs_vqa_earthmind_4b"

    req = SatQueryRequest(
        query="What is the type of infrastructure and terrain visible in this satellite scene?",
        images={"image": "satellite_rgb_bytes"}
    )

    response = asyncio.run(orchestrator.execute_query(req))
    assert response.status in ("success", "partial", "failed")
    assert response.model_id == "rs_vqa_earthmind_4b"
    assert len(response.trace.steps) >= 4
