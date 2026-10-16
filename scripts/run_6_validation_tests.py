"""SatQuery Official 6-Test Validation Script.

Executes the 6 mandatory validation tests against official EarthMind-4B and TEOChat
specialists deployed on Hugging Face Spaces (ZeroGPU) via SatQuery's End-to-End Orchestrator:

EarthMind Test 1: Optical image captioning/description
EarthMind Test 2: Building counting/VQA
EarthMind Test 3: Water body segmentation (prediction_masks)
EarthMind Test 4: S1 + S2 multisensor reasoning (predict_forward_multi)
TEOChat Test 1: T1 + T2 change detection ("What changed between these two dates?")
TEOChat Test 2: T1 + T2 built-up expansion ("Has the built-up area increased?")

Records for every test:
- Input image source/type
- Prompt
- Actual model response
- Presence of real bounding boxes or masks
- Confidence value (real or null - NEVER simulated)
- HTTP status code and latency
"""
import os
import sys
import time
import json
import base64
import asyncio
from typing import Dict, Any, Optional

# Set up project path
sys.path.insert(0, os.path.abspath("."))

from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry
from backend.app.router.orchestrator import CapabilityOrchestrator
from backend.app.schemas.query import SatQueryRequest


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    ext = "png" if path.lower().endswith(".png") else "jpeg"
    return f"data:image/{ext};base64,{base64.b64encode(data).decode('ascii')}"


async def run_orchestrator_test(
    orchestrator: CapabilityOrchestrator,
    test_id: str,
    name: str,
    query: str,
    images: Dict[str, str],
    image_desc: str,
    capability_override: Optional[str] = None
) -> Dict[str, Any]:
    print(f"\n{'='*70}")
    print(f"Executing: {name} [{test_id}]")
    print(f"Image Source: {image_desc}")
    print(f"Prompt: {query}")
    if capability_override:
        print(f"Capability Override: {capability_override}")
    print(f"{'='*70}")

    req = SatQueryRequest(
        query=query,
        images=images,
        capability_override=capability_override
    )

    t0 = time.time()
    result = {
        "test_id": test_id,
        "name": name,
        "image_source": image_desc,
        "prompt": query,
        "capability": None,
        "model_id": None,
        "status": None,
        "latency_ms": None,
        "response": None,
        "has_boxes": False,
        "has_masks": False,
        "confidence": None,
        "evidence_count": 0,
        "error": None
    }

    try:
        response = await orchestrator.execute_query(req)
        latency = (time.time() - t0) * 1000.0

        result["status"] = response.status
        result["capability"] = response.capability
        result["model_id"] = response.model_id
        result["latency_ms"] = round(latency, 2)
        result["response"] = response.answer
        result["confidence"] = response.confidence
        result["evidence_count"] = len(response.evidence)

        # Check evidence for real boxes and masks
        for ev in response.evidence:
            if ev.type == "spatial_grounding" or (ev.data and "boxes" in ev.data and ev.data["boxes"]):
                result["has_boxes"] = True
            if ev.type == "segmentation_mask" or (ev.data and "mask" in ev.data and ev.data["mask"]):
                result["has_masks"] = True

        print(f"[STATUS] {response.status.upper()} ({latency:.1f}ms)")
        print(f"[MODEL] {response.model_id} (v{response.model_version})")
        print(f"[PREDICTION] {response.answer[:300]}...")
        print(f"[BOXES DETECTED] {'Yes' if result['has_boxes'] else 'None'}")
        print(f"[MASK DETECTED] {'Yes' if result['has_masks'] else 'None'}")
        print(f"[CONFIDENCE] {response.confidence} (Real or Null)")

        if response.status == "failed" and response.trace and response.trace.primary_model_error:
            result["error"] = response.trace.primary_model_error
            print(f"[ERROR] {result['error']}")

    except Exception as e:
        latency = (time.time() - t0) * 1000.0
        result["latency_ms"] = round(latency, 2)
        result["error"] = str(e)
        result["status"] = "error"
        print(f"[EXCEPTION] {e} ({latency:.1f}ms)")

    return result


async def main():
    print("SatQuery Official Validation Suite - 6 Required Tests")
    print("Loading Capability and Model Registries...")
    cap_reg = CapabilityRegistry("config/capabilities.yaml")
    model_reg = ModelRegistry("config/models.yaml")
    orchestrator = CapabilityOrchestrator(cap_reg, model_reg)

    print("Encoding test satellite scenes...")
    img_opt1 = encode_image("data/sample_test_data/sample_satellite_rgb.png")
    img_opt2 = encode_image("data/sample_test_data/realistic_satellite_scene.png")
    img_sar = encode_image("data/sample_test_data/band_VV.png")
    img_t1 = encode_image("data/sample_test_data/bitemporal_t1_baseline.png")
    img_t2 = encode_image("data/sample_test_data/bitemporal_t2_target.png")

    results = []

    # 1. EarthMind Test 1: Optical image captioning/description
    r1 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="earthmind_test_1",
        name="EarthMind Test 1: Optical image captioning/description",
        query="Describe this satellite scene in detail, focusing on land cover types, vegetation, and infrastructure.",
        images={"image": img_opt1},
        image_desc="Optical RGB Scene (data/sample_test_data/sample_satellite_rgb.png)",
        capability_override="single_image_remote_sensing_vqa"
    )
    results.append(r1)

    # 2. EarthMind Test 2: Building counting/VQA
    r2 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="earthmind_test_2",
        name="EarthMind Test 2: Building counting/VQA",
        query="How many industrial or residential buildings are visible in this satellite scene?",
        images={"image": img_opt2},
        image_desc="Optical Satellite Scene with Buildings (data/sample_test_data/realistic_satellite_scene.png)",
        capability_override="single_image_remote_sensing_vqa"
    )
    results.append(r2)

    # 3. EarthMind Test 3: Water body segmentation (prediction_masks)
    r3 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="earthmind_test_3",
        name="EarthMind Test 3: Water body segmentation (prediction_masks)",
        query="Segment all water bodies and rivers in this image.",
        images={"image": img_opt1},
        image_desc="Optical RGB Scene with River/Water Body (data/sample_test_data/sample_satellite_rgb.png)",
        capability_override="single_image_remote_sensing_vqa"
    )
    results.append(r3)

    # 4. EarthMind Test 4: S1 + S2 multisensor reasoning (predict_forward_multi)
    r4 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="earthmind_test_4",
        name="EarthMind Test 4: S1 + S2 multisensor reasoning (predict_forward_multi)",
        query="Jointly analyze the optical and SAR radar imagery to identify urban structures and surface water.",
        images={"optical": img_opt1, "sar": img_sar},
        image_desc="Sentinel-2 Optical RGB + Sentinel-1 SAR VV (data/sample_test_data/sample_satellite_rgb.png + band_VV.png)",
        capability_override="optical_sar_classification"
    )
    results.append(r4)

    # 5. TEOChat Test 1: T1 + T2 change detection ("What changed between these two dates?")
    r5 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="teochat_test_1",
        name="TEOChat Test 1: T1 + T2 change detection",
        query="What changed between these two dates?",
        images={"t1": img_t1, "t2": img_t2},
        image_desc="T1 Pre-Flood Baseline vs T2 Post-Flood Target (data/sample_test_data/bitemporal_t1_baseline.png + bitemporal_t2_target.png)",
        capability_override="bi_temporal_change_analysis"
    )
    results.append(r5)

    # 6. TEOChat Test 2: T1 + T2 built-up expansion ("Has the built-up area increased?")
    r6 = await run_orchestrator_test(
        orchestrator=orchestrator,
        test_id="teochat_test_2",
        name="TEOChat Test 2: T1 + T2 built-up expansion",
        query="Has the built-up area increased between the two observations?",
        images={"t1": img_t1, "t2": img_t2},
        image_desc="T1 Pre-Flood Baseline vs T2 Post-Flood Target (data/sample_test_data/bitemporal_t1_baseline.png + bitemporal_t2_target.png)",
        capability_override="bi_temporal_change_analysis"
    )
    results.append(r6)

    # Save summary report
    out_file = "scripts/validation_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n=======================================================")
    print(f"Validation Suite Finished. Saved all 6 results to {out_file}")
    print(f"=======================================================")


if __name__ == "__main__":
    asyncio.run(main())
