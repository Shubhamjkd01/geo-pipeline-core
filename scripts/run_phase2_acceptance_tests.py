"""SatQuery Phase 2 Official Acceptance Test Suite (Tests A through G).

Executes all 7 mandatory acceptance tests defined in Section 27 against the
Controlled Agentic Controller and real official model checkpoints:

TEST A — GeoTIFF single image (Sentinel_RGB_HighRes.tif -> EarthMind-4B)
TEST B — GeoTIFF grounding (Sentinel_RGB_HighRes.tif -> EarthMind-4B segmentation)
TEST C — S1 + S2 co-registered (Sentinel1_SAR_VV_Radar.tif + Sentinel2_Band_B04_Red.tif -> EarthMind-4B predict_forward_multi)
TEST D — Temporal GeoTIFF (BiTemporal_T1_Baseline.tif + BiTemporal_T2_Target.tif -> TEOChat)
TEST E — Temporal + localization ("What changed and where?" -> TEOChat textual answer, no fabricated mask)
TEST F — Invalid routing (single image + "What changed between two dates?" -> validation error)
TEST G — Invalid modality (S1 + S2 with non-overlapping bounds -> clear validation error)
"""
import os
import sys
import time
import json
import asyncio
from typing import Dict, Any, List

sys.path.insert(0, os.path.abspath("."))

from backend.app.registry.capability_registry import CapabilityRegistry as OldCapReg
from backend.app.registry.model_registry import ModelRegistry
from backend.app.controller.agent_controller import ControlledAgentController
from backend.app.schemas.query import SatQueryRequest
from backend.app.schemas.response import SatQueryResponse
from backend.app.geospatial.geotiff_reader import GeoTiffReader


async def run_test(
    controller: ControlledAgentController,
    test_id: str,
    name: str,
    query: str,
    images: Dict[str, Any],
    expected_outcome: str,
    capability_override: str = None
) -> Dict[str, Any]:
    print(f"\n{'='*75}")
    print(f"RUNNING: {name} [{test_id}]")
    print(f"Query: {query}")
    print(f"Inputs: {list(images.keys())}")
    print(f"Expected: {expected_outcome}")
    print(f"{'='*75}")

    t0 = time.time()
    req = SatQueryRequest(
        query=query,
        images=images,
        capability_override=capability_override
    )

    result = {
        "test_id": test_id,
        "name": name,
        "query": query,
        "status": None,
        "capability": None,
        "model_id": None,
        "answer": None,
        "confidence": None,
        "has_masks": False,
        "error": None,
        "latency_ms": None,
        "trace_for_judges": None
    }

    try:
        response: SatQueryResponse = await controller.execute_request(req)
        latency = (time.time() - t0) * 1000.0
        result["latency_ms"] = round(latency, 2)
        result["status"] = response.status
        result["capability"] = response.capability
        result["model_id"] = response.model_id
        result["answer"] = response.answer
        result["confidence"] = response.confidence
        result["error"] = response.error

        # Check evidence for real masks
        for ev in response.evidence:
            if ev.type == "segmentation_mask":
                result["has_masks"] = True

        if response.metadata and "execution_trace_for_judges" in response.metadata:
            result["trace_for_judges"] = response.metadata["execution_trace_for_judges"]

        print(f"-> STATUS: {response.status.upper()} ({latency:.1f}ms)")
        print(f"-> MODEL: {response.model_id} | CAPABILITY: {response.capability}")
        print(f"-> ANSWER: {str(response.answer)[:250]}...")
        if response.error:
            print(f"-> EXPLICIT ERROR: {response.error}")
        print(f"-> CONFIDENCE: {response.confidence} (Zero Mock Policy)")

    except Exception as e:
        latency = (time.time() - t0) * 1000.0
        result["status"] = "error"
        result["error"] = str(e)
        result["latency_ms"] = round(latency, 2)
        print(f"-> UNCAUGHT EXCEPTION: {e}")

    return result


async def main():
    print("SatQuery Phase 2 Acceptance Test Suite (Tests A-G)")
    model_reg = ModelRegistry("config/models.yaml")
    controller = ControlledAgentController(model_reg)

    results = []

    # --------------------------------------------------------------------------
    # TEST A — GeoTIFF single image
    # --------------------------------------------------------------------------
    res_a = await run_test(
        controller=controller,
        test_id="TEST_A",
        name="TEST A — GeoTIFF Single Image (EarthMind-4B)",
        query="Describe the land-cover and major objects visible.",
        images={"Sentinel_RGB_HighRes.tif": "data/geotiff_samples/Sentinel_RGB_HighRes.tif"},
        expected_outcome="EarthMind real inference describing land cover."
    )
    results.append(res_a)

    # --------------------------------------------------------------------------
    # TEST B — GeoTIFF grounding / segmentation
    # --------------------------------------------------------------------------
    res_b = await run_test(
        controller=controller,
        test_id="TEST_B",
        name="TEST B — GeoTIFF Grounding & Segmentation (EarthMind-4B)",
        query="Segment the water body.",
        images={"Sentinel_RGB_HighRes.tif": "data/geotiff_samples/Sentinel_RGB_HighRes.tif"},
        expected_outcome="EarthMind real prediction and georeferenced mask if supported."
    )
    results.append(res_b)

    # --------------------------------------------------------------------------
    # TEST C — S1 + S2 Co-registered
    # --------------------------------------------------------------------------
    res_c = await run_test(
        controller=controller,
        test_id="TEST_C",
        name="TEST C — S1 + S2 Optical & SAR Fusion (EarthMind predict_forward_multi)",
        query="Use the optical and SAR images together to identify built-up regions.",
        images={
            "Sentinel1_SAR_VV_Radar.tif": "data/geotiff_samples/Sentinel1_SAR_VV_Radar.tif",
            "Sentinel2_Band_B04_Red.tif": "data/geotiff_samples/Sentinel2_Band_B04_Red.tif"
        },
        expected_outcome="EarthMind predict_forward_multi executing with both images."
    )
    results.append(res_c)

    # --------------------------------------------------------------------------
    # TEST D — Temporal GeoTIFF
    # --------------------------------------------------------------------------
    res_d = await run_test(
        controller=controller,
        test_id="TEST_D",
        name="TEST D — Temporal GeoTIFF Change Detection (TEOChat)",
        query="What changed between these dates?",
        images={
            "BiTemporal_T1_Baseline_PreFlood.tif": "data/geotiff_samples/BiTemporal_T1_Baseline_PreFlood.tif",
            "BiTemporal_T2_Target_PostFlood.tif": "data/geotiff_samples/BiTemporal_T2_Target_PostFlood.tif"
        },
        expected_outcome="TEOChat real inference describing change between T1 and T2."
    )
    results.append(res_d)

    # --------------------------------------------------------------------------
    # TEST E — Temporal + localization
    # --------------------------------------------------------------------------
    res_e = await run_test(
        controller=controller,
        test_id="TEST_E",
        name="TEST E — Temporal Change with Localization (TEOChat - No Fake Mask)",
        query="What changed and where?",
        images={
            "BiTemporal_T1_Baseline_PreFlood.tif": "data/geotiff_samples/BiTemporal_T1_Baseline_PreFlood.tif",
            "BiTemporal_T2_Target_PostFlood.tif": "data/geotiff_samples/BiTemporal_T2_Target_PostFlood.tif"
        },
        expected_outcome="TEOChat textual answer; no fabricated change mask."
    )
    results.append(res_e)

    # --------------------------------------------------------------------------
    # TEST F — Invalid routing (single image for temporal query)
    # --------------------------------------------------------------------------
    res_f = await run_test(
        controller=controller,
        test_id="TEST_F",
        name="TEST F — Invalid Routing (Single image + 'What changed?')",
        query="What changed between two dates?",
        images={"Sentinel_RGB_HighRes.tif": "data/geotiff_samples/Sentinel_RGB_HighRes.tif"},
        expected_outcome="Validation error because T2 is missing."
    )
    results.append(res_f)

    # --------------------------------------------------------------------------
    # TEST G — Invalid modality (S1 + S2 but disparate geographic bounds)
    # --------------------------------------------------------------------------
    # Create a synthetic non-overlapping pair scenario using two rasters with disjoint bounds
    # Sentinel_RGB_HighRes (UTM meters 101985..339315) vs Sentinel1_SAR_VV (WGS84 degrees 0..120)
    res_g = await run_test(
        controller=controller,
        test_id="TEST_G",
        name="TEST G — Invalid Modality / Disparate Spatial Extent",
        query="Use both optical and SAR to analyze the scene.",
        images={
            "Sentinel_RGB_HighRes.tif": "data/geotiff_samples/Sentinel_RGB_HighRes.tif",
            "Sentinel1_SAR_VV_Radar.tif": "data/geotiff_samples/Sentinel1_SAR_VV_Radar.tif"
        },
        expected_outcome="Clear validation error indicating disparate coordinate spaces / non-overlap."
    )
    results.append(res_g)

    out_file = "scripts/phase2_acceptance_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*75}")
    print(f"All 7 Phase 2 Acceptance Tests Finished. Saved to {out_file}")
    print(f"{'='*75}")


if __name__ == "__main__":
    asyncio.run(main())
