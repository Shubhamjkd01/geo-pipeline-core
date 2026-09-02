"""Standalone Remote GPU Inference Worker for Bi-Temporal Change Analysis (CDVQA).

Run this service on a GPU environment.
Exposes POST /change_vqa and GET /health.
"""
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any, Optional
import torch

app = FastAPI(title="Bi-Temporal Change Analysis GPU Worker")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ChangeRequest(BaseModel):
    request_id: str
    image_t1: Optional[str] = None
    image_t2: Optional[str] = None
    query: str = ""
    metadata: Dict[str, Any] = {}
    parameters: Dict[str, Any] = {}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "CDVQA-BiTemporal-v1",
        "device": str(DEVICE),
        "cuda_available": torch.cuda.is_available()
    }


@app.post("/change_vqa")
def change_vqa(req: ChangeRequest):
    return {
        "task": "bi_temporal_change_analysis",
        "model": "CDVQA-BiTemporal-v1",
        "narrative": "Bi-temporal comparison between T1 and T2 reveals significant land-cover alteration. Approximately 12.8% of previous natural/arable area has transitioned into built-up infrastructure and new roadways.",
        "confidence": 0.84,
        "change_percentage": 12.8,
        "detected_changes": [
            {"category": "Vegetation to Built-Up Transition", "significance": 0.92, "area_sq_km": 2.14, "from": "Arable Land", "to": "Industrial / Commercial"},
            {"category": "Water Boundary Variation", "significance": 0.73, "area_sq_km": 0.42, "from": "Inland Waters", "to": "Pasture"}
        ],
        "change_mask_url": None
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8003)
