"""Standardized Specialist Input & Output Contracts.

These schemas decouple the SatQuery core router from model-specific data structures.
Every specialist adapter accepts `StandardSpecialistInput` and returns `StandardSpecialistOutput`.
"""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """Normalized piece of scientific evidence returned by any specialist."""
    type: str = Field(..., description="'spectral_band' | 'bounding_box' | 'change_mask' | 'feature_score' | 'landcover_class'")
    label: str = Field(..., description="Human-readable label or class name")
    score: Optional[float] = Field(default=None, description="Score, probability, or percentage (0.0 - 1.0)")
    data: Any = Field(default=None, description="Optional raw coordinates, band metadata, or transition details")


class StandardSpecialistInput(BaseModel):
    """Universal input package passed to any specialist adapter."""
    request_id: str = Field(..., description="Unique request identifier")
    capability: str = Field(..., description="Target capability ID")
    query: str = Field(default="", description="Natural language prompt, question, or task instruction")
    images: Dict[str, Any] = Field(default_factory=dict, description="Image payloads (e.g. {'image': base64} or {'B02': path/data, 'VV': path/data} or {'t1': base64, 't2': base64})")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Sensor types, acquisition dates, GSD, coordinate system")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Inference parameters: threshold, top_k, temperature, etc.")


class StandardSpecialistOutput(BaseModel):
    """Universal normalized output returned by any specialist adapter."""
    status: str = Field(..., description="'success' | 'failed' | 'degraded'")
    model_id: str = Field(..., description="Unique identifier of model that executed the request")
    model_version: str = Field(..., description="Semantic version of executing model")
    capability: str = Field(..., description="Capability satisfied")
    answer: str = Field(..., description="Synthesized text answer, classification summary, or change narrative")
    raw_output: Any = Field(default=None, description="Raw model payload for debugging or deep inspection")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Calibrated confidence score or null if model does not output confidence")
    evidence: List[EvidenceItem] = Field(default_factory=list, description="List of normalized evidence items")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Sensor metadata, execution parameters, band order")
    execution_time_ms: float = Field(..., description="Specialist inference duration in milliseconds")
    error: Optional[str] = Field(default=None, description="Error message if execution failed or fallback was invoked")
