"""SatQuery Final Response Schema."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from backend.app.schemas.contracts import EvidenceItem
from backend.app.schemas.trace import ExecutionTrace


class ConfidenceBreakdown(BaseModel):
    """Detailed breakdown of multi-factor confidence scoring."""
    final_score: float = Field(..., ge=0.0, le=1.0, description="Synthesized confidence score")
    model_signal: float = Field(..., ge=0.0, le=1.0, description="Raw model certainty / logit margin")
    data_quality: float = Field(..., ge=0.0, le=1.0, description="Input data validity, band completeness, SNR")
    evidence_grounding: float = Field(..., ge=0.0, le=1.0, description="Corroboration by spectral signatures or masks")
    semantic_consistency: float = Field(..., ge=0.0, le=1.0, description="Alignment between prompt intent and findings")


class SatQueryResponse(BaseModel):
    """Final comprehensive response returned to the user or frontend."""
    request_id: str
    status: str = Field(..., description="'success' | 'partial' | 'failed'")
    capability: str = Field(..., description="Capability satisfied")
    model_id: str = Field(..., description="Model ID that generated the primary result")
    model_version: str = Field(..., description="Semantic version of executing model")
    answer: str = Field(..., description="Scientifically formatted natural language answer or land-cover summary")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Overall confidence score or null if model does not output confidence")
    confidence_breakdown: Optional[ConfidenceBreakdown] = None
    evidence: List[EvidenceItem] = Field(default_factory=list, description="Extracted scientific evidence")
    trace: ExecutionTrace = Field(..., description="Complete audit trace of decision and execution steps")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Sensors, processing parameters, and timestamps")
    error: Optional[str] = None
