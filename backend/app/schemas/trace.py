"""Execution Trace and Audit Schemas."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TraceStep(BaseModel):
    """An individual lifecycle step recorded in the execution trace."""
    step_id: int = Field(..., description="Chronological step index")
    name: str = Field(..., description="Step name (e.g. 'input_validation', 'capability_routing', 'model_inference')")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    status: str = Field(default="completed", description="'started' | 'completed' | 'failed' | 'fallback_triggered'")
    duration_ms: float = Field(default=0.0, description="Step duration in milliseconds")
    details: Dict[str, Any] = Field(default_factory=dict, description="Step-specific metadata and logs")


class ExecutionTrace(BaseModel):
    """Full end-to-end execution trace for transparency and auditability."""
    request_id: str
    capability_requested: Optional[str] = None
    capability_resolved: str
    model_id_selected: str
    model_version: str
    runtime_type: str
    endpoint_used: Optional[str] = None
    fallback_used: bool = False
    primary_model_error: Optional[str] = None
    total_execution_time_ms: float
    steps: List[TraceStep] = Field(default_factory=list)
