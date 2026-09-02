"""Execution Trace Manager.

Records end-to-end lifecycle telemetry, step timings, routing decisions,
and failover events for full transparency and reproducibility.
"""
import time
from typing import Any, Dict, List, Optional
from backend.app.schemas.trace import ExecutionTrace, TraceStep


class TraceManager:
    """Tracks and records execution steps across the query lifecycle."""

    def __init__(self, request_id: str, capability_requested: Optional[str] = None):
        self.request_id = request_id
        self.capability_requested = capability_requested
        self.capability_resolved: str = "unresolved"
        self.model_id_selected: str = "none"
        self.model_version: str = "none"
        self.runtime_type: str = "none"
        self.endpoint_used: Optional[str] = None
        self.fallback_used: bool = False
        self.primary_model_error: Optional[str] = None
        self.start_time: float = time.time()
        self.steps: List[TraceStep] = []
        self._step_counter: int = 1

    def add_step(
        self,
        name: str,
        status: str = "completed",
        duration_ms: float = 0.0,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an audit step to the trace."""
        step = TraceStep(
            step_id=self._step_counter,
            name=name,
            status=status,
            duration_ms=round(duration_ms, 2),
            details=details or {},
        )
        self.steps.append(step)
        self._step_counter += 1

    def set_resolution(
        self,
        capability: str,
        model_id: str,
        model_version: str,
        runtime_type: str,
        endpoint: Optional[str] = None,
    ) -> None:
        """Set the active resolution metadata."""
        self.capability_resolved = capability
        self.model_id_selected = model_id
        self.model_version = model_version
        self.runtime_type = runtime_type
        self.endpoint_used = endpoint

    def mark_fallback(self, primary_error: str) -> None:
        """Mark that a fallback specialist was triggered."""
        self.fallback_used = True
        self.primary_model_error = primary_error

    def build_trace(self) -> ExecutionTrace:
        """Build the final immutable ExecutionTrace object."""
        total_time_ms = round((time.time() - self.start_time) * 1000.0, 2)
        return ExecutionTrace(
            request_id=self.request_id,
            capability_requested=self.capability_requested,
            capability_resolved=self.capability_resolved,
            model_id_selected=self.model_id_selected,
            model_version=self.model_version,
            runtime_type=self.runtime_type,
            endpoint_used=self.endpoint_used,
            fallback_used=self.fallback_used,
            primary_model_error=self.primary_model_error,
            total_execution_time_ms=total_time_ms,
            steps=self.steps,
        )
