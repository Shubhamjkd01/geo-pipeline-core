"""Abstract Base Model Adapter Interface.

Every specialist adapter inherits from this class.
Ensures uniform input validation, prediction execution, response normalization, and health checks.
"""
from abc import ABC, abstractmethod
import time
from typing import Any, Dict, List
from backend.app.schemas.contracts import StandardSpecialistInput, StandardSpecialistOutput
from backend.app.runtimes.base import BaseRuntimeDriver


class BaseModelAdapter(ABC):
    """Abstract interface for all pluggable specialist adapters."""

    def __init__(self, config: Dict[str, Any], runtime_driver: BaseRuntimeDriver):
        self.config = config
        self.runtime_driver = runtime_driver
        self.model_id = config.get("id", "unknown_model")
        self.version = config.get("version", "1.0.0")
        self.capability = config.get("capability", "unknown_capability")
        self.metadata = config.get("metadata", {})

    @abstractmethod
    def supported_capabilities(self) -> List[str]:
        """Return list of capability IDs supported by this adapter."""
        pass

    @abstractmethod
    async def validate_input(self, inputs: StandardSpecialistInput) -> bool:
        """Validate whether input modalities, band presence, or query format are valid."""
        pass

    @abstractmethod
    async def predict(self, inputs: StandardSpecialistInput) -> StandardSpecialistOutput:
        """Execute inference via the runtime driver and normalize response to StandardSpecialistOutput."""
        pass

    async def health_check(self) -> Dict[str, Any]:
        """Check underlying runtime driver health."""
        driver_health = await self.runtime_driver.check_health()
        return {
            "model_id": self.model_id,
            "version": self.version,
            "capability": self.capability,
            "runtime_health": driver_health
        }

    def _create_fallback_output(self, inputs: StandardSpecialistInput, error_msg: str, start_time: float) -> StandardSpecialistOutput:
        """Helper to construct a failure output when unhandled exceptions arise."""
        duration_ms = (time.time() - start_time) * 1000.0
        return StandardSpecialistOutput(
            status="failed",
            model_id=self.model_id,
            model_version=self.version,
            capability=self.capability,
            answer=f"Specialist execution failed: {error_msg}",
            confidence=0.0,
            evidence=[],
            metadata=self.metadata,
            execution_time_ms=duration_ms,
            error=error_msg
        )
