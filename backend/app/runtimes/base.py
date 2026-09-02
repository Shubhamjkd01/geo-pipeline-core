"""Base Runtime Driver Interface.

Runtime drivers abstract the transport protocol (HTTP, local in-process, gRPC)
from the specialist adapter.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseRuntimeDriver(ABC):
    """Abstract interface for executing model workloads across diverse environments."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    async def invoke(self, payload: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
        """Send payload to the runtime and return the raw response dictionary."""
        pass

    @abstractmethod
    async def check_health(self) -> Dict[str, Any]:
        """Check if the execution runtime is healthy and ready for requests."""
        pass
