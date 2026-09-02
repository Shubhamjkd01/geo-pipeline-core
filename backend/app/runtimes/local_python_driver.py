"""In-process Python Runtime Driver for Lightweight CPU Specialists."""
import importlib
import logging
from typing import Any, Dict
from backend.app.runtimes.base import BaseRuntimeDriver

logger = logging.getLogger("satquery.runtimes.local")


class LocalPythonRuntimeDriver(BaseRuntimeDriver):
    """Executes lightweight Python code directly in-process."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.module_path = config.get("module_path")
        self.class_name = config.get("class_name")
        self._instance = None

    def _get_instance(self):
        if self._instance is None and self.module_path and self.class_name:
            mod = importlib.import_module(self.module_path)
            cls = getattr(mod, self.class_name)
            self._instance = cls(self.config)
        return self._instance

    async def invoke(self, payload: Dict[str, Any], timeout: float = 30.0) -> Dict[str, Any]:
        """Invoke local in-process executor."""
        instance = self._get_instance()
        if instance is not None and hasattr(instance, "execute_raw"):
            return await instance.execute_raw(payload)
        # Direct pass-through for synthetic/mock adapters
        return payload

    async def check_health(self) -> Dict[str, Any]:
        """Local runtime is always healthy and reachable."""
        return {
            "status": "healthy",
            "reachable": True,
            "type": "local_python",
            "memory_safe": True
        }
