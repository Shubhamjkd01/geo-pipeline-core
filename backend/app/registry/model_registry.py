"""Configuration-Driven Dynamic Model Registry.

Decouples the router from specific model names.
Allows models to be swapped, prioritized, or fallen back to purely via configuration.
"""
import os
import re
import asyncio
import logging
import importlib
from typing import Any, Dict, List, Optional
import yaml
from pydantic import BaseModel, Field

from backend.app.runtimes.http_driver import HttpRuntimeDriver
from backend.app.runtimes.local_python_driver import LocalPythonRuntimeDriver

logger = logging.getLogger("satquery.registry.model")


class ModelConfig(BaseModel):
    """Pydantic model representing a model registered in models.yaml."""
    id: str = Field(..., description="Unique model identifier")
    display_name: str
    version: str = "1.0.0"
    capability: str = Field(..., description="The capability this model satisfies")
    adapter_class: str = Field(..., description="Python import path of the adapter class")
    enabled: bool = True
    priority: int = 100
    fallback_model_id: Optional[str] = None
    checkpoint: Dict[str, Any] = Field(default_factory=dict)
    runtime: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _expand_env_vars(raw_text: str) -> str:
    """Expand ${VAR:-default} and ${VAR} patterns in YAML string."""
    pattern = re.compile(r"\$\{([A-Za-z0-9_]+)(?::-(.*?))?\}")

    def replace_match(match):
        var_name = match.group(1)
        default_val = match.group(2) if match.group(2) is not None else ""
        return os.environ.get(var_name, default_val)

    return pattern.sub(replace_match, raw_text)


class ModelRegistry:
    """Dynamic Model Registry managing model configurations, adapters, priorities, and fallbacks."""

    def __init__(self, config_path: str = "config/models.yaml"):
        self.config_path = config_path
        self._models: Dict[str, ModelConfig] = {}
        self._adapters: Dict[str, Any] = {}
        self.settings: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load and parse models from YAML with environment variable substitution."""
        if not os.path.exists(self.config_path):
            logger.warning("Models config not found at %s. Initializing empty.", self.config_path)
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        expanded_text = _expand_env_vars(raw_text)
        data = yaml.safe_load(expanded_text) or {}

        self.settings = data.get("settings", {})
        models_data = data.get("models", [])

        self._models = {}
        self._adapters = {}

        for item in models_data:
            model_cfg = ModelConfig(**item)
            self._models[model_cfg.id] = model_cfg
            try:
                adapter_instance = self._build_adapter(model_cfg)
                self._adapters[model_cfg.id] = adapter_instance
            except Exception as exc:
                logger.error("Failed to initialize adapter for model '%s': %s", model_cfg.id, exc)

        logger.info("Loaded %d models into Model Registry from %s", len(self._models), self.config_path)

    def _build_adapter(self, model_cfg: ModelConfig) -> Any:
        """Dynamically instantiate the adapter class with its configured runtime driver."""
        # 1. Build runtime driver
        runtime_type = model_cfg.runtime.get("type", "local_python")
        if runtime_type == "http":
            driver = HttpRuntimeDriver(model_cfg.runtime)
        else:
            driver = LocalPythonRuntimeDriver(model_cfg.runtime)

        # 2. Import and instantiate adapter class
        module_path, class_name = model_cfg.adapter_class.rsplit(".", 1)
        module = importlib.import_module(module_path)
        adapter_cls = getattr(module, class_name)

        return adapter_cls(config=model_cfg.model_dump(), runtime_driver=driver)

    def get_model(self, model_id: str) -> Optional[ModelConfig]:
        """Retrieve model configuration by ID."""
        return self._models.get(model_id)

    def get_adapter(self, model_id: str) -> Optional[Any]:
        """Retrieve instantiated adapter for a given model ID."""
        return self._adapters.get(model_id)

    def get_active_model_for_capability(self, capability_id: str) -> Optional[ModelConfig]:
        """Find the enabled model with highest priority for a given capability."""
        eligible = [
            m for m in self._models.values()
            if m.capability == capability_id and m.enabled
        ]
        if not eligible:
            return None
        # Sort descending by priority
        eligible.sort(key=lambda m: m.priority, reverse=True)
        return eligible[0]

    def get_fallback_model(self, model_id: str) -> Optional[ModelConfig]:
        """Retrieve the configured fallback model for a given model ID."""
        model = self.get_model(model_id)
        if not model or not model.fallback_model_id:
            return None
        return self.get_model(model.fallback_model_id)

    def list_models_for_capability(self, capability_id: str) -> List[ModelConfig]:
        """List all models registered for a capability, sorted by priority."""
        eligible = [
            m for m in self._models.values()
            if m.capability == capability_id
        ]
        eligible.sort(key=lambda m: m.priority, reverse=True)
        return eligible

    def list_all_models(self) -> List[ModelConfig]:
        """List all registered models."""
        return list(self._models.values())

    async def check_all_health(self) -> Dict[str, Any]:
        """Check health across all registered model adapters in parallel."""
        tasks = []
        model_ids = list(self._adapters.keys())
        for model_id in model_ids:
            tasks.append(self._adapters[model_id].health_check())

        results = await asyncio.gather(*tasks, return_exceptions=True)
        health_results = {}
        for model_id, res in zip(model_ids, results):
            if isinstance(res, Exception):
                health_results[model_id] = {"status": "error", "error": str(res)}
            else:
                health_results[model_id] = res
        return health_results
