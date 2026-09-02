"""Registry package initialization."""
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry, ModelConfig

__all__ = [
    "CapabilityRegistry",
    "ModelRegistry",
    "ModelConfig",
]
