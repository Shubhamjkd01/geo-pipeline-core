"""Dynamic Capability Registry.

Loads and queries declared remote sensing capabilities from YAML.
"""
import os
import logging
from typing import Dict, List, Optional
import yaml
from backend.app.schemas.capability import CapabilityConfig

logger = logging.getLogger("satquery.registry.capability")


class CapabilityRegistry:
    """Manages the catalog of remote sensing tasks and capabilities."""

    def __init__(self, config_path: str = "config/capabilities.yaml"):
        self.config_path = config_path
        self._capabilities: Dict[str, CapabilityConfig] = {}
        self.load()

    def load(self) -> None:
        """Load capability definitions from YAML file."""
        if not os.path.exists(self.config_path):
            logger.warning("Capabilities config not found at %s. Initializing empty.", self.config_path)
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        items = data.get("capabilities", [])
        self._capabilities = {}
        for item in items:
            cap = CapabilityConfig(**item)
            self._capabilities[cap.id] = cap

        logger.info("Loaded %d capabilities from %s", len(self._capabilities), self.config_path)

    def get(self, capability_id: str) -> Optional[CapabilityConfig]:
        """Retrieve capability definition by ID."""
        return self._capabilities.get(capability_id)

    def list_all(self) -> List[CapabilityConfig]:
        """List all registered capabilities."""
        return list(self._capabilities.values())

    def exists(self, capability_id: str) -> bool:
        """Check if capability exists."""
        return capability_id in self._capabilities
