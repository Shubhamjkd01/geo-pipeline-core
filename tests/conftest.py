"""Pytest Configuration and Fixtures for SatQuery Test Suite."""
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry
from backend.app.router.orchestrator import CapabilityOrchestrator


@pytest.fixture(scope="session")
def client():
    """FastAPI TestClient fixture."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def test_cap_registry():
    """Isolated capability registry fixture."""
    return CapabilityRegistry("config/capabilities.yaml")


@pytest.fixture
def test_model_registry():
    """Isolated model registry fixture."""
    return ModelRegistry("config/models.yaml")


@pytest.fixture
def test_orchestrator(test_cap_registry, test_model_registry):
    """Isolated orchestrator fixture."""
    return CapabilityOrchestrator(
        capability_registry=test_cap_registry,
        model_registry=test_model_registry
    )
