"""End-to-End API Integration Tests."""
import pytest
from fastapi.testclient import TestClient


def test_capabilities_endpoint(client: TestClient):
    """Test GET /api/v1/capabilities."""
    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    data = response.json()
    assert "capabilities" in data
    assert data["count"] >= 3


def test_models_endpoint(client: TestClient):
    """Test GET /api/v1/models."""
    response = client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert data["count"] >= 3


def test_health_endpoint(client: TestClient):
    """Test GET /api/v1/health."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert "gateway" in data
    assert data["gateway"]["status"] == "healthy"


def test_query_endpoint_execution(client: TestClient):
    """Test POST /api/v1/query with simulated fallback."""
    payload = {
        "query": "Identify urban areas and water bodies using optical and SAR data",
        "images": {"B02": "mock_data", "VV": "mock_data"},
        "parameters": {"threshold": 0.50}
    }
    response = client.post("/api/v1/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "request_id" in data
    assert data["capability"] == "optical_sar_classification"
    assert "confidence" in data
    assert "trace" in data
    assert len(data["trace"]["steps"]) >= 4
