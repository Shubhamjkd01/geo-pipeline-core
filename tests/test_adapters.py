"""Unit Tests for Specialist Adapters and Data Contract Normalization."""
import asyncio
from backend.app.schemas.contracts import StandardSpecialistInput
from backend.app.specialists.mock_fallback import MockFallbackAdapter
from backend.app.runtimes.local_python_driver import LocalPythonRuntimeDriver


def test_mock_fallback_adapter_contracts():
    """Verify MockFallbackAdapter normalizes outputs into StandardSpecialistOutput."""
    driver = LocalPythonRuntimeDriver({})
    adapter = MockFallbackAdapter(
        config={"id": "test_mock", "version": "1.0.0", "capability": "optical_sar_classification"},
        runtime_driver=driver
    )

    req = StandardSpecialistInput(
        request_id="test-123",
        capability="optical_sar_classification",
        query="Classify land cover",
        images={"B02": "data", "VV": "data"}
    )

    output = asyncio.run(adapter.predict(req))
    assert output.status == "success"
    assert output.model_id == "test_mock"
    assert output.capability == "optical_sar_classification"
    assert output.confidence > 0.0
    assert len(output.evidence) > 0
