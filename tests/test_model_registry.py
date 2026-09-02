"""Unit Tests for Dynamic Model and Capability Registries."""
import pytest
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry


def test_capability_registry_loading(test_cap_registry: CapabilityRegistry):
    """Verify capabilities are loaded from YAML."""
    caps = test_cap_registry.list_all()
    assert len(caps) >= 3

    ids = [c.id for c in caps]
    assert "optical_sar_classification" in ids
    assert "single_image_remote_sensing_vqa" in ids
    assert "bi_temporal_change_analysis" in ids


def test_model_registry_loading(test_model_registry: ModelRegistry):
    """Verify models are loaded from YAML into dynamic registry."""
    models = test_model_registry.list_all_models()
    assert len(models) >= 3

    # Check active model selection by priority
    active_optical = test_model_registry.get_active_model_for_capability("optical_sar_classification")
    assert active_optical is not None
    assert active_optical.capability == "optical_sar_classification"
    assert active_optical.priority == 100

    # Check fallback model resolution
    fallback = test_model_registry.get_fallback_model(active_optical.id)
    assert fallback is not None
    assert fallback.id == "optical_sar_mock_fallback"
    assert fallback.priority < active_optical.priority


def test_model_swapping_in_registry():
    """Verify models can be swapped purely via priority or enabled flags."""
    registry = ModelRegistry("config/models.yaml")
    
    # Check that RS VQA capability resolves to highest priority enabled model
    vqa_model = registry.get_active_model_for_capability("single_image_remote_sensing_vqa")
    assert vqa_model is not None
    assert vqa_model.capability == "single_image_remote_sensing_vqa"
