"""Unit Tests for Intent Classification & Capability Routing (Zero Model Hardcoding)."""
import pytest
from backend.app.router.intent_classifier import IntentClassifier


def test_intent_classification_optical_sar():
    """Verify queries with optical/SAR or land cover intent route to optical_sar_classification."""
    classifier = IntentClassifier()

    cap, conf, rationale = classifier.classify(
        query="Use optical and SAR bands to classify land cover",
        images={}
    )
    assert cap == "optical_sar_classification"
    assert conf > 0.80

    # Also test band modality detection
    cap2, _, _ = classifier.classify(
        query="",
        images={"B02": "...", "B03": "...", "B04": "...", "VH": "...", "VV": "..."}
    )
    assert cap2 == "optical_sar_classification"


def test_intent_classification_change_detection():
    """Verify change detection and bi-temporal queries route to bi_temporal_change_analysis."""
    classifier = IntentClassifier()

    cap, conf, _ = classifier.classify(
        query="What changes occurred between before and after the flood?",
        images={}
    )
    assert cap == "bi_temporal_change_analysis"
    assert conf > 0.80

    # Dual image detection
    cap2, _, _ = classifier.classify(
        query="",
        images={"t1": "...", "t2": "..."}
    )
    assert cap2 == "bi_temporal_change_analysis"


def test_intent_classification_vqa():
    """Verify visual question answering queries route to single_image_remote_sensing_vqa."""
    classifier = IntentClassifier()

    cap, conf, _ = classifier.classify(
        query="Count the number of aircraft on the airport runway",
        images={"image": "..."}
    )
    assert cap == "single_image_remote_sensing_vqa"
    assert conf > 0.80


def test_explicit_capability_override():
    """Verify explicit user overrides take precedence."""
    classifier = IntentClassifier()

    cap, conf, rationale = classifier.classify(
        query="Identify crops",
        images={},
        capability_override="single_image_remote_sensing_vqa"
    )
    assert cap == "single_image_remote_sensing_vqa"
    assert conf == 1.0
