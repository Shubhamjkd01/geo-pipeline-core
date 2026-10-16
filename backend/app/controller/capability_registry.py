"""Strict Capability Registry for Controlled Model Specialists.

Defines exact input requirements, supported modalities, allowed tasks, and model bindings.
Tools can only be called when all registry requirements are strictly satisfied.
"""
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class CapabilitySpec(BaseModel):
    """Specification defining what a specialist can and cannot execute."""
    id: str
    display_name: str
    description: str
    target_tool: str
    primary_model_id: str
    required_image_count: int
    accepts_modalities: List[str]
    allowed_tasks: List[str]
    supports_spatial_grounding: bool = False
    requires_temporal_pair: bool = False
    requires_multisensor_pair: bool = False


# Catalog of officially validated AI specialists
SPECIALIST_CAPABILITIES: Dict[str, CapabilitySpec] = {
    "EARTHMIND_SINGLE_IMAGE": CapabilitySpec(
        id="EARTHMIND_SINGLE_IMAGE",
        display_name="EarthMind-4B Single-Image RS Specialist",
        description="Single-image remote sensing visual question answering, captioning, object counting, and segmentation.",
        target_tool="earthmind",
        primary_model_id="rs_vqa_earthmind_4b",
        required_image_count=1,
        accepts_modalities=["optical", "multispectral", "sar"],
        allowed_tasks=["vqa", "captioning", "grounding", "segmentation"],
        supports_spatial_grounding=True,
        requires_temporal_pair=False,
        requires_multisensor_pair=False
    ),
    "EARTHMIND_MULTISENSOR": CapabilitySpec(
        id="EARTHMIND_MULTISENSOR",
        display_name="EarthMind-4B Optical+SAR Multisensor Specialist",
        description="Cross-modal joint reasoning and multi-label classification using paired Sentinel-1 SAR and Sentinel-2 Optical rasters.",
        target_tool="earthmind",
        primary_model_id="optical_sar_earthmind_4b",
        required_image_count=2,
        accepts_modalities=["optical", "sar", "multispectral"],
        allowed_tasks=["optical_sar_analysis", "multisensor_reasoning"],
        supports_spatial_grounding=False,
        requires_temporal_pair=False,
        requires_multisensor_pair=True
    ),
    "TEOCHAT_TEMPORAL": CapabilitySpec(
        id="TEOCHAT_TEMPORAL",
        display_name="TEOChat Bi-Temporal Remote Sensing Specialist",
        description="Bi-temporal satellite image reasoning (T1 -> T2), temporal change description, and change-based VQA.",
        target_tool="teochat",
        primary_model_id="change_analysis_teochat_v1",
        required_image_count=2,
        accepts_modalities=["optical", "multispectral"],
        allowed_tasks=["change_vqa", "change_description", "temporal_reasoning"],
        supports_spatial_grounding=False,
        requires_temporal_pair=True,
        requires_multisensor_pair=False
    )
}


class CapabilityRegistry:
    """Validator and lookup service for specialist capabilities."""

    @staticmethod
    def get_spec(capability_id: str) -> Optional[CapabilitySpec]:
        return SPECIALIST_CAPABILITIES.get(capability_id)

    @staticmethod
    def list_all() -> List[CapabilitySpec]:
        return list(SPECIALIST_CAPABILITIES.values())
