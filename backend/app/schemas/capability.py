"""SatQuery Capability Schema Definitions."""
from typing import List, Optional
from pydantic import BaseModel, Field


class CapabilityConfig(BaseModel):
    """Configuration definition for a declared remote sensing capability."""
    id: str = Field(..., description="Unique machine-readable capability identifier")
    display_name: str = Field(..., description="Human-readable title")
    description: str = Field(..., description="Detailed description of what this capability analyzes")
    input_modalities: List[str] = Field(default_factory=list, description="Supported input modalities")
    required_bands: List[str] = Field(default_factory=list, description="Specific named bands if required (e.g. S2/S1)")
    output_type: str = Field(..., description="'multilabel_probabilities' | 'natural_language_reasoning' | 'change_narrative_and_mask'")
    default_classes: Optional[int] = Field(default=None, description="Number of output classification categories if applicable")
    supports_bounding_boxes: bool = Field(default=False, description="Whether capability returns spatial grounding coordinates")
    requires_temporal_metadata: bool = Field(default=False, description="Whether capability requires observation timestamps")


class CapabilityListResponse(BaseModel):
    """API response model for listing all registered capabilities."""
    capabilities: List[CapabilityConfig]
    count: int
