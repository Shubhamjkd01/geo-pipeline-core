"""Controller State Schemas and Typed Execution Plan Containers.

Encapsulates strict typed state over which the Controlled Agent reasons.
Prevents unconstrained LLMs from fabricating parameters, models, or confidence scores.
"""
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from backend.app.geospatial.raster_metadata import RasterMetadata


class PlanStep(BaseModel):
    """A single typed execution step in the agent's plan."""
    step_id: int
    tool: str = Field(..., description="Target tool / specialist identifier, e.g. 'earthmind' or 'teochat'")
    model_id: str = Field(..., description="Registered model ID, e.g. 'rs_vqa_earthmind_4b' or 'change_analysis_teochat_v1'")
    task: str = Field(..., description="Target task: 'vqa' | 'captioning' | 'grounding' | 'multisensor_analysis' | 'temporal_change_qa'")
    inputs: Dict[str, Any] = Field(default_factory=dict, description="Resolved input arguments passed to specialist")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Typed inference parameters")


class ExecutionPlan(BaseModel):
    """Deterministic, structured execution plan built by the controller."""
    intent: str = Field(..., description="Resolved user query intent")
    capability_id: str = Field(..., description="Resolved capability identifier")
    rationale: str = Field(..., description="Audit rationale explaining why this plan was selected")
    inputs: List[str] = Field(default_factory=list, description="List of logical input labels, e.g. ['T1', 'T2'] or ['S1', 'S2']")
    steps: List[PlanStep] = Field(default_factory=list, description="Ordered execution steps")


class InputConfigurationState(BaseModel):
    """Immutable input configuration state evaluated before planning."""
    files: List[Dict[str, Any]] = Field(default_factory=list, description="Normalized metadata of ingested files")
    num_images: int = Field(default=0, description="Total number of input rasters")
    modalities: List[str] = Field(default_factory=list, description="Detected modalities (e.g. ['optical', 'sar'])")
    sensors: List[str] = Field(default_factory=list, description="Detected sensors (e.g. ['sentinel-2', 'sentinel-1'])")
    is_temporal_pair: bool = Field(default=False, description="True if two images are different observation dates of same region")
    is_multisensor_pair: bool = Field(default=False, description="True if two images are S1 SAR + S2 Optical over same region")
    is_georeferenced: bool = Field(default=True, description="True if inputs contain valid geospatial CRS and bounds")
    crs: Optional[str] = Field(default=None, description="Primary coordinate reference system")
    query: str = Field(default="", description="Cleaned natural-language query")
    intent: Optional[str] = Field(default=None, description="Classified intent enum")
    plan: Optional[ExecutionPlan] = Field(default=None, description="Active execution plan")
    tool_outputs: List[Dict[str, Any]] = Field(default_factory=list, description="Raw outputs returned by executed tools")
    errors: List[str] = Field(default_factory=list, description="Validation or execution error messages")
