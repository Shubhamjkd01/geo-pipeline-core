"""User Query and Request Schemas."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SatQueryRequest(BaseModel):
    """User-facing API query payload.
    Supports single image, dual bi-temporal images, or 12-band GeoTIFF dictionaries.
    """
    query: str = Field(default="", description="Natural language question, task description, or analysis prompt")
    capability_override: Optional[str] = Field(default=None, description="Optional explicit capability ID override")
    model_override: Optional[str] = Field(default=None, description="Optional explicit model ID override for testing/benchmarks")
    images: Dict[str, Any] = Field(default_factory=dict, description="Image inputs: {'image': 'base64/url'} or {'B02': 'base64', 'VV': '...'} or {'t1': 'base64', 't2': 'base64'}")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Sensor types, acquisition dates, spatial resolution (GSD)")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Inference parameters (e.g. {'threshold': 0.5, 'top_k': 5, 'temperature': 0.2})")


class ImageUploadMetadata(BaseModel):
    """Metadata describing uploaded imagery."""
    filename: str
    content_type: str
    size_bytes: int
    band_name: Optional[str] = None
    timestamp: Optional[str] = None
