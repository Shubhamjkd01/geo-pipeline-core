"""Specialists package initialization."""
from backend.app.specialists.base import BaseModelAdapter
from backend.app.specialists.optical_sar import OpticalSarAdapter
from backend.app.specialists.rs_vqa import RemoteSensingVqaAdapter
from backend.app.specialists.change_analysis import ChangeAnalysisAdapter
from backend.app.specialists.mock_fallback import MockFallbackAdapter

__all__ = [
    "BaseModelAdapter",
    "OpticalSarAdapter",
    "RemoteSensingVqaAdapter",
    "ChangeAnalysisAdapter",
    "MockFallbackAdapter",
]
