"""Capabilities Endpoints (Dynamic UI & Agent Discovery)."""
from fastapi import APIRouter, Request
from backend.app.schemas.capability import CapabilityListResponse

router = APIRouter()


@router.get("", response_model=CapabilityListResponse)
async def list_capabilities(request: Request):
    """List all registered remote sensing capabilities.

    The frontend and external agents call this endpoint to discover supported tasks.
    """
    cap_registry = request.app.state.capability_registry
    caps = cap_registry.list_all()
    return CapabilityListResponse(capabilities=caps, count=len(caps))
