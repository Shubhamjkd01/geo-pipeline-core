"""Model Registry Endpoints (Inspection & Live Reloading)."""
from fastapi import APIRouter, Request, HTTPException

router = APIRouter()


@router.get("")
async def list_models(request: Request):
    """List all registered models, their capabilities, runtime drivers, and priorities."""
    model_registry = request.app.state.model_registry
    models = model_registry.list_all_models()
    return {
        "models": [m.model_dump() for m in models],
        "count": len(models)
    }


@router.get("/by-capability/{capability_id}")
async def list_models_for_capability(capability_id: str, request: Request):
    """List models implementing a specific capability in priority order."""
    model_registry = request.app.state.model_registry
    models = model_registry.list_models_for_capability(capability_id)
    return {
        "capability": capability_id,
        "models": [m.model_dump() for m in models],
        "active_model": model_registry.get_active_model_for_capability(capability_id)
    }


@router.post("/reload")
async def reload_models(request: Request):
    """Reload models.yaml and update the registry without restarting the server."""
    try:
        model_registry = request.app.state.model_registry
        model_registry.load()
        return {
            "status": "success",
            "message": "Model registry reloaded successfully.",
            "total_models": len(model_registry.list_all_models())
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to reload model registry: {str(exc)}")
