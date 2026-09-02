"""Health & Diagnostic Endpoints."""
from fastapi import APIRouter, Request

router = APIRouter()


@router.get("")
async def health_check(request: Request):
    """System-wide health check verifying backend gateway and all remote worker endpoints."""
    model_registry = request.app.state.model_registry
    remote_health = await model_registry.check_all_health()

    all_healthy = all(
        h.get("runtime_health", {}).get("status") == "healthy"
        for h in remote_health.values()
    ) if remote_health else True

    return {
        "status": "healthy" if all_healthy else "degraded",
        "gateway": {
            "status": "healthy",
            "environment": "local_laptop_8gb_safe"
        },
        "models": remote_health
    }
