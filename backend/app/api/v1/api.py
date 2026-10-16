"""APIRouter aggregation for v1 endpoints."""
from fastapi import APIRouter
from backend.app.api.v1.endpoints import query, capabilities, models, health, geotiff

api_router = APIRouter()
api_router.include_router(query.router, prefix="/query", tags=["Query"])
api_router.include_router(geotiff.router, prefix="/geotiff", tags=["GeoTIFF"])
api_router.include_router(capabilities.router, prefix="/capabilities", tags=["Capabilities"])
api_router.include_router(models.router, prefix="/models", tags=["Models"])
api_router.include_router(health.router, prefix="/health", tags=["Health"])
