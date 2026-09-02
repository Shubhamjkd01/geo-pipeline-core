"""SatQuery FastAPI Application Gateway.

Lightweight, memory-efficient (< 300 MB RAM) orchestrator designed for 8 GB laptops.
"""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.registry.capability_registry import CapabilityRegistry
from backend.app.registry.model_registry import ModelRegistry
from backend.app.router.orchestrator import CapabilityOrchestrator
from backend.app.api.v1.api import api_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to initialize registries at startup."""
    setup_logging(settings.LOG_LEVEL)

    # 1. Initialize Capability & Model Registries
    cap_registry = CapabilityRegistry(settings.CAPABILITIES_CONFIG_PATH)
    model_registry = ModelRegistry(settings.MODELS_CONFIG_PATH)

    # 2. Initialize Orchestrator
    orchestrator = CapabilityOrchestrator(
        capability_registry=cap_registry,
        model_registry=model_registry
    )

    # Attach to app state for dependency access
    app.state.capability_registry = cap_registry
    app.state.model_registry = model_registry
    app.state.orchestrator = orchestrator

    yield


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Agentic, model-agnostic remote sensing analysis platform.",
    lifespan=lifespan
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API v1 Router
app.include_router(api_router, prefix=settings.API_V1_STR)

# Mount Frontend Static Assets
frontend_dir = os.path.abspath("frontend")
if os.path.isdir(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    js_dir = os.path.join(frontend_dir, "js")
    if os.path.isdir(js_dir):
        app.mount("/js", StaticFiles(directory=js_dir), name="js")

    css_dir = os.path.join(frontend_dir, "css")
    if os.path.isdir(css_dir):
        app.mount("/css", StaticFiles(directory=css_dir), name="css")

    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_path = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return {"message": "SatQuery API is online. Frontend index.html not found."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
