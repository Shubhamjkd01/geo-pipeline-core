"""Main Query Execution Endpoint."""
import base64
from typing import List, Optional
from fastapi import APIRouter, Request, UploadFile, File, Form, HTTPException
from backend.app.schemas.query import SatQueryRequest
from backend.app.schemas.response import SatQueryResponse

router = APIRouter()


@router.post("", response_model=SatQueryResponse)
async def execute_query_json(
    query_req: SatQueryRequest,
    request: Request
):
    """Execute a satellite analysis query using JSON payload."""
    orchestrator = request.app.state.orchestrator
    try:
        response = await orchestrator.execute_query(query_req)
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query execution error: {str(exc)}")


@router.post("/multipart", response_model=SatQueryResponse)
async def execute_query_multipart(
    request: Request,
    query: str = Form(""),
    capability_override: Optional[str] = Form(None),
    model_override: Optional[str] = Form(None),
    files: List[UploadFile] = File(default=[])
):
    """Execute a query with direct multipart file uploads (e.g. 12 GeoTIFFs or T1/T2 pair)."""
    orchestrator = request.app.state.orchestrator

    # Convert uploaded files to base64 images dict
    images_dict = {}
    for f in files:
        content = await f.read()
        b64 = base64.b64encode(content).decode("utf-8")
        # Use filename or stem as key (e.g. 'B02', 'B03', 'VH', 'VV', 't1', 't2')
        key = f.filename.rsplit(".", 1)[0]
        images_dict[key] = b64

    query_req = SatQueryRequest(
        query=query,
        capability_override=capability_override,
        model_override=model_override,
        images=images_dict,
        metadata={"uploaded_files": [f.filename for f in files]}
    )

    try:
        response = await orchestrator.execute_query(query_req)
        return response
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query execution error: {str(exc)}")
