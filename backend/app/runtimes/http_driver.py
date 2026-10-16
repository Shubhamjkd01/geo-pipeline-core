"""Async HTTP Runtime Driver for Remote Model Workers.

Supports:
1. Standard FastAPI / REST microservices (e.g. POST /predict)
2. Hugging Face Spaces Gradio API (with automatic HF_TOKEN ZeroGPU authentication)
"""
import os
import json
import base64
import logging
from typing import Any, Dict, Optional, List
import httpx
from backend.app.runtimes.base import BaseRuntimeDriver

logger = logging.getLogger("satquery.runtimes.http")


def get_hf_token() -> Optional[str]:
    """Retrieve HF_TOKEN from environment or .env file across multiple search paths."""
    token = os.getenv("HF_TOKEN")
    if token and token.strip():
        return token.strip().strip('"\'')

    search_paths = [
        ".env",
        os.path.join(os.getcwd(), ".env"),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".env")),
        r"c:\SaTQuerry\.env",
    ]
    for path in search_paths:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line_str = line.strip()
                        if line_str.startswith("HF_TOKEN="):
                            val = line_str.split("=", 1)[1].strip().strip('"\'')
                            if val:
                                return val
            except Exception:
                pass
    return None


class HttpRuntimeDriver(BaseRuntimeDriver):
    """Executes remote model calls over HTTP / REST or Hugging Face Gradio Spaces."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.endpoint = config.get("endpoint", "")
        self.health_endpoint = config.get("health_endpoint", "")
        self.default_timeout = float(config.get("timeout_seconds", 45.0))
        self.hf_token = get_hf_token()

    def _get_auth_headers(self) -> Dict[str, str]:
        """Build request headers with Hugging Face Token if available."""
        headers = {"Content-Type": "application/json"}
        token = self.hf_token or get_hf_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    async def _invoke_gradio_space(self, client: httpx.AsyncClient, base_url: str, fn_name: str, data_args: List[Any]) -> Any:
        """Call Hugging Face Gradio Space using authenticated 2-step Event Stream API."""
        headers = self._get_auth_headers()
        call_url = f"{base_url}/gradio_api/call/{fn_name}"
        post_res = await client.post(call_url, json={"data": data_args}, headers=headers)
        post_res.raise_for_status()
        event_id = post_res.json().get("event_id")
        if not event_id:
            raise ValueError(f"Gradio Space did not return event_id: {post_res.text}")

        # Fetch event stream result with authentication
        stream_url = f"{base_url}/gradio_api/call/{fn_name}/{event_id}"
        stream_res = await client.get(stream_url, headers=headers)
        stream_res.raise_for_status()

        # Parse SSE (Server-Sent Events) payload
        lines = stream_res.text.strip().split("\n")
        data_lines = []
        for line in lines:
            line_str = line.strip()
            if line_str.startswith("data:"):
                payload_str = line_str[len("data:"):].strip()
                if payload_str:
                    data_lines.append(payload_str)

        if data_lines:
            for raw_json in reversed(data_lines):
                try:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, list):
                        return parsed
                    elif isinstance(parsed, dict):
                        if parsed.get("error") is not None:
                            raise RuntimeError(f"Hugging Face ZeroGPU Error: {parsed['error']}")
                        if "confidences" in parsed or "label" in parsed or len(parsed) > 1:
                            return parsed
                except Exception as e:
                    if "Hugging Face ZeroGPU Error" in str(e):
                        raise
                    continue

            # Fallback to first non-error parsed json
            return json.loads(data_lines[-1])

        raise ValueError(f"No valid data returned in Gradio event stream: {stream_res.text[:200]}")

    async def invoke(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        """Post payload to remote inference microservice or Hugging Face Space."""
        if not self.endpoint:
            raise ValueError("HttpRuntimeDriver error: 'endpoint' URL is not configured.")

        timeout_val = timeout if timeout is not None else self.default_timeout
        headers = self._get_auth_headers()

        async with httpx.AsyncClient(timeout=timeout_val) as client:
            def to_gradio_img(img_in):
                if not img_in:
                    return None
                if isinstance(img_in, dict):
                    if "url" in img_in:
                        return {"url": img_in["url"]}
                    if "path" in img_in:
                        return to_gradio_img(img_in["path"])
                if isinstance(img_in, str):
                    if img_in.startswith("data:image"):
                        return {"url": img_in}
                    elif os.path.exists(img_in):
                        try:
                            with open(img_in, "rb") as f:
                                b64 = base64.b64encode(f.read()).decode("utf-8")
                            ext = "png" if img_in.lower().endswith(".png") else "jpeg"
                            return {"url": f"data:image/{ext};base64,{b64}"}
                        except Exception as e:
                            logger.warning(f"Could not encode local image {img_in}: {e}")
                            return None
                    elif img_in.startswith("http://") or img_in.startswith("https://"):
                        return {"url": img_in}
                return None

            # 1. Handle Hugging Face EarthMind Space (sy1998/EarthMind-4B)
            if "earthmind-service.hf.space" in self.endpoint:
                base_url = "https://shubham0328an-satquery-earthmind-service.hf.space"
                query = payload.get("query", "Describe this satellite image.")
                task_type = payload.get("task_type", "vqa")
                img_opt = payload.get("image")
                img_sar = payload.get("image_sar")

                gradio_opt = to_gradio_img(img_opt)
                gradio_sar = to_gradio_img(img_sar)

                gradio_out = await self._invoke_gradio_space(
                    client, base_url, "predict",
                    [gradio_opt, gradio_sar, query, task_type]
                )
                if isinstance(gradio_out, list) and len(gradio_out) >= 1:
                    answer = str(gradio_out[0])
                    boxes = gradio_out[1] if len(gradio_out) > 1 and isinstance(gradio_out[1], list) else []
                    mask = gradio_out[2] if len(gradio_out) > 2 else None
                    return {
                        "status": "success",
                        "answer": answer,
                        "prediction": answer,
                        "bounding_boxes": boxes,
                        "mask": mask,
                        "confidence": None,
                        "task_type": task_type
                    }
                raise ValueError(f"Unexpected EarthMind output format: {gradio_out}")

            # 2. Handle Hugging Face TEOChat Space (jirvin16/TEOChat)
            elif "teochat-service.hf.space" in self.endpoint:
                base_url = "https://shubham0328an-satquery-teochat-service.hf.space"
                query = payload.get("query", "What changed between these two dates?")
                img_t1 = payload.get("image_t1") or payload.get("image")
                img_t2 = payload.get("image_t2")

                gradio_t1 = to_gradio_img(img_t1)
                gradio_t2 = to_gradio_img(img_t2)

                gradio_out = await self._invoke_gradio_space(
                    client, base_url, "predict",
                    [gradio_t1, gradio_t2, query]
                )
                if isinstance(gradio_out, list) and len(gradio_out) >= 1:
                    answer = str(gradio_out[0])
                    return {
                        "status": "success",
                        "answer": answer,
                        "delta_narrative": answer,
                        "confidence": None
                    }
                elif isinstance(gradio_out, str):
                    return {
                        "status": "success",
                        "answer": gradio_out,
                        "delta_narrative": gradio_out,
                        "confidence": None
                    }
                raise ValueError(f"Unexpected TEOChat output format: {gradio_out}")

            # 3. Handle Legacy Hugging Face GeoChat Space
            elif "geochat-service.hf.space" in self.endpoint:
                base_url = "https://shubham0328an-satquery-geochat-service.hf.space"
                query = payload.get("query", "Describe this satellite image.")
                task_type = payload.get("task_type", "vqa")
                params = payload.get("parameters", {})
                temp = float(params.get("temperature", 0.2))
                tokens = int(params.get("max_tokens", 512))
                image_input = payload.get("image")
                gradio_image = to_gradio_img(image_input)

                gradio_out = await self._invoke_gradio_space(
                    client, base_url, "execute_vlm_inference",
                    [gradio_image, query, task_type, temp, tokens]
                )
                if isinstance(gradio_out, list) and len(gradio_out) >= 1:
                    text = str(gradio_out[0])
                    raw_boxes = gradio_out[1] if len(gradio_out) > 1 else []
                    boxes = []
                    if isinstance(raw_boxes, list):
                        for idx, b in enumerate(raw_boxes):
                            if isinstance(b, list) and len(b) == 4:
                                boxes.append({
                                    "box_id": f"bbox_{idx + 1}",
                                    "raw_coords_1000": [int(coord * 1000) if coord <= 1.0 else int(coord) for coord in b],
                                    "normalized_coords": {
                                        "ymin": b[0] if b[0] <= 1.0 else round(b[0] / 1000.0, 4),
                                        "xmin": b[1] if b[1] <= 1.0 else round(b[1] / 1000.0, 4),
                                        "ymax": b[2] if b[2] <= 1.0 else round(b[2] / 1000.0, 4),
                                        "xmax": b[3] if b[3] <= 1.0 else round(b[3] / 1000.0, 4),
                                    }
                                })
                    return {
                        "status": "success",
                        "text": text,
                        "answer": text,
                        "bounding_boxes": boxes,
                        "task_type": task_type
                    }
                else:
                    raise ValueError(f"Unexpected GeoChat output format: {gradio_out}")

            # 2. Handle Hugging Face BIFOLD Space
            elif "bifold-service.hf.space" in self.endpoint:
                base_url = "https://shubham0328an-satquery-bifold-service.hf.space"
                threshold = float(payload.get("threshold", 0.50))
                
                query_str = str(payload.get("query", "")).lower()
                if "urban" in query_str or "commercial" in query_str or "industrial" in query_str or "building" in query_str:
                    preset = "Urban Commercial & Industrial Units"
                elif "water" in query_str or "marine" in query_str or "river" in query_str or "lake" in query_str:
                    preset = "Inland Water & Marine Bodies"
                elif "forest" in query_str or "tree" in query_str or "wood" in query_str or "dense" in query_str:
                    preset = "Coniferous & Mixed Dense Forest"
                else:
                    preset = "Agricultural Farmland & Crops"

                gradio_out = await self._invoke_gradio_space(
                    client, base_url, "run_bifold_inference",
                    [preset, threshold]
                )
                if isinstance(gradio_out, (list, dict)):
                    class_data = gradio_out[0] if isinstance(gradio_out, list) else gradio_out
                    ranked = []
                    if isinstance(class_data, dict):
                        if "confidences" in class_data and isinstance(class_data["confidences"], list):
                            ranked = [
                                (item["label"], float(item["confidence"]))
                                for item in class_data["confidences"]
                                if "label" in item and "confidence" in item
                            ]
                        else:
                            ranked = sorted(
                                [(k, float(v)) for k, v in class_data.items() if isinstance(v, (int, float))],
                                key=lambda x: x[1],
                                reverse=True
                            )

                    selected = [(k, v) for k, v in ranked if v >= threshold]
                    return {
                        "status": "success",
                        "all_scores": ranked,
                        "selected": selected,
                        "predictions": {k: v for k, v in ranked}
                    }

            # 3. Standard REST POST fallback
            try:
                response = await client.post(self.endpoint, json=payload, headers=headers)
                response.raise_for_status()
                return response.json()
            except httpx.TimeoutException as exc:
                logger.error("Timeout connecting to remote model worker %s: %s", self.endpoint, exc)
                raise TimeoutError(f"Remote worker at {self.endpoint} timed out after {timeout_val}s.") from exc
            except httpx.HTTPStatusError as exc:
                logger.error("HTTP error from remote worker %s: %s (Status: %d)", self.endpoint, exc, exc.response.status_code)
                raise RuntimeError(f"Remote worker returned HTTP {exc.response.status_code}: {exc.response.text}") from exc
            except httpx.RequestError as exc:
                logger.error("Connection error to remote worker %s: %s", self.endpoint, exc)
                raise ConnectionError(f"Failed to connect to remote worker at {self.endpoint}: {str(exc)}") from exc

    async def check_health(self) -> Dict[str, Any]:
        """Ping remote health endpoint."""
        target_url = self.health_endpoint or self.endpoint
        if not target_url:
            return {"status": "unconfigured", "reachable": False}

        headers = self._get_auth_headers()
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                res = await client.get(target_url, headers=headers)
                is_healthy = (res.status_code in (200, 206))
                return {
                    "status": "healthy" if is_healthy else "degraded",
                    "reachable": True,
                    "status_code": res.status_code,
                    "details": res.json() if is_healthy and "application/json" in res.headers.get("content-type", "") else res.text[:200]
                }
        except Exception as exc:
            return {
                "status": "offline",
                "reachable": False,
                "error": str(exc)
            }
