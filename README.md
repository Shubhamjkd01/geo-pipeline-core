# SatQuery (`geo-pipeline-core`)

**Model-agnostic multi-spectral geospatial processing, GeoTIFF ingestion, and vision-language orchestration pipeline for Earth Observation.**

SatQuery separates a lightweight local **FastAPI orchestration gateway and scientific GeoTIFF pipeline** from heavy remote **GPU vision-language inference services** hosted on Hugging Face ZeroGPU Spaces. Local execution handles raster validation, CRS/metadata extraction, co-registration verification, immutable storage, deterministic policy routing, and audit tracing while delegating model inference to official remote checkpoints.

---

## Key Highlights

- **Immutable GeoTIFF Ingestion & Integrity:** Uploaded `.tif` / `.tiff` rasters are preserved byte-exact in `storage/originals/` with SHA-256 verification. Display-only PNG previews are generated separately in `storage/previews/`, ensuring models always reference the original scientific raster rather than compressed proxies.
- **Deterministic 11-Stage Agentic Controller:** Every query executes through `ControlledAgentController` with hard-coded routing guardrails (Policy Rules 1–7) that prevent invalid routing, ambiguous multi-image dispatch, and fabricated masks or metrics.
- **Model-Agnostic Dynamic Registry:** Capabilities and models are declared in YAML (`config/capabilities.yaml`, `config/models.yaml`) and hot-reloadable via `POST /api/v1/models/reload` without restarting the server.
- **Real Model Outputs Only (Zero Mock Mode in v2.0):** In the active v2.0 configuration (`enable_automatic_fallbacks: false`), SatQuery routes strictly to two official remote specialists—**EarthMind-4B** (`sy1998/EarthMind-4B`) and **TEOChat** (`jirvin16/TEOChat`). When a model does not return a confidence score or segmentation mask, the API returns `null` / empty values rather than synthetic numbers.
- **Spatial Co-Registration & Compatibility Guard:** Paired inputs (bi-temporal `T1`/`T2` or `Optical + SAR`) are validated for CRS compatibility, bounding-box Intersection over Union (IoU, minimum 50% overlap by default), and modality consistency before inference.
- **Auditable Execution Traces:** Every response conforms to `SatQueryResponse` and includes a step-by-step `ExecutionTrace` with per-step status, latency in milliseconds, and diagnostic details.
- **Interactive Web Studio UI:** Bundled single-page web interface served directly by FastAPI with Three.js 3D Earth visualization, raster preview/metadata inspection, Anime.js animations, and jsPDF report export.

---

## System Architecture

```mermaid
flowchart TD
    Client["Web Studio UI (frontend/) / REST API Clients"] --> GW["FastAPI Gateway (backend/app/main.py)"]

    subgraph Geospatial["Scientific GeoTIFF Pipeline (backend/app/geospatial/)"]
        Upload["POST /api/v1/geotiff/upload"] --> Store["RasterStorage (SHA-256 immutable originals)"]
        Store --> Reader["GeoTiffReader (rasterio metadata + modality detection)"]
        Reader --> Preview["Visualization Proxy (storage/previews/*.png)"]
        Reader --> Meta["Metadata Store (storage/metadata/*.json)"]
        Meta --> Coreg["Pair Co-Registration Validator (CRS + IoU >= 50%)"]
    end

    GW --> Upload
    GW --> QueryAPI["POST /api/v1/query | /api/v1/geotiff/analyze"]
    QueryAPI --> Orch["CapabilityOrchestrator"]
    Orch --> Ctrl["ControlledAgentController (11-Stage Pipeline)"]

    subgraph Controller["Deterministic Routing & Execution"]
        S1["1. Input Validator"] --> S2["2. Input Configuration"]
        S2 --> S36["3–6. Intent Classification, Capability Match & Policy Rules (1–7)"]
        S36 --> S7["7. Tool Executor (HttpRuntimeDriver)"]
        S7 --> S8["8. Output Validator"]
        S8 --> S9["9. Evidence Fusion"]
        S9 --> S10["10. Answer Composer"]
        S10 --> S11["11. Auditable Execution Trace"]
    end

    Ctrl --> S1
    S36 -.-> Reg["Dynamic Model Registry (config/models.yaml)"]
    S7 -->|HTTP / Gradio SSE + HF_TOKEN| EM["EarthMind-4B (sy1998/EarthMind-4B)<br/>Single-Image VQA, Captioning, Grounding & Optical+SAR"]
    S7 -->|HTTP / Gradio SSE + HF_TOKEN| TC["TEOChat (jirvin16/TEOChat)<br/>Bi-Temporal Change VQA (T1 -> T2)"]
```

### Trace Stages Emitted by `ControlledAgentController`

Implemented in [`backend/app/controller/agent_controller.py`](backend/app/controller/agent_controller.py), the orchestrator records structured `TraceStep` entries under:

1. `1_input_validator` — Ingests file paths, stored `tif_*` IDs, or benchmark image payloads and extracts raster metadata.
2. `2_input_configuration` — Builds `InputConfigurationState` (image count, detected modalities, temporal/multisensor pair flags).
3. `3_to_6_planning_and_policy_check` — Runs `PolicyRulesEngine.build_plan_for_state()` and `validate_step()` to produce an authorized `ExecutionPlan` or reject invalid requests deterministically.
4. `7_tool_executor` — Resolves the active model adapter from `ModelRegistry` and invokes the remote service through `HttpRuntimeDriver` (supports both REST JSON and Hugging Face Gradio 2-step SSE API).
5. `8_output_validator` — Verifies specialist output contract compliance and checks for errors.
6. `9_evidence_fusion` — Combines geospatial metadata, temporal metadata, bounding boxes, and real masks (if returned).
7. `10_answer_composer` — Assembles the `SatQueryResponse` payload with honest `confidence` (never fabricated).

---

## Active Capabilities & AI Specialists (v2.0)

Defined in [`config/capabilities.yaml`](config/capabilities.yaml) and [`config/models.yaml`](config/models.yaml):

| Capability ID | Model ID | Official Checkpoint | Adapter Class | Env Override (Endpoint) | Default Remote Service |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `single_image_remote_sensing_vqa` | `rs_vqa_earthmind_4b` | `sy1998/EarthMind-4B` | `backend.app.specialists.rs_vqa.RemoteSensingVqaAdapter` | `EARTHMIND_SERVICE_URL` / `EARTHMIND_HEALTH_URL` | `SatQuery-EarthMind-Service` (HF Space) |
| `optical_sar_classification` | `optical_sar_earthmind_4b` | `sy1998/EarthMind-4B` | `backend.app.specialists.optical_sar.OpticalSarAdapter` | `EARTHMIND_SERVICE_URL` / `EARTHMIND_HEALTH_URL` | `SatQuery-EarthMind-Service` (HF Space) |
| `bi_temporal_change_analysis` | `change_analysis_teochat_v1` | `jirvin16/TEOChat` | `backend.app.specialists.change_analysis.ChangeAnalysisAdapter` | `TEOCHAT_SERVICE_URL` / `TEOCHAT_HEALTH_URL` | `SatQuery-TEOChat-Service` (HF Space) |

> **Registry Settings (`config/models.yaml`):**
> `default_timeout_seconds: 60`, `enable_automatic_fallbacks: false`, `max_fallback_depth: 0`.
> All active adapters use `runtime.type: "http"` and pass `Authorization: Bearer <HF_TOKEN>` when `HF_TOKEN` is set.

### Hard Routing Policy Rules (Rules 1–7)

Enforced in [`backend/app/controller/policy_rules.py`](backend/app/controller/policy_rules.py) before any model is called:

| Rule | Condition | Action / Target |
| :--- | :--- | :--- |
| **Rule 1** | Single image + general VQA prompt | Route to `EARTHMIND_SINGLE_IMAGE` (`task="vqa"`) |
| **Rule 2** | Single image + caption/describe prompt | Route to `EARTHMIND_SINGLE_IMAGE` (`task="captioning"`) |
| **Rule 3** | Single image + segment/mask/ground/locate prompt | Route to `EARTHMIND_SINGLE_IMAGE` (`task="segmentation"`, `predict_mask=True`) |
| **Rule 4** | Paired Optical (S2) + SAR (S1) / joint multisensor query | Route to `EARTHMIND_MULTISENSOR` (`optical_sar_earthmind_4b`) |
| **Rule 5** | Bi-temporal pair (`T1`, `T2`) / change query | Route to `TEOCHAT_TEMPORAL` (`change_analysis_teochat_v1`, `task="change_vqa"`) |
| **Rule 6** | Bi-temporal pair + localization query (`where`, `localize`, `mask`) | Route to `TEOCHAT_TEMPORAL` for textual spatial reasoning (no fabricated change mask) |
| **Rule 7** | 0 images, or change query with `< 2` images, or ambiguous multi-image pair | Deterministically reject with an explicit validation error |

---

## Scientific GeoTIFF Processing Pipeline

Located in [`backend/app/geospatial/`](backend/app/geospatial/):

- **`raster_storage.py` (`RasterStorage`)**
  - Accepts only `.tif` and `.tiff` uploads up to **200 MB**.
  - Sanitizes filenames and assigns unique IDs (`tif_<12-hex>`).
  - Writes untouched originals atomically to `storage/originals/`, previews to `storage/previews/`, and metadata JSON to `storage/metadata/`.
  - Provides `verify_integrity(file_id, expected_sha256)` for SHA-256 verification and `cleanup(file_id)` on failed validation.
- **`geotiff_reader.py` (`GeoTiffReader`)**
  - Uses `rasterio` to open GeoTIFFs from disk or `MemoryFile`.
  - Extracts CRS (EPSG/WKT), affine geotransform, spatial bounds, pixel resolution (GSD), band count, band descriptions, dtype, nodata value, driver name, and acquisition timestamp (from TIFF tags or filename date patterns).
  - Handles unreferenced TIFFs honestly (`is_georeferenced=False`, `crs=None`) without fabricating coordinates.
- **`modality_detector.py` (`detect_modality`)**
  - Hierarchical modality and sensor identification using: (1) explicit user hint, (2) embedded band descriptions (`B01`–`B12`, `B8A`, `VV`, `VH`, `HH`, `HV`), (3) TIFF metadata tags, (4) filename/path patterns, and (5) band-count fallback.
- **`registration.py` (`verify_pair_coregistration`, `reproject_to_reference`)**
  - Checks CRS consistency, transforms bounds when needed, computes geographic bounding-box IoU, and rejects pairs below the overlap threshold (`min_overlap_ratio=0.50` default).
- **`visualization.py`**
  - Generates display-only uint8 PNG previews using 2nd–98th percentile contrast stretching (`max_dim=1024`) without modifying original raster arrays.
- **`raster_metadata.py` (`RasterMetadata`)**
  - Supports `pixel_to_geo()`, `geo_to_pixel()`, and `calculate_mask_area_km2()` derived strictly from actual pixel resolution and CRS (projected meters or EPSG:4326 latitude-corrected degrees).
- **`raster_preprocessor.py` (`RasterPreprocessor`)**
  - Exports 2D binary masks back to georeferenced `uint8` GeoTIFFs preserving the reference CRS, affine transform, and raster dimensions.

---

## Project Structure

```text
geo-pipeline-core/
├── backend/
│   └── app/
│       ├── main.py                      # FastAPI entrypoint, static mounts, lifespan setup
│       ├── api/v1/
│       │   ├── api.py                   # v1 router aggregation
│       │   └── endpoints/
│       │       ├── query.py             # POST /api/v1/query & /multipart
│       │       ├── geotiff.py           # Upload, sample load, preview, metadata, pair validation, analyze, export_mask
│       │       ├── capabilities.py      # GET /api/v1/capabilities
│       │       ├── models.py            # GET /api/v1/models, by-capability, POST /reload
│       │       └── health.py            # GET /api/v1/health (gateway + remote checks)
│       ├── controller/
│       │   ├── agent_controller.py      # 11-stage ControlledAgentController
│       │   ├── capability_registry.py   # Strict CapabilitySpec definitions
│       │   ├── policy_rules.py          # PolicyRulesEngine (Rules 1–7)
│       │   └── state.py                 # InputConfigurationState, ExecutionPlan, PlanStep
│       ├── core/
│       │   ├── config.py                # Pydantic BaseSettings (.env support)
│       │   └── logging.py               # Logging setup
│       ├── geospatial/                  # GeoTIFF ingestion, storage, modality, co-registration, visualization
│       ├── registry/                    # Dynamic YAML CapabilityRegistry & ModelRegistry
│       ├── router/                      # CapabilityOrchestrator & IntentClassifier
│       ├── runtimes/                    # BaseRuntimeDriver, HttpRuntimeDriver (REST + Gradio SSE), LocalPythonDriver
│       ├── schemas/                     # Pydantic v2 request/response/contract/trace schemas
│       ├── services/                    # Supporting engines (confidence, evidence, synthesis, trace manager)
│       └── specialists/                 # EarthMind-4B, Optical+SAR, TEOChat adapters (+ legacy mock fallback)
├── config/
│   ├── capabilities.yaml                # Domain capability definitions (v2.0)
│   └── models.yaml                      # Active model registry (EarthMind-4B & TEOChat)
├── data/
│   ├── sample_RGB_geotiff.tif
│   ├── geotiff_samples/                 # 13 sample GeoTIFFs (S2 bands, S1 VV/VH, DEM, bi-temporal pair, RGB)
│   └── sample_test_data/                # 17 PNG test assets (12 S2/S1 bands, bi-temporal pair, change mask, RGB)
├── deploy_hf/
│   ├── earthmind_gradio/                # Active HF ZeroGPU Space app for EarthMind-4B
│   ├── teochat_gradio/                  # Active HF ZeroGPU Space app + vendored Video-LLaVA code for TEOChat
│   ├── sync_earthmind_space.py          # Git-based HF Space deployer for EarthMind-4B
│   ├── sync_teochat_space.py            # Git-based HF Space deployer for TEOChat
│   ├── bifold_gradio/, bifold_space/    # Legacy/reference BIFOLD ResNet-50 deployments
│   ├── geochat_gradio/                  # Legacy/reference GeoChat-7B deployment
│   └── sync_space.py, sync_geochat_space.py
├── frontend/
│   ├── index.html                       # Single-page UI (Home, Login, Studio views)
│   ├── css/style.css                    # Studio styling
│   ├── js/app.js                        # Frontend logic & API integration
│   ├── assets/                          # Images, Earth textures, demo workflow video
│   └── data/sample_test_data/           # Client-accessible sample band & scene previews
├── remote_services/                     # Reference standalone FastAPI GPU workers & Colab launcher notebook
│   ├── colab_gpu_launcher.ipynb
│   ├── optical_sar_service/app.py       # Reference BIFOLD ResNet-50 worker
│   ├── rs_vqa_service/app.py            # Reference GeoChat-7B worker
│   └── change_analysis_service/app.py   # Reference CDVQA worker
├── scripts/
│   ├── run_6_validation_tests.py        # End-to-end 6-test remote specialist validation script
│   ├── run_phase2_acceptance_tests.py   # Phase 2 acceptance suite (Tests A–G)
│   ├── validation_results.json          # Recorded run output from 6-test script
│   └── phase2_acceptance_results.json   # Recorded run output from Tests A–G
├── tests/                               # 7 pytest modules (40 collected tests)
├── .env.example
├── requirements.txt
└── run.bat                              # Windows launcher script
```

> **Note on Legacy / Reference Modules:** Earlier iterations used **BIFOLD ResNet-50** (BigEarthNet v2.0 12-band fusion), **GeoChat-7B**, and **CDVQA** with an in-process mock fallback. Those files remain in the repository (`remote_services/`, `deploy_hf/bifold_*`, `deploy_hf/geochat_gradio/`, `backend/app/specialists/mock_fallback.py`, and `backend/app/services/`) for reference and unit tests, but are **not** active in `config/models.yaml` v2.0.

---

## API Reference

All routes are served by FastAPI (`http://localhost:8000` by default). Interactive OpenAPI documentation is available at `/docs`.

### Query & Registry Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/query` | Execute a JSON `SatQueryRequest` through the 11-stage controller |
| `POST` | `/api/v1/query/multipart` | Execute a query with multipart file uploads (converted to base64 payloads) |
| `GET` | `/api/v1/capabilities` | List all registered remote sensing capabilities |
| `GET` | `/api/v1/models` | List all registered models, runtime drivers, and priorities |
| `GET` | `/api/v1/models/by-capability/{capability_id}` | List models for a capability ordered by priority |
| `POST` | `/api/v1/models/reload` | Hot-reload `config/models.yaml` without restarting the server |
| `GET` | `/api/v1/health` | Check local gateway health and ping configured remote worker endpoints |

### GeoTIFF Pipeline Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/geotiff/upload` | Validate, store untouched original (`.tif`/`.tiff`), extract metadata, and generate preview PNG |
| `POST` | `/api/input/upload` | Route alias for `POST /api/v1/geotiff/upload` |
| `POST` | `/api/v1/geotiff/load-sample?sample_id=...` | Load a bundled sample GeoTIFF (`sentinel2`, `bitemporal_t1`, `bitemporal_t2`, `sar_vh`, `sar_vv`, `optical`) |
| `GET` | `/api/v1/geotiff/preview/{file_id}` | Return the display-only PNG preview (`X-Visualization-Notice` header set) |
| `GET` | `/api/v1/geotiff/metadata/{file_id}` | Return stored normalized metadata JSON for an uploaded raster |
| `POST` | `/api/v1/geotiff/validate-pair` | Validate CRS, spatial overlap (IoU), and compatibility for a pair of `file_id`s |
| `POST` | `/api/v1/geotiff/analyze` | Unified analysis endpoint supporting `mode`: `"single"`, `"bitemporal"`, or `"optical_sar"` |
| `POST` | `/api/v1/geotiff/inspect` | Inspect a GeoTIFF directly in memory and return metadata + base64 visual proxy |
| `POST` | `/api/v1/geotiff/export_mask` | Export a 2D binary segmentation mask as a georeferenced GeoTIFF download |

### Static & UI Routes

- `GET /` — Serves `frontend/index.html`
- `/static`, `/js`, `/css`, `/assets`, `/data` — Frontend static assets
- `/previews` — Generated visualization PNG previews from `storage/previews/`

### Example: Upload and Analyze a GeoTIFF

```bash
# 1. Upload a GeoTIFF (original preserved untouched; preview generated separately)
curl -X POST http://127.0.0.1:8000/api/v1/geotiff/upload \
  -F "file=@data/geotiff_samples/Sentinel_RGB_HighRes.tif"

# 2. Run single-image analysis using the returned file_id
curl -X POST http://127.0.0.1:8000/api/v1/geotiff/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "mode": "single",
    "file_id": "<file_id_from_step_1>",
    "query": "Describe the land cover and major features visible."
  }'
```

---

## Getting Started

### 1. Prerequisites

- **Python 3.10+** (verified in this workspace with Python 3.14 on Windows)
- **GDAL / Rasterio** (required for all GeoTIFF reading, metadata extraction, co-registration, and mask export)
- **Hugging Face Token (`HF_TOKEN`)** (required for authenticated calls and ZeroGPU access to remote Spaces)

### 2. Clone & Install Dependencies

```bash
git clone https://github.com/Shubhamjkd01/geo-pipeline-core.git
cd geo-pipeline-core

pip install -r requirements.txt
pip install rasterio
```

> **Important Dependency Note:** `rasterio` is imported by `backend/app/geospatial/geotiff_reader.py`, `registration.py`, and `raster_preprocessor.py`, but is not currently listed inside `requirements.txt`. Install `rasterio` separately as shown above.

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials and endpoints:

```bash
cp .env.example .env
```

Active v2.0 variables read by `backend/app/core/config.py`, `config/models.yaml`, and `HttpRuntimeDriver`:

```env
SATQUERY_ENV=production
SATQUERY_HOST=0.0.0.0
SATQUERY_PORT=8000
SATQUERY_LOG_LEVEL=INFO

# Required for authenticated Hugging Face ZeroGPU Space inference
HF_TOKEN=your_huggingface_token_here

# Optional overrides for active v2.0 remote model services
EARTHMIND_SERVICE_URL=https://shubham0328an-satquery-earthmind-service.hf.space/predict
EARTHMIND_HEALTH_URL=https://shubham0328an-satquery-earthmind-service.hf.space/health
TEOCHAT_SERVICE_URL=https://shubham0328an-satquery-teochat-service.hf.space/change_vqa
TEOCHAT_HEALTH_URL=https://shubham0328an-satquery-teochat-service.hf.space/health

# Optional override for local raster storage location (defaults to ./storage)
SATQUERY_STORAGE_DIR=storage
```

> **Note:** `.env.example` still includes legacy `BIFOLD_*`, `GEOCHAT_*`, `CDVQA_*`, and `ENABLE_AUTOMATIC_FALLBACKS` keys from v1. Never commit your real `.env` file or API tokens (`.env` is excluded via `.gitignore`).

### 4. Run the Server

Cross-platform:
```bash
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Windows helper script ([`run.bat`](run.bat)):
```bat
run.bat
```
*(Note: `run.bat` invokes `"C:\Program Files\Python314\python.exe"`; adjust the path if Python is installed elsewhere.)*

Then open:
- **Web Studio UI:** `http://127.0.0.1:8000`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`

---

## Bundled Sample Data

### GeoTIFF Samples (`data/geotiff_samples/` & `data/sample_RGB_geotiff.tif`)
- `Sentinel_RGB_HighRes.tif` (`sample_id=sentinel2`)
- `BiTemporal_T1_Baseline_PreFlood.tif` (`sample_id=bitemporal_t1`)
- `BiTemporal_T2_Target_PostFlood.tif` (`sample_id=bitemporal_t2`)
- `Sentinel1_SAR_VH_Radar.tif` (`sample_id=sar_vh`)
- `Sentinel1_SAR_VV_Radar.tif` (`sample_id=sar_vv`)
- `Sentinel2_Band_B02_Blue.tif`, `B03_Green.tif`, `B04_Red.tif`, `B08_NIR.tif`, `B11_SWIR.tif`, `B12_SWIR2.tif`
- `Elevation_Digital_Terrain.tif`, `Satellite_Surface_Float32.tif`
- `data/sample_RGB_geotiff.tif` (`sample_id=optical`)

### PNG Benchmark Assets (`data/sample_test_data/`)
- 10 Sentinel-2 band PNGs (`band_B02.png`–`band_B12.png`, `band_B8A.png`)
- 2 Sentinel-1 SAR polarization PNGs (`band_VV.png`, `band_VH.png`)
- Bi-temporal test set (`bitemporal_t1_baseline.png`, `bitemporal_t2_target.png`, `bitemporal_change_mask.png`)
- RGB scenes (`sample_satellite_rgb.png`, `realistic_satellite_scene.png`)

---

## Deploying Remote Model Services (Hugging Face Spaces)

Active v2.0 deployment bundles use `HF_TOKEN` from your environment or `.env`:

```bash
# Deploy EarthMind-4B ZeroGPU Space (deploy_hf/earthmind_gradio/)
python deploy_hf/sync_earthmind_space.py

# Deploy TEOChat ZeroGPU Space (deploy_hf/teochat_gradio/)
python deploy_hf/sync_teochat_space.py
```

Legacy/reference deployment assets are also included under `deploy_hf/bifold_gradio/`, `deploy_hf/bifold_space/`, `deploy_hf/geochat_gradio/`, and `remote_services/` (including `remote_services/colab_gpu_launcher.ipynb`).

---

## Testing & Verification

### Automated Test Suite (`tests/`)

The repository contains **7 test modules** (**40 collected tests** via `pytest --collect-only`):

| Test File | Scope |
| :--- | :--- |
| `tests/test_geotiff_pipeline.py` | 17 tests covering `.tif`/`.tiff` upload, rejecting `.jpg`/`.png`/corrupted/non-raster files, metadata extraction, unreferenced TIFF handling, separate preview generation, SHA-256 immutability, single/bi-temporal/optical+SAR pair validation, UI payload contract, and passing original TIFFs to the pipeline |
| `tests/test_api.py` | FastAPI endpoint tests (`/capabilities`, `/models`, `/health`, `/query`) |
| `tests/test_capability_routing.py` | Intent classification & capability override tests |
| `tests/test_model_registry.py` | Capability & model registry YAML loading and model swapping |
| `tests/test_adapters.py` | Legacy mock fallback adapter contract tests |
| `tests/test_bifold_specialist.py` | BIFOLD constant, band validation, normalization, adapter, and registry tests |
| `tests/test_geochat_specialist.py` | GeoChat task detection, bbox normalization, validation, adapter, and registry tests |

Run the non-`test_api.py` test suite (6 modules, 36 tests):
```bash
python -m pytest tests/test_geotiff_pipeline.py tests/test_adapters.py tests/test_bifold_specialist.py tests/test_capability_routing.py tests/test_geochat_specialist.py tests/test_model_registry.py -v
```
Verified in this workspace:
- `tests/test_geotiff_pipeline.py`: **`17 passed` in 0.76s**
- `test_adapters.py`, `test_bifold_specialist.py`, `test_capability_routing.py`, `test_geochat_specialist.py`, `test_model_registry.py`: **`19 passed` in 26.79s**
- (Both runs emitted deprecation warnings from FastAPI/Python 3.14 and rasterio.)

> **Note on Live Network Tests:** Because v2.0 disables automatic mock fallbacks (`enable_automatic_fallbacks: false`), tests in `tests/test_api.py` (such as `test_query_endpoint_execution` and `test_health_endpoint`) communicate with the configured remote Hugging Face Spaces and depend on network connectivity and available ZeroGPU quota.

### End-to-End Validation Scripts (`scripts/`)

- **`scripts/run_6_validation_tests.py`** — Runs 6 end-to-end tests across EarthMind-4B (captioning, counting/VQA, water segmentation, S1+S2 multisensor) and TEOChat (change detection, built-up expansion), saving output to `scripts/validation_results.json`.
- **`scripts/run_phase2_acceptance_tests.py`** — Runs Acceptance Tests A–G against `ControlledAgentController` and GeoTIFF samples, saving output to `scripts/phase2_acceptance_results.json`.

---

## Known Limitations & Current Status

For full transparency during technical review:

1. **Remote ZeroGPU Quota:** In the recorded Phase 2 acceptance run (`scripts/phase2_acceptance_results.json`), `TEST_A` (EarthMind-4B single-image captioning) succeeded end-to-end (`21.9s`, `EPSG:32618`), while `TEST_B`–`TEST_E` hit free-tier Hugging Face ZeroGPU daily quota limits (`30s requested vs. 28s left`). `TEST_F` (single image + change query) and `TEST_G` (non-overlapping Optical+SAR pair, `0.0%` overlap) were correctly rejected by the local policy and co-registration guards in `3.1ms` and `13.5ms`.
2. **Earlier Remote Container Dependency Logs:** The earlier recorded `scripts/validation_results.json` captured missing-package errors (`einops` on EarthMind, `clip_loss` version mismatch on TEOChat `transformers`). Current `deploy_hf/earthmind_gradio/requirements.txt` and `deploy_hf/teochat_gradio/requirements.txt` explicitly include `einops>=0.6.1` and `transformers>=4.37.2` (TEOChat) / `transformers>=4.42.3` (EarthMind).
3. **Configuration Drift Between v1 and v2.0:** `requirements.txt` omits `rasterio`, `.env.example` lists legacy v1 endpoint variable names, and a few legacy docs/test comments in the repo still describe v1 BIFOLD/GeoChat/mock-fallback behavior. The authoritative active runtime specification is [`config/models.yaml`](config/models.yaml) + [`backend/app/controller/agent_controller.py`](backend/app/controller/agent_controller.py).
4. **Hardcoded Windows Path in `run.bat`:** `run.bat` points directly to `C:\Program Files\Python314\python.exe`. Use `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` for portable execution.
5. **Security Hygiene:** Do not commit `.env` files or embed Hugging Face tokens in documentation or scripts. If any token was ever committed previously in auxiliary docs (such as quickstart spreadsheets), revoke and rotate it immediately.

---

## Upstream Model References

- **EarthMind-4B:** [`sy1998/EarthMind-4B`](https://huggingface.co/sy1998/EarthMind-4B) — [github.com/shuyansy/EarthMind](https://github.com/shuyansy/EarthMind)
- **TEOChat:** [`jirvin16/TEOChat`](https://huggingface.co/jirvin16/TEOChat) — [github.com/ermongroup/TEOChat](https://github.com/ermongroup/TEOChat)
