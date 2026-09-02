# 🛰️ SatQuery: Model-Agnostic Agentic Remote Sensing Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![ZeroGPU](https://img.shields.io/badge/HuggingFace-ZeroGPU-orange.svg)](https://huggingface.co/spaces)
[![Tests](https://img.shields.io/badge/Tests-23%20Passing-brightgreen.svg)](tests/)
[![Memory](https://img.shields.io/badge/RAM%20Footprint-%3C20MB%20RSS-success.svg)](backend/)

**SatQuery** is a high-performance, model-agnostic remote sensing AI platform designed to run lightweight agentic workflows on local commodity hardware (< 300MB RAM) while orchestrating state-of-the-art vision-language models and multi-spectral neural networks deployed on Hugging Face ZeroGPU clouds.

---

## 🌟 Key Features

* **🧠 Model-Agnostic Dynamic Registry:** Hot-swap and route models via declarative `config/models.yaml` and `config/capabilities.yaml` without changing application code.
* **🛡️ Zero-Downtime Fallback Engine:** Automatic in-process simulation fallbacks prevent gateway crashes during remote cloud worker timeouts or network outages.
* **🛰️ Live Specialist 1 — BIFOLD ResNet-50:** 12-Channel Sentinel-2 (Optical) + Sentinel-1 (SAR) multi-sensor fusion predicting 19 BigEarthNet v2.0 Corine Land Cover classes.
* **👁️ Live Specialist 2 — GeoChat-7B VLM:** Grounded Large Vision-Language Model (`MBZUAI/geochat-7b`) supporting Remote Sensing Visual Question Answering (VQA), Scene Captioning, and Spatial Grounding with normalized bounding boxes `[ymin, xmin, ymax, xmax]`.
* **📊 Multi-Factor Calibrated Confidence Engine:** Scientific scoring synthesizing raw model certainty, spectral band completeness, spatial evidence grounding, and semantic consistency.
* **⏱️ Real-Time Audit Trace:** Millisecond-level transparency logging every execution stage from validation to model inference.
* **🚀 1-Click Cloud Deployers:** Standalone Python automation scripts to push and sync microservices to Hugging Face Spaces in seconds.

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    User["Client / Web UI Dashboard (Port 8000)"] --> Gateway["FastAPI Async Gateway (<20MB RAM)"]
    Gateway --> Intent["Intent Classifier & Modality Router"]
    Intent --> Registry["Dynamic Model Registry (models.yaml)"]
    
    Registry -->|optical_sar_classification| S1["Specialist 1: BIFOLD ResNet-50 12-Band"]
    Registry -->|single_image_remote_sensing_vqa| S2["Specialist 2: GeoChat-7B RS-VLM"]
    Registry -->|bi_temporal_change_analysis| S3["Specialist 3: CDVQA Adapter"]
    
    S1 --> HF1["Hugging Face ZeroGPU: SatQuery-bifold-service"]
    S2 --> HF2["Hugging Face ZeroGPU: SatQuery-geochat-service"]
    
    Registry -.->|Fallback on Outage| Mock["In-Process Fallback Engine (0% Crash)"]
    
    Gateway --> Confidence["Multi-Factor Confidence Calibrator"]
    Gateway --> Trace["Audit Trace Logger (ms)"]
```

---

## 🚀 Quick Start Guide

### 1. Clone & Setup Environment
```bash
git clone https://github.com/Shubham0328an/SatQuery.git
cd SatQuery

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
# Add your HF_TOKEN in .env for authenticated ZeroGPU quota
```

### 3. Launch Local Platform Gateway
```bash
python -m uvicorn backend.app.main:app --reload
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser!

---

## 🧪 Running Automated Tests

SatQuery includes a comprehensive test suite covering contracts, preprocessing math, capability routing, adapters, and registry resolution:

```bash
python -m pytest tests/ -v
```

---

## 📁 Repository Structure

```text
SaTQuerry/
├── backend/                  # FastAPI Application Core
│   ├── app/
│   │   ├── api/v1/          # REST Endpoints (/query, /capabilities, /models, /health)
│   │   ├── registry/        # CapabilityRegistry & ModelRegistry
│   │   ├── router/          # Orchestrator & IntentClassifier
│   │   ├── runtimes/        # HttpRuntimeDriver (SSE & Auth) & LocalDriver
│   │   ├── specialists/     # BIFOLD, GeoChat-7B, CDVQA, and Fallback Adapters
│   │   └── schemas/         # Pydantic input/output contracts
│   └── main.py              # Application Gateway Entrypoint
├── config/                  # Declarative Platform Configurations
│   ├── capabilities.yaml    # Standard capability definitions
│   └── models.yaml          # Model registry, endpoints, and priorities
├── deploy_hf/               # Hugging Face ZeroGPU Deployment Microservices
│   ├── bifold_gradio/       # ResNet-50 12-Channel Space code
│   ├── geochat_gradio/      # 4-bit GeoChat-7B Space code
│   ├── sync_space.py        # 1-Click BIFOLD sync tool
│   └── sync_geochat_space.py# 1-Click GeoChat sync tool
├── frontend/                # Interactive Web Dashboard
│   ├── index.html           # Dark-themed dashboard UI
│   ├── css/style.css        # Clean responsive styles
│   └── js/app.js            # Reactive frontend logic & visualizers
├── tests/                   # Automated Pytest Suite (23 Tests)
├── data/sample_test_data/   # Sample satellite scenes & spectral bands
├── requirements.txt         # Python project dependencies
├── .env.example             # Environment template
└── README.md                # Project documentation
```

---

## 📄 License
This project is licensed under the Apache 2.0 License.
