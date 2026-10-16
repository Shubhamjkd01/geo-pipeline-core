# 🛰️ SatQuery AI: Detailed Multi-Branch Technical Architecture (Curved Edition)

```mermaid
flowchart TD
    %% Tier 1: Input Ingestion Branching
    subgraph S1["<b>1. MULTI-MODAL INGESTION &amp; PAYLOAD ASSEMBLY</b>"]
        User("<b>👤 Operator Natural Language Query</b>")
        In_RGB("<b>📸 Single RGB Image</b><br/>3-Channel Optical")
        In_Temp("<b>⏳ Bi-Temporal Pair</b><br/>T₁ Baseline + T₂ Target")
        In_SAR("<b>📡 12-Band Multi-Spectral</b><br/>10 Optical (S2) + 2 SAR (S1)")
        
        Pack("<b>📦 Client Serializer (app.js)</b><br/>Base64 Encoding &amp; JSON Packaging")
    end

    User &amp; In_RGB &amp; In_Temp &amp; In_SAR --> Pack

    %% Tier 2: Edge Gateway
    subgraph S2["<b>2. EDGE GATEWAY &amp; SCHEMA CONTRACT GUARD</b>"]
        GW("<b>⚡ FastAPI Async ASGI Router</b><br/>POST /api/v1/query Endpoint")
        Pydantic("<b>🛡️ Pydantic v2 Contract Guard</b><br/>Schema Validation &amp; UUID Request Tracking")
    end

    Pack --> GW --> Pydantic

    %% Tier 3: Agentic Routing Decision Fork
    subgraph S3["<b>3. AGENTIC INTENT CLASSIFICATION &amp; ROUTING FORK</b>"]
        Router("<b>🧠 Intent &amp; Modality Classifier</b><br/>Keyword Semantics + Tensor Detection")
        
        Fork_VQA{"<b>Path 1: VQA Intent</b>"}
        Fork_Change{"<b>Path 2: Change Intent</b>"}
        Fork_Fusion{"<b>Path 3: Fusion Intent</b>"}
    end

    Pydantic --> Router
    Router -->|Detects Single RGB Prompt| Fork_VQA
    Router -->|Detects Temporal Pair| Fork_Change
    Router -->|Detects 12-Band Array| Fork_Fusion

    %% Tier 4: Model Registry & Dynamic Lookup
    subgraph S4["<b>4. DYNAMIC MODEL REGISTRY (models.yaml)</b>"]
        Reg_VLM("<b>🗄️ RS-VLM Adapter Lookup</b><br/>Resolves GeoChat-7B Cloud Endpoint")
        Reg_Change("<b>🗄️ Siamese Adapter Lookup</b><br/>Resolves CDVQA Endpoint")
        Reg_Fusion("<b>🗄️ Fusion Adapter Lookup</b><br/>Resolves ResNet-50 Endpoint")
    end

    Fork_VQA --> Reg_VLM
    Fork_Change --> Reg_Change
    Fork_Fusion --> Reg_Fusion

    %% Tier 5: Cloud AI Inference & Fail-Safe Shield
    subgraph S5["<b>5. CLOUD AI INFERENCE &amp; FAIL-SAFE SHIELD</b>"]
        Driver("<b>🚀 HttpRuntimeDriver</b><br/>Async HTTP with Bearer HF_TOKEN")
        
        M_VLM("<b>👁️ RS-VLM Multimodal Model</b><br/>• RS-VQA &amp; Scene Captioning<br/>• Spatial Grounding [ymin..xmax]")
        M_Change("<b>🔄 Siamese Change Network</b><br/>• Spatial-Temporal Differencing<br/>• Disaster &amp; Urban Growth Deltas")
        M_Fusion("<b>🌐 Multi-Sensor Deep Fusion</b><br/>• Optical + SAR Multi-Modal Fusion<br/>• 19 Land Cover Classes")
        
        Fallback("<b>🛡️ ZERO-DOWNTIME SAFETY SHIELD</b><br/>In-Process Deterministic Simulation (0% Crash)")
    end

    Reg_VLM --> Driver --> M_VLM
    Reg_Change --> Driver --> M_Change
    Reg_Fusion --> Driver --> M_Fusion

    M_VLM -. Timeout / Outage .-> Fallback
    M_Change -. Timeout / Outage .-> Fallback
    M_Fusion -. Timeout / Outage .-> Fallback

    %% Tier 6: Post-Processing, Evidence & Calibration
    subgraph S6["<b>6. OUTPUT HARMONIZATION &amp; MULTI-FACTOR CALIBRATION</b>"]
        Norm("<b>🔄 Unified Output Harmonizer</b><br/>StandardSpecialistOutput Contract")
        
        Out_Ans("<b>📝 Scientific Synthesis</b><br/>Earth Observation Nomenclature")
        Out_BBox("<b>🎯 Spatial Evidence Engine</b><br/>Coordinate Rescaling [0.0..1.0]")
        Out_Conf("<b>📊 4-Factor Confidence Calibrator</b><br/>0.40(M) + 0.20(Q) + 0.25(G) + 0.15(C)")
        Out_Trace("<b>⏱️ Real-Time Audit Logger</b><br/>Millisecond Execution Traces")
    end

    M_VLM &amp; M_Change &amp; M_Fusion &amp; Fallback --> Norm
    Norm --> Out_Ans &amp; Out_BBox &amp; Out_Conf &amp; Out_Trace

    %% Tier 7: Dual Studio Presentation Channels
    subgraph S7["<b>7. DUAL STUDIO GUI &amp; CLIENT DELIVERY</b>"]
        Canvas_HUD("<b>🗺️ Left Satellite Canvas HUD</b><br/>Real-Time Bounding Box Layer")
        Console_HUD("<b>💻 Right Intelligence Console</b><br/>Answer Stream + Confidence Gauge")
        API_Export("<b>📡 External API &amp; GeoJSON Export</b><br/>Production GIS Integration")
    end

    Out_Ans --> Console_HUD
    Out_BBox --> Canvas_HUD
    Out_Conf --> Console_HUD
    Out_Trace --> Console_HUD
    Norm --> API_Export

    %% Class Definitions
    classDef client fill:#0ea5e9,stroke:#0284c7,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef gateway fill:#6366f1,stroke:#4f46e5,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef router fill:#4338ca,stroke:#3730a3,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef vlm fill:#0284c7,stroke:#0369a1,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef change fill:#f59e0b,stroke:#d97706,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef fusion fill:#10b981,stroke:#059669,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef safety fill:#ef4444,stroke:#dc2626,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef post fill:#8b5cf6,stroke:#7c3aed,stroke-width:2px,color:#ffffff,rx:12px,ry:12px
    classDef gui fill:#0f766e,stroke:#115e59,stroke-width:2px,color:#ffffff,rx:12px,ry:12px

    User:::client
    In_RGB:::client
    In_Temp:::client
    In_SAR:::client
    Pack:::client
    GW:::gateway
    Pydantic:::gateway
    Router:::router
    Fork_VQA:::router
    Fork_Change:::router
    Fork_Fusion:::router
    Reg_VLM:::vlm
    Reg_Change:::change
    Reg_Fusion:::fusion
    Driver:::gateway
    M_VLM:::vlm
    M_Change:::change
    M_Fusion:::fusion
    Fallback:::safety
    Norm:::post
    Out_Ans:::post
    Out_BBox:::post
    Out_Conf:::post
    Out_Trace:::post
    Canvas_HUD:::gui
    Console_HUD:::gui
    API_Export:::gui
```
