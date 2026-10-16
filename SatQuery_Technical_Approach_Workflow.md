# 🛰️ SatQuery AI: Bold & Punchy Slide Architecture (Ready for PPT)

```mermaid
---
config:
  layout: dagre
---
flowchart LR
    User("<h3><b>👤 OPERATOR</b></h3><b>Query + Satellite Imagery</b>") --> Orch("<h3><b>🧠 ORCHESTRATOR</b></h3><b>Validation • Intent • Routing</b>")
    
    Orch -- "<b>Single Image</b>" --> B_Single("<h3><b>📸 Single RGB</b></h3>")
    Orch -- "<b>Bi-Temporal</b>" --> B_Change("<h3><b>⏳ Temporal (T1+T2)</b></h3>")
    Orch -- "<b>Multi-Sensor</b>" --> B_Fusion("<h3><b>📡 12-Band S2/S1</b></h3>")
    
    B_Single --> M_VLM("<h3><b>👁️ RS-VLM Model</b></h3><b>• VQA &amp; Captioning</b><br><b>• Spatial Grounding [BBox]</b>")
    B_Change --> M_Change("<h3><b>🔄 Siamese Network</b></h3><b>• Urban &amp; Disaster Deltas</b><br><b>• Land-Use Shift Detection</b>")
    B_Fusion --> M_Fusion("<h3><b>🌐 Deep Sensor Fusion</b></h3><b>• 10 Optical + 2 SAR Bands</b><br><b>• 19 Land Cover Classes</b>")
    
    M_VLM -. "<b>Fallback</b>" .-> Fallback("<h3><b>🛡️ SAFETY SHIELD</b></h3><b>Simulation (0% Crash)</b>")
    M_Change -. "<b>Fallback</b>" .-> Fallback
    M_Fusion -. "<b>Fallback</b>" .-> Fallback
    
    M_VLM --> Norm("<h3><b>🔄 HARMONIZER</b></h3><b>Tensor Standardization</b>")
    M_Change --> Norm
    M_Fusion --> Norm
    Fallback --> Norm
    
    Norm --> Out_A("<h3><b>📝 ANSWER</b></h3><b>Scientific Output</b>")
    Norm --> Out_E("<h3><b>🎯 EVIDENCE</b></h3><b>BBoxes &amp; Top-K</b>")
    Norm --> Out_C("<h3><b>📊 CONFIDENCE</b></h3><b>4-Factor Score</b>")
    
    Out_A --> Trace("<h3><b>⏱️ AUDIT TRACE</b></h3><b>Real-Time Logs (ms)</b>")
    Out_E --> Trace
    Out_C --> Trace
    Trace --> GUI("<h3><b>💻 DUAL STUDIO GUI</b></h3><b>Live Canvas + Telemetry</b>")

    User:::client
    Orch:::orch
    B_Single:::branchSingle
    B_Change:::branchChange
    B_Fusion:::branchFusion
    M_VLM:::vlm
    M_Change:::change
    M_Fusion:::fusion
    Fallback:::safety
    Norm:::normalizer
    Out_A:::triadAnswer
    Out_E:::triadEvidence
    Out_C:::triadConfidence
    Trace:::trace
    GUI:::gui

    classDef client fill:#0ea5e9,stroke:#0284c7,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef orch fill:#6366f1,stroke:#4f46e5,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef branchSingle fill:#e0f2fe,stroke:#0284c7,stroke-width:2.5px,color:#0369a1,rx:12px,ry:12px
    classDef branchChange fill:#fef3c7,stroke:#d97706,stroke-width:2.5px,color:#92400e,rx:12px,ry:12px
    classDef branchFusion fill:#dcfce7,stroke:#16a34a,stroke-width:2.5px,color:#15803d,rx:12px,ry:12px
    classDef vlm fill:#0284c7,stroke:#0369a1,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef change fill:#f59e0b,stroke:#d97706,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef fusion fill:#10b981,stroke:#059669,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef safety fill:#ef4444,stroke:#dc2626,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef normalizer fill:#8b5cf6,stroke:#7c3aed,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef triadAnswer fill:#f0fdf4,stroke:#22c55e,stroke-width:2.5px,color:#15803d,rx:12px,ry:12px
    classDef triadEvidence fill:#faf5ff,stroke:#a855f7,stroke-width:2.5px,color:#6b21a8,rx:12px,ry:12px
    classDef triadConfidence fill:#ecfeff,stroke:#06b6d4,stroke-width:2.5px,color:#0e7490,rx:12px,ry:12px
    classDef trace fill:#475569,stroke:#334155,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
    classDef gui fill:#14b8a6,stroke:#0d9488,stroke-width:3px,color:#ffffff,rx:14px,ry:14px
```
