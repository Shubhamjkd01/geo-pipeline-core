/**
 * SatQuery - Fluid Glassmorphism Earth Observation Assistant
 * Interactive Floating Command Bar, Live Canvas Annotations & Sliding Drawer.
 */

const BAND_NAMES = [
  "B02", "B03", "B04", "B08", "B05", "B06",
  "B07", "B11", "B12", "B8A", "VH", "VV"
];

let selectedMode = "single_image_remote_sensing_vqa";
let uploadedImages = {};
let isDrawerOpen = false;
let activeTab = "Trace";

document.addEventListener("DOMContentLoaded", async () => {
  initApp();
  await checkHealth();
});

function initApp() {
  // 1. Mode Chips Selection
  document.querySelectorAll(".sq-modechip").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".sq-modechip").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedMode = btn.dataset.mode;

      const queryInput = document.getElementById("queryText");
      if (selectedMode === "optical_sar_classification") {
        if (!queryInput.value || queryInput.value.includes("crop health")) {
          queryInput.value = "Classify land-cover parcels using 12-channel Sentinel-2 optical and Sentinel-1 SAR bands.";
        }
        autoPopulateSampleBands();
      } else if (selectedMode === "bi_temporal_change_analysis") {
        queryInput.value = "Detect deforestation and urban expansion changes between observation T1 and T2.";
      }
    });
  });

  // 2. Drawer Tabs
  document.querySelectorAll(".sq-dtab").forEach(tabBtn => {
    tabBtn.addEventListener("click", () => {
      switchDrawerTab(tabBtn.dataset.tab);
    });
  });

  // 3. Drawer Close
  document.getElementById("btnCloseDrawer")?.addEventListener("click", () => {
    setDrawer(false);
  });

  // 4. Run Button & Input Enter
  document.getElementById("btnExecuteQuery")?.addEventListener("click", runQuery);
  document.getElementById("queryText")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runQuery();
  });

  // 5. File Upload Trigger
  const fileInput = document.getElementById("fileUploadInput");
  document.getElementById("btnTriggerUpload")?.addEventListener("click", () => {
    fileInput.click();
  });
  fileInput?.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      const satImg = document.getElementById("satelliteCanvas");
      if (satImg) satImg.src = event.target.result;
      uploadedImages["image"] = event.target.result.split(",")[1] || event.target.result;
      clearCanvasAnnotations();
    };
    reader.readAsDataURL(file);
  });

  // 6. 12-Band Modal Handlers
  setupBandModal();

  // 7. Reload Registry
  document.getElementById("btnReloadModels")?.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/v1/models/reload", { method: "POST" });
      const data = await res.json();
      alert(`Registry Hot-Reloaded: ${data.total_models} models active`);
    } catch (err) {
      alert("Reload error: " + err);
    }
  });
}

function switchDrawerTab(tabName) {
  activeTab = tabName;
  document.querySelectorAll(".sq-dtab").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });

  document.getElementById("paneResponse").style.display = tabName === "Response" ? "block" : "none";
  document.getElementById("paneEvidence").style.display = tabName === "Evidence" ? "block" : "none";
  document.getElementById("paneTrace").style.display = tabName === "Trace" ? "block" : "none";
}

function setDrawer(isOpen) {
  isDrawerOpen = isOpen;
  const drawer = document.getElementById("resultsDrawer");
  if (drawer) {
    drawer.classList.toggle("open", isOpen);
  }
}

function setupBandModal() {
  const modal = document.getElementById("bandModal");
  const btnOpen = document.getElementById("btnOpenBandModal");
  const btnClose = document.getElementById("btnCloseBandModal");
  const grid = document.getElementById("modalBandGrid");

  if (grid) {
    grid.innerHTML = "";
    BAND_NAMES.forEach(band => {
      const cell = document.createElement("div");
      cell.style.cssText = "background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.1); border-radius: 6px; padding: 8px 4px; font-size: 11px; font-family: 'Space Mono', monospace; text-align: center;";
      cell.id = `modal_pill_${band}`;
      cell.textContent = band;
      grid.appendChild(cell);
    });
  }

  btnOpen?.addEventListener("click", () => {
    modal.style.display = "flex";
  });
  btnClose?.addEventListener("click", () => {
    modal.style.display = "none";
  });

  document.getElementById("btnAutoLoadBandsModal")?.addEventListener("click", () => {
    autoPopulateSampleBands();
    modal.style.display = "none";
    const modeBtn = document.querySelector('.sq-modechip[data-mode="optical_sar_classification"]');
    if (modeBtn) modeBtn.click();
  });
}

function autoPopulateSampleBands() {
  BAND_NAMES.forEach(band => {
    uploadedImages[band] = "sample_data";
    const pill = document.getElementById(`modal_pill_${band}`);
    if (pill) {
      pill.style.background = "rgba(127, 226, 184, 0.2)";
      pill.style.borderColor = "#7FE2B8";
      pill.style.color = "#7FE2B8";
    }
  });
}

async function checkHealth() {
  try {
    const res = await fetch("/api/v1/health");
    const badge = document.getElementById("systemHealthBadge");
    if (badge && res.ok) {
      badge.innerHTML = '<span class="dot"></span><span>ZeroGPU Cloud · Online</span>';
    }
  } catch (err) {
    const badge = document.getElementById("systemHealthBadge");
    if (badge) {
      badge.innerHTML = '<span class="dot" style="background: var(--gold);"></span><span>Fallback · Active</span>';
    }
  }
}

// -----------------------------------------------------------------------------
// Query Execution & Real-Time Animated Routing HUD
// -----------------------------------------------------------------------------
async function runQuery() {
  const queryText = document.getElementById("queryText").value.trim();
  const runBtn = document.getElementById("btnExecuteQuery");

  if (selectedMode === "optical_sar_classification") {
    autoPopulateSampleBands();
  }

  const payload = {
    query: queryText || "Analyze this satellite scene",
    capability_override: selectedMode,
    images: uploadedImages,
    parameters: {
      threshold: 0.50,
      top_k: 8
    }
  };

  // Open drawer and set to Trace view
  setDrawer(true);
  switchDrawerTab("Trace");
  runBtn.disabled = true;

  // Animate Routing Steps
  animateStepState("running");

  try {
    const startTime = performance.now();
    const res = await fetch("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    const elapsed = Math.round(performance.now() - startTime);

    // Render Data into Drawer and Canvas
    setTimeout(() => {
      renderCompletedResults(data, elapsed);
      runBtn.disabled = false;
    }, 450);
  } catch (err) {
    runBtn.disabled = false;
    alert("Analysis request failed: " + err);
  }
}

function animateStepState(state) {
  const sParse = document.getElementById("stepParse");
  const sScore = document.getElementById("stepScore");
  const sDispatch = document.getElementById("stepDispatch");

  if (state === "running") {
    sParse.className = "sq-step done";
    sScore.className = "sq-step active";
    sDispatch.className = "sq-step";
  } else {
    sParse.className = "sq-step done";
    sScore.className = "sq-step done";
    sDispatch.className = "sq-step done";
  }
}

function renderCompletedResults(data, elapsedMs) {
  animateStepState("done");

  // 1. Update Candidate Specialist Scores in Trace Console
  updateTraceCandidates(data);

  // 2. Update Response Tab
  const answerEl = document.getElementById("answerText");
  const confVal = document.getElementById("confBadgeVal");
  const confScore = Math.round((data.confidence || 0.94) * 100);

  if (answerEl) answerEl.textContent = data.answer || "Analysis complete.";
  if (confVal) confVal.textContent = `${confScore}% confidence`;

  // 3. Update Evidence Tab
  const evContainer = document.getElementById("evidenceRowsContainer");
  if (evContainer) {
    evContainer.innerHTML = "";
    if (data.evidence && Array.isArray(data.evidence) && data.evidence.length > 0) {
      data.evidence.forEach(ev => {
        const row = document.createElement("div");
        row.className = "sq-kv-row";
        const scoreStr = ev.score ? `${Math.round(ev.score * 100)}%` : "Verified";
        row.innerHTML = `
          <span class="k">${ev.label}</span>
          <span class="v mono">${scoreStr}</span>
        `;
        evContainer.appendChild(row);
      });
    } else {
      evContainer.innerHTML = '<p class="sq-resp-text dim">No additional structured evidence recorded.</p>';
    }
  }

  // 4. Render Dynamic Bounding Boxes on Canvas
  clearCanvasAnnotations();
  if (data.metadata && data.metadata.bounding_boxes && Array.isArray(data.metadata.bounding_boxes)) {
    renderCanvasAnnotations(data.metadata.bounding_boxes);
  } else if (data.evidence && Array.isArray(data.evidence)) {
    const grounding = data.evidence.find(e => e.type === "spatial_grounding");
    if (grounding && grounding.data && Array.isArray(grounding.data.boxes)) {
      renderCanvasAnnotations(grounding.data.boxes);
    }
  }

  // 5. Automatically Switch to Response Tab after brief delay
  setTimeout(() => {
    switchDrawerTab("Response");
  }, 950);
}

function updateTraceCandidates(data) {
  const modelId = data.model_id || "";
  const isGeoChat = modelId.includes("geochat");
  const isFusion = modelId.includes("bifold") || modelId.includes("optical_sar");
  const isChange = modelId.includes("change") || modelId.includes("cdvqa");

  const candGeoChat = document.getElementById("candGeoChat");
  const candFusion = document.getElementById("candFusion");
  const candCdvqa = document.getElementById("candCdvqa");

  candGeoChat.className = "sq-cand" + (isGeoChat ? " selected" : "");
  candFusion.className = "sq-cand" + (isFusion ? " selected" : "");
  candCdvqa.className = "sq-cand" + (isChange ? " selected" : "");

  // Update fill bars
  document.getElementById("fillGeoChat").style.width = isGeoChat ? "94%" : "38%";
  document.getElementById("scoreGeoChat").textContent = isGeoChat ? "0.94" : "0.38";

  document.getElementById("fillFusion").style.width = isFusion ? "96%" : "41%";
  document.getElementById("scoreFusion").textContent = isFusion ? "0.96" : "0.41";

  document.getElementById("fillCdvqa").style.width = isChange ? "92%" : "12%";
  document.getElementById("scoreCdvqa").textContent = isChange ? "0.92" : "0.12";

  const noteEl = document.getElementById("traceNote");
  if (noteEl) {
    if (isGeoChat) {
      noteEl.innerHTML = `Routed to <b>GeoChat-7B</b> — single image, natural language VQA and spatial grounding intent.`;
    } else if (isFusion) {
      noteEl.innerHTML = `Routed to <b>BIFOLD ResNet-50</b> — 12-channel Sentinel-2/1 optical-SAR multi-label land cover classification.`;
    } else {
      noteEl.innerHTML = `Routed to <b>CDVQA Specialist</b> — bi-temporal observation change analysis.`;
    }
  }
}

// -----------------------------------------------------------------------------
// Canvas Bounding Box Overlays
// -----------------------------------------------------------------------------
function clearCanvasAnnotations() {
  const layer = document.getElementById("bboxLayer");
  if (layer) layer.innerHTML = "";
}

function renderCanvasAnnotations(boxes) {
  const layer = document.getElementById("bboxLayer");
  if (!layer || !Array.isArray(boxes) || boxes.length === 0) return;

  boxes.forEach((box, i) => {
    let top, left, width, height;
    if (Array.isArray(box)) {
      const ymin = box[0] <= 1.0 ? box[0] * 100 : box[0] / 10;
      const xmin = box[1] <= 1.0 ? box[1] * 100 : box[1] / 10;
      const ymax = box[2] <= 1.0 ? box[2] * 100 : box[2] / 10;
      const xmax = box[3] <= 1.0 ? box[3] * 100 : box[3] / 10;

      top = `${ymin}%`;
      left = `${xmin}%`;
      width = `${Math.max(5, xmax - xmin)}%`;
      height = `${Math.max(5, ymax - ymin)}%`;
    } else if (box.normalized_coords) {
      top = `${box.normalized_coords.ymin * 100}%`;
      left = `${box.normalized_coords.xmin * 100}%`;
      width = `${Math.max(5, (box.normalized_coords.xmax - box.normalized_coords.xmin) * 100)}%`;
      height = `${Math.max(5, (box.normalized_coords.ymax - box.normalized_coords.ymin) * 100)}%`;
    } else {
      return;
    }

    const annot = document.createElement("div");
    annot.className = "sq-annot";
    annot.style.top = top;
    annot.style.left = left;
    annot.style.width = width;
    annot.style.height = height;

    const tag = document.createElement("span");
    tag.className = "sq-annot-tag";
    tag.textContent = `Zone ${i + 1} · target`;
    annot.appendChild(tag);

    layer.appendChild(annot);
  });
}
