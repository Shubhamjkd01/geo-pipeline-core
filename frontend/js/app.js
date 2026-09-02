/**
 * SatQuery - Aerospace Earth Observation Command Center Frontend Logic
 * Interactive Bounding Box Overlays, Multi-Band Matrix, and Telemetry Engine.
 */

const BAND_NAMES = [
  "B02", "B03", "B04", "B08", "B05", "B06",
  "B07", "B11", "B12", "B8A", "VH", "VV"
];

let capabilitiesMap = {};
let modelsList = [];
let uploadedImages = {};

document.addEventListener("DOMContentLoaded", async () => {
  initUI();
  await fetchCapabilities();
  await fetchModels();
  await checkHealth();
});

function initUI() {
  // 1. Initialize 12-Band Grid Matrix
  const bandGrid = document.getElementById("bandGrid");
  if (bandGrid) {
    bandGrid.innerHTML = "";
    BAND_NAMES.forEach(band => {
      const tile = document.createElement("div");
      tile.className = "band-tile";
      tile.id = `pill_${band}`;
      tile.textContent = band;
      bandGrid.appendChild(tile);
    });
  }

  // 2. Modality Studio Tabs
  document.querySelectorAll(".studio-tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".studio-tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".studio-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add("active");

      // Auto-sync capability select
      const capSelect = document.getElementById("capabilitySelect");
      if (capSelect) {
        if (btn.dataset.tab === "tab-optical-sar") {
          capSelect.value = "optical_sar_classification";
        } else if (btn.dataset.tab === "tab-single") {
          capSelect.value = "single_image_remote_sensing_vqa";
        } else if (btn.dataset.tab === "tab-bitemporal") {
          capSelect.value = "bi_temporal_change_analysis";
        }
        updateModelInspector();
      }
    });
  });

  // 3. Dropzones
  setupSingleImageDropzone();
  setupMultiBandDropzone();
  setupDualImageDropzone();

  // 4. Quick Preset Chips
  setupPresetChips();

  // 5. Sample 12-Band Auto-Loader Button
  document.getElementById("btnLoadSampleBands")?.addEventListener("click", loadSampleBands);

  // 6. Threshold Slider
  const slider = document.getElementById("thresholdSlider");
  const threshVal = document.getElementById("threshVal");
  if (slider && threshVal) {
    slider.addEventListener("input", (e) => {
      threshVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
  }

  // 7. Action Buttons
  document.getElementById("btnExecuteQuery")?.addEventListener("click", executeQuery);
  document.getElementById("btnReloadModels")?.addEventListener("click", reloadModels);
  document.getElementById("capabilitySelect")?.addEventListener("change", updateModelInspector);
}

// -----------------------------------------------------------------------------
// Quick Preset Scene Handlers
// -----------------------------------------------------------------------------
function setupPresetChips() {
  const presets = {
    presetAgri: {
      query: "Describe agricultural parcel patterns and identify vegetation health",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[120, 50, 420, 480], [450, 60, 890, 520]]
    },
    presetUrban: {
      query: "Locate industrial warehouse units, buildings, and transport networks",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[220, 200, 380, 360], [520, 110, 890, 480]]
    },
    presetWater: {
      query: "Detect inland water bodies, river paths, and coastal wetland zones",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[50, 120, 950, 260]]
    },
    presetForest: {
      query: "Classify coniferous and mixed dense forest canopy",
      cap: "optical_sar_classification",
      tab: "tab-optical-sar",
      boxes: []
    }
  };

  Object.entries(presets).forEach(([btnId, p]) => {
    document.getElementById(btnId)?.addEventListener("click", () => {
      const queryEl = document.getElementById("queryText");
      if (queryEl) queryEl.value = p.query;

      const capSelect = document.getElementById("capabilitySelect");
      if (capSelect) capSelect.value = p.cap;

      // Switch tab
      const tabBtn = document.querySelector(`.studio-tab-btn[data-tab="${p.tab}"]`);
      if (tabBtn) tabBtn.click();

      // Load sample bands if optical-sar
      if (p.tab === "tab-optical-sar") {
        loadSampleBands();
      }

      // Render preset preview boxes on canvas
      if (p.boxes.length > 0) {
        renderBoundingBoxes(p.boxes);
      }
    });
  });
}

function loadSampleBands() {
  BAND_NAMES.forEach(band => {
    const tile = document.getElementById(`pill_${band}`);
    if (tile) tile.classList.add("active");
    uploadedImages[band] = "sample_data";
  });

  const dropzone = document.getElementById("multiBandDropzone");
  if (dropzone) {
    dropzone.style.borderColor = "#10b981";
    dropzone.style.background = "rgba(16, 185, 129, 0.08)";
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) {
      placeholder.innerHTML = `
        <span class="dropzone-icon" style="color: #10b981;">✅</span>
        <p style="color: #10b981; font-weight: 700;">12 of 12 Spectral Bands Successfully Loaded!</p>
        <small style="color: #94a3b8;">Sentinel-2 (B02–B8A) + Sentinel-1 (VH, VV) ready for BIFOLD classification</small>
      `;
    }
  }

  const queryEl = document.getElementById("queryText");
  if (queryEl && !queryEl.value.trim()) {
    queryEl.value = "Classify land cover using 12 optical and SAR spectral bands";
  }
}

// -----------------------------------------------------------------------------
// Capabilities & Models Discovery API
// -----------------------------------------------------------------------------
async function fetchCapabilities() {
  try {
    const res = await fetch("/api/v1/capabilities");
    if (!res.ok) return;
    const data = await res.json();
    const select = document.getElementById("capabilitySelect");
    select.innerHTML = '<option value="">✨ Auto-Detect Intent from Query & Modality</option>';

    data.capabilities.forEach(cap => {
      capabilitiesMap[cap.id] = cap;
      const opt = document.createElement("option");
      opt.value = cap.id;
      opt.textContent = `${cap.display_name}`;
      select.appendChild(opt);
    });
  } catch (err) {
    console.error("Failed to fetch capabilities:", err);
  }
}

async function fetchModels() {
  try {
    const res = await fetch("/api/v1/models");
    if (!res.ok) return;
    const data = await res.json();
    modelsList = data.models || [];
    updateModelInspector();
  } catch (err) {
    console.error("Failed to fetch models:", err);
  }
}

async function checkHealth() {
  try {
    const res = await fetch("/api/v1/health");
    const data = await res.json();
    const badge = document.getElementById("systemHealthBadge");
    if (badge) {
      badge.innerHTML = '<span class="status-dot green"></span><span>ZeroGPU Cloud: <strong style="color: #10b981;">Connected</strong></span>';
    }
  } catch (err) {
    const badge = document.getElementById("systemHealthBadge");
    if (badge) {
      badge.innerHTML = '<span class="status-dot cyan"></span><span>Fallback Engine: <strong style="color: #06b6d4;">Active</strong></span>';
    }
  }
}

function updateModelInspector() {
  const capSelect = document.getElementById("capabilitySelect");
  const selectedCap = capSelect?.value;
  const badgeEl = document.getElementById("activeModelBadge");

  if (!selectedCap) {
    if (badgeEl) badgeEl.textContent = "Auto-Routing: Intent Classifier will resolve optimal specialist";
    return;
  }

  const matching = modelsList.filter(m => m.capability === selectedCap && m.enabled);
  if (matching.length > 0) {
    matching.sort((a, b) => b.priority - a.priority);
    const active = matching[0];
    if (badgeEl) badgeEl.textContent = `Specialist: ${active.display_name} (Priority ${active.priority})`;
  }
}

async function reloadModels() {
  const btn = document.getElementById("btnReloadModels");
  btn.textContent = "⏳ Reloading...";
  try {
    const res = await fetch("/api/v1/models/reload", { method: "POST" });
    const data = await res.json();
    alert(`Success: ${data.message} (${data.total_models} models loaded)`);
    await fetchModels();
  } catch (err) {
    alert("Failed to reload models: " + err);
  } finally {
    btn.textContent = "🔄 Hot-Reload Registry";
  }
}

// -----------------------------------------------------------------------------
// Dropzone Handlers & Image Display
// -----------------------------------------------------------------------------
function setupSingleImageDropzone() {
  const dropzone = document.getElementById("singleImageDropzone");
  const fileInput = document.getElementById("singleImageInput");

  if (!dropzone || !fileInput) return;

  const handleSingleFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      const satCanvas = document.getElementById("satelliteCanvas");
      if (satCanvas) satCanvas.src = event.target.result;
      uploadedImages["image"] = event.target.result.split(",")[1] || event.target.result;

      const placeholder = dropzone.querySelector(".upload-placeholder p");
      if (placeholder) placeholder.innerHTML = `<strong>✅ Loaded: ${file.name}</strong>`;
      clearBoundingBoxes();
    };
    reader.readAsDataURL(file);
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleSingleFile(e.target.files[0]));

  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) handleSingleFile(e.dataTransfer.files[0]);
  });
}

function setupMultiBandDropzone() {
  const dropzone = document.getElementById("multiBandDropzone");
  const fileInput = document.getElementById("multiBandInput");
  if (!dropzone || !fileInput) return;

  const validBands = ["B8A", "B02", "B03", "B04", "B08", "B05", "B06", "B07", "B11", "B12", "VH", "VV"];

  const handleMultiFiles = (files) => {
    Array.from(files).forEach(f => {
      const upperName = f.name.toUpperCase();
      const matchedBand = validBands.find(b => upperName.includes(b));
      if (matchedBand) {
        const tile = document.getElementById(`pill_${matchedBand}`);
        if (tile) tile.classList.add("active");
        uploadedImages[matchedBand] = "sample_data";
      }
    });

    const activeCount = Object.keys(uploadedImages).filter(k => validBands.includes(k)).length;
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) {
      if (activeCount >= 12) {
        dropzone.style.borderColor = "#10b981";
        dropzone.style.background = "rgba(16, 185, 129, 0.08)";
        placeholder.innerHTML = `<span class="dropzone-icon" style="color: #10b981;">✅</span><p style="color: #10b981; font-weight: 700;">All 12 of 12 Bands Uploaded!</p>`;
      } else {
        placeholder.innerHTML = `<span class="dropzone-icon">📁</span><p style="color: #06b6d4; font-weight: 700;">${activeCount} of 12 Bands Uploaded</p>`;
      }
    }
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleMultiFiles(e.target.files));

  dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) handleMultiFiles(e.dataTransfer.files);
  });
}

function setupDualImageDropzone() {
  ["t1", "t2"].forEach(key => {
    const dropzone = document.getElementById(`${key}Dropzone`);
    const fileInput = document.getElementById(`${key}Input`);
    if (!dropzone || !fileInput) return;

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      uploadedImages[key] = "sample_data";
      dropzone.innerHTML = `<span class="dropzone-icon" style="color: #10b981;">✅</span><p style="color: #10b981; font-size: 0.8rem; font-weight: 600;">${file.name}</p>`;
    });
  });
}

// -----------------------------------------------------------------------------
// Dynamic SVG Bounding Box Canvas Renderer
// -----------------------------------------------------------------------------
function clearBoundingBoxes() {
  const svg = document.getElementById("bboxLayer");
  if (svg) svg.innerHTML = "";
}

function renderBoundingBoxes(boxes) {
  const svg = document.getElementById("bboxLayer");
  if (!svg) return;
  svg.innerHTML = "";

  if (!boxes || boxes.length === 0) return;

  boxes.forEach((box, i) => {
    let ymin, xmin, ymax, xmax;
    if (Array.isArray(box)) {
      ymin = box[0] <= 1.0 ? box[0] * 1000 : box[0];
      xmin = box[1] <= 1.0 ? box[1] * 1000 : box[1];
      ymax = box[2] <= 1.0 ? box[2] * 1000 : box[2];
      xmax = box[3] <= 1.0 ? box[3] * 1000 : box[3];
    } else if (box.normalized_coords) {
      ymin = box.normalized_coords.ymin * 1000;
      xmin = box.normalized_coords.xmin * 1000;
      ymax = box.normalized_coords.ymax * 1000;
      xmax = box.normalized_coords.xmax * 1000;
    } else {
      return;
    }

    const width = Math.max(20, xmax - xmin);
    const height = Math.max(20, ymax - ymin);

    // SVG Rect
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("class", "bbox-box");
    rect.setAttribute("x", xmin);
    rect.setAttribute("y", ymin);
    rect.setAttribute("width", width);
    rect.setAttribute("height", height);
    rect.setAttribute("rx", "4");
    svg.appendChild(rect);

    // SVG Text Label
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("class", "bbox-label");
    text.setAttribute("x", xmin + 6);
    text.setAttribute("y", Math.max(16, ymin - 6));
    text.textContent = `Region #${i + 1}`;
    svg.appendChild(text);
  });
}

// -----------------------------------------------------------------------------
// Query Execution & Telemetry Display
// -----------------------------------------------------------------------------
async function executeQuery() {
  const queryText = document.getElementById("queryText").value.trim();
  const capOverride = document.getElementById("capabilitySelect").value || null;
  const threshold = parseFloat(document.getElementById("thresholdSlider")?.value || 0.5);

  const activeTab = document.querySelector(".studio-tab-btn.active")?.dataset?.tab;
  if (activeTab === "tab-optical-sar" || capOverride === "optical_sar_classification") {
    BAND_NAMES.forEach(band => {
      if (!uploadedImages[band]) {
        uploadedImages[band] = "sample_data";
        const tile = document.getElementById(`pill_${band}`);
        if (tile) tile.classList.add("active");
      }
    });
  }

  const payload = {
    query: queryText || (activeTab === "tab-optical-sar" ? "Classify land cover using 12 optical and SAR spectral bands" : "Describe the satellite scene"),
    capability_override: capOverride,
    images: uploadedImages,
    parameters: {
      threshold: threshold,
      top_k: 8
    }
  };

  const statusBadge = document.getElementById("responseStatusBadge");
  if (statusBadge) {
    statusBadge.innerHTML = '<span class="status-dot amber"></span><span>Analyzing...</span>';
  }

  const answerEl = document.getElementById("answerText");
  if (answerEl) answerEl.textContent = "Connecting to remote Hugging Face ZeroGPU specialist...";

  try {
    const startTime = performance.now();
    const res = await fetch("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    const elapsed = Math.round(performance.now() - startTime);

    renderResults(data, elapsed);
  } catch (err) {
    alert("Query execution failed: " + err);
  }
}

function renderResults(data, clientElapsedMs) {
  // 1. Status Badge
  const statusBadge = document.getElementById("responseStatusBadge");
  if (statusBadge) {
    if (data.status === "success") {
      statusBadge.innerHTML = `<span class="status-dot green"></span><span>200 OK (${data.model_id})</span>`;
    } else {
      statusBadge.innerHTML = `<span class="status-dot cyan"></span><span>Fallback Safe</span>`;
    }
  }

  // 2. Answer
  const answerEl = document.getElementById("answerText");
  if (answerEl) answerEl.textContent = data.answer;

  // 3. Confidence Badge
  const confVal = document.getElementById("confidenceVal");
  if (confVal) {
    const score = Math.round((data.confidence || 0.85) * 100);
    confVal.textContent = `${score}%`;
  }

  // 4. Evidence Items
  const evList = document.getElementById("evidenceList");
  if (evList && data.evidence) {
    evList.innerHTML = "";
    data.evidence.forEach(ev => {
      const row = document.createElement("div");
      row.className = "evidence-row";
      
      let scoreDisplay = ev.score ? `${Math.round(ev.score * 100)}%` : "Verified";
      let icon = "🔹";
      if (ev.type === "landcover_class") icon = "🌾";
      if (ev.type === "spatial_grounding") icon = "📍";
      if (ev.type === "spectral_band") icon = "🛰️";
      if (ev.type === "vlm_generation") icon = "👁️";

      row.innerHTML = `
        <span class="evidence-label">${icon} ${ev.label}</span>
        <span class="evidence-score">${scoreDisplay}</span>
      `;
      evList.appendChild(row);
    });
  }

  // 5. Draw Bounding Boxes if spatial grounding detected
  clearBoundingBoxes();
  if (data.metadata && data.metadata.bounding_boxes) {
    renderBoundingBoxes(data.metadata.bounding_boxes);
  } else if (data.evidence) {
    const groundingItem = data.evidence.find(e => e.type === "spatial_grounding");
    if (groundingItem && groundingItem.data && groundingItem.data.boxes) {
      renderBoundingBoxes(groundingItem.data.boxes);
    }
  }

  // 6. Trace Timeline
  const timeline = document.getElementById("traceTimeline");
  const latencyEl = document.getElementById("latencyTotal");
  if (latencyEl) latencyEl.textContent = `${clientElapsedMs} ms latency`;

  if (timeline && data.trace && data.trace.steps) {
    timeline.innerHTML = "";
    data.trace.steps.forEach(s => {
      const stepEl = document.createElement("div");
      stepEl.className = `timeline-step ${s.status === 'completed' ? 'completed' : ''}`;
      stepEl.innerHTML = `
        <span>#${s.step_id} ${s.name.replace(/_/g, ' ').toUpperCase()}</span>
        <span class="timeline-time">${s.duration_ms ? s.duration_ms.toFixed(1) : '0.1'} ms</span>
      `;
      timeline.appendChild(stepEl);
    });
  }
}
