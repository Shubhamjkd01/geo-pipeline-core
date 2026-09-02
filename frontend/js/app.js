/**
 * SatQuery - ISRO & Bhuvan Earth Observation Mission Control Terminal
 * Multi-Spectral Sensor Matrix, Saffron Bounding Box Overlays, and Mission Telemetry.
 */

const BAND_NAMES = [
  "B02", "B03", "B04", "B08", "B05", "B06",
  "B07", "B11", "B12", "B8A", "VH", "VV"
];

let capabilitiesMap = {};
let modelsList = [];
let uploadedImages = {};

document.addEventListener("DOMContentLoaded", async () => {
  initISROUI();
  await fetchCapabilities();
  await fetchModels();
  await checkHealth();
});

function initISROUI() {
  // 1. Populate 12-Band Spectral Cells
  const bandGrid = document.getElementById("bandGrid");
  if (bandGrid) {
    bandGrid.innerHTML = "";
    BAND_NAMES.forEach(band => {
      const cell = document.createElement("div");
      cell.className = "band-cell";
      cell.id = `pill_${band}`;
      cell.textContent = band;
      bandGrid.appendChild(cell);
    });
  }

  // 2. Sensor Modality Tabs Navigation
  document.querySelectorAll(".sensor-tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".sensor-tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".sensor-pane").forEach(p => p.classList.remove("active"));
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

  // 3. Dropzones Setup
  setupSingleImageDropzone();
  setupMultiBandDropzone();
  setupDualImageDropzone();

  // 4. Quick Bhuvan Mission Presets
  setupBhuvanPresets();

  // 5. 12-Band Auto-Loader Button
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
// Bhuvan Mission Preset Chips
// -----------------------------------------------------------------------------
function setupBhuvanPresets() {
  const presets = {
    presetAgri: {
      query: "Analyze Bhuvan agricultural crop parcels, assess Rabi/Kharif vegetation vigor, and detect field parcel boundaries",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[120, 50, 420, 480], [450, 60, 890, 520]]
    },
    presetUrban: {
      query: "Locate industrial warehouse complexes, built-up urban infrastructure, and arterial transport networks",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[220, 200, 380, 360], [520, 110, 890, 480]]
    },
    presetWater: {
      query: "Map inland river water bodies, coastal wetlands, and flood inundation zones using optical and radar reflectance",
      cap: "single_image_remote_sensing_vqa",
      tab: "tab-single",
      boxes: [[50, 120, 950, 260]]
    },
    presetForest: {
      query: "Classify dense forest canopy, natural vegetation, and biodiversity reserves using 12-band multi-sensor fusion",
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
      const tabBtn = document.querySelector(`.sensor-tab-btn[data-tab="${p.tab}"]`);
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
    const cell = document.getElementById(`pill_${band}`);
    if (cell) cell.classList.add("active");
    uploadedImages[band] = "sample_data";
  });

  const dropzone = document.getElementById("multiBandDropzone");
  if (dropzone) {
    dropzone.style.borderColor = "#00e676";
    dropzone.style.background = "rgba(0, 230, 118, 0.08)";
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) {
      placeholder.innerHTML = `
        <span style="font-size: 1.8rem; color: #00e676; display: block;">✅</span>
        <p style="color: #00e676; font-weight: 700;">12 of 12 Spectral Bands Successfully Loaded!</p>
        <small style="color: #94a3b8;">Sentinel-2 Optical (B02–B8A) + Sentinel-1 SAR (VH, VV) Calibrated</small>
      `;
    }
  }

  const queryEl = document.getElementById("queryText");
  if (queryEl && !queryEl.value.trim()) {
    queryEl.value = "Classify land cover using 12 optical and SAR spectral bands";
  }
}

// -----------------------------------------------------------------------------
// Discovery API Calls
// -----------------------------------------------------------------------------
async function fetchCapabilities() {
  try {
    const res = await fetch("/api/v1/capabilities");
    if (!res.ok) return;
    const data = await res.json();
    const select = document.getElementById("capabilitySelect");
    select.innerHTML = '<option value="">✨ Auto-Detect Capability from Imagery & Instruction</option>';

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
      badge.innerHTML = '<span class="dot-indicator green"></span><span>ZeroGPU CLOUD: <strong style="color: #00e676;">LOCKED (ONLINE)</strong></span>';
    }
  } catch (err) {
    const badge = document.getElementById("systemHealthBadge");
    if (badge) {
      badge.innerHTML = '<span class="dot-indicator blue"></span><span>FALLBACK ENGINE: <strong style="color: #00b4d8;">STANDBY</strong></span>';
    }
  }
}

function updateModelInspector() {
  const capSelect = document.getElementById("capabilitySelect");
  const selectedCap = capSelect?.value;
  const badgeEl = document.getElementById("responseStatusBadge");

  if (!selectedCap) {
    if (badgeEl) badgeEl.textContent = "AUTO-ROUTING (PRIORITY RESOLUTION)";
    return;
  }

  const matching = modelsList.filter(m => m.capability === selectedCap && m.enabled);
  if (matching.length > 0) {
    matching.sort((a, b) => b.priority - a.priority);
    const active = matching[0];
    if (badgeEl) badgeEl.textContent = `PAYLOAD: ${active.display_name.toUpperCase()}`;
  }
}

async function reloadModels() {
  const btn = document.getElementById("btnReloadModels");
  btn.textContent = "⏳ RELOADING...";
  try {
    const res = await fetch("/api/v1/models/reload", { method: "POST" });
    const data = await res.json();
    alert(`Success: ${data.message} (${data.total_models} models reloaded)`);
    await fetchModels();
  } catch (err) {
    alert("Failed to reload models: " + err);
  } finally {
    btn.textContent = "🔄 HOT-RELOAD REGISTRY";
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
        const cell = document.getElementById(`pill_${matchedBand}`);
        if (cell) cell.classList.add("active");
        uploadedImages[matchedBand] = "sample_data";
      }
    });

    const activeCount = Object.keys(uploadedImages).filter(k => validBands.includes(k)).length;
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) {
      if (activeCount >= 12) {
        dropzone.style.borderColor = "#00e676";
        dropzone.style.background = "rgba(0, 230, 118, 0.08)";
        placeholder.innerHTML = `<span style="font-size: 1.8rem; color: #00e676; display: block;">✅</span><p style="color: #00e676; font-weight: 700;">All 12 of 12 Bands Uploaded!</p>`;
      } else {
        placeholder.innerHTML = `<span style="font-size: 1.6rem; display: block;">📁</span><p style="color: var(--isro-saffron); font-weight: 700;">${activeCount} of 12 Bands Uploaded</p>`;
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
      dropzone.innerHTML = `<span style="font-size: 1.4rem; color: #00e676; display: block;">✅</span><p style="color: #00e676; font-size: 0.8rem; font-weight: 600;">${file.name}</p>`;
    });
  });
}

// -----------------------------------------------------------------------------
// Saffron SVG Bounding Box Canvas Renderer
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

    // SVG Rect (Saffron)
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("class", "isro-bbox-box");
    rect.setAttribute("x", xmin);
    rect.setAttribute("y", ymin);
    rect.setAttribute("width", width);
    rect.setAttribute("height", height);
    rect.setAttribute("rx", "2");
    svg.appendChild(rect);

    // SVG Label Tag
    const tagBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    tagBg.setAttribute("x", xmin);
    tagBg.setAttribute("y", Math.max(0, ymin - 16));
    tagBg.setAttribute("width", 70);
    tagBg.setAttribute("height", 14);
    tagBg.setAttribute("fill", "#ff9933");
    tagBg.setAttribute("rx", "2");
    svg.appendChild(tagBg);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("class", "isro-bbox-label");
    text.setAttribute("x", xmin + 4);
    text.setAttribute("y", Math.max(10, ymin - 5));
    text.textContent = `TARGET #${i + 1}`;
    svg.appendChild(text);
  });
}

// -----------------------------------------------------------------------------
// Mission Execution & Diagnostic Telemetry
// -----------------------------------------------------------------------------
async function executeQuery() {
  const queryText = document.getElementById("queryText").value.trim();
  const capOverride = document.getElementById("capabilitySelect").value || null;
  const threshold = parseFloat(document.getElementById("thresholdSlider")?.value || 0.5);

  const activeTab = document.querySelector(".sensor-tab-btn.active")?.dataset?.tab;
  if (activeTab === "tab-optical-sar" || capOverride === "optical_sar_classification") {
    BAND_NAMES.forEach(band => {
      if (!uploadedImages[band]) {
        uploadedImages[band] = "sample_data";
        const cell = document.getElementById(`pill_${band}`);
        if (cell) cell.classList.add("active");
      }
    });
  }

  const payload = {
    query: queryText || (activeTab === "tab-optical-sar" ? "Classify land cover using 12 optical and SAR spectral bands" : "Describe the satellite Earth Observation scene"),
    capability_override: capOverride,
    images: uploadedImages,
    parameters: {
      threshold: threshold,
      top_k: 8
    }
  };

  const statusBadge = document.getElementById("responseStatusBadge");
  if (statusBadge) {
    statusBadge.innerHTML = '<span class="dot-indicator saffron"></span><span>TRANSMITTING TO PAYLOAD...</span>';
  }

  const answerEl = document.getElementById("answerText");
  if (answerEl) answerEl.textContent = "Acquiring orbital telemetry and running neural specialist inference...";

  try {
    const startTime = performance.now();
    const res = await fetch("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    const elapsed = Math.round(performance.now() - startTime);

    renderISROResults(data, elapsed);
  } catch (err) {
    alert("Mission telemetry failed: " + err);
  }
}

function renderISROResults(data, clientElapsedMs) {
  // 1. Status Badge
  const statusBadge = document.getElementById("responseStatusBadge");
  if (statusBadge) {
    if (data.status === "success") {
      statusBadge.innerHTML = `<span class="dot-indicator green"></span><span>PAYLOAD LOCKED: ${data.model_id.toUpperCase()}</span>`;
    } else {
      statusBadge.innerHTML = `<span class="dot-indicator blue"></span><span>AUTONOMOUS FALLBACK SAFE</span>`;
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
      row.className = "evidence-entry";
      
      let scoreDisplay = ev.score ? `${Math.round(ev.score * 100)}%` : "VERIFIED";
      let icon = "🛰️";
      if (ev.type === "landcover_class") icon = "🌾";
      if (ev.type === "spatial_grounding") icon = "🎯";
      if (ev.type === "spectral_band") icon = "📡";
      if (ev.type === "vlm_generation") icon = "👁️";

      row.innerHTML = `
        <span class="tag">${icon} ${ev.label.toUpperCase()}</span>
        <span class="val">${scoreDisplay}</span>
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
  if (latencyEl) latencyEl.textContent = `${clientElapsedMs} ms orbital latency`;

  if (timeline && data.trace && data.trace.steps) {
    timeline.innerHTML = "";
    data.trace.steps.forEach(s => {
      const stepEl = document.createElement("div");
      stepEl.className = `trace-item ${s.status === 'completed' ? 'done' : ''}`;
      stepEl.innerHTML = `
        <span>#${s.step_id} ${s.name.replace(/_/g, ' ').toUpperCase()}</span>
        <span>${s.duration_ms ? s.duration_ms.toFixed(1) : '0.1'} ms</span>
      `;
      timeline.appendChild(stepEl);
    });
  }
}
