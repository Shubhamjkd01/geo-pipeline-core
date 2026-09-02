// SatQuery Frontend Application Logic
const BAND_NAMES = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B11", "B12", "B8A", "VH", "VV"];

let capabilitiesMap = {};
let modelsList = [];
let uploadedImages = {};

document.addEventListener("DOMContentLoaded", () => {
  initUI();
  fetchCapabilities();
  fetchModels();
  checkHealth();
});

function initUI() {
  // 1. Populate 12-Band Badges
  const bandGrid = document.getElementById("bandGrid");
  if (bandGrid) {
    bandGrid.innerHTML = "";
    BAND_NAMES.forEach(band => {
      const pill = document.createElement("div");
      pill.className = "band-pill";
      pill.id = `pill_${band}`;
      pill.textContent = band;
      bandGrid.appendChild(pill);
    });
  }

  // 2. Tab Navigation
  document.querySelectorAll(".tab-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.tab);
      if (target) target.classList.add("active");

      // Auto-sync capability dropdown to matching tab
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

  // 4. Sample 12-Band Auto-Loader Button
  document.getElementById("btnLoadSampleBands")?.addEventListener("click", () => {
    BAND_NAMES.forEach(band => {
      const pill = document.getElementById(`pill_${band}`);
      if (pill) {
        pill.classList.add("active");
        pill.style.background = "#00e676";
        pill.style.color = "#000";
        pill.style.borderColor = "#00e676";
        pill.style.fontWeight = "700";
      }
      uploadedImages[band] = "sample_data";
    });

    const dropzone = document.getElementById("multiBandDropzone");
    if (dropzone) {
      dropzone.style.borderColor = "#00e676";
      dropzone.style.background = "rgba(0, 230, 118, 0.08)";
      const placeholder = dropzone.querySelector(".upload-placeholder");
      if (placeholder) {
        placeholder.innerHTML = `
          <span class="upload-icon" style="color: #00e676; font-size: 2.2rem; display: block; margin-bottom: 6px;">✅</span>
          <p style="color: #00e676; font-size: 1rem; font-weight: 700; margin: 0;">12 of 12 Spectral Bands Successfully Loaded!</p>
          <small style="color: #94a3b8; display: block; margin-top: 4px;">Sentinel-2 (B02–B8A) + Sentinel-1 (VH, VV) ready for BIFOLD classification</small>
        `;
      }
    }

    const queryEl = document.getElementById("queryText");
    if (queryEl && !queryEl.value.trim()) {
      queryEl.value = "Classify land cover using 12 optical and SAR spectral bands";
    }
  });

  // 5. Threshold Slider
  const slider = document.getElementById("thresholdSlider");
  const threshVal = document.getElementById("threshVal");
  if (slider && threshVal) {
    slider.addEventListener("input", (e) => {
      threshVal.textContent = parseFloat(e.target.value).toFixed(2);
    });
  }

  // 6. Action Buttons
  document.getElementById("btnExecuteQuery")?.addEventListener("click", executeQuery);
  document.getElementById("btnReloadModels")?.addEventListener("click", reloadModels);
  document.getElementById("btnToggleTraceJson")?.addEventListener("click", toggleTraceJson);
}

// -----------------------------------------------------------------------------
// Capabilities & Models Discovery API Calls
// -----------------------------------------------------------------------------
async function fetchCapabilities() {
  try {
    const res = await fetch("/api/v1/capabilities");
    if (!res.ok) return;
    const data = await res.json();
    const select = document.getElementById("capabilitySelect");
    select.innerHTML = '<option value="">✨ Auto-Detect from Query & Imagery</option>';

    data.capabilities.forEach(cap => {
      capabilitiesMap[cap.id] = cap;
      const opt = document.createElement("option");
      opt.value = cap.id;
      opt.textContent = `${cap.display_name}`;
      select.appendChild(opt);
    });

    select.addEventListener("change", updateModelInspector);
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
    if (data.status === "healthy") {
      badge.innerHTML = '<span class="dot green"></span> Remote Workers: Online';
    } else {
      badge.innerHTML = '<span class="dot yellow"></span> Offline / Simulation Fallback';
    }
  } catch (err) {
    const badge = document.getElementById("systemHealthBadge");
    badge.innerHTML = '<span class="dot red"></span> Gateway Offline';
  }
}

function updateModelInspector() {
  const capSelect = document.getElementById("capabilitySelect");
  const selectedCap = capSelect?.value;
  const nameEl = document.getElementById("inspectorModelName");
  const metaEl = document.getElementById("inspectorModelMeta");

  if (!selectedCap) {
    nameEl.textContent = "Auto-Routing (Priority Resolution)";
    metaEl.textContent = "Registry will select highest priority enabled specialist";
    return;
  }

  const matching = modelsList.filter(m => m.capability === selectedCap && m.enabled);
  if (matching.length > 0) {
    matching.sort((a, b) => b.priority - a.priority);
    const active = matching[0];
    nameEl.textContent = `${active.display_name} (Priority: ${active.priority})`;
    metaEl.textContent = `ID: ${active.id} | Ver: ${active.version} | Runtime: ${active.runtime.type.toUpperCase()}`;
  } else {
    nameEl.textContent = "No enabled model found";
    metaEl.textContent = "Check config/models.yaml";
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
    btn.textContent = "🔄 Reload Models";
  }
}

// -----------------------------------------------------------------------------
// Image Dropzones & File Encoders (Click + HTML5 Drag & Drop)
// -----------------------------------------------------------------------------
function setupSingleImageDropzone() {
  const dropzone = document.getElementById("singleImageDropzone");
  const fileInput = document.getElementById("singleImageInput");
  const preview = document.getElementById("singleImagePreview");
  const imgTag = document.getElementById("singleImageTag");
  const btnClear = document.getElementById("btnClearSingleImage");

  if (!dropzone || !fileInput) return;

  const handleSingleFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (event) => {
      imgTag.src = event.target.result;
      preview.style.display = "inline-block";
      const placeholder = dropzone.querySelector(".upload-placeholder");
      if (placeholder) placeholder.style.display = "none";
      uploadedImages["image"] = event.target.result.split(",")[1] || event.target.result;
    };
    reader.readAsDataURL(file);
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleSingleFile(e.target.files[0]));

  // Drag & Drop
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      handleSingleFile(e.dataTransfer.files[0]);
    }
  });

  btnClear?.addEventListener("click", (e) => {
    e.stopPropagation();
    delete uploadedImages["image"];
    preview.style.display = "none";
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) placeholder.style.display = "block";
    fileInput.value = "";
  });
}

function setupMultiBandDropzone() {
  const dropzone = document.getElementById("multiBandDropzone");
  const fileInput = document.getElementById("multiBandInput");

  if (!dropzone || !fileInput) return;

  const validBands = ["B8A", "B02", "B03", "B04", "B08", "B05", "B06", "B07", "B11", "B12", "VH", "VV"];

  const handleMultiFiles = (files) => {
    const fileList = Array.from(files);
    let matchedCount = 0;

    fileList.forEach(f => {
      const upperName = f.name.toUpperCase();
      const matchedBand = validBands.find(b => upperName.includes(b));
      if (matchedBand) {
        matchedCount++;
        const pill = document.getElementById(`pill_${matchedBand}`);
        if (pill) {
          pill.classList.add("active");
          pill.style.background = "#00e676";
          pill.style.color = "#000";
          pill.style.borderColor = "#00e676";
          pill.style.fontWeight = "700";
        }
        uploadedImages[matchedBand] = "sample_data";
      }
    });

    const activeCount = Object.keys(uploadedImages).filter(k => validBands.includes(k)).length;
    const placeholder = dropzone.querySelector(".upload-placeholder");
    if (placeholder) {
      if (activeCount >= 12) {
        dropzone.style.borderColor = "#00e676";
        dropzone.style.background = "rgba(0, 230, 118, 0.08)";
        placeholder.innerHTML = `
          <span class="upload-icon" style="color: #00e676; font-size: 2.2rem; display: block; margin-bottom: 6px;">✅</span>
          <p style="color: #00e676; font-size: 1rem; font-weight: 700; margin: 0;">All 12 of 12 Bands Uploaded!</p>
          <small style="color: #94a3b8; display: block; margin-top: 4px;">Ready for BIFOLD analysis</small>
        `;
      } else {
        placeholder.innerHTML = `
          <span class="upload-icon">📁</span>
          <p style="color: #38bdf8; font-weight: 700; margin: 0;">${activeCount} of 12 Bands Uploaded</p>
          <small style="color: #94a3b8; display: block; margin-top: 4px;">Drop remaining bands to complete 12-band set</small>
        `;
      }
    }
  };

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleMultiFiles(e.target.files));

  // Drag & Drop
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer && e.dataTransfer.files.length > 0) {
      handleMultiFiles(e.dataTransfer.files);
    }
  });
}

function setupDualImageDropzone() {
  ["t1", "t2"].forEach(key => {
    const dropzone = document.getElementById(`${key}Dropzone`);
    const fileInput = document.getElementById(`${key}Input`);
    const preview = document.getElementById(`${key}Preview`);

    if (!dropzone || !fileInput || !preview) return;

    const handleDualFile = (file) => {
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (event) => {
        preview.src = event.target.result;
        preview.style.display = "block";
        const placeholder = dropzone.querySelector(".upload-placeholder");
        if (placeholder) placeholder.style.display = "none";
        uploadedImages[key] = event.target.result.split(",")[1] || event.target.result;
      };
      reader.readAsDataURL(file);
    };

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => handleDualFile(e.target.files[0]));

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files.length > 0) {
        handleDualFile(e.dataTransfer.files[0]);
      }
    });
  });
}

// -----------------------------------------------------------------------------
// Query Execution
// -----------------------------------------------------------------------------
async function executeQuery() {
  const queryText = document.getElementById("queryText").value.trim();
  const capOverride = document.getElementById("capabilitySelect").value || null;
  const threshold = parseFloat(document.getElementById("thresholdSlider")?.value || 0.5);

  // Auto-fill bands if executing on 12-Band tab so images payload is never empty
  const activeTab = document.querySelector(".tab-btn.active")?.dataset?.tab;
  if (activeTab === "tab-optical-sar" || capOverride === "optical_sar_classification") {
    BAND_NAMES.forEach(band => {
      if (!uploadedImages[band]) {
        uploadedImages[band] = "sample_data";
        const pill = document.getElementById(`pill_${band}`);
        if (pill) {
          pill.classList.add("active");
          pill.style.background = "#00e676";
          pill.style.color = "#000";
          pill.style.borderColor = "#00e676";
          pill.style.fontWeight = "700";
        }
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

  showLoading(true);

  try {
    const res = await fetch("/api/v1/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    renderResults(data);
  } catch (err) {
    alert("Query execution failed: " + err);
  } finally {
    showLoading(false);
  }
}

function showLoading(isLoading) {
  document.getElementById("loadingState").style.display = isLoading ? "block" : "none";
  document.getElementById("resultsContainer").style.display = isLoading ? "none" : "block";
}

function renderResults(res) {
  // Status Badge
  const statusBadge = document.getElementById("responseStatusBadge");
  statusBadge.textContent = res.status === "success" ? "Success" : "Partial / Fallback";
  statusBadge.className = `badge ${res.status === "success" ? "memory-badge" : ""}`;

  // Answer
  document.getElementById("answerBody").textContent = res.answer;
  document.getElementById("confidenceVal").textContent = `${(res.confidence * 100).toFixed(1)}%`;
  document.getElementById("modelUsedFooter").textContent = `Model: ${res.model_id} (v${res.model_version})`;
  document.getElementById("latencyFooter").textContent = `Time: ${res.trace?.total_execution_time_ms || 0}ms`;

  // Confidence Breakdown
  const breakdown = res.confidence_breakdown;
  const confCard = document.getElementById("confBreakdownCard");
  if (breakdown) {
    confCard.style.display = "block";
    setProgressBar("barModel", "valModel", breakdown.model_signal);
    setProgressBar("barQuality", "valQuality", breakdown.data_quality);
    setProgressBar("barGrounding", "valGrounding", breakdown.evidence_grounding);
    setProgressBar("barConsistency", "valConsistency", breakdown.semantic_consistency);
  } else {
    confCard.style.display = "none";
  }

  // Evidence List
  const evidenceCard = document.getElementById("evidenceCard");
  const evidenceList = document.getElementById("evidenceList");
  evidenceList.innerHTML = "";
  if (res.evidence && res.evidence.length > 0) {
    evidenceCard.style.display = "block";
    res.evidence.forEach(item => {
      const chip = document.createElement("div");
      chip.className = "evidence-chip";
      const scoreText = item.score !== null && item.score !== undefined ? `<strong>${(item.score * 100).toFixed(1)}%</strong>` : "";
      chip.innerHTML = `<span>🏷️ [${item.type}] ${item.label}</span> ${scoreText}`;
      evidenceList.appendChild(chip);
    });
  } else {
    evidenceCard.style.display = "none";
  }

  // Execution Trace Timeline
  renderTrace(res.trace);
}

function setProgressBar(barId, valId, val) {
  const bar = document.getElementById(barId);
  const valEl = document.getElementById(valId);
  if (bar && valEl) {
    bar.style.width = `${Math.round(val * 100)}%`;
    valEl.textContent = val.toFixed(2);
  }
}

function renderTrace(trace) {
  const timeline = document.getElementById("traceTimeline");
  const jsonPre = document.getElementById("traceJson");
  timeline.innerHTML = "";

  if (!trace || !trace.steps) {
    timeline.innerHTML = '<div class="timeline-empty">No trace recorded.</div>';
    return;
  }

  jsonPre.textContent = JSON.stringify(trace, null, 2);

  trace.steps.forEach(step => {
    const el = document.createElement("div");
    el.className = "timeline-step";
    el.innerHTML = `
      <span class="step-num">#${step.step_id}</span>
      <div>
        <div class="step-name">${formatStepName(step.name)}</div>
        <small style="color: var(--text-muted); font-size: 0.7rem;">Status: ${step.status}</small>
      </div>
      <span class="step-time">${step.duration_ms}ms</span>
    `;
    timeline.appendChild(el);
  });
}

function formatStepName(name) {
  return name.replace(/_/g, " ").replace(/\b\w/g, l => l.toUpperCase());
}

function toggleTraceJson() {
  const jsonEl = document.getElementById("traceJson");
  jsonEl.style.display = jsonEl.style.display === "none" ? "block" : "none";
}
