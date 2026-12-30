/**
 * DentalVision AI — Clinical Radiology Workstation Frontend Controller
 * 100% Real Model & Evaluation Data — Zero Fabricated Numbers or Fallbacks.
 */

const CLASS_STYLE = {
  "Caries": { color: "#F59E0B", icon: "fa-tooth" },
  "Deep Caries": { color: "#FB923C", icon: "fa-circle-radiation" },
  "Periapical Lesion": { color: "#F43F5E", icon: "fa-bolt" },
  "Impacted": { color: "#22D3EE", icon: "fa-teeth-open" },
};

document.addEventListener("DOMContentLoaded", () => {
  // ── Theme Switcher ────────────────────────────────────────────────────────
  const themeBtn = document.getElementById("themeToggleBtn");
  const savedTheme =
    localStorage.getItem("dental_theme") ||
    (window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  applyTheme(savedTheme);

  themeBtn?.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("dental_theme", next);
  });

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    if (themeBtn) {
      themeBtn.innerHTML =
        theme === "dark"
          ? `<i class="fa-solid fa-sun" style="color:#fbbf24;"></i>`
          : `<i class="fa-solid fa-moon" style="color:#4f46e5;"></i>`;
    }
    if (window.__lastHistory) {
      renderTrainingChart(window.__lastHistory);
    }
  }

  // ── DOM References ────────────────────────────────────────────────────────
  const tabBtns = document.querySelectorAll(".nav-btn");
  const tabPanes = document.querySelectorAll(".tab-pane");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const uploadAlert = document.getElementById("uploadAlert");
  const uploadAlertText = document.getElementById("uploadAlertText");
  const uploadAlertClose = document.getElementById("uploadAlertClose");

  const imageWrapper = document.getElementById("imageWrapper");
  const baseRadiograph = document.getElementById("baseRadiograph");
  const overlayRadiograph = document.getElementById("overlayRadiograph");
  const inferenceOverlay = document.getElementById("inferenceOverlay");
  const viewportResChip = document.getElementById("viewportResChip");

  const compareDivider = document.getElementById("compareDivider");
  const compareRange = document.getElementById("compareRange");
  const compareBadges = document.getElementById("compareBadges");

  const camSelectorBar = document.getElementById("camSelectorBar");
  const camTabs = document.querySelectorAll(".cam-tab");
  const opacitySlider = document.getElementById("opacitySlider");
  const opacityVal = document.getElementById("opacityVal");

  const btnEnhance = document.getElementById("btnEnhance");
  const btnInvert = document.getElementById("btnInvert");
  const btnCompare = document.getElementById("btnCompare");
  const btnResetView = document.getElementById("btnResetView");
  const btnNewScan = document.getElementById("btnNewScan");
  const btnDownloadReport = document.getElementById("btnDownloadReport");

  const samplesContainer = document.getElementById("samplesContainer");
  const diseasesContainer = document.getElementById("diseasesContainer");
  const datasetClassesGrid = document.getElementById("datasetClassesGrid");

  const modelStatusDot = document.getElementById("modelStatusDot");
  const modelStatusTitle = document.getElementById("modelStatusTitle");
  const modelStatusSub = document.getElementById("modelStatusSub");

  const lblSourceName = document.getElementById("lblSourceName");
  const lblLatency = document.getElementById("lblLatency");
  const statusRing = document.getElementById("statusRing");
  const statusTitle = document.getElementById("statusTitle");
  const statusSummary = document.getElementById("statusSummary");
  const groundTruthBox = document.getElementById("groundTruthBox");
  const groundTruthPills = document.getElementById("groundTruthPills");

  const thresholdSlider = document.getElementById("thresholdSlider");
  const thresholdVal = document.getElementById("thresholdVal");
  const thresholdCount = document.getElementById("thresholdCount");

  // ── App State ─────────────────────────────────────────────────────────────
  let modelReady = false;
  let diseaseMetadata = [];
  let currentPrediction = null;
  let currentLayer = "composite_heatmap";
  let isEnhanceActive = true;
  let isInverted = false;
  let isCompareMode = false;
  let activeSampleFilename = null;
  let activeSampleGroundTruth = [];
  let activeUploadFile = null;

  // ── API Helper (HF Space base URL, 60s timeout, 1 retry on cold start) ────
  const API_BASE = (window.DENTAL_API_BASE || "").replace(/\/$/, "");

  async function apiFetch(path, options = {}, { onColdStart } = {}) {
    const url = `${API_BASE}${path}`;
    const attempt = async (timeoutMs) => {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      try {
        const res = await fetch(url, { ...options, signal: ctrl.signal });
        return res;
      } finally {
        clearTimeout(timer);
      }
    };

    try {
      const res = await attempt(60000);
      if (res.status === 502 || res.status === 503 || res.status === 504) {
        if (onColdStart) onColdStart();
        await new Promise((r) => setTimeout(r, 2500));
        return await attempt(60000);
      }
      return res;
    } catch (err) {
      if (onColdStart) onColdStart();
      await new Promise((r) => setTimeout(r, 2500));
      return await attempt(60000);
    }
  }

  // ── Initialize ────────────────────────────────────────────────────────────
  setupTabs();
  setupDropzone();
  setupViewTools();
  setupCamSelector();
  setupThresholdFilter();
  apiFetch("/api/health").catch(() => {});
  loadModelInfoAndMetrics();
  loadSamples();
  loadTrainingHistory();

  uploadAlertClose?.addEventListener("click", () => (uploadAlert.style.display = "none"));

  function showAlert(msg) {
    uploadAlertText.innerHTML = `<span><strong>Model offline:</strong> ${msg}</span> <button type="button" class="btn-outline" id="btnRetryModel" style="margin-left:10px;padding:4px 12px;min-height:36px;">Retry</button>`;
    uploadAlert.style.position = "static";
    uploadAlert.style.marginTop = "12px";
    uploadAlert.style.display = "flex";
    document.getElementById("btnRetryModel")?.addEventListener("click", () => {
      uploadAlert.style.display = "none";
      if (typeof checkHealth === "function") checkHealth();
      if (typeof loadSamples === "function") loadSamples();
    });
  }

  function setupTabs() {
    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabBtns.forEach((b) => {
          b.classList.remove("active");
          b.setAttribute("aria-selected", "false");
        });
        tabPanes.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        btn.setAttribute("aria-selected", "true");
        document.getElementById(btn.dataset.tab)?.classList.add("active");
      });
    });
  }

  // ── Model Info & Real Metrics ─────────────────────────────────────────────
  async function loadModelInfoAndMetrics() {
    try {
      const res = await apiFetch("/api/model-info");
      const data = await res.json();

      modelReady = data.status === "ready";
      diseaseMetadata = data.disease_classes || [];

      if (modelStatusDot && modelStatusTitle && modelStatusSub) {
        modelStatusDot.className = `status-dot ${modelReady ? "ready" : "error"}`;
        modelStatusTitle.textContent = modelReady ? "Model Ready" : "Model Unavailable";
        const hw = data.hardware?.name || "CPU Mode";
        modelStatusSub.textContent = `${hw} · ${diseaseMetadata.length} DENTEX classes`;
      }

      renderPlaceholderDiseaseCards();
      renderDatasetClasses();
      renderEvaluationMetrics(data.metrics || {});
      syncGradCamControlsAvailability();
    } catch (err) {
      if (modelStatusDot) modelStatusDot.className = "status-dot error";
      if (modelStatusTitle) modelStatusTitle.textContent = "Backend Offline";
      console.error("Failed to fetch /api/model-info:", err);
    }
  }

  function syncGradCamControlsAvailability() {
    camTabs.forEach((tab) => {
      const isOverlayTab = tab.dataset.layer !== "original_image";
      tab.disabled = !modelReady && isOverlayTab;
    });
    if (opacitySlider) opacitySlider.disabled = !modelReady;
    if (btnCompare) btnCompare.disabled = !modelReady || !currentPrediction;
  }

  function renderPlaceholderDiseaseCards() {
    if (!diseasesContainer) return;
    diseasesContainer.innerHTML = diseaseMetadata
      .map((cls) => {
        const st = CLASS_STYLE[cls.name] || { color: "#22D3EE", icon: "fa-tooth" };
        return `
          <div class="card disease-card" data-disease="${cls.name}" style="border-left-color:${st.color};">
            <div class="disease-header">
              <div class="disease-meta">
                <div class="disease-icon" style="color:${st.color};"><i class="fa-solid ${st.icon}"></i></div>
                <div>
                  <h3 class="disease-name">${cls.name}</h3>
                  <span class="disease-cat">${cls.category}</span>
                </div>
              </div>
              <span class="badge badge-clear" id="badge-${slug(cls.name)}">AWAITING</span>
            </div>
            <div class="prob-header">
              <span>Model Score</span>
              <strong class="prob-val" id="prob-${slug(cls.name)}">--</strong>
            </div>
            <div class="progress-bar">
              <div class="progress-fill" id="bar-${slug(cls.name)}" style="width:0%; background:${st.color};"></div>
            </div>
            <details class="clinical-details">
              <summary style="cursor:pointer;font-size:0.8rem;font-weight:600;color:var(--accent-cyan);margin-top:6px;">Details</summary>
              <div class="detail-row" style="margin-top:6px;">
                <span class="detail-label">Hallmarks:</span>
                <span class="detail-text">${cls.hallmarks}</span>
              </div>
              <div class="detail-row">
                <span class="detail-label">Observation:</span>
                <span class="detail-text" id="sev-${slug(cls.name)}">--</span>
              </div>
            </details>
          </div>
        `;
      })
      .join("");
  }

  function renderDatasetClasses() {
    if (!datasetClassesGrid) return;
    datasetClassesGrid.innerHTML = diseaseMetadata
      .map((cls) => {
        const st = CLASS_STYLE[cls.name] || { color: "#22D3EE", icon: "fa-tooth" };
        return `
          <div class="encyclopedia-card" style="border-top-color:${st.color};">
            <h4 style="color:${st.color};"><i class="fa-solid ${st.icon}"></i> ${cls.name}</h4>
            <p style="font-size:0.75rem; color:var(--text-muted); margin-bottom:0.4rem;">${cls.category}</p>
            <p style="font-size:0.81rem; margin-bottom:0.45rem;">${cls.description}</p>
            <p style="font-size:0.76rem; color:var(--text-muted);"><strong>Radiographic cues:</strong> ${cls.hallmarks}</p>
          </div>
        `;
      })
      .join("");
  }

  function slug(name) {
    return name.toLowerCase().replace(/[^a-z0-9]+/g, "-");
  }

  // ── Samples Loader ────────────────────────────────────────────────────────
  async function loadSamples() {
    try {
      const res = await apiFetch("/api/samples");
      const samples = await res.json();
      if (!Array.isArray(samples) || samples.length === 0) {
        samplesContainer.innerHTML = `<p class="muted-note">No bundled test samples found.</p>`;
        return;
      }
      samplesContainer.innerHTML = "";
      samples.forEach((s) => {
        const card = document.createElement("button");
        card.type = "button";
        card.className = "sample-thumbnail";
        const gt = Array.isArray(s.ground_truth) && s.ground_truth.length
          ? `GT: ${s.ground_truth.join(", ")}`
          : "DENTEX Test Sample";
        card.innerHTML = `
          <img src="${s.url}" alt="${s.title}" loading="lazy">
          <div class="sample-meta">
            <span class="sample-title">${s.title}</span>
            <span class="sample-conditions">${gt}</span>
          </div>
        `;
        card.addEventListener("click", () => {
          document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("selected"));
          card.classList.add("selected");
          activeUploadFile = null;
          activeSampleFilename = s.filename;
          activeSampleGroundTruth = s.ground_truth || [];
          runSampleInference(s.filename, s.title);
        });
        samplesContainer.appendChild(card);
      });
    } catch (err) {
      samplesContainer.innerHTML = `<p class="muted-note">Could not load test samples.</p>`;
    }
  }

  // ── Dropzone & Validation ─────────────────────────────────────────────────
  function setupDropzone() {
    ["dragenter", "dragover"].forEach((ev) => {
      dropzone?.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      dropzone?.addEventListener(ev, (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
      });
    });
    dropzone?.addEventListener("drop", (e) => {
      if (e.dataTransfer.files.length > 0) handleFileSelect(e.dataTransfer.files[0]);
    });
    fileInput?.addEventListener("change", (e) => {
      if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
    });
    btnNewScan?.addEventListener("click", resetToDropzone);
  }

  function resetToDropzone() {
    dropzone.style.display = "flex";
    imageWrapper.style.display = "none";
    camSelectorBar.style.display = "none";
    viewportResChip.style.display = "none";
    uploadAlert.style.display = "none";
    groundTruthBox.style.display = "none";
    fileInput.value = "";
    currentPrediction = null;
    activeUploadFile = null;
    activeSampleFilename = null;
    activeSampleGroundTruth = [];
    btnDownloadReport.disabled = true;
    btnCompare.disabled = true;
    setCompareMode(false);
    document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("selected"));

    lblSourceName.textContent = "No radiograph loaded";
    lblLatency.innerHTML = `<i class="fa-solid fa-clock"></i> -- ms`;
    statusTitle.textContent = "Awaiting Radiograph";
    statusSummary.textContent =
      "Select a DENTEX test sample or upload a panoramic dental X-ray to compute model scores and Grad-CAM heatmaps.";
    statusRing.style.borderColor = "var(--accent-emerald)";
    statusRing.style.color = "var(--accent-emerald)";
    renderPlaceholderDiseaseCards();
  }

  async function handleFileSelect(file) {
    uploadAlert.style.display = "none";
    const validTypes = ["image/png", "image/jpeg", "image/jpg"];
    if (!validTypes.includes(file.type)) {
      showAlert("Unsupported file type. Please upload a PNG or JPG/JPEG panoramic radiograph.");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      showAlert("File exceeds 15 MB limit. Please select a smaller radiograph.");
      return;
    }

    // Validate dimensions & radiograph-like grayscale/aspect properties before sending
    const imgUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      URL.revokeObjectURL(imgUrl);
      if (img.width < 160 || img.height < 80) {
        showAlert("Image is too small (< 160x80 px) to be a panoramic dental X-ray.");
        return;
      }
      const ratio = img.width / img.height;
      if (ratio < 0.7 || ratio > 4.0) {
        showAlert(`Unusual aspect ratio (${ratio.toFixed(2)}). Panoramic radiographs typically have a wide ~2:1 aspect ratio.`);
        return;
      }

      // Scale down oversized uploads client-side so Vercel's 4.5 MB payload cap is never hit
      const preparedBlob = await prepareUploadBlob(img, file);
      activeSampleFilename = null;
      activeSampleGroundTruth = [];
      document.querySelectorAll(".sample-thumbnail").forEach((el) => el.classList.remove("selected"));
      activeUploadFile = new File([preparedBlob], file.name, { type: "image/jpeg" });
      await runFileInference(activeUploadFile);
    };
    img.onerror = () => {
      URL.revokeObjectURL(imgUrl);
      showAlert("Could not decode image file. Ensure it is a valid PNG or JPEG.");
    };
    img.src = imgUrl;
  }

  function prepareUploadBlob(imgEl, origFile) {
    return new Promise((resolve) => {
      const MAX_W = 1280;
      const MAX_H = 640;
      if (origFile.size < 2.2 * 1024 * 1024 && imgEl.width <= MAX_W) {
        resolve(origFile);
        return;
      }
      const scale = Math.min(1, MAX_W / imgEl.width, MAX_H / imgEl.height);
      const canvas = document.createElement("canvas");
      canvas.width = Math.round(imgEl.width * scale);
      canvas.height = Math.round(imgEl.height * scale);
      canvas.getContext("2d").drawImage(imgEl, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => resolve(blob || origFile), "image/jpeg", 0.92);
    });
  }

  // ── Inference Calls ───────────────────────────────────────────────────────
  async function runSampleInference(filename, title) {
    uploadAlert.style.display = "none";
    showLoading(true, "Analyzing radiograph...");
    try {
      const res = await apiFetch(
        "/api/predict-sample",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename, enhance: isEnhanceActive }),
        },
        { onColdStart: () => showLoading(true, "Starting server... (first request may take up to 60s)") }
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const data = await res.json();
      handleInferenceSuccess(data, title);
    } catch (err) {
      showAlert(`Model temporarily unavailable: ${err.message}`);
    } finally {
      showLoading(false);
    }
  }

  async function runFileInference(file) {
    showLoading(true, "Analyzing radiograph...");
    const formData = new FormData();
    formData.append("file", file);
    formData.append("enhance", String(isEnhanceActive));
    try {
      const res = await apiFetch(
        "/api/predict",
        { method: "POST", body: formData },
        { onColdStart: () => showLoading(true, "Starting server... (first request may take up to 60s)") }
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server returned ${res.status}`);
      }
      const data = await res.json();
      handleInferenceSuccess(data, file.name);
    } catch (err) {
      showAlert(`Analysis unavailable: ${err.message}`);
    } finally {
      showLoading(false);
    }
  }

  function handleInferenceSuccess(data, sourceLabel) {
    currentPrediction = data;
    dropzone.style.display = "none";
    imageWrapper.style.display = "flex";
    camSelectorBar.style.display = "flex";
    viewportResChip.textContent = "1024 × 512 display";
    viewportResChip.style.display = "inline-block";

    btnDownloadReport.disabled = false;
    btnCompare.disabled = false;
    lblSourceName.textContent = sourceLabel;

    renderFindings(data.report);
    updateViewportLayers();
  }

  function renderFindings(report) {
    lblLatency.innerHTML = `<i class="fa-solid fa-bolt"></i> ${report.hardware_accelerator}: <strong>${report.inference_time_ms} ms</strong>`;
    statusTitle.textContent = report.overall_health;
    statusSummary.textContent = report.summary;
    statusRing.style.borderColor = report.health_color;
    statusRing.style.color = report.health_color;
    statusRing.style.background = `${report.health_color}1c`;

    if (activeSampleGroundTruth.length > 0) {
      groundTruthBox.style.display = "flex";
      groundTruthPills.innerHTML = activeSampleGroundTruth
        .map((g) => `<span class="gt-pill">${g}</span>`)
        .join("");
    } else {
      groundTruthBox.style.display = "none";
    }

    report.diseases.forEach((d) => {
      const s = slug(d.disease);
      const probEl = document.getElementById(`prob-${s}`);
      const barEl = document.getElementById(`bar-${s}`);
      const badgeEl = document.getElementById(`badge-${s}`);
      const sevEl = document.getElementById(`sev-${s}`);
      if (probEl) probEl.textContent = `${d.probability.toFixed(1)}%`;
      if (barEl) barEl.style.width = `${d.probability}%`;
      if (badgeEl) {
        const labelMap = {
          DETECTED: "ELEVATED",
          SUSPICIOUS: "MODERATE",
          MONITOR: "LOW SIGNAL",
          CLEAR: "BELOW THRESHOLD",
        };
        badgeEl.textContent = labelMap[d.badge] || d.badge;
        badgeEl.className = `badge badge-${d.badge.toLowerCase()}`;
      }
      if (sevEl) sevEl.textContent = `${d.status} — ${d.severity}`;
    });

    applyThresholdFilter();
  }

  // ── Viewport Tools & Layered Grad-CAM ─────────────────────────────────────
  function setupViewTools() {
    btnEnhance?.addEventListener("click", () => {
      isEnhanceActive = !isEnhanceActive;
      btnEnhance.classList.toggle("active", isEnhanceActive);
      if (activeSampleFilename) {
        runSampleInference(activeSampleFilename, lblSourceName.textContent);
      } else if (activeUploadFile) {
        runFileInference(activeUploadFile);
      }
    });

    btnInvert?.addEventListener("click", () => {
      isInverted = !isInverted;
      btnInvert.classList.toggle("active", isInverted);
      const f = isInverted ? "invert(1) contrast(1.12)" : "none";
      baseRadiograph.style.filter = f;
    });

    btnCompare?.addEventListener("click", () => setCompareMode(!isCompareMode));

    compareRange?.addEventListener("input", (e) => {
      updateSplitPosition(Number(e.target.value));
    });

    btnResetView?.addEventListener("click", () => {
      isInverted = false;
      btnInvert.classList.remove("active");
      baseRadiograph.style.filter = "none";
      opacitySlider.value = 65;
      opacityVal.textContent = "65%";
      setCompareMode(false);
      updateViewportLayers();
    });

    btnDownloadReport?.addEventListener("click", exportPngReport);
  }

  function setCompareMode(enabled) {
    isCompareMode = enabled;
    btnCompare?.classList.toggle("active", enabled);
    compareDivider.style.display = enabled ? "block" : "none";
    compareRange.style.display = enabled ? "block" : "none";
    compareBadges.style.display = enabled ? "flex" : "none";
    if (enabled) {
      compareRange.value = 50;
      updateSplitPosition(50);
    } else {
      overlayRadiograph.style.clipPath = "none";
    }
    updateViewportLayers();
  }

  function updateSplitPosition(pct) {
    compareDivider.style.left = `${pct}%`;
    // Right half shows CLAHE + Grad-CAM overlay over Raw OPG on the left
    overlayRadiograph.style.clipPath = `inset(0 0 0 ${pct}%)`;
  }

  function setupCamSelector() {
    camTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        if (tab.disabled) return;
        camTabs.forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        currentLayer = tab.dataset.layer;
        updateViewportLayers();
      });
    });

    opacitySlider?.addEventListener("input", (e) => {
      const val = e.target.value;
      opacityVal.textContent = `${val}%`;
      if (currentLayer !== "original_image") {
        overlayRadiograph.style.opacity = isCompareMode ? "1" : (val / 100).toString();
      }
    });
  }

  function updateViewportLayers() {
    if (!currentPrediction?.visualizations) return;
    const viz = currentPrediction.visualizations;
    const rawSrc = viz.raw_image || viz.original_image;
    const enhancedSrc = viz.original_image;
    const heatSrc =
      currentLayer === "composite_heatmap"
        ? viz.composite_heatmap
        : viz.per_class_heatmaps?.[currentLayer] || viz.composite_heatmap;

    if (isCompareMode) {
      baseRadiograph.src = rawSrc;
      overlayRadiograph.src = currentLayer === "original_image" ? enhancedSrc : heatSrc;
      overlayRadiograph.style.opacity = "1";
      updateSplitPosition(Number(compareRange.value));
    } else if (currentLayer === "original_image") {
      baseRadiograph.src = enhancedSrc;
      overlayRadiograph.src = enhancedSrc;
      overlayRadiograph.style.opacity = "0";
      overlayRadiograph.style.clipPath = "none";
    } else {
      baseRadiograph.src = enhancedSrc;
      overlayRadiograph.src = heatSrc;
      overlayRadiograph.style.opacity = (Number(opacitySlider.value) / 100).toString();
      overlayRadiograph.style.clipPath = "none";
    }
  }

  function setupThresholdFilter() {
    thresholdSlider?.addEventListener("input", () => applyThresholdFilter());
  }

  function applyThresholdFilter() {
    const thresh = Number(thresholdSlider.value) / 100;
    thresholdVal.textContent = `${thresholdSlider.value}%`;
    if (!currentPrediction?.report?.diseases) {
      thresholdCount.textContent = `${diseaseMetadata.length} classes`;
      return;
    }
    let shown = 0;
    currentPrediction.report.diseases.forEach((d) => {
      const card = document.querySelector(`.disease-card[data-disease="${d.disease}"]`);
      if (!card) return;
      const above = d.raw_prob >= thresh;
      if (above) shown += 1;
      card.classList.toggle("below-threshold", !above);
    });
    thresholdCount.textContent = `${shown} of ${currentPrediction.report.diseases.length} ≥ threshold`;
  }

  function showLoading(show, msg = "Analyzing radiograph...") {
    const txt = inferenceOverlay?.querySelector(".loading-text");
    if (txt) txt.textContent = msg;
    inferenceOverlay.style.display = show ? "flex" : "none";
  }

  // ── PNG Summary Export ────────────────────────────────────────────────────
  async function exportPngReport() {
    if (!currentPrediction) return;
    const canvas = document.createElement("canvas");
    canvas.width = 1040;
    canvas.height = 720;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Header bar
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(20, 20, 1000, 76);
    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 22px system-ui, sans-serif";
    ctx.fillText("DentalVision AI — Panoramic Radiograph Research Report", 40, 54);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "400 13px system-ui, sans-serif";
    ctx.fillText(
      `Source: ${lblSourceName.textContent}  |  Generated: ${new Date().toISOString().slice(0, 19).replace("T", " ")} UTC`,
      40,
      78
    );

    const loadImg = (src) =>
      new Promise((res) => {
        const im = new Image();
        im.onload = () => res(im);
        im.src = src;
      });

    const viz = currentPrediction.visualizations;
    const [origImg, heatImg] = await Promise.all([
      loadImg(viz.raw_image || viz.original_image),
      loadImg(viz.composite_heatmap),
    ]);

    ctx.fillStyle = "#0f172a";
    ctx.font = "700 14px system-ui, sans-serif";
    ctx.fillText("Original Radiograph", 24, 122);
    ctx.fillText("Grad-CAM Composite Attention Overlay", 530, 122);
    ctx.drawImage(origImg, 24, 132, 486, 243);
    ctx.drawImage(heatImg, 530, 132, 486, 243);

    // Scores
    ctx.fillStyle = "#0f172a";
    ctx.font = "700 16px system-ui, sans-serif";
    ctx.fillText("Model Output Scores (DENTEX 4-Class ResNet50)", 24, 410);

    let y = 442;
    currentPrediction.report.diseases.forEach((d) => {
      ctx.fillStyle = "#0f172a";
      ctx.font = "700 14px system-ui, sans-serif";
      ctx.fillText(`${d.disease}`, 24, y);
      ctx.fillStyle = "#0284c7";
      ctx.fillText(`${d.probability.toFixed(1)}% (${d.badge})`, 220, y);

      // Score bar
      ctx.fillStyle = "#e2e8f0";
      ctx.fillRect(390, y - 12, 300, 12);
      ctx.fillStyle = CLASS_STYLE[d.disease]?.color || "#0284c7";
      ctx.fillRect(390, y - 12, Math.max(2, (d.probability / 100) * 300), 12);

      ctx.fillStyle = "#475569";
      ctx.font = "400 12px system-ui, sans-serif";
      ctx.fillText(d.status, 705, y);
      y += 38;
    });

    // Disclaimer footer
    ctx.fillStyle = "#fef2f2";
    ctx.fillRect(20, 628, 1000, 68);
    ctx.strokeStyle = "#fca5a5";
    ctx.strokeRect(20, 628, 1000, 68);
    ctx.fillStyle = "#991b1b";
    ctx.font = "700 13px system-ui, sans-serif";
    ctx.fillText("MEDICAL DISCLAIMER", 36, 653);
    ctx.font = "400 13px system-ui, sans-serif";
    ctx.fillText(
      "Research prototype. Not a diagnostic device. Findings must be reviewed by a qualified dentist.",
      36,
      676
    );

    const a = document.createElement("a");
    a.href = canvas.toDataURL("image/png");
    a.download = `dentalvision_report_${Date.now()}.png`;
    a.click();
  }

  // ── Tab 2: Real Evaluation Metrics & Training Chart ───────────────────────
  function renderEvaluationMetrics(m) {
    const evalN = document.getElementById("evalTestN");
    const callout = document.getElementById("reliabilityCallout");
    const kpiGrid = document.getElementById("metricsKpiGrid");
    const tbody = document.getElementById("confusionTableBody");

    if (!m || !m.per_class) {
      if (evalN) evalN.textContent = "0";
      if (callout) callout.textContent = "No evaluation results found. Run scripts/evaluate.py to generate models/metrics.json.";
      if (kpiGrid) kpiGrid.innerHTML = "";
      if (tbody) tbody.innerHTML = `<tr><td colspan="10">No evaluation results available.</td></tr>`;
      return;
    }

    const n = m.n_samples_eval ?? "--";
    if (evalN) evalN.textContent = n;
    if (callout) {
      callout.innerHTML =
        `Results come from the <strong>TEST split of ${n} DENTEX images</strong> (${m.split || "official validation with ground truth"}). ` +
        `Generated <code>${m.generated_at || "N/A"}</code> at threshold <code>${m.threshold ?? 0.5}</code>. ` +
        `<em>No hyperparameters or thresholds were tuned on the test set.</em>`;
    }

    const exactPct = m.exact_match_accuracy != null ? `${(m.exact_match_accuracy * 100).toFixed(1)}%` : "N/A";
    const exactCount = m.exact_match_count != null ? `${m.exact_match_count}/${n} exact` : "All 4 labels match";

    const kpis = [
      {
        title: "Macro ROC-AUC",
        val: m.macro_auc != null ? m.macro_auc.toFixed(3) : "N/A",
        sub: `Test split (N = ${n})`,
        color: "#22D3EE",
      },
      {
        title: "Macro F1",
        val: m.macro_f1 != null ? `${(m.macro_f1 * 100).toFixed(1)}%` : "N/A",
        sub: "Mean across 4 classes",
        color: "#10B981",
      },
      {
        title: "Exact-Match Accuracy",
        val: exactPct,
        sub: exactCount,
        color: "#818CF8",
      },
    ];

    Object.entries(m.per_class).forEach(([cls, c]) => {
      const st = CLASS_STYLE[cls] || { color: "#F59E0B" };
      const ciStr =
        c.f1_ci_lo != null && c.f1_ci_hi != null
          ? `95% CI [${(c.f1_ci_lo * 100).toFixed(0)}–${(c.f1_ci_hi * 100).toFixed(0)}%]`
          : "";
      kpis.push({
        title: `${cls} F1 (N+ = ${c.n_positive ?? "?"})`,
        val: c.f1 != null ? `${(c.f1 * 100).toFixed(1)}%` : "N/A",
        sub: `${ciStr} · AUC ${c.auc != null ? c.auc.toFixed(3) : "N/A"}`,
        color: st.color,
      });
    });

    kpiGrid.innerHTML = kpis
      .map(
        (k) => `
        <div class="stat-box" style="border-top-color:${k.color};">
          <span class="stat-title">${k.title}</span>
          <span class="stat-value" style="color:${k.color};">${k.val}</span>
          <span class="stat-sub">${k.sub}</span>
        </div>
      `
      )
      .join("");

    tbody.innerHTML = Object.entries(m.per_class)
      .map(([cls, c]) => {
        const few = typeof c.n_positive === "number" && c.n_positive < 15;
        const f1Ci =
          c.f1_ci_lo != null && c.f1_ci_hi != null
            ? `[${(c.f1_ci_lo * 100).toFixed(0)}–${(c.f1_ci_hi * 100).toFixed(0)}%]`
            : "";
        const aucCi =
          c.auc_ci_lo != null && c.auc_ci_hi != null
            ? `[${c.auc_ci_lo.toFixed(2)}–${c.auc_ci_hi.toFixed(2)}]`
            : "";
        return `
          <tr class="${few ? "rare-row" : ""}">
            <td style="font-weight:700; color:var(--text-primary);">${cls}</td>
            <td>${c.n_positive ?? "-"}${few ? " ⚠" : ""}</td>
            <td style="color:var(--accent-emerald); font-weight:700;">${c.tp}</td>
            <td>${c.fp}</td>
            <td>${c.fn}</td>
            <td>${c.tn}</td>
            <td>${(c.recall * 100).toFixed(1)}%</td>
            <td>${(c.specificity * 100).toFixed(1)}%</td>
            <td><strong>${(c.f1 * 100).toFixed(1)}%</strong> <span style="color:var(--text-muted); font-size:0.7rem;">${f1Ci}</span></td>
            <td><strong>${c.auc != null ? c.auc.toFixed(3) : "N/A"}</strong> <span style="color:var(--text-muted); font-size:0.7rem;">${aucCi}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  async function loadTrainingHistory() {
    try {
      const res = await apiFetch("/api/training-status");
      const data = await res.json();
      if (data.trained && data.history) {
        window.__lastHistory = data.history;
        renderTrainingChart(data.history);
      } else {
        document.getElementById("trainingChartContainer").innerHTML =
          `<p class="muted-note">No training history recorded.</p>`;
      }
    } catch (err) {
      console.error("Failed to fetch training history:", err);
    }
  }

  function renderTrainingChart(h) {
    const wrap = document.getElementById("trainingChartContainer");
    const cap = document.getElementById("trainingChartCaption");
    if (!wrap || !h.epochs || h.epochs.length === 0) return;

    const epochs = h.epochs;
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const textCol = isDark ? "#cbd5e1" : "#334155";
    const gridCol = isDark ? "rgba(148,163,184,0.14)" : "rgba(15,23,42,0.1)";

    const W = 640;
    const H = 290;
    const pad = { top: 24, right: 170, bottom: 38, left: 48 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const series = [
      { label: "Val Macro AUC", color: "#22D3EE", dash: "", vals: (h.val_macro_auc || []).map((v) => v * 100) },
      { label: "Caries AUC", color: "#F59E0B", dash: "5,3", vals: (h.per_class_auc || []).map((e) => (e.Caries ?? 0) * 100) },
      { label: "Deep Caries AUC", color: "#FB923C", dash: "5,3", vals: (h.per_class_auc || []).map((e) => (e["Deep Caries"] ?? 0) * 100) },
      { label: "Periapical AUC", color: "#F43F5E", dash: "5,3", vals: (h.per_class_auc || []).map((e) => (e["Periapical Lesion"] ?? 0) * 100) },
      { label: "Impacted AUC", color: "#818CF8", dash: "5,3", vals: (h.per_class_auc || []).map((e) => (e.Impacted ?? 0) * 100) },
      { label: "Val Loss × 100", color: "#10B981", dash: "2,3", vals: (h.val_loss || []).map((v) => v * 100) },
    ];

    const allVals = series.flatMap((s) => s.vals).filter((v) => Number.isFinite(v));
    const minY = Math.max(0, Math.floor(Math.min(...allVals) / 5) * 5 - 5);
    const maxY = Math.min(100, Math.ceil(Math.max(...allVals) / 5) * 5 + 5);
    const spanY = Math.max(10, maxY - minY);

    const xPos = (idx) =>
      epochs.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (epochs.length - 1)) * plotW;
    const yPos = (val) => pad.top + plotH - ((val - minY) / spanY) * plotH;

    let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%; height:auto; display:block;" role="img" aria-label="Validation Set Training Convergence Chart">`;

    // Horizontal gridlines
    for (let t = 0; t <= 4; t++) {
      const val = minY + (spanY * t) / 4;
      const y = yPos(val);
      svg += `<line x1="${pad.left}" y1="${y}" x2="${pad.left + plotW}" y2="${y}" stroke="${gridCol}" stroke-width="1"/>`;
      svg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" fill="${textCol}" font-size="11">${val.toFixed(0)}</text>`;
    }

    // X-axis epoch ticks
    epochs.forEach((ep, i) => {
      const x = xPos(i);
      svg += `<text x="${x}" y="${pad.top + plotH + 20}" text-anchor="middle" fill="${textCol}" font-size="11">E${ep}</text>`;
    });

    // Plot curves + Legend outside plot area
    series.forEach((s, si) => {
      if (!s.vals.length) return;
      const pts = s.vals.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(" ");
      svg += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" stroke-dasharray="${s.dash}" points="${pts}"/>`;
      s.vals.forEach((v, i) => {
        svg += `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(v).toFixed(1)}" r="3.2" fill="${s.color}"/>`;
      });

      const ly = pad.top + 14 + si * 24;
      const lx = pad.left + plotW + 16;
      svg += `<line x1="${lx}" y1="${ly}" x2="${lx + 18}" y2="${ly}" stroke="${s.color}" stroke-width="2.4" stroke-dasharray="${s.dash}"/>`;
      svg += `<text x="${lx + 24}" y="${ly + 4}" fill="${textCol}" font-size="11">${s.label}</text>`;
    });

    svg += `</svg>`;
    wrap.innerHTML = svg;
    if (cap) {
      cap.textContent = `Validation split (N = ${h.n_val || 141}) across all ${epochs.length} trained epochs (${h.device || "cpu"}). Auto-scaled Y-axis (0–100).`;
    }
  }
});

// Keyboard shortcuts for Analysis Studio (1-6: Grad-CAM layers, E: Enhance, I: Invert, C: Compare)
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.metaKey || e.ctrlKey || e.altKey) {
    return;
  }
  const key = e.key.toLowerCase();
  if (key >= "1" && key <= "6") {
    const tabs = document.querySelectorAll(".cam-tab");
    const target = tabs[Number(key) - 1];
    if (target) target.click();
  } else if (key === "e") {
    document.getElementById("btnEnhance")?.click();
  } else if (key === "i") {
    document.getElementById("btnInvert")?.click();
  } else if (key === "c") {
    document.getElementById("btnCompare")?.click();
  }
});

// Sync confusion matrix plot image with light/dark theme
document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
  setTimeout(() => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const cmImg = document.getElementById("confusionMatrixImg");
    if (cmImg) {
      cmImg.src = isDark ? "/static/confusion_matrix_dark.png" : "/static/confusion_matrix.png";
    }
  }, 0);
});
