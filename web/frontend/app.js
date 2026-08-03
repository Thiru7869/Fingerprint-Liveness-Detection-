"use strict";

const API_BASE = "/api";

// ---------- Webcam capture-guide / auto-capture tuning constants ----------
// These are lightweight, un-tuned heuristic defaults (no camera was available
// to calibrate against during development) - adjust if real-world testing
// shows false triggers or a guide that never turns green.
const ANALYSIS_SIZE = 96; // px, downsampled square region analyzed each tick
const ANALYSIS_INTERVAL_MS = 200;
const STABLE_DURATION_MS = 1500; // how long all checks must hold before auto-capture
const BRIGHTNESS_MIN = 50; // 0-255 grayscale mean
const BRIGHTNESS_MAX = 210;
const SHARPNESS_MIN = 4; // mean adjacent-pixel gradient; higher = more in-focus detail
const STABILITY_MAX_DIFF = 6; // mean abs pixel diff vs previous tick; lower = steadier
const CONTENT_VARIANCE_MIN = 15; // pixel variance inside the guide; low = likely empty background

const els = {
  healthBanner: document.getElementById("health-banner"),
  modelStatusBadge: document.getElementById("model-status-badge"),
  modelStatusText: document.getElementById("model-status-text"),

  tabButtons: Array.from(document.querySelectorAll(".tab-button")),
  tabPanels: Array.from(document.querySelectorAll(".tab-panel")),

  uploadDropzone: document.getElementById("upload-dropzone"),
  uploadInput: document.getElementById("upload-input"),
  uploadPreview: document.getElementById("upload-preview"),
  uploadPredictBtn: document.getElementById("upload-predict-btn"),

  webcamUnsupported: document.getElementById("webcam-unsupported"),
  webcamSwitchToUpload: document.getElementById("webcam-switch-to-upload"),
  webcamVideo: document.getElementById("webcam-video"),
  webcamOverlay: document.getElementById("webcam-overlay"),
  webcamCanvas: document.getElementById("webcam-canvas"),
  webcamCapturedPreview: document.getElementById("webcam-captured-preview"),
  webcamInstruction: document.getElementById("webcam-instruction"),
  webcamChecklist: document.getElementById("webcam-checklist"),
  webcamProgress: document.getElementById("webcam-progress"),
  webcamProgressFill: document.getElementById("webcam-progress-fill"),
  webcamStartBtn: document.getElementById("webcam-start-btn"),
  webcamCaptureBtn: document.getElementById("webcam-capture-btn"),
  webcamRetakeBtn: document.getElementById("webcam-retake-btn"),
  checkBrightness: document.getElementById("check-brightness"),
  checkBlur: document.getElementById("check-blur"),
  checkStability: document.getElementById("check-stability"),
  checkCentered: document.getElementById("check-centered"),

  samplesEmpty: document.getElementById("samples-empty"),
  samplesGallery: document.getElementById("samples-gallery"),

  resultCard: document.getElementById("result-card"),
  resultDismissBtn: document.getElementById("result-dismiss-btn"),
  resultBadge: document.getElementById("result-badge"),
  resultConfidenceValue: document.getElementById("result-confidence-value"),
  resultConfidenceFill: document.getElementById("result-confidence-fill"),
  resultScore: document.getElementById("result-score"),
  resultLatency: document.getElementById("result-latency"),

  loadingIndicator: document.getElementById("loading-indicator"),
  errorBanner: document.getElementById("error-banner"),
  toastContainer: document.getElementById("toast-container"),
};

let uploadedFile = null;
let samplesLoaded = false;

// Webcam capture state machine: "idle" (never started) | "live" (streaming,
// analyzing) | "captured" (showing a captured frame / result).
let webcamCaptureState = "idle";
let webcamStream = null;
let analysisTimer = null;
let previousGrayFrame = null;
let consecutiveGoodTicks = 0;

// ---------- Shared UI helpers ----------

function showLoading() {
  els.loadingIndicator.classList.remove("hidden");
  clearError();
}

function hideLoading() {
  els.loadingIndicator.classList.add("hidden");
}

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function clearError() {
  els.errorBanner.classList.add("hidden");
  els.errorBanner.textContent = "";
}

function showToast(message) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 3000);
}

function renderResult(data) {
  els.resultCard.classList.remove("hidden");
  const isLive = data.prediction === "LIVE";

  els.resultBadge.textContent = isLive ? "LIVE" : "SPOOF";
  els.resultBadge.className = "badge " + (isLive ? "live" : "spoof");

  const confidencePercent = (data.confidence * 100).toFixed(2);
  els.resultConfidenceValue.textContent = confidencePercent + "%";
  els.resultConfidenceFill.style.width = confidencePercent + "%";
  els.resultConfidenceFill.className = "confidence-fill " + (isLive ? "live" : "spoof");

  els.resultScore.textContent = data.score.toFixed(4);
  els.resultLatency.textContent = data.inference_time_ms.toFixed(2) + " ms";
  els.resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  showToast("Prediction complete");
}

function resetResult() {
  els.resultCard.classList.add("hidden");
}

els.resultDismissBtn.addEventListener("click", resetResult);

async function parseErrorDetail(response) {
  try {
    const body = await response.json();
    return body.detail || `Request failed with status ${response.status}`;
  } catch (_err) {
    return `Request failed with status ${response.status}`;
  }
}

// ---------- Health check / model status badge ----------

async function checkHealth() {
  try {
    const response = await fetch(`${API_BASE}/health`);
    const data = await response.json();
    setModelStatusBadge(data.model_ready);
    if (!data.model_ready) {
      els.healthBanner.textContent =
        "Demo model is not ready yet: " + data.detail + " Predictions are disabled until then.";
      els.healthBanner.classList.remove("hidden");
    } else {
      els.healthBanner.classList.add("hidden");
    }
  } catch (_err) {
    setModelStatusBadge(false);
    els.healthBanner.textContent = "Could not reach the backend API. Is the server running?";
    els.healthBanner.classList.remove("hidden");
  }
}

function setModelStatusBadge(isReady) {
  els.modelStatusBadge.className = "status-badge " + (isReady ? "status-badge--ready" : "status-badge--not-ready");
  els.modelStatusText.textContent = isReady ? "Model Ready" : "Model Not Ready";
}

// ---------- Tabs ----------

function activateTab(tabName) {
  const leavingWebcam = els.tabPanels.some((p) => p.classList.contains("active") && p.id === "tab-webcam");
  const enteringWebcam = tabName === "webcam";

  els.tabButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.tab === tabName));
  els.tabPanels.forEach((panel) => panel.classList.toggle("active", panel.id === `tab-${tabName}`));

  if (tabName === "samples" && !samplesLoaded) {
    loadSamples();
  }

  // Pause (not stop) the analysis loop while the webcam tab isn't visible,
  // so a backgrounded tab doesn't keep auto-capturing; resume seamlessly
  // when the user comes back, without re-requesting camera permission.
  if (leavingWebcam && !enteringWebcam && webcamCaptureState === "live") {
    stopAnalysisLoop();
  } else if (enteringWebcam && webcamCaptureState === "live" && webcamStream) {
    startAnalysisLoop();
  }
}

els.tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});

// ---------- Upload flow ----------

function handleUploadedFile(file) {
  if (!file) {
    return;
  }
  uploadedFile = file;
  els.uploadPreview.src = URL.createObjectURL(file);
  els.uploadPreview.classList.remove("hidden");
  els.uploadPredictBtn.disabled = false;
}

els.uploadInput.addEventListener("change", () => handleUploadedFile(els.uploadInput.files[0]));

els.uploadDropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  els.uploadDropzone.classList.add("dragover");
});
els.uploadDropzone.addEventListener("dragleave", () => els.uploadDropzone.classList.remove("dragover"));
els.uploadDropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  els.uploadDropzone.classList.remove("dragover");
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  handleUploadedFile(file);
});

els.uploadPredictBtn.addEventListener("click", async () => {
  if (!uploadedFile) {
    return;
  }
  const formData = new FormData();
  formData.append("file", uploadedFile);
  await submitPrediction(formData);
});

// ---------- Webcam flow: setup, guide overlay, capture ----------

function webcamIsSupported() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

function showWebcamUnsupported(message) {
  els.webcamUnsupported.classList.remove("hidden");
  els.webcamStartBtn.disabled = true;
  if (message) {
    showError(message);
  }
}

els.webcamStartBtn.addEventListener("click", async () => {
  if (!webcamIsSupported()) {
    showWebcamUnsupported("This browser does not support webcam access (navigator.mediaDevices.getUserMedia is unavailable).");
    return;
  }
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    });
  } catch (err) {
    showWebcamUnsupported("Camera access was denied or unavailable: " + err.message);
    return;
  }

  els.webcamVideo.srcObject = webcamStream;
  try {
    await els.webcamVideo.play();
  } catch (_err) {
    // Some browsers autoplay muted video without an explicit play() call succeeding as a promise; ignore.
  }

  resizeOverlayCanvas();
  els.webcamStartBtn.classList.add("hidden");
  els.webcamCaptureBtn.classList.remove("hidden");
  els.webcamInstruction.classList.remove("hidden");
  els.webcamChecklist.classList.remove("hidden");
  els.webcamProgress.classList.remove("hidden");
  els.webcamCapturedPreview.classList.add("hidden");
  els.webcamVideo.classList.remove("hidden");

  webcamCaptureState = "live";
  startAnalysisLoop();
});

els.webcamSwitchToUpload.addEventListener("click", () => activateTab("upload"));

window.addEventListener("resize", () => {
  if (webcamCaptureState === "live") {
    resizeOverlayCanvas();
  }
});
els.webcamVideo.addEventListener("loadedmetadata", resizeOverlayCanvas);

function resizeOverlayCanvas() {
  const canvas = els.webcamOverlay;
  const video = els.webcamVideo;
  canvas.width = video.clientWidth || video.videoWidth || 480;
  canvas.height = video.clientHeight || video.videoHeight || 360;
}

/** Proportional guide rectangle (a centered, fingertip-shaped area) in the given width/height space. */
function getGuideRect(width, height) {
  const w = width * 0.34;
  const h = height * 0.52;
  return { x: (width - w) / 2, y: (height - h) / 2, w, h };
}

function roundRectPath(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

function guideColorForProgress(progress) {
  if (progress >= 1) return "#16a34a"; // green - about to capture
  if (progress > 0.3) return "#d97706"; // amber - partially stable
  return "rgba(255,255,255,0.85)"; // neutral - waiting
}

function drawOverlay(progress) {
  const canvas = els.webcamOverlay;
  if (!canvas.width || !canvas.height) {
    return;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Subtle rule-of-thirds alignment grid.
  ctx.strokeStyle = "rgba(255,255,255,0.22)";
  ctx.lineWidth = 1;
  for (let i = 1; i < 3; i++) {
    const x = (canvas.width / 3) * i;
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, canvas.height);
    ctx.stroke();
    const y = (canvas.height / 3) * i;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(canvas.width, y);
    ctx.stroke();
  }

  // Centered fingertip capture guide.
  const rect = getGuideRect(canvas.width, canvas.height);
  ctx.strokeStyle = guideColorForProgress(progress);
  ctx.lineWidth = 3;
  roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
  ctx.stroke();
}

// ---------- Lightweight client-side frame-quality heuristics ----------
// Pure Canvas 2D pixel analysis - no external CV/ML library, and entirely
// separate from the PAD model itself. These only gate *when* a frame is
// auto-captured; the actual LIVE/SPOOF decision always comes from the
// backend's predict_image() (src/inference.py), never from this code.

const analysisCanvas = document.createElement("canvas");
analysisCanvas.width = ANALYSIS_SIZE;
analysisCanvas.height = ANALYSIS_SIZE;
const analysisCtx = analysisCanvas.getContext("2d", { willReadFrequently: true });

function toGrayscale(imageData) {
  const { data } = imageData;
  const gray = new Float32Array(data.length / 4);
  for (let i = 0, j = 0; i < data.length; i += 4, j++) {
    gray[j] = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
  }
  return gray;
}

function mean(values) {
  let total = 0;
  for (let i = 0; i < values.length; i++) total += values[i];
  return total / values.length;
}

function computeSharpness(gray, size) {
  let total = 0;
  let count = 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size - 1; x++) {
      const idx = y * size + x;
      total += Math.abs(gray[idx] - gray[idx + 1]);
      count++;
    }
  }
  return total / count;
}

function computeVariance(gray, meanValue) {
  let sumSq = 0;
  for (let i = 0; i < gray.length; i++) {
    const d = gray[i] - meanValue;
    sumSq += d * d;
  }
  return sumSq / gray.length;
}

function meanAbsDiff(a, b) {
  let total = 0;
  for (let i = 0; i < a.length; i++) total += Math.abs(a[i] - b[i]);
  return total / a.length;
}

/** Analyze the guide region of the current video frame; returns null if the video isn't ready yet. */
function analyzeFrame() {
  const video = els.webcamVideo;
  if (!video.videoWidth || !video.videoHeight) {
    return null;
  }
  const rect = getGuideRect(video.videoWidth, video.videoHeight);
  analysisCtx.drawImage(video, rect.x, rect.y, rect.w, rect.h, 0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE);
  const imageData = analysisCtx.getImageData(0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE);
  const gray = toGrayscale(imageData);

  const brightness = mean(gray);
  const sharpness = computeSharpness(gray, ANALYSIS_SIZE);
  const variance = computeVariance(gray, brightness);
  const stability = previousGrayFrame ? meanAbsDiff(gray, previousGrayFrame) : Infinity;
  previousGrayFrame = gray;

  return { brightness, sharpness, variance, stability };
}

function evaluateChecks(metrics) {
  return {
    brightness: metrics.brightness >= BRIGHTNESS_MIN && metrics.brightness <= BRIGHTNESS_MAX,
    blur: metrics.sharpness >= SHARPNESS_MIN,
    stability: metrics.stability <= STABILITY_MAX_DIFF,
    centered: metrics.variance >= CONTENT_VARIANCE_MIN,
  };
}

function updateChecklistUI(checks) {
  els.checkBrightness.classList.toggle("check-ok", checks.brightness);
  els.checkBlur.classList.toggle("check-ok", checks.blur);
  els.checkStability.classList.toggle("check-ok", checks.stability);
  els.checkCentered.classList.toggle("check-ok", checks.centered);
}

function updateInstructionText(checks, metrics) {
  if (!checks.brightness) {
    els.webcamInstruction.textContent =
      metrics.brightness < BRIGHTNESS_MIN ? "Move to a brighter area" : "Reduce glare or brightness";
  } else if (!checks.blur) {
    els.webcamInstruction.textContent = "Hold the camera steady and in focus";
  } else if (!checks.stability) {
    els.webcamInstruction.textContent = "Hold still…";
  } else if (!checks.centered) {
    els.webcamInstruction.textContent = "Place your finger inside the guide";
  } else {
    els.webcamInstruction.textContent = "Perfect — capturing…";
  }
}

function startAnalysisLoop() {
  consecutiveGoodTicks = 0;
  previousGrayFrame = null;
  stopAnalysisLoop();
  analysisTimer = setInterval(analysisTick, ANALYSIS_INTERVAL_MS);
}

function stopAnalysisLoop() {
  if (analysisTimer) {
    clearInterval(analysisTimer);
    analysisTimer = null;
  }
}

function analysisTick() {
  const metrics = analyzeFrame();
  if (!metrics) {
    return;
  }

  const checks = evaluateChecks(metrics);
  updateChecklistUI(checks);
  updateInstructionText(checks, metrics);

  const allGood = checks.brightness && checks.blur && checks.stability && checks.centered;
  consecutiveGoodTicks = allGood ? consecutiveGoodTicks + 1 : 0;

  const progress = Math.min(1, (consecutiveGoodTicks * ANALYSIS_INTERVAL_MS) / STABLE_DURATION_MS);
  els.webcamProgressFill.style.width = progress * 100 + "%";
  drawOverlay(progress);

  if (progress >= 1) {
    stopAnalysisLoop();
    captureAndPredict();
  }
}

els.webcamCaptureBtn.addEventListener("click", () => {
  // Manual override: capture immediately regardless of the auto-capture stability check.
  stopAnalysisLoop();
  captureAndPredict();
});

els.webcamRetakeBtn.addEventListener("click", () => {
  resetResult();
  els.webcamCapturedPreview.classList.add("hidden");
  els.webcamVideo.classList.remove("hidden");
  els.webcamOverlay.classList.remove("hidden");
  els.webcamInstruction.classList.remove("hidden");
  els.webcamChecklist.classList.remove("hidden");
  els.webcamProgress.classList.remove("hidden");
  els.webcamCaptureBtn.classList.remove("hidden");
  els.webcamRetakeBtn.classList.add("hidden");
  webcamCaptureState = "live";
  startAnalysisLoop();
});

async function captureAndPredict() {
  const video = els.webcamVideo;
  const canvas = els.webcamCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    if (!blob) {
      showError("Could not capture a frame from the webcam.");
      webcamCaptureState = "live";
      startAnalysisLoop();
      return;
    }

    webcamCaptureState = "captured";
    els.webcamCapturedPreview.src = URL.createObjectURL(blob);
    els.webcamCapturedPreview.classList.remove("hidden");
    els.webcamVideo.classList.add("hidden");
    els.webcamOverlay.classList.add("hidden");
    els.webcamInstruction.classList.add("hidden");
    els.webcamChecklist.classList.add("hidden");
    els.webcamProgress.classList.add("hidden");
    els.webcamCaptureBtn.classList.add("hidden");
    els.webcamRetakeBtn.classList.remove("hidden");

    const formData = new FormData();
    formData.append("file", blob, "webcam-capture.jpg");
    await submitPrediction(formData);
  }, "image/jpeg");
}

// ---------- Samples flow ----------

async function loadSamples() {
  samplesLoaded = true;
  try {
    const response = await fetch(`${API_BASE}/samples`);
    const samples = await response.json();
    renderSamples(samples);
  } catch (_err) {
    showError("Could not load sample images from the backend.");
  }
}

function renderSamples(samples) {
  els.samplesGallery.innerHTML = "";
  if (!samples || samples.length === 0) {
    els.samplesEmpty.classList.remove("hidden");
    return;
  }
  els.samplesEmpty.classList.add("hidden");

  samples.forEach((sample) => {
    const card = document.createElement("div");
    card.className = "sample-card";

    const img = document.createElement("img");
    img.src = `${API_BASE}/samples/${encodeURIComponent(sample.id)}/image`;
    img.alt = `Sample ${sample.label_hint}`;

    const label = document.createElement("div");
    label.className = "sample-label";
    label.textContent = `Sample ${sample.label_hint}`;

    const button = document.createElement("button");
    button.className = "primary-button";
    button.type = "button";
    button.textContent = "Predict";
    button.addEventListener("click", () => predictSample(sample.id));

    card.append(img, label, button);
    els.samplesGallery.appendChild(card);
  });
}

async function predictSample(sampleId) {
  showLoading();
  try {
    const response = await fetch(`${API_BASE}/samples/${encodeURIComponent(sampleId)}/predict`, {
      method: "POST",
    });
    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }
    renderResult(await response.json());
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
  }
}

// ---------- Shared prediction submission (upload + webcam both use this) ----------

async function submitPrediction(formData) {
  showLoading();
  try {
    const response = await fetch(`${API_BASE}/predict`, { method: "POST", body: formData });
    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }
    renderResult(await response.json());
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
  }
}

// ---------- Init ----------

checkHealth();
