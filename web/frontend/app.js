"use strict";

const API_BASE = "/api";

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
  webcamPlaceholder: document.getElementById("webcam-placeholder"),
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
  samplesSkeleton: document.getElementById("samples-skeleton"),
  samplesGallery: document.getElementById("samples-gallery"),
  samplesSyntheticNote: document.getElementById("samples-synthetic-note"),
  resultSyntheticNote: document.getElementById("result-synthetic-note"),

  resultCard: document.getElementById("result-card"),
  resultDismissBtn: document.getElementById("result-dismiss-btn"),
  resultBadge: document.getElementById("result-badge"),
  resultConfidenceValue: document.getElementById("result-confidence-value"),
  resultConfidenceFill: document.getElementById("result-confidence-fill"),
  resultScore: document.getElementById("result-score"),
  resultLatency: document.getElementById("result-latency"),
  resultThreshold: document.getElementById("result-threshold"),
  interpretationHeadline: document.getElementById("result-interpretation-headline"),
  interpretationDetail: document.getElementById("result-interpretation-detail"),
  marginScaleThreshold: document.getElementById("margin-scale-threshold"),
  marginScaleMarker: document.getElementById("margin-scale-marker"),
  qualityGaugeArc: document.getElementById("quality-gauge-arc"),
  qualityGaugeValue: document.getElementById("quality-gauge-value"),
  qualityStatusBadge: document.getElementById("quality-status-badge"),
  qualitySummaryText: document.getElementById("quality-summary-text"),
  qualityMetrics: document.getElementById("quality-metrics"),
  techModel: document.getElementById("tech-model"),
  techVersion: document.getElementById("tech-version"),
  techDimensions: document.getElementById("tech-dimensions"),
  techTimestamp: document.getElementById("tech-timestamp"),
  techTimings: document.getElementById("tech-timings"),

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

// Quality-heuristic guide overlay + auto-capture, shared with the /collect
// pages via capture-guide.js (loaded before this script - see index.html).
// onReady (progress reaches 1) fires captureAndPredict(), same as before
// this was extracted.
const captureGuide = new CaptureGuide(
  {
    video: els.webcamVideo,
    overlay: els.webcamOverlay,
    instruction: els.webcamInstruction,
    checklist: {
      brightness: els.checkBrightness,
      blur: els.checkBlur,
      stability: els.checkStability,
      centered: els.checkCentered,
    },
    progressFill: els.webcamProgressFill,
  },
  () => captureAndPredict()
);

// ---------- Shared UI helpers ----------

function showLoading() {
  els.loadingIndicator.classList.remove("hidden");
  clearError();
}

/**
 * Replace the loading label so the user knows which stage is running.
 * A single unchanging spinner through prepare -> upload -> infer makes a
 * multi-second wait feel like a hang.
 */
function setLoadingText(message) {
  const label = els.loadingIndicator.querySelector("span:last-child");
  if (label) label.textContent = message;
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

  // Shown at the precision the model actually produced (4dp) - rounding
  // harder would imply a certainty the score does not carry.
  els.resultScore.textContent = data.score.toFixed(4);
  els.resultThreshold.textContent =
    data.threshold == null ? "not calibrated" : data.threshold.toFixed(4);
  els.resultLatency.textContent = data.inference_time_ms.toFixed(2) + " ms";

  renderInterpretation(data);
  renderQuality(data.quality);
  renderTechnical(data);

  // A score on a generated tile is a real number about a fake input. Say so
  // next to the number rather than only in the gallery's section note.
  els.resultSyntheticNote.classList.toggle("hidden", !data.synthetic_input);

  els.resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
  showToast("Prediction complete");
}

const STATUS_ICONS = {
  good: "\u2713",
  warn: "!",
  poor: "\u00d7",
};

/**
 * The model's own numbers, and what they do and don't establish.
 *
 * The margin matters more than the confidence percentage: 0.9901 against a
 * threshold of 0.99 is a coin-flip dressed up as 99% certainty. The scale
 * plots both so the gap is visible rather than asserted.
 */
function renderInterpretation(data) {
  const interp = data.confidence_interpretation || {};
  els.interpretationHeadline.textContent = interp.headline || "\u2014";
  els.interpretationDetail.textContent = interp.detail || "";

  els.interpretationHeadline.className =
    "report-headline report-headline--" + (interp.band || "unavailable");

  if (data.threshold != null) {
    els.marginScaleThreshold.style.left = (data.threshold * 100).toFixed(2) + "%";
    els.marginScaleMarker.style.left = (data.score * 100).toFixed(2) + "%";
    els.marginScaleMarker.classList.toggle("margin-scale-marker--live", data.prediction === "LIVE");
  }
}

/** Measurements of the image. Never described as the model's reasoning. */
function renderQuality(quality) {
  if (!quality || !quality.metrics) return;

  const score = quality.overall_score;
  els.qualityGaugeValue.textContent = score;

  // r=50 circle: circumference 2*pi*50. Offset the dash to fill by score%.
  const circumference = 2 * Math.PI * 50;
  els.qualityGaugeArc.style.strokeDasharray = String(circumference);
  els.qualityGaugeArc.style.strokeDashoffset = String(circumference * (1 - score / 100));
  els.qualityGaugeArc.setAttribute("class", "gauge-arc gauge-arc--" + quality.overall_status);

  els.qualityStatusBadge.textContent = quality.overall_status.toUpperCase();
  els.qualityStatusBadge.className = "quality-badge quality-badge--" + quality.overall_status;
  els.qualitySummaryText.textContent = quality.summary;

  els.qualityMetrics.innerHTML = "";
  quality.metrics.forEach((metric) => {
    const li = document.createElement("li");
    li.className = "quality-metric quality-metric--" + metric.status;

    const head = document.createElement("div");
    head.className = "quality-metric-head";

    const icon = document.createElement("span");
    icon.className = "quality-metric-icon";
    icon.textContent = STATUS_ICONS[metric.status];
    // The icon repeats the status that the class colours; give assistive
    // tech the word rather than a bare glyph.
    icon.setAttribute("aria-label", metric.status);
    icon.setAttribute("role", "img");

    const name = document.createElement("span");
    name.className = "quality-metric-name";
    name.textContent = metric.label;

    const value = document.createElement("span");
    value.className = "quality-metric-value";
    value.textContent = metric.display;

    head.append(icon, name, value);

    const detail = document.createElement("p");
    detail.className = "quality-metric-detail";
    detail.textContent = metric.detail;

    li.append(head, detail);
    els.qualityMetrics.appendChild(li);
  });
}

function renderTechnical(data) {
  els.techModel.textContent = data.model_name || "\u2014";
  els.techVersion.textContent = data.model_version || "\u2014";

  const q = data.quality || {};
  els.techDimensions.textContent =
    q.width && q.height ? `${q.width} \u00d7 ${q.height} px (${q.megapixels} MP)` : "\u2014";
  els.techTimestamp.textContent = new Date().toLocaleString();

  els.techTimings.innerHTML = "";
  const timings = data.timings_ms || {};
  Object.keys(timings).forEach((stage) => {
    const li = document.createElement("li");
    const label = stage.replace(/_/g, " ");
    li.innerHTML = `<span>${label}</span><span>${timings[stage].toFixed(2)} ms</span>`;
    els.techTimings.appendChild(li);
  });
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
    const response = await apiFetch(`${API_BASE}/health`);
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
    captureGuide.stop();
  } else if (enteringWebcam && webcamCaptureState === "live" && webcamStream) {
    captureGuide.start();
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

  // Downscale before upload where it helps. A multi-megabyte phone photo
  // otherwise spends seconds transferring pixels the server discards.
  els.uploadPredictBtn.disabled = true;
  showLoading();
  setLoadingText("Preparing image...");

  const prepared = await prepareImageForUpload(uploadedFile);
  if (prepared.resized) {
    setLoadingText(
      `Uploading (${formatBytes(prepared.originalBytes)} -> ${formatBytes(prepared.finalBytes)})...`
    );
  } else {
    setLoadingText("Uploading...");
  }

  const formData = new FormData();
  formData.append("file", prepared.blob, uploadedFile.name || "upload.jpg");
  await submitPrediction(formData);
  els.uploadPredictBtn.disabled = false;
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

  els.webcamPlaceholder.classList.add("hidden");
  captureGuide.resizeOverlay();
  els.webcamStartBtn.classList.add("hidden");
  els.webcamCaptureBtn.classList.remove("hidden");
  els.webcamInstruction.classList.remove("hidden");
  els.webcamChecklist.classList.remove("hidden");
  els.webcamProgress.classList.remove("hidden");
  els.webcamCapturedPreview.classList.add("hidden");
  els.webcamVideo.classList.remove("hidden");

  webcamCaptureState = "live";
  captureGuide.start();
});

els.webcamSwitchToUpload.addEventListener("click", () => activateTab("upload"));

window.addEventListener("resize", () => {
  if (webcamCaptureState === "live") {
    captureGuide.resizeOverlay();
  }
});
els.webcamVideo.addEventListener("loadedmetadata", () => captureGuide.resizeOverlay());

els.webcamCaptureBtn.addEventListener("click", () => {
  // Manual override: capture immediately regardless of the auto-capture stability check.
  captureGuide.stop();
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
  captureGuide.start();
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
      captureGuide.start();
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
  els.samplesSkeleton.classList.remove("hidden");
  try {
    const response = await apiFetch(`${API_BASE}/samples`);
    const samples = await response.json();
    renderSamples(samples);
  } catch (_err) {
    showError("Could not load sample images from the backend.");
  } finally {
    els.samplesSkeleton.classList.add("hidden");
  }
}

function renderSamples(samples) {
  els.samplesGallery.innerHTML = "";
  if (!samples || samples.length === 0) {
    els.samplesEmpty.classList.remove("hidden");
    els.samplesSyntheticNote.classList.add("hidden");
    return;
  }
  els.samplesEmpty.classList.add("hidden");
  els.samplesSyntheticNote.classList.toggle(
    "hidden",
    !samples.some((sample) => sample.synthetic)
  );

  samples.forEach((sample) => {
    const card = document.createElement("div");
    card.className = "sample-card";

    const img = document.createElement("img");
    img.src = `${API_BASE}/samples/${encodeURIComponent(sample.id)}/image`;
    img.alt = `Sample ${sample.label_hint}`;
    // Only the first row is above the fold; the rest can wait until scrolled to.
    img.loading = "lazy";
    // Decode off the main thread so a gallery of large JPEGs doesn't jank the
    // page while the user is already scrolling it.
    img.decoding = "async";

    const label = document.createElement("div");
    label.className = "sample-label";
    label.textContent = `Sample ${sample.label_hint}`;

    if (sample.synthetic) {
      // Labelled on the tile itself, not only in the section note - a user who
      // scrolls straight to the grid still has to see it.
      const tag = document.createElement("span");
      tag.className = "sample-tag";
      tag.textContent = "Demo";
      tag.title = "Procedurally generated illustration, not a real fingerprint";
      label.appendChild(tag);
      card.classList.add("sample-card--synthetic");
    }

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
    const response = await apiFetch(`${API_BASE}/samples/${encodeURIComponent(sampleId)}/predict`, {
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
    const response = await apiFetch(`${API_BASE}/predict`, { method: "POST", body: formData });
    if (!response.ok) {
      throw new Error(await parseErrorDetail(response));
    }
    renderResult(await response.json());
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
    setLoadingText("Running inference...");
  }
}

// ---------- Init ----------

checkHealth();

// Supports cross-page links like navbar's "Try Sample" (index.html#tab-samples).
if (window.location.hash === "#tab-samples") {
  activateTab("samples");
} else if (window.location.hash === "#tab-webcam") {
  activateTab("webcam");
}
