"use strict";

const LABEL_TEXT = {
  live: "Live finger",
  spoof_print: "Spoof — printed photo",
  spoof_screen: "Spoof — screen replay",
};

const els = {
  loadingSection: document.getElementById("mobile-loading"),
  invalidSection: document.getElementById("mobile-invalid"),
  captureSection: document.getElementById("mobile-capture-area"),
  doneSection: document.getElementById("mobile-done"),
  labelHeading: document.getElementById("mobile-label-heading"),

  cameraUnavailable: document.getElementById("mobile-camera-unavailable"),
  video: document.getElementById("mobile-video"),
  placeholder: document.getElementById("mobile-placeholder"),
  overlay: document.getElementById("mobile-overlay"),
  canvas: document.getElementById("mobile-canvas"),
  instruction: document.getElementById("mobile-instruction"),
  checklist: document.getElementById("mobile-checklist"),
  checkBrightness: document.getElementById("mobile-check-brightness"),
  checkBlur: document.getElementById("mobile-check-blur"),
  checkStability: document.getElementById("mobile-check-stability"),
  checkCentered: document.getElementById("mobile-check-centered"),
  progress: document.getElementById("mobile-progress"),
  progressFill: document.getElementById("mobile-progress-fill"),
  startBtn: document.getElementById("mobile-start-btn"),
  captureBtn: document.getElementById("mobile-capture-btn"),

  loadingIndicator: document.getElementById("loading-indicator"),
  errorBanner: document.getElementById("error-banner"),
};

const sessionId = new URLSearchParams(window.location.search).get("session");

function showSection(section) {
  [els.loadingSection, els.invalidSection, els.captureSection, els.doneSection].forEach((s) =>
    s.classList.toggle("active", s === section)
  );
  [els.loadingSection, els.invalidSection, els.captureSection, els.doneSection].forEach((s) =>
    s.classList.toggle("hidden", s !== section)
  );
}

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.classList.remove("hidden");
}

function clearError() {
  els.errorBanner.classList.add("hidden");
  els.errorBanner.textContent = "";
}

async function parseErrorDetail(response) {
  try {
    const body = await response.json();
    return body.detail || `Request failed with status ${response.status}`;
  } catch (_err) {
    return `Request failed with status ${response.status}`;
  }
}

const captureGuide = new CaptureGuide(
  {
    video: els.video,
    overlay: els.overlay,
    instruction: els.instruction,
    checklist: {
      brightness: els.checkBrightness,
      blur: els.checkBlur,
      stability: els.checkStability,
      centered: els.checkCentered,
    },
    progressFill: els.progressFill,
  },
  () => uploadCapture()
);

function resizeOverlay() {
  captureGuide.resizeOverlay();
}

els.startBtn.addEventListener("click", async () => {
  if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) {
    els.cameraUnavailable.classList.remove("hidden");
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } },
    });
  } catch (err) {
    showError("Camera access was denied or unavailable: " + err.message);
    els.cameraUnavailable.classList.remove("hidden");
    return;
  }

  els.video.srcObject = stream;
  try {
    await els.video.play();
  } catch (_err) {
    // Some browsers autoplay muted video without an explicit play() call succeeding as a promise; ignore.
  }

  els.placeholder.classList.add("hidden");
  resizeOverlay();
  els.startBtn.classList.add("hidden");
  els.captureBtn.classList.remove("hidden");
  els.instruction.classList.remove("hidden");
  els.checklist.classList.remove("hidden");
  els.progress.classList.remove("hidden");

  captureGuide.start();
});

window.addEventListener("resize", resizeOverlay);
els.video.addEventListener("loadedmetadata", resizeOverlay);

els.captureBtn.addEventListener("click", () => {
  captureGuide.stop();
  uploadCapture();
});

function uploadCapture() {
  const canvas = els.canvas;
  canvas.width = els.video.videoWidth;
  canvas.height = els.video.videoHeight;
  const context = canvas.getContext("2d");
  context.drawImage(els.video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    if (!blob) {
      showError("Could not capture a frame from the camera.");
      captureGuide.start();
      return;
    }

    els.loadingIndicator.classList.remove("hidden");
    clearError();
    try {
      const formData = new FormData();
      formData.append("file", blob, "capture.jpg");
      const response = await apiFetch(`/api/collect/sessions/${encodeURIComponent(sessionId)}/upload`, {
        method: "POST",
        body: formData,
      });
      if (response.status === 404 || response.status === 409) {
        showSection(els.invalidSection);
        return;
      }
      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }
      showSection(els.doneSection);
    } catch (err) {
      showError(err.message);
      captureGuide.start();
    } finally {
      els.loadingIndicator.classList.add("hidden");
    }
  }, "image/jpeg");
}

// ---------- Init: validate the session before ever requesting camera access ----------

async function init() {
  if (!sessionId) {
    showSection(els.invalidSection);
    return;
  }

  try {
    const response = await apiFetch(`/api/collect/sessions/${encodeURIComponent(sessionId)}/status`);
    if (!response.ok) {
      showSection(els.invalidSection);
      return;
    }
    const body = await response.json();
    if (body.status === "captured") {
      showSection(els.invalidSection);
      return;
    }
    els.labelHeading.textContent = `Capture: ${LABEL_TEXT[body.label] || body.label}`;
    showSection(els.captureSection);
  } catch (_err) {
    showSection(els.invalidSection);
  }
}

init();
