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
  review: document.getElementById("mobile-review"),
  reviewImage: document.getElementById("mobile-review-image"),
  uploadBtn: document.getElementById("mobile-upload-btn"),
  retakeBtn: document.getElementById("mobile-retake-btn"),
  uploadProgress: document.getElementById("mobile-upload-progress"),
  uploadFill: document.getElementById("mobile-upload-fill"),
  uploadText: document.getElementById("mobile-upload-text"),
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
  () => captureForReview()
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

els.uploadBtn.addEventListener("click", () => uploadCapture());
els.retakeBtn.addEventListener("click", () => {
  discardPending();
  captureGuide.start();
});

els.captureBtn.addEventListener("click", () => {
  captureGuide.stop();
  captureForReview();
});

// The frame awaiting the user's decision. Held as a Blob so the upload
// sends exactly the bytes that were previewed.
let pendingBlob = null;
let pendingObjectUrl = null;

/**
 * Freeze the current frame and show it for review.
 *
 * Called by the auto-capture guide instead of uploading directly: the user
 * gets to reject a blurred or badly framed shot before it is committed.
 */
function captureForReview() {
  const canvas = els.canvas;
  canvas.width = els.video.videoWidth;
  canvas.height = els.video.videoHeight;
  const context = canvas.getContext("2d");
  context.drawImage(els.video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob((blob) => {
    if (!blob) {
      showError("Could not capture a frame from the camera.");
      captureGuide.start();
      return;
    }

    pendingBlob = blob;
    if (pendingObjectUrl) URL.revokeObjectURL(pendingObjectUrl);
    pendingObjectUrl = URL.createObjectURL(blob);

    els.reviewImage.src = pendingObjectUrl;
    els.review.classList.remove("hidden");
    els.captureBtn.classList.add("hidden");
    els.uploadBtn.classList.remove("hidden");
    els.retakeBtn.classList.remove("hidden");

    // Stop analysing while the user decides - the guide would otherwise keep
    // running against a preview the user is no longer pointing at anything.
    captureGuide.stop();
  }, "image/jpeg", 0.92);
}

function discardPending() {
  pendingBlob = null;
  if (pendingObjectUrl) {
    URL.revokeObjectURL(pendingObjectUrl);
    pendingObjectUrl = null;
  }
  els.review.classList.add("hidden");
  els.uploadBtn.classList.add("hidden");
  els.retakeBtn.classList.add("hidden");
  els.captureBtn.classList.remove("hidden");
  els.uploadProgress.classList.add("hidden");
  els.uploadFill.style.width = "0%";
}

function setUploadProgress(percent, message) {
  els.uploadProgress.classList.remove("hidden");
  els.uploadFill.style.width = percent + "%";
  els.uploadText.textContent = message;
}

/**
 * Upload the reviewed frame.
 *
 * XMLHttpRequest rather than fetch purely for upload progress events -
 * fetch still cannot report request-body progress, and on a phone
 * connection a multi-second upload with no feedback reads as a hang.
 */
function uploadCapture() {
  if (!pendingBlob) return;

  els.uploadBtn.disabled = true;
  els.retakeBtn.disabled = true;
  clearError();
  setUploadProgress(0, "Uploading\u2026");

  const formData = new FormData();
  formData.append("file", pendingBlob, "capture.jpg");

  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/collect/sessions/${encodeURIComponent(sessionId)}/upload`);
  xhr.withCredentials = true;

  xhr.upload.addEventListener("progress", (event) => {
    if (!event.lengthComputable) return;
    const percent = Math.round((event.loaded / event.total) * 100);
    setUploadProgress(percent, percent < 100 ? `Uploading\u2026 ${percent}%` : "Processing\u2026");
  });

  xhr.addEventListener("load", () => {
    els.uploadBtn.disabled = false;
    els.retakeBtn.disabled = false;

    if (xhr.status === 404 || xhr.status === 409) {
      showSection(els.invalidSection);
      return;
    }
    if (xhr.status < 200 || xhr.status >= 300) {
      let detail = `Upload failed with status ${xhr.status}`;
      try {
        detail = JSON.parse(xhr.responseText).detail || detail;
      } catch (_err) {
        /* keep the status-code message */
      }
      showError(detail);
      discardPending();
      captureGuide.start();
      return;
    }

    setUploadProgress(100, "Uploaded");
    discardPending();
    showSection(els.doneSection);
  });

  xhr.addEventListener("error", () => {
    els.uploadBtn.disabled = false;
    els.retakeBtn.disabled = false;
    showError("Network error while uploading. Check your connection and try again.");
  });

  xhr.send(formData);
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
