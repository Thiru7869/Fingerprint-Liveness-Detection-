"use strict";

const API_BASE = "/api/collect";
const STATUS_POLL_INTERVAL_MS = 2000;

const els = {
  labelInputs: Array.from(document.querySelectorAll('#label-picker input[name="label"]')),

  workflowTabDevice: document.getElementById("workflow-tab-device"),
  workflowTabPhone: document.getElementById("workflow-tab-phone"),
  workflowPanelDevice: document.getElementById("workflow-panel-device"),
  workflowPanelPhone: document.getElementById("workflow-panel-phone"),
  autoSwitchNote: document.getElementById("auto-switch-note"),

  cameraUnavailable: document.getElementById("camera-unavailable"),
  localCaptureArea: document.getElementById("local-capture-area"),
  localVideo: document.getElementById("local-video"),
  localPlaceholder: document.getElementById("local-placeholder"),
  localOverlay: document.getElementById("local-overlay"),
  localCanvas: document.getElementById("local-canvas"),
  localInstruction: document.getElementById("local-instruction"),
  localChecklist: document.getElementById("local-checklist"),
  localCheckBrightness: document.getElementById("local-check-brightness"),
  localCheckBlur: document.getElementById("local-check-blur"),
  localCheckStability: document.getElementById("local-check-stability"),
  localCheckCentered: document.getElementById("local-check-centered"),
  localProgress: document.getElementById("local-progress"),
  localProgressFill: document.getElementById("local-progress-fill"),
  localStartBtn: document.getElementById("local-start-btn"),
  localCaptureBtn: document.getElementById("local-capture-btn"),
  localCount: document.getElementById("local-count"),

  qrArea: document.getElementById("qr-area"),
  qrImage: document.getElementById("qr-image"),
  sessionStatus: document.getElementById("session-status"),
  phoneUnavailable: document.getElementById("phone-unavailable"),
  phoneCount: document.getElementById("phone-count"),

  loadingIndicator: document.getElementById("loading-indicator"),
  errorBanner: document.getElementById("error-banner"),
  toastContainer: document.getElementById("toast-container"),

  progressSkeleton: document.getElementById("progress-skeleton"),
  progressStats: document.getElementById("progress-stats"),
  progressLiveCount: document.getElementById("progress-live-count"),
  progressLiveFill: document.getElementById("progress-live-fill"),
  progressPrintCount: document.getElementById("progress-print-count"),
  progressPrintFill: document.getElementById("progress-print-fill"),
  progressScreenCount: document.getElementById("progress-screen-count"),
  progressScreenFill: document.getElementById("progress-screen-fill"),

  deviceCameraApi: document.getElementById("device-info-camera-api"),
  deviceCameraCount: document.getElementById("device-info-camera-count"),
  deviceType: document.getElementById("device-info-device-type"),
  deviceResolution: document.getElementById("device-info-resolution"),

  shortcutsBtn: document.getElementById("shortcuts-btn"),
  shortcutsCloseBtn: document.getElementById("shortcuts-close-btn"),
  shortcutsDialog: document.getElementById("shortcuts-dialog"),
};

let selectedLabel = "live";
let localStream = null;
let capturedCount = 0;
let currentSessionId = null;
let statusPollTimer = null;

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

async function parseErrorDetail(response) {
  try {
    const body = await response.json();
    return body.detail || `Request failed with status ${response.status}`;
  } catch (_err) {
    return `Request failed with status ${response.status}`;
  }
}

function updateCountDisplays() {
  const text = `${capturedCount} saved this session`;
  els.localCount.textContent = text;
  els.localCount.classList.remove("hidden");
  els.phoneCount.textContent = text;
  els.phoneCount.classList.remove("hidden");
}

// ---------- Label picker ----------

els.labelInputs.forEach((input) => {
  input.addEventListener("change", () => {
    if (!input.checked) return;
    selectedLabel = input.value;
    els.labelInputs.forEach((otherInput) => {
      otherInput.closest(".label-option").classList.toggle("selected", otherInput.value === selectedLabel);
    });
    // A new label means any in-flight phone session was for the old label - drop it.
    resetPhoneHandoff();
    if (isPhoneWorkflowActive()) {
      startPhoneSession();
    }
  });
});

// ---------- Workflow toggle (This Device <-> Capture with Phone) ----------

function isPhoneWorkflowActive() {
  return els.workflowTabPhone.classList.contains("active");
}

function switchWorkflow(target, options = {}) {
  const deviceActive = target === "device";
  els.workflowTabDevice.classList.toggle("active", deviceActive);
  els.workflowTabDevice.setAttribute("aria-selected", String(deviceActive));
  els.workflowTabPhone.classList.toggle("active", !deviceActive);
  els.workflowTabPhone.setAttribute("aria-selected", String(!deviceActive));
  els.workflowPanelDevice.classList.toggle("active", deviceActive);
  els.workflowPanelPhone.classList.toggle("active", !deviceActive);

  if (!options.keepAutoNote) {
    els.autoSwitchNote.classList.add("hidden");
  }

  if (deviceActive) {
    stopStatusPolling();
  } else if (!currentSessionId) {
    startPhoneSession();
  }
}

els.workflowTabDevice.addEventListener("click", () => switchWorkflow("device"));
els.workflowTabPhone.addEventListener("click", () => switchWorkflow("phone"));

// ---------- Proactive camera detection (before requesting permission) ----------

async function deviceHasCamera() {
  if (!(navigator.mediaDevices && navigator.mediaDevices.enumerateDevices)) {
    return true; // can't tell in advance - let the Enable Camera attempt decide
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.some((device) => device.kind === "videoinput");
  } catch (_err) {
    return true; // enumeration itself failing isn't proof there's no camera
  }
}

async function detectCameraAndChooseDefaultWorkflow() {
  const hasCamera = await deviceHasCamera();
  if (!hasCamera) {
    els.autoSwitchNote.classList.remove("hidden");
    switchWorkflow("phone", { keepAutoNote: true });
  }
}

// ---------- Local (this device's) capture ----------

function localCameraIsSupported() {
  return !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
}

const captureGuide = new CaptureGuide(
  {
    video: els.localVideo,
    overlay: els.localOverlay,
    instruction: els.localInstruction,
    checklist: {
      brightness: els.localCheckBrightness,
      blur: els.localCheckBlur,
      stability: els.localCheckStability,
      centered: els.localCheckCentered,
    },
    progressFill: els.localProgressFill,
  },
  () => captureLocal()
);

function resizeLocalOverlay() {
  captureGuide.resizeOverlay();
}

els.localStartBtn.addEventListener("click", async () => {
  if (!localCameraIsSupported()) {
    showCameraUnavailable();
    return;
  }
  try {
    localStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: { ideal: "environment" } },
    });
  } catch (err) {
    showError("Camera access was denied or unavailable: " + err.message);
    showCameraUnavailable();
    return;
  }

  els.localVideo.srcObject = localStream;
  try {
    await els.localVideo.play();
  } catch (_err) {
    // Some browsers autoplay muted video without an explicit play() call succeeding as a promise; ignore.
  }

  els.localPlaceholder.classList.add("hidden");
  resizeLocalOverlay();
  els.localStartBtn.classList.add("hidden");
  els.localCaptureBtn.classList.remove("hidden");
  els.localInstruction.classList.remove("hidden");
  els.localChecklist.classList.remove("hidden");
  els.localProgress.classList.remove("hidden");
  updateCountDisplays();

  captureGuide.start();
});

window.addEventListener("resize", () => {
  if (localStream) {
    resizeLocalOverlay();
  }
});
els.localVideo.addEventListener("loadedmetadata", resizeLocalOverlay);

els.localCaptureBtn.addEventListener("click", () => {
  captureGuide.stop();
  captureLocal();
});

function showCameraUnavailable() {
  els.cameraUnavailable.classList.remove("hidden");
  els.localCaptureArea.classList.add("hidden");
  els.localStartBtn.classList.add("hidden");
  els.localCaptureBtn.classList.add("hidden");
}

async function captureLocal() {
  const video = els.localVideo;
  const canvas = els.localCanvas;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext("2d");
  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    if (!blob) {
      showError("Could not capture a frame from the camera.");
      captureGuide.start();
      return;
    }

    showLoading();
    try {
      const formData = new FormData();
      formData.append("label", selectedLabel);
      formData.append("file", blob, "capture.jpg");
      const response = await apiFetch(`${API_BASE}/local`, { method: "POST", body: formData });
      if (!response.ok) {
        throw new Error(await parseErrorDetail(response));
      }
      const body = await response.json();
      capturedCount += 1;
      updateCountDisplays();
      showToast(`Saved ${body.filename}`);
      refreshProgress();
    } catch (err) {
      showError(err.message);
    } finally {
      hideLoading();
    }

    // Keep going - dataset collection wants many captures in a row, unlike
    // a single-shot-then-result flow.
    captureGuide.start();
  }, "image/jpeg");
}

// ---------- Phone handoff (QR pairing) ----------

function resetPhoneHandoff() {
  stopStatusPolling();
  currentSessionId = null;
  els.qrArea.classList.add("hidden");
  els.phoneUnavailable.classList.add("hidden");
  els.sessionStatus.textContent = "Waiting for your phone…";
  els.sessionStatus.classList.remove("session-status--captured");
}

async function startPhoneSession() {
  resetPhoneHandoff();
  showLoading();
  try {
    const response = await apiFetch(`${API_BASE}/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label: selectedLabel }),
    });
    if (!response.ok) {
      const detail = await parseErrorDetail(response);
      els.phoneUnavailable.textContent = detail;
      els.phoneUnavailable.classList.remove("hidden");
      return;
    }
    const body = await response.json();
    currentSessionId = body.session_id;
    els.qrImage.src = body.qr_data_uri;
    els.qrArea.classList.remove("hidden");
    startStatusPolling();
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
  }
}

function startStatusPolling() {
  stopStatusPolling();
  statusPollTimer = setInterval(pollSessionStatus, STATUS_POLL_INTERVAL_MS);
}

function stopStatusPolling() {
  if (statusPollTimer) {
    clearInterval(statusPollTimer);
    statusPollTimer = null;
  }
}

async function pollSessionStatus() {
  if (!currentSessionId) return;
  try {
    const response = await apiFetch(`${API_BASE}/sessions/${encodeURIComponent(currentSessionId)}/status`);
    if (response.status === 404) {
      stopStatusPolling();
      els.sessionStatus.textContent = "This code has expired. A new one will be generated.";
      currentSessionId = null;
      setTimeout(() => {
        if (isPhoneWorkflowActive()) startPhoneSession();
      }, 1500);
      return;
    }
    if (!response.ok) {
      return; // transient error - just try again next tick
    }
    const body = await response.json();
    if (body.status === "captured") {
      stopStatusPolling();
      capturedCount += 1;
      updateCountDisplays();
      els.sessionStatus.textContent = `Received ${body.filename} from your phone!`;
      els.sessionStatus.classList.add("session-status--captured");
      showToast(`Saved ${body.filename} from phone`);
      refreshProgress();
      // Ready for the next shot - a fresh session keeps the same QR-scan-once flow going.
      currentSessionId = null;
      setTimeout(() => {
        if (isPhoneWorkflowActive()) startPhoneSession();
      }, 1500);
    }
  } catch (_err) {
    // Network hiccup - next poll tick will retry.
  }
}

// ---------- Dataset progress ----------

function setProgressBar(countEl, fillEl, count, target) {
  countEl.textContent = `${count} / ${target}`;
  const pct = target > 0 ? Math.min(100, (count / target) * 100) : 0;
  fillEl.style.width = `${pct}%`;
}

async function refreshProgress() {
  try {
    const response = await apiFetch(`${API_BASE}/progress`);
    if (!response.ok) return;
    const body = await response.json();
    setProgressBar(els.progressLiveCount, els.progressLiveFill, body.live, body.live_target);
    setProgressBar(els.progressPrintCount, els.progressPrintFill, body.spoof_print, body.spoof_print_target);
    setProgressBar(els.progressScreenCount, els.progressScreenFill, body.spoof_screen, body.spoof_screen_target);
    els.progressSkeleton.classList.add("hidden");
    els.progressStats.classList.remove("hidden");
  } catch (_err) {
    // Leave the skeleton showing - a retry isn't essential for this bonus feature.
  }
}

// ---------- Device compatibility indicator ----------

function detectDeviceType() {
  const isTouchPrimary = navigator.maxTouchPoints > 0 && /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent);
  if (/iPad|Tablet/i.test(navigator.userAgent) || (isTouchPrimary && Math.min(screen.width, screen.height) > 500)) {
    return "Tablet";
  }
  return isTouchPrimary ? "Mobile" : "Desktop / Laptop";
}

async function initDeviceInfo() {
  const supportsGetUserMedia = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
  els.deviceCameraApi.textContent = supportsGetUserMedia ? "Supported" : "Not supported";

  els.deviceType.textContent = detectDeviceType();
  els.deviceResolution.textContent = `${screen.width} × ${screen.height}`;

  if (!(navigator.mediaDevices && navigator.mediaDevices.enumerateDevices)) {
    els.deviceCameraCount.textContent = "Unknown";
    return;
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cameraCount = devices.filter((device) => device.kind === "videoinput").length;
    els.deviceCameraCount.textContent = cameraCount > 0 ? String(cameraCount) : "None detected";
  } catch (_err) {
    els.deviceCameraCount.textContent = "Unknown";
  }
}

// ---------- Keyboard shortcuts dialog ----------

function openShortcutsDialog() {
  els.shortcutsDialog.classList.remove("hidden");
  els.shortcutsCloseBtn.focus();
}

function closeShortcutsDialog() {
  els.shortcutsDialog.classList.add("hidden");
  els.shortcutsBtn.focus();
}

els.shortcutsBtn.addEventListener("click", openShortcutsDialog);
els.shortcutsCloseBtn.addEventListener("click", closeShortcutsDialog);
els.shortcutsDialog.addEventListener("click", (event) => {
  if (event.target === els.shortcutsDialog) closeShortcutsDialog();
});

function isTypingInField(target) {
  return target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA");
}

document.addEventListener("keydown", (event) => {
  if (isTypingInField(event.target)) return;

  if (event.key === "Escape" && !els.shortcutsDialog.classList.contains("hidden")) {
    closeShortcutsDialog();
    return;
  }
  if (event.key === "?") {
    openShortcutsDialog();
    return;
  }
  if (["1", "2", "3"].includes(event.key)) {
    const index = Number(event.key) - 1;
    const input = els.labelInputs[index];
    if (input) {
      input.checked = true;
      input.dispatchEvent(new Event("change"));
    }
    return;
  }
  if ((event.key === " " || event.key.toLowerCase() === "c") && isPhoneWorkflowActive() === false) {
    if (!els.localCaptureBtn.classList.contains("hidden")) {
      event.preventDefault();
      els.localCaptureBtn.click();
    }
  }
});

// ---------- Init ----------

detectCameraAndChooseDefaultWorkflow();
refreshProgress();
initDeviceInfo();
