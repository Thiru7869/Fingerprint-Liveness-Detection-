"use strict";

const API_BASE = "/api/collect";
// 1.2s: fast enough that an upload from the phone appears essentially
// immediately on the desktop, slow enough not to hammer the endpoint
// while a QR code sits unscanned. Polling only runs while the phone
// panel is open and a session exists.
const STATUS_POLL_INTERVAL_MS = 1200;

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
  localHandOverlay: document.getElementById("local-hand-overlay"),
  handTrackingStatus: document.getElementById("hand-tracking-status"),
  historyCount: document.getElementById("history-count"),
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
  phoneIntro: document.getElementById("phone-intro"),
  generateQrBtn: document.getElementById("generate-qr-btn"),
  qrImage: document.getElementById("qr-image"),
  sessionStatus: document.getElementById("session-status"),
  phoneUnavailable: document.getElementById("phone-unavailable"),
  phonePreview: document.getElementById("phone-preview"),
  phonePreviewImage: document.getElementById("phone-preview-image"),
  phonePreviewCaption: document.getElementById("phone-preview-caption"),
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

  cameraOnboarding: document.getElementById("camera-onboarding"),
  cameraStatus: document.getElementById("camera-status"),
  cameraStatusText: document.getElementById("camera-status-text"),
  captureFlash: document.getElementById("capture-flash"),
  cameraPickerRow: document.getElementById("camera-picker-row"),
  cameraSelect: document.getElementById("camera-select"),
  cameraErrorTitle: document.getElementById("camera-error-title"),
  cameraErrorDetail: document.getElementById("camera-error-detail"),
  cameraRetryBtn: document.getElementById("camera-retry-btn"),
  cameraFallbackPhoneBtn: document.getElementById("camera-fallback-phone-btn"),
  localStopBtn: document.getElementById("local-stop-btn"),
  switchToPhoneLink: document.getElementById("switch-to-phone-link"),
  switchToDeviceLink: document.getElementById("switch-to-device-link"),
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

/**
 * Show how many images this history session holds.
 *
 * Surfacing the count before the cap is reached is what stops "your session
 * is full" from arriving as a surprise on the sixth capture.
 */
function updateHistoryCount(result) {
  if (!els.historyCount) return;
  els.historyCount.textContent = `${result.stored} of ${result.limit} images stored in history`;
  els.historyCount.classList.remove("hidden");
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
    // A new label means any in-flight phone session was for the old label -
    // drop it and make the user re-generate, rather than quietly minting a
    // fresh session they did not ask for.
    resetPhoneHandoff();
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
  }
  // Deliberately does NOT start a session. Showing the phone panel is not
  // consent to create a pairing session or render a QR code - the user has
  // to ask, via the Generate QR button. This also stops the no-camera
  // fallback path from silently creating server-side sessions nobody wanted.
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
  // The device camera is the default and stays the default. This only moves
  // the user when the device genuinely cannot capture - and even then it
  // shows the phone panel's explanation and button, not a QR code.
  const hasCamera = await deviceHasCamera();
  if (!hasCamera) {
    els.autoSwitchNote.classList.remove("hidden");
    switchWorkflow("phone", { keepAutoNote: true });
  }
}

// ---------- Local (this device's) capture ----------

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
  // The hand layer must match the guide layer exactly, or the landmarks
  // will be drawn at a different scale from the capture guide.
  const source = els.localOverlay;
  els.localHandOverlay.width = source.width;
  els.localHandOverlay.height = source.height;
}

/**
 * Reflect camera state in one persistent indicator.
 *
 * The button text alone can't do this job: once the camera is live the
 * button says "Capture Now", which tells you what you can do but not
 * whether the device is currently streaming. A recording indicator is also
 * the honest thing to show while a camera is on.
 */
function setCameraStatus(state, text) {
  els.cameraStatus.className = "camera-status camera-status--" + state;
  els.cameraStatusText.textContent = text;
}

/**
 * Brief flash over the stage when a frame is saved.
 *
 * A toast alone is easy to miss while you're looking at your fingertip in
 * the preview, and the capture is exactly the moment you're not looking at
 * the rest of the page. Respects prefers-reduced-motion via CSS.
 */
function flashCaptureSuccess() {
  els.captureFlash.classList.remove("capture-flash--active");
  // Force a reflow so re-adding the class restarts the animation when
  // captures happen back to back.
  void els.captureFlash.offsetWidth;
  els.captureFlash.classList.add("capture-flash--active");
}

/**
 * Human-readable guidance for each getUserMedia failure.
 *
 * The raw DOMException names mean nothing to a user, and the recovery
 * differs sharply per case - "allow the permission" is useless advice when
 * the real problem is another app holding the camera.
 */
/**
 * @param {{title: string, detail: string}} described - already-diagnosed reason
 */
function showCameraError(described) {
  setCameraStatus("error", "Camera unavailable");
  els.cameraErrorTitle.textContent = described.title;
  els.cameraErrorDetail.textContent = described.detail;
  els.cameraUnavailable.classList.remove("hidden");
  els.localStartBtn.classList.remove("hidden");
  els.localStartBtn.disabled = false;
  els.localStartBtn.textContent = "Capture Images";
}

function hideCameraError() {
  els.cameraUnavailable.classList.add("hidden");
}

/**
 * Populate the camera picker.
 *
 * Shown whenever more than one video input exists. This matters more on
 * desktop than it looks: a Windows laptop often exposes both the colour
 * webcam and a Windows Hello infrared sensor, and the IR one produces a
 * near-black frame. If the browser's default lands on the wrong one, the
 * picker is the escape hatch.
 */
async function refreshCameraList() {
  const cameras = await CameraKit.listCameras();

  if (cameras.length < 2) {
    els.cameraPickerRow.classList.add("hidden");
    return;
  }

  const previous = els.cameraSelect.value;
  els.cameraSelect.innerHTML = "";
  cameras.forEach((cam, index) => {
    const option = document.createElement("option");
    option.value = cam.deviceId;
    option.textContent = cam.label || "Camera " + (index + 1);
    els.cameraSelect.appendChild(option);
  });
  if (previous && cameras.some((c) => c.deviceId === previous)) {
    els.cameraSelect.value = previous;
  }
  els.cameraPickerRow.classList.remove("hidden");
}

function stopLocalStream() {
  CameraKit.stopStream(localStream, els.localVideo);
  localStream = null;
  captureGuide.stop();
  if (window.HandGuide) HandGuide.stop();
}

/**
 * Request the camera and start previewing immediately.
 *
 * One click from "Capture Images" to a live preview, with no intermediate
 * device-selection step - that is what makes this feel like Meet or Zoom
 * rather than a setup wizard.
 */
async function startLocalCamera(deviceId) {
  // Diagnose before touching getUserMedia, so an insecure origin or an
  // unsupported browser is reported as itself rather than as "no camera".
  const blocked = CameraKit.diagnoseCameraSupport();
  if (blocked) {
    showCameraError(blocked);
    return false;
  }

  hideCameraError();
  els.localStartBtn.disabled = true;
  els.localStartBtn.textContent = "Starting camera...";
  setCameraStatus("starting", "Requesting camera access...");

  stopLocalStream();

  const result = await CameraKit.openCamera(deviceId);
  if (!result.ok) {
    showCameraError(result.reason);
    return false;
  }
  localStream = result.stream;

  els.localVideo.srcObject = localStream;
  try {
    await els.localVideo.play();
  } catch (_err) {
    // Some browsers resolve autoplay of a muted stream without settling the
    // promise. The stream is attached either way; readiness is checked below.
  }

  // play() resolving does not mean the frame has dimensions yet. Everything
  // that measures pixels - the quality analyser, the overlay, hand tracking
  // - reads zero until this settles, which looks like a frozen preview.
  const ready = await CameraKit.waitForVideoReady(els.localVideo);

  els.localPlaceholder.classList.add("hidden");
  els.cameraOnboarding.classList.add("hidden");
  setCameraStatus("live", result.usedFallback ? "Camera active (default device)" : "Camera active");
  resizeLocalOverlay();
  els.localStartBtn.classList.add("hidden");
  els.localStartBtn.disabled = false;
  els.localCaptureBtn.classList.remove("hidden");
  els.localStopBtn.classList.remove("hidden");
  els.localInstruction.classList.remove("hidden");
  els.localChecklist.classList.remove("hidden");
  els.localProgress.classList.remove("hidden");
  updateCountDisplays();

  if (result.usedFallback) {
    showToast("That camera was unavailable - using the default instead");
  }
  if (!ready) {
    // Honest rather than silent: the stream is live but never produced a
    // sized frame, which usually means a virtual/IR device.
    els.localInstruction.textContent =
      "Camera opened but is not producing video. Try another camera from the dropdown.";
  }

  // Re-enumerate now that permission is granted: this is the pass that
  // turns "Camera 1" into the real device name.
  await refreshCameraList();

  captureGuide.start();
  startHandTracking();
  return true;
}

/**
 * Bring up fingertip tracking, and say plainly when it is not available.
 *
 * Capture never waits on this: the quality checks and auto-capture run
 * regardless, so a machine that cannot load the model is slower to aim but
 * not blocked.
 */
async function startHandTracking() {
  if (!window.HandGuide) return;

  els.handTrackingStatus.classList.remove("hidden");
  els.handTrackingStatus.textContent = "Loading fingertip tracking\u2026";
  els.handTrackingStatus.className = "hand-tracking-status hand-tracking-status--loading";

  const ok = await HandGuide.start(els.localVideo, els.localHandOverlay, onHandGuidance);

  if (!ok) {
    // Named honestly rather than left as a dead loading message.
    els.handTrackingStatus.className = "hand-tracking-status hand-tracking-status--off";
    els.handTrackingStatus.textContent =
      "Fingertip tracking unavailable \u2014 " +
      (HandGuide.reason || "unknown reason") +
      " Quality checks are still running.";
    return;
  }

  els.handTrackingStatus.className = "hand-tracking-status hand-tracking-status--on";
  els.handTrackingStatus.textContent = "Fingertip tracking active";
}

/**
 * Hand guidance takes priority over the image-statistics guidance.
 *
 * Both are measured, but landmark position is the more specific and more
 * actionable of the two: "move your finger up" beats "low variance in the
 * guide region". Once the fingertip is correctly placed, the quality
 * message (focus, lighting) is the useful one again, so control passes
 * back.
 */
function onHandGuidance(guidance) {
  if (!guidance) return;
  captureGuide.setExternalGuidance(guidance.key === "ok" ? null : guidance.text);
}

els.localStartBtn.addEventListener("click", () => startLocalCamera(els.cameraSelect.value || null));
els.cameraRetryBtn.addEventListener("click", () => startLocalCamera(els.cameraSelect.value || null));

els.cameraSelect.addEventListener("change", () => {
  if (localStream) startLocalCamera(els.cameraSelect.value);
});

els.localStopBtn.addEventListener("click", () => {
  stopLocalStream();
  els.localVideo.srcObject = null;
  els.localPlaceholder.classList.remove("hidden");
  els.localStopBtn.classList.add("hidden");
  els.localCaptureBtn.classList.add("hidden");
  els.localInstruction.classList.add("hidden");
  els.localChecklist.classList.add("hidden");
  els.localProgress.classList.add("hidden");
  els.localStartBtn.classList.remove("hidden");
  els.localStartBtn.textContent = "Capture Images";
  els.cameraOnboarding.classList.remove("hidden");
  els.handTrackingStatus.classList.add("hidden");
  const handCtx = els.localHandOverlay.getContext("2d");
  handCtx.clearRect(0, 0, els.localHandOverlay.width, els.localHandOverlay.height);
  setCameraStatus("idle", "Camera off");
});

els.generateQrBtn.addEventListener("click", () => startPhoneSession());
els.switchToPhoneLink.addEventListener("click", () => switchWorkflow("phone"));
els.cameraFallbackPhoneBtn.addEventListener("click", () => switchWorkflow("phone"));
els.switchToDeviceLink.addEventListener("click", () => switchWorkflow("device"));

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
      flashCaptureSuccess();
      showToast(`Saved ${body.filename}`);
      refreshProgress();

      // Mirror into the signed-in user's history. Best-effort: a signed-out
      // user or an unconfigured database stores nothing and says nothing,
      // because the capture itself already succeeded.
      if (window.HistoryClient) {
        const dataUrl = canvas.toDataURL("image/jpeg", 0.85);
        const result = await HistoryClient.storeCaptureInHistory(dataUrl, null, "desktop_webcam");
        if (result.saved) {
          updateHistoryCount(result);
        } else if (result.full) {
          showToast(
            `History session is full (${result.limit} of ${result.limit}). Starting a new one.`
          );
          HistoryClient.resetHistorySession();
        }
      }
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
  els.phoneIntro.classList.remove("hidden");
  els.phoneUnavailable.classList.add("hidden");
  els.phonePreview.classList.add("hidden");
  els.sessionStatus.textContent = "Waiting for your phone…";
  els.sessionStatus.classList.remove("session-status--captured");
}

/**
 * Say why pairing cannot run, and what would make it work.
 *
 * The constraint is not arbitrary and users deserve the actual rule: a
 * phone browser will not open its camera unless the page is on a secure
 * origin. Localhost is exempt, which is why desktop capture works in local
 * development - but the phone reaches this server over the network, where
 * that exemption does not apply. So a plain http:// LAN address cannot
 * work no matter how the pairing is implemented, and pretending otherwise
 * would produce a QR code that leads to a dead camera.
 */
function showPairingUnavailable(detail) {
  els.phoneUnavailable.innerHTML = "";

  const title = document.createElement("strong");
  title.textContent = "Phone pairing is not available on this deployment.";

  const why = document.createElement("p");
  why.textContent = detail;

  const rule = document.createElement("p");
  rule.className = "hint";
  rule.textContent =
    "Phone cameras only work on pages served over HTTPS. A plain http:// address on your " +
    "local network cannot open the camera, so pairing needs this server published over " +
    "HTTPS (set PUBLIC_BASE_URL, or deploy it). Desktop capture on this page is unaffected.";

  els.phoneUnavailable.append(title, why, rule);
  els.phoneUnavailable.classList.remove("hidden");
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
      showPairingUnavailable(detail);
      return;
    }
    const body = await response.json();
    currentSessionId = body.session_id;
    els.qrImage.src = body.qr_data_uri;
    els.qrArea.classList.remove("hidden");
    els.phoneIntro.classList.add("hidden");
    els.sessionStatus.textContent = "Waiting for your phone to scan the code…";
    els.sessionStatus.classList.remove("session-status--captured");
    els.sessionStatus.classList.add("session-status--waiting");
    startStatusPolling();
  } catch (err) {
    showError(err.message);
  } finally {
    hideLoading();
  }
}

function startStatusPolling() {
  stopStatusPolling();
  // Fire once straight away: a phone that uploads before the first interval
  // elapses would otherwise appear to hang for a second.
  pollSessionStatus();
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
      els.sessionStatus.textContent = `Received ${body.filename} from your phone.`;
      els.sessionStatus.classList.remove("session-status--waiting");
      els.sessionStatus.classList.add("session-status--captured");

      // Show what actually arrived. A filename only tells you something was
      // received; the preview tells you whether it was the right thing, which
      // matters when the capture happened on a device you were not looking at.
      if (body.image_url) {
        els.phonePreviewImage.src = body.image_url + "?t=" + Date.now();
        els.phonePreviewCaption.textContent = `${body.filename} — saved to the staging folder`;
        els.phonePreview.classList.remove("hidden");
      }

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
refreshCameraList();
refreshProgress();
initDeviceInfo();
