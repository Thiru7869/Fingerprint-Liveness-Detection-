"use strict";

/**
 * Reusable webcam capture guide: renders a centered guide overlay on a
 * <canvas>, runs lightweight per-frame quality heuristics (brightness,
 * blur, stability, framing) via pure Canvas2D pixel math - no external
 * CV/ML library - and calls a completion callback once all checks hold
 * steady for STABLE_DURATION_MS. Entirely separate from the PAD model
 * itself: this only gates *when* a frame looks capture-worthy. What
 * happens with that frame (predict-demo's /api/predict, or the /collect
 * pages' dataset-save endpoints) is the caller's job, not this module's.
 *
 * Used by the predict-demo webcam tab (app.js) and both /collect pages
 * (collect.js, collect-mobile.js) - one implementation instead of three
 * near-identical copies of the same ~150 lines. These are lightweight,
 * un-tuned heuristic defaults (no camera was available to calibrate
 * against during original development) - adjust if real-world testing
 * shows false triggers or a guide that never turns green.
 */

const ANALYSIS_SIZE = 96; // px, downsampled square region analyzed each tick
const ANALYSIS_INTERVAL_MS = 200;
const STABLE_DURATION_MS = 1500; // how long all checks must hold before onReady fires
const BRIGHTNESS_MIN = 50; // 0-255 grayscale mean
const BRIGHTNESS_MAX = 210;
const SHARPNESS_MIN = 4; // mean adjacent-pixel gradient; higher = more in-focus detail
const STABILITY_MAX_DIFF = 6; // mean abs pixel diff vs previous tick; lower = steadier
const CONTENT_VARIANCE_MIN = 15; // pixel variance inside the guide; low = likely empty background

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
  if (progress >= 1) return "#16a34a"; // green - about to fire onReady
  if (progress > 0.3) return "#d97706"; // amber - partially stable
  return "rgba(255,255,255,0.85)"; // neutral - waiting
}

/**
 * @param {Object} refs - DOM element references. Only `video` and `overlay` are required;
 *   the rest are optional and simply skipped if not provided.
 * @param {HTMLVideoElement} refs.video
 * @param {HTMLCanvasElement} refs.overlay - guide overlay canvas, resized to match the video's displayed size
 * @param {HTMLElement} [refs.instruction] - text element for guidance messages
 * @param {Object} [refs.checklist] - { brightness, blur, stability, centered } check-item elements
 * @param {HTMLElement} [refs.progressFill] - progress bar fill element
 * @param {Function} onReady - called with no arguments once all checks hold for STABLE_DURATION_MS
 */
class CaptureGuide {
  constructor(refs, onReady) {
    this._refs = refs;
    this._onReady = onReady;

    this._analysisCanvas = document.createElement("canvas");
    this._analysisCanvas.width = ANALYSIS_SIZE;
    this._analysisCanvas.height = ANALYSIS_SIZE;
    this._analysisCtx = this._analysisCanvas.getContext("2d", { willReadFrequently: true });

    this._timer = null;
    this._previousGrayFrame = null;
    this._consecutiveGoodTicks = 0;
  }

  /** Call after the video's dimensions are known (e.g. on 'loadedmetadata' or window resize). */
  resizeOverlay() {
    const canvas = this._refs.overlay;
    const video = this._refs.video;
    canvas.width = video.clientWidth || video.videoWidth || 480;
    canvas.height = video.clientHeight || video.videoHeight || 360;
  }

  start() {
    this._consecutiveGoodTicks = 0;
    this._previousGrayFrame = null;
    this.stop();
    this._timer = setInterval(() => this._tick(), ANALYSIS_INTERVAL_MS);
  }

  stop() {
    if (this._timer) {
      clearInterval(this._timer);
      this._timer = null;
    }
  }

  _analyzeFrame() {
    const video = this._refs.video;
    if (!video.videoWidth || !video.videoHeight) {
      return null;
    }
    const rect = getGuideRect(video.videoWidth, video.videoHeight);
    this._analysisCtx.drawImage(video, rect.x, rect.y, rect.w, rect.h, 0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE);
    const imageData = this._analysisCtx.getImageData(0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE);
    const gray = toGrayscale(imageData);

    const brightness = mean(gray);
    const sharpness = computeSharpness(gray, ANALYSIS_SIZE);
    const variance = computeVariance(gray, brightness);
    const stability = this._previousGrayFrame ? meanAbsDiff(gray, this._previousGrayFrame) : Infinity;
    this._previousGrayFrame = gray;

    return { brightness, sharpness, variance, stability };
  }

  _evaluateChecks(metrics) {
    return {
      brightness: metrics.brightness >= BRIGHTNESS_MIN && metrics.brightness <= BRIGHTNESS_MAX,
      blur: metrics.sharpness >= SHARPNESS_MIN,
      stability: metrics.stability <= STABILITY_MAX_DIFF,
      centered: metrics.variance >= CONTENT_VARIANCE_MIN,
    };
  }

  _updateChecklistUI(checks) {
    const checklist = this._refs.checklist;
    if (!checklist) return;
    if (checklist.brightness) checklist.brightness.classList.toggle("check-ok", checks.brightness);
    if (checklist.blur) checklist.blur.classList.toggle("check-ok", checks.blur);
    if (checklist.stability) checklist.stability.classList.toggle("check-ok", checks.stability);
    if (checklist.centered) checklist.centered.classList.toggle("check-ok", checks.centered);
  }

  _updateInstructionText(checks, metrics) {
    const instruction = this._refs.instruction;
    if (!instruction) return;
    if (!checks.brightness) {
      instruction.textContent =
        metrics.brightness < BRIGHTNESS_MIN ? "Move to a brighter area" : "Reduce glare or brightness";
    } else if (!checks.blur) {
      instruction.textContent = "Hold the camera steady and in focus";
    } else if (!checks.stability) {
      instruction.textContent = "Hold still…";
    } else if (!checks.centered) {
      instruction.textContent = "Place your finger inside the guide";
    } else {
      instruction.textContent = "Perfect — capturing…";
    }
  }

  _drawOverlay(progress) {
    const canvas = this._refs.overlay;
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

  _tick() {
    const metrics = this._analyzeFrame();
    if (!metrics) {
      return;
    }

    const checks = this._evaluateChecks(metrics);
    this._updateChecklistUI(checks);
    this._updateInstructionText(checks, metrics);

    const allGood = checks.brightness && checks.blur && checks.stability && checks.centered;
    this._consecutiveGoodTicks = allGood ? this._consecutiveGoodTicks + 1 : 0;

    const progress = Math.min(1, (this._consecutiveGoodTicks * ANALYSIS_INTERVAL_MS) / STABLE_DURATION_MS);
    if (this._refs.progressFill) {
      this._refs.progressFill.style.width = progress * 100 + "%";
    }
    this._drawOverlay(progress);

    if (progress >= 1) {
      this.stop();
      this._onReady();
    }
  }
}

// No bundler in this project (plain <script> includes) - expose globally.
window.CaptureGuide = CaptureGuide;
