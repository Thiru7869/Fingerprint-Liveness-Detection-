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

// Countdown shown once the frame has been good long enough that firing is
// imminent. Gives the user a beat to stop moving rather than the capture
// happening without warning.
const COUNTDOWN_FROM = 3;

// Rendering is decoupled from analysis: analysis runs every 200ms (enough
// for the quality checks, cheap on CPU) while the overlay animates on
// requestAnimationFrame so the scan line is smooth rather than 5fps.
const SCAN_PERIOD_MS = 2600;

const prefersReducedMotion =
  typeof window !== "undefined" &&
  window.matchMedia &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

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
    this._rafId = null;
    this._previousGrayFrame = null;
    this._consecutiveGoodTicks = 0;
    this._lastMetrics = null;
    this._progress = 0;
    this._externalGuidance = null;
    this._wantsRunning = false;
    this._onVisibility = () => this._handleVisibilityChange();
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
    this._progress = 0;
    this.stop();
    this._wantsRunning = true;
    document.addEventListener("visibilitychange", this._onVisibility);
    if (document.visibilityState !== "hidden") {
      this._timer = setInterval(() => this._tick(), ANALYSIS_INTERVAL_MS);
    }
    this._startRenderLoop();
  }

  stop() {
    this._wantsRunning = false;
    document.removeEventListener("visibilitychange", this._onVisibility);
    if (this._timer) {
      clearInterval(this._timer);
      this._timer = null;
    }
    if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  /**
   * Redraw on every frame, independent of the 200ms analysis tick.
   *
   * Driving the overlay from the analysis timer would animate the scan line
   * at 5fps. Analysis stays at 200ms because running the quality checks per
   * frame is wasted CPU for no extra information.
   */
  _startRenderLoop() {
    const render = () => {
      this._drawOverlay(this._progress);
      this._rafId = requestAnimationFrame(render);
    };
    this._rafId = requestAnimationFrame(render);
  }

  /**
   * Suspend analysis while the tab is hidden.
   *
   * Found while debugging the render loop: browsers suspend
   * requestAnimationFrame in a background tab, but setInterval keeps firing.
   * So the overlay froze while the quality checks kept accumulating - and
   * auto-capture could fire, saving a frame, with the page not even visible.
   * Capturing someone's camera while they are looking at another tab is not
   * acceptable, so analysis now stops with the rendering.
   */
  _handleVisibilityChange() {
    if (document.visibilityState === "hidden") {
      if (this._timer) {
        clearInterval(this._timer);
        this._timer = null;
      }
      // Reset progress: a run of "good" ticks from before the tab was
      // hidden should not count toward a capture the user cannot see.
      this._consecutiveGoodTicks = 0;
      this._progress = 0;
    } else if (this._wantsRunning && !this._timer) {
      this._timer = setInterval(() => this._tick(), ANALYSIS_INTERVAL_MS);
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

  /**
   * One instruction at a time, always derived from a measured value.
   *
   * Every branch below is triggered by a number this class actually
   * computed from the frame - brightness, sharpness, inter-frame difference
   * or in-guide variance. Nothing here guesses at things the code cannot
   * see ("your finger is at the wrong angle"), because presenting a guess
   * as a detection is exactly the kind of invented feedback this project
   * avoids. Static tips that are not measured live in the onboarding list
   * instead, where they read as advice rather than observation.
   *
   * Ordered by what blocks capture first: a dark frame makes the sharpness
   * reading meaningless, so exposure is corrected before focus.
   */
  /**
   * Let a more specific guidance source override the instruction line.
   *
   * Hand tracking knows where the fingertip actually is; these image
   * statistics only know how the guide region looks. When both have
   * something to say, the landmark-based message is the more actionable
   * one, so it wins - and passing null hands the line back.
   */
  setExternalGuidance(text) {
    this._externalGuidance = text || null;
  }

  _updateInstructionText(checks, metrics) {
    const instruction = this._refs.instruction;
    if (!instruction) return;

    let message;
    if (this._externalGuidance) {
      message = this._externalGuidance;
    } else if (!checks.centered && metrics.variance < CONTENT_VARIANCE_MIN / 2) {
      // Almost no tonal variation inside the guide - nothing is in it.
      message = "Place your fingertip inside the guide";
    } else if (!checks.brightness) {
      message =
        metrics.brightness < BRIGHTNESS_MIN
          ? "Too dark — move to a brighter area"
          : "Too bright — reduce glare or move out of direct light";
    } else if (!checks.blur) {
      message = "Out of focus — move slightly further away and hold steady";
    } else if (!checks.stability) {
      message = "Hold still…";
    } else if (!checks.centered) {
      message = "Fill more of the guide with your fingertip";
    } else {
      message = "Looking good — keep still";
    }

    if (instruction.textContent !== message) {
      instruction.textContent = message;
    }
  }

  /**
   * Dim everything outside the capture guide.
   *
   * Does the same job as a viewfinder mask: the eye goes to the bright
   * region, so "put your fingertip in the oval" needs less explaining.
   */
  _drawVignette(ctx, canvas, rect) {
    ctx.save();
    ctx.fillStyle = "rgba(0,0,0,0.42)";
    ctx.beginPath();
    ctx.rect(0, 0, canvas.width, canvas.height);
    roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
    ctx.fill("evenodd");
    ctx.restore();
  }

  /** Rule-of-thirds alignment grid, inside the guide only. */
  _drawGrid(ctx, rect) {
    ctx.save();
    roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
    ctx.clip();
    ctx.strokeStyle = "rgba(255,255,255,0.16)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 3; i++) {
      const x = rect.x + (rect.w / 3) * i;
      ctx.beginPath();
      ctx.moveTo(x, rect.y);
      ctx.lineTo(x, rect.y + rect.h);
      ctx.stroke();
      const y = rect.y + (rect.h / 3) * i;
      ctx.beginPath();
      ctx.moveTo(rect.x, y);
      ctx.lineTo(rect.x + rect.w, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  /** Corner brackets marking the capture boundary. */
  _drawCorners(ctx, rect, color) {
    const len = Math.min(rect.w, rect.h) * 0.18;
    const pad = 6;
    const x1 = rect.x - pad;
    const y1 = rect.y - pad;
    const x2 = rect.x + rect.w + pad;
    const y2 = rect.y + rect.h + pad;

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";
    const corners = [
      [x1, y1 + len, x1, y1, x1 + len, y1],
      [x2 - len, y1, x2, y1, x2, y1 + len],
      [x2, y2 - len, x2, y2, x2 - len, y2],
      [x1 + len, y2, x1, y2, x1, y2 - len],
    ];
    corners.forEach(([ax, ay, bx, by, cx, cy]) => {
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.lineTo(cx, cy);
      ctx.stroke();
    });
    ctx.restore();
  }

  /** Scan line sweeping the guide, as a sensor-style "actively reading" cue. */
  _drawScanLine(ctx, rect, phase) {
    if (prefersReducedMotion) return;
    const y = rect.y + rect.h * phase;

    ctx.save();
    roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
    ctx.clip();

    const gradient = ctx.createLinearGradient(0, y - 26, 0, y + 26);
    gradient.addColorStop(0, "rgba(120,200,255,0)");
    gradient.addColorStop(0.5, "rgba(120,200,255,0.5)");
    gradient.addColorStop(1, "rgba(120,200,255,0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(rect.x, y - 26, rect.w, 52);

    ctx.strokeStyle = "rgba(160,215,255,0.85)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(rect.x, y);
    ctx.lineTo(rect.x + rect.w, y);
    ctx.stroke();
    ctx.restore();
  }

  /**
   * Focus and exposure meters.
   *
   * Both plot a measured value against the threshold that decides its check,
   * so the bar shows how far off the frame is - not merely pass/fail.
   */
  _drawMeters(ctx, canvas, metrics) {
    if (!metrics) return;
    const barW = 68;
    const barH = 4;
    const x = 12;
    let y = 14;

    const meters = [
      {
        label: "FOCUS",
        // Normalised against 2x the pass threshold so a comfortably sharp
        // frame sits near full rather than pinning instantly.
        fill: Math.max(0, Math.min(1, metrics.sharpness / (SHARPNESS_MIN * 2))),
        ok: metrics.sharpness >= SHARPNESS_MIN,
      },
      {
        label: "LIGHT",
        fill: Math.max(0, Math.min(1, metrics.brightness / 255)),
        ok: metrics.brightness >= BRIGHTNESS_MIN && metrics.brightness <= BRIGHTNESS_MAX,
      },
    ];

    ctx.save();
    ctx.font = "600 8px system-ui, sans-serif";
    ctx.textBaseline = "middle";
    meters.forEach((meter) => {
      ctx.fillStyle = "rgba(255,255,255,0.75)";
      ctx.fillText(meter.label, x, y + barH / 2);

      const bx = x + 32;
      ctx.fillStyle = "rgba(0,0,0,0.45)";
      ctx.fillRect(bx, y, barW, barH);
      ctx.fillStyle = meter.ok ? "#34d399" : "#f0a733";
      ctx.fillRect(bx, y, barW * meter.fill, barH);
      y += 14;
    });
    ctx.restore();
  }

  /** Countdown numeral once capture is imminent. */
  _drawCountdown(ctx, canvas, rect, progress) {
    if (progress <= 0.3 || progress >= 1) return;
    const remaining = Math.ceil((1 - progress) * COUNTDOWN_FROM);
    if (remaining < 1) return;

    ctx.save();
    ctx.font = "700 46px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.strokeStyle = "rgba(0,0,0,0.4)";
    ctx.lineWidth = 4;
    const cx = rect.x + rect.w / 2;
    const cy = rect.y + rect.h / 2;
    ctx.strokeText(String(remaining), cx, cy);
    ctx.fillText(String(remaining), cx, cy);
    ctx.restore();
  }

  _drawOverlay(progress) {
    const canvas = this._refs.overlay;
    if (!canvas.width || !canvas.height) {
      return;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const rect = getGuideRect(canvas.width, canvas.height);
    const color = guideColorForProgress(progress);
    const phase = prefersReducedMotion
      ? 0
      : ((Date.now() % SCAN_PERIOD_MS) / SCAN_PERIOD_MS);
    // Ping-pong so the line sweeps down and back rather than jumping.
    const sweep = phase < 0.5 ? phase * 2 : (1 - phase) * 2;

    this._drawVignette(ctx, canvas, rect);
    this._drawGrid(ctx, rect);
    this._drawScanLine(ctx, rect, sweep);

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
    ctx.stroke();

    // Progress traced around the guide, so the fill the user is waiting on
    // is on the thing they are already looking at.
    if (progress > 0) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 4;
      ctx.lineCap = "round";
      const perimeter = 2 * (rect.w + rect.h);
      ctx.setLineDash([perimeter * progress, perimeter]);
      roundRectPath(ctx, rect.x, rect.y, rect.w, rect.h, rect.w / 2);
      ctx.stroke();
      ctx.restore();
    }

    this._drawCorners(ctx, rect, color);
    this._drawMeters(ctx, canvas, this._lastMetrics);
    this._drawCountdown(ctx, canvas, rect, progress);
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
    this._progress = progress;
    this._lastMetrics = metrics;
    if (this._refs.progressFill) {
      this._refs.progressFill.style.width = progress * 100 + "%";
    }

    if (progress >= 1) {
      this.stop();
      this._onReady();
    }
  }
}

// No bundler in this project (plain <script> includes) - expose globally.
window.CaptureGuide = CaptureGuide;
