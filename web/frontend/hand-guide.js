"use strict";

/**
 * Real fingertip tracking with MediaPipe Hand Landmarker.
 *
 * Replaces guidance that only ever described image statistics. The quality
 * checks (focus, exposure, stability) still run and still matter, but they
 * cannot tell a fingertip from a wall - so "centre your finger" was advice,
 * not an observation. This module actually locates the hand.
 *
 * What is measured, and therefore what may be said:
 *
 *   - 21 landmarks per hand, from the model. The index fingertip is
 *     landmark 8; its MCP knuckle is landmark 5.
 *   - Fingertip position in normalised frame coordinates -> "move left",
 *     "move up", "centre it".
 *   - Apparent finger size, as the tip-to-knuckle distance -> "too far",
 *     "too close". Distance in real units is NOT recoverable from a single
 *     uncalibrated camera, so this is deliberately phrased as apparent size
 *     and never as centimetres.
 *   - Frame-to-frame tip movement -> "hold still".
 *
 * What is NOT claimed: nothing about which finger, whose hand, or whether
 * the skin is real. The landmarker finds hands; it says nothing about
 * liveness. That is the PAD model's job and it runs server-side on the
 * captured frame.
 *
 * Degradation is deliberate and total: if the assets are missing, WASM is
 * unavailable, or initialisation fails for any reason, tracking silently
 * turns itself off and the existing quality-only guidance carries on. Hand
 * tracking is an assist, never a gate on capture.
 */

const HAND_ASSETS = "/vendor/mediapipe";  // served by the static mount at web/frontend/

// Landmark indices from the MediaPipe hand model.
const TIP_INDEX = 8; // index fingertip
const MCP_INDEX = 5; // index knuckle

// Fractions of the frame's shorter edge. Below MIN the finger is too small
// to resolve ridge detail; above MAX it is usually clipping the frame.
const APPARENT_SIZE_MIN = 0.16;
const APPARENT_SIZE_MAX = 0.42;

// Normalised distance from frame centre before we ask the user to re-centre.
const CENTRE_TOLERANCE = 0.16;

// Normalised per-frame tip movement above which the hand is judged moving.
const MOTION_TOLERANCE = 0.02;

// A detection older than this is stale: the hand has left the frame.
const DETECTION_TIMEOUT_MS = 400;

const state = {
  landmarker: null,
  status: "idle", // idle | loading | ready | unavailable
  reason: null,
  running: false,
  rafId: null,
  video: null,
  overlay: null,
  lastResult: null,
  lastSeenAt: 0,
  lastTip: null,
  onUpdate: null,
};

function supportsWasmSimd() {
  try {
    // Minimal module containing a v128 instruction; throws if SIMD is absent.
    return WebAssembly.validate(
      new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10,
        10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
      ])
    );
  } catch (_err) {
    return false;
  }
}

/**
 * Load the model once. Never throws - failure sets status and returns false,
 * because capture must keep working without tracking.
 */
async function init() {
  if (state.status === "ready") return true;
  if (state.status === "unavailable") return false;
  if (state.status === "loading") return false;

  state.status = "loading";

  if (!supportsWasmSimd()) {
    state.status = "unavailable";
    state.reason = "This browser does not support WebAssembly SIMD, which the hand model needs.";
    return false;
  }

  try {
    const vision = await import(`${HAND_ASSETS}/vision_bundle.mjs`);
    const fileset = await vision.FilesetResolver.forVisionTasks(`${HAND_ASSETS}/wasm`);

    state.landmarker = await vision.HandLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath: `${HAND_ASSETS}/hand_landmarker.task`,
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      // One hand: this is a single-fingertip capture flow, and tracking two
      // would only create ambiguity about which one the guide refers to.
      numHands: 1,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });

    state.status = "ready";
    return true;
  } catch (err) {
    state.status = "unavailable";
    state.reason = (err && err.message) || "Hand tracking failed to initialise.";
    // Deliberately not rethrown: the capture flow does not depend on this.
    console.warn("[hand-guide] tracking unavailable:", state.reason);
    return false;
  }
}

/**
 * Turn landmarks into a measurement, or null when nothing is detected.
 *
 * Coordinates are normalised 0..1 by the model, so everything downstream is
 * resolution-independent.
 */
function measure(landmarks, previousTip) {
  const tip = landmarks[TIP_INDEX];
  const mcp = landmarks[MCP_INDEX];
  if (!tip || !mcp) return null;

  const apparentSize = Math.hypot(tip.x - mcp.x, tip.y - mcp.y);
  const offsetX = tip.x - 0.5;
  const offsetY = tip.y - 0.5;
  const offCentre = Math.hypot(offsetX, offsetY);
  const motion = previousTip ? Math.hypot(tip.x - previousTip.x, tip.y - previousTip.y) : 0;

  return { tip, mcp, apparentSize, offsetX, offsetY, offCentre, motion };
}

/**
 * One instruction, chosen from measurements only.
 *
 * Ordering is by what blocks a usable capture first: a finger that is not
 * present cannot be centred, and one that is too small to resolve will not
 * be helped by centring either.
 */
function guidanceFor(measurement) {
  if (!measurement) {
    return { key: "absent", text: "No fingertip detected — hold one finger up to the camera" };
  }
  const { apparentSize, offsetX, offsetY, offCentre, motion } = measurement;

  if (apparentSize < APPARENT_SIZE_MIN) {
    return { key: "far", text: "Too far — move your finger closer to the camera" };
  }
  if (apparentSize > APPARENT_SIZE_MAX) {
    return { key: "near", text: "Too close — move your finger back slightly" };
  }
  if (offCentre > CENTRE_TOLERANCE) {
    // Name the dominant axis; two directions at once is harder to act on.
    if (Math.abs(offsetY) > Math.abs(offsetX)) {
      return {
        key: "vertical",
        text: offsetY > 0 ? "Move your finger up a little" : "Move your finger down a little",
      };
    }
    return {
      key: "horizontal",
      text: offsetX > 0 ? "Move your finger left a little" : "Move your finger right a little",
    };
  }
  if (motion > MOTION_TOLERANCE) {
    return { key: "motion", text: "Hold still…" };
  }
  return { key: "ok", text: "Fingertip centred — hold steady" };
}

function drawOverlay(measurement, landmarks) {
  const canvas = state.overlay;
  if (!canvas || !canvas.width) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  if (!measurement) return;

  // Skeleton: enough to show the hand was genuinely found, faint enough not
  // to compete with the capture guide.
  ctx.save();
  ctx.strokeStyle = "rgba(120,200,255,0.5)";
  ctx.lineWidth = 1.5;
  const BONES = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17],
  ];
  BONES.forEach(([a, b]) => {
    const p = landmarks[a];
    const q = landmarks[b];
    if (!p || !q) return;
    ctx.beginPath();
    ctx.moveTo(p.x * w, p.y * h);
    ctx.lineTo(q.x * w, q.y * h);
    ctx.stroke();
  });

  ctx.fillStyle = "rgba(160,215,255,0.75)";
  landmarks.forEach((pt, i) => {
    if (i === TIP_INDEX) return;
    ctx.beginPath();
    ctx.arc(pt.x * w, pt.y * h, 2.2, 0, Math.PI * 2);
    ctx.fill();
  });

  // The capture ring follows the tracked fingertip, and is sized from the
  // measured apparent finger size - so it is showing what was detected, not
  // a fixed decoration.
  const tipX = measurement.tip.x * w;
  const tipY = measurement.tip.y * h;
  const radius = Math.max(18, measurement.apparentSize * Math.min(w, h) * 0.85);
  const centred = measurement.offCentre <= CENTRE_TOLERANCE;

  ctx.strokeStyle = centred ? "#34d399" : "#f0a733";
  ctx.lineWidth = 2.5;
  ctx.beginPath();
  ctx.arc(tipX, tipY, radius, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = ctx.strokeStyle;
  ctx.beginPath();
  ctx.arc(tipX, tipY, 4, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function loop() {
  if (!state.running) return;

  const video = state.video;
  if (video && video.readyState >= 2 && video.videoWidth > 0 && state.landmarker) {
    try {
      const result = state.landmarker.detectForVideo(video, performance.now());
      const landmarks = result && result.landmarks && result.landmarks[0];

      if (landmarks) {
        const measurement = measure(landmarks, state.lastTip);
        state.lastTip = measurement ? measurement.tip : null;
        state.lastResult = { measurement, landmarks };
        state.lastSeenAt = performance.now();
      } else if (performance.now() - state.lastSeenAt > DETECTION_TIMEOUT_MS) {
        state.lastResult = null;
        state.lastTip = null;
      }
    } catch (_err) {
      // A single bad frame must not kill the loop.
    }
  }

  const current = state.lastResult;
  const measurement = current ? current.measurement : null;

  if (current) drawOverlay(measurement, current.landmarks);
  if (state.onUpdate) state.onUpdate(guidanceFor(measurement), measurement);

  state.rafId = requestAnimationFrame(loop);
}

async function start(video, overlay, onUpdate) {
  state.video = video;
  state.overlay = overlay;
  state.onUpdate = onUpdate || null;

  const ok = await init();
  if (!ok) return false;

  if (state.running) return true;
  state.running = true;
  state.lastResult = null;
  state.lastTip = null;
  state.lastSeenAt = 0;
  state.rafId = requestAnimationFrame(loop);
  return true;
}

function stop() {
  state.running = false;
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  state.lastResult = null;
  state.lastTip = null;
}

window.HandGuide = {
  start,
  stop,
  init,
  measure,
  guidanceFor,
  supportsWasmSimd,
  get status() {
    return state.status;
  },
  get reason() {
    return state.reason;
  },
  get lastMeasurement() {
    return state.lastResult ? state.lastResult.measurement : null;
  },
  TIP_INDEX,
  MCP_INDEX,
  APPARENT_SIZE_MIN,
  APPARENT_SIZE_MAX,
  CENTRE_TOLERANCE,
};
