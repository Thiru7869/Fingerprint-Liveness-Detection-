"use strict";

/**
 * Camera acquisition, diagnosis and lifecycle.
 *
 * Extracted from collect.js because the same four bugs were reachable from
 * three pages, and because "why did the camera not open" deserves a real
 * answer rather than one generic message.
 *
 * The bugs this module exists to fix:
 *
 * 1. facingMode: "environment" was requested on the desktop capture page.
 *    That is a phone concept - the rear camera. On a laptop it biases
 *    selection away from the built-in webcam, and on Windows machines with
 *    a Windows Hello IR sensor it can select the infrared camera, which
 *    returns an essentially black frame. A black preview from a camera that
 *    technically opened is indistinguishable from "the webcam is broken".
 *    Desktop now sends no facingMode at all and takes the browser default.
 *
 * 2. An insecure origin was reported as "no camera found". getUserMedia is
 *    gated on a secure context, so over http:// on a LAN address
 *    navigator.mediaDevices is undefined - nothing to do with hardware.
 *    Telling someone to plug in a webcam when the real fix is to use
 *    https:// or localhost sends them in entirely the wrong direction.
 *
 * 3. "API unavailable" and "no camera present" produced the same message.
 *
 * 4. The quality guide could start before the video had dimensions.
 *    play() resolving does not mean videoWidth > 0, and the analyser
 *    silently no-ops on a zero-sized frame, so the guide looked dead.
 */

const CAMERA_UNSUPPORTED = "unsupported";
const CAMERA_INSECURE = "insecure-origin";

/**
 * Why can't we use the camera here? Returns null when we can.
 *
 * Checked before touching getUserMedia so the failure can be explained in
 * terms of the actual cause rather than whatever DOMException falls out.
 */
function diagnoseCameraSupport() {
  // localhost is treated as a secure context by browsers even over http,
  // which is why local dev works without TLS but a LAN IP does not.
  const secure =
    window.isSecureContext ||
    location.protocol === "https:" ||
    ["localhost", "127.0.0.1", "::1", ""].includes(location.hostname);

  if (!secure) {
    return {
      code: CAMERA_INSECURE,
      title: "Camera blocked: this page is not on a secure origin.",
      detail:
        `Browsers only allow camera access over HTTPS or on localhost. This page is ` +
        `served from "${location.protocol}//${location.hostname}", so the camera API is ` +
        `unavailable - this is a browser security rule, not a problem with your webcam. ` +
        `Open the site over https://, or via http://localhost, and the camera will work.`,
    };
  }

  if (!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)) {
    return {
      code: CAMERA_UNSUPPORTED,
      title: "This browser does not support camera capture.",
      detail:
        "navigator.mediaDevices.getUserMedia is unavailable. Chrome, Edge, Firefox and " +
        "Safari all support it on recent versions - updating the browser usually resolves this.",
    };
  }

  return null;
}

/**
 * Human-readable guidance for a getUserMedia rejection.
 *
 * The raw DOMException names mean nothing to a user, and the recovery is
 * genuinely different per case - "allow the permission" is useless advice
 * when the real problem is another app holding the device.
 */
function describeCameraError(err) {
  const name = err && err.name;

  if (name === "NotAllowedError" || name === "SecurityError") {
    return {
      title: "Camera permission was blocked.",
      detail:
        "Click the camera icon in your browser's address bar, choose Allow for this site, " +
        "then press Try again. If you dismissed the prompt, reloading the page brings it back.",
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return {
      title: "No camera was found on this device.",
      detail:
        "The browser reports no video input. Connect a webcam and press Try again, or use " +
        "the mobile fallback below.",
    };
  }
  if (name === "OverconstrainedError") {
    return {
      title: "The selected camera could not be opened.",
      detail:
        `No camera satisfied the requested settings${
          err && err.constraint ? ` (constraint: ${err.constraint})` : ""
        }. Pick a different camera from the dropdown, or press Try again to use the default.`,
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError" || name === "AbortError") {
    return {
      title: "The camera is already in use.",
      detail:
        "Another application (Zoom, Teams, Meet, or another browser tab) is holding the " +
        "camera. Close it and press Try again. On Windows, check the camera privacy " +
        "settings if this persists.",
    };
  }
  if (name === "TypeError") {
    return {
      title: "The camera request was rejected by the browser.",
      detail: "No usable video constraints were accepted. Press Try again to use defaults.",
    };
  }

  return {
    title: "Could not start the camera.",
    detail:
      (err && (err.message || err.name)) ||
      "An unexpected error occurred while opening the camera. Press Try again.",
  };
}

/**
 * Build getUserMedia constraints.
 *
 * NOTE the deliberate absence of facingMode on desktop. Requesting
 * "environment" here was the original bug: it is meaningful on a phone and
 * actively harmful on a laptop, where it steers selection away from the
 * built-in webcam. With no facingMode the browser returns its default
 * camera, which is the one the user expects, and the picker handles the
 * multi-camera case explicitly.
 */
function buildConstraints(deviceId, { preferFront = false } = {}) {
  const video = {
    width: { ideal: 1280 },
    height: { ideal: 720 },
  };
  if (deviceId) {
    video.deviceId = { exact: deviceId };
  } else if (preferFront) {
    video.facingMode = { ideal: "user" };
  }
  return { video, audio: false };
}

/**
 * Wait until the video element actually has pixel dimensions.
 *
 * play() resolving only means playback started; videoWidth can still be 0
 * for another frame or two. Anything that measures the frame - the quality
 * analyser, the overlay canvas, hand tracking - reads zero and silently
 * does nothing, which looks exactly like a frozen preview.
 */
function waitForVideoReady(video, timeoutMs = 4000) {
  return new Promise((resolve) => {
    if (video.videoWidth > 0 && video.videoHeight > 0) {
      resolve(true);
      return;
    }
    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      video.removeEventListener("loadedmetadata", onMeta);
      video.removeEventListener("resize", onMeta);
      clearTimeout(timer);
      resolve(ok);
    };
    const onMeta = () => {
      if (video.videoWidth > 0) done(true);
    };
    video.addEventListener("loadedmetadata", onMeta);
    video.addEventListener("resize", onMeta);
    // Resolve false rather than hanging: the caller should still show the
    // preview and let the user try, not sit on a spinner forever.
    const timer = setTimeout(() => done(false), timeoutMs);
  });
}

/**
 * Enumerate video inputs.
 *
 * Labels are empty until permission has been granted at least once, which
 * is why callers re-enumerate after the stream opens - that second pass is
 * what turns "Camera 1" into the real hardware name.
 */
async function listCameras() {
  if (!(navigator.mediaDevices && navigator.mediaDevices.enumerateDevices)) {
    return [];
  }
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput");
  } catch (_err) {
    return [];
  }
}

/**
 * Stop every track and detach the stream.
 *
 * Both halves matter. Leaving srcObject pointing at stopped tracks keeps the
 * element referencing a dead stream, and on some browsers the camera
 * indicator light stays on until the element releases it.
 */
function stopStream(stream, video) {
  if (stream) {
    stream.getTracks().forEach((track) => {
      try {
        track.stop();
      } catch (_err) {
        /* already ended */
      }
    });
  }
  if (video) {
    try {
      video.pause();
    } catch (_err) {
      /* not playing */
    }
    video.srcObject = null;
  }
}

/**
 * Open a camera, with one honest retry.
 *
 * An exact deviceId can fail when that camera was unplugged or is held by
 * another app; falling back to the default beats dead-ending the user. The
 * fallback is only attempted for device-specific failures - a denied
 * permission will not be fixed by asking again with different constraints,
 * so that error is surfaced immediately.
 */
async function openCamera(deviceId, options = {}) {
  const unsupported = diagnoseCameraSupport();
  if (unsupported) {
    return { ok: false, reason: unsupported };
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia(buildConstraints(deviceId, options));
    return { ok: true, stream, usedFallback: false };
  } catch (err) {
    const permanent = ["NotAllowedError", "SecurityError", "NotFoundError", "DevicesNotFoundError"];
    if (!deviceId || permanent.includes(err && err.name)) {
      return { ok: false, reason: describeCameraError(err), error: err };
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia(buildConstraints(null, options));
      return { ok: true, stream, usedFallback: true };
    } catch (fallbackErr) {
      return { ok: false, reason: describeCameraError(fallbackErr), error: fallbackErr };
    }
  }
}

window.CameraKit = {
  diagnoseCameraSupport,
  describeCameraError,
  buildConstraints,
  waitForVideoReady,
  listCameras,
  stopStream,
  openCamera,
  CAMERA_UNSUPPORTED,
  CAMERA_INSECURE,
};
