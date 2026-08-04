"use strict";

/**
 * Client for storing captures into the signed-in user's history.
 *
 * Everything here is best-effort and silent on failure by design. Capture
 * and prediction are the primary function; saving to history is a
 * convenience layered on top. A signed-out user, an unconfigured database,
 * or a full session must never turn a successful capture into a visible
 * error - so the only failure that surfaces is the one the user can act on
 * (the session being full), and even that is a notice rather than a block.
 *
 * Nothing is stored for anonymous users. There is no anonymous code path
 * here at all: storing someone's fingerprint captures when they have no way
 * to find or delete them later would be indefensible.
 */

const HISTORY_CLIENT_API = "/api/history";

const historyState = {
  sessionId: null,
  stored: 0,
  limit: 5,
  available: null, // null = not yet determined
  source: "desktop_webcam",
};

/**
 * Open a history session, if the user is signed in and storage exists.
 * Returns false for every "not applicable" case, which callers ignore.
 */
async function ensureHistorySession(source) {
  if (historyState.sessionId) return true;
  if (historyState.available === false) return false;

  historyState.source = source || historyState.source;

  try {
    const response = await apiFetch(`${HISTORY_CLIENT_API}/sessions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      credentials: "include",
      body: JSON.stringify({ source: historyState.source }),
    });

    if (!response.ok) {
      // 401 (signed out) and 503 (no database) are both ordinary states.
      historyState.available = false;
      return false;
    }

    const body = await response.json();
    historyState.sessionId = body.session_id;
    historyState.stored = body.stored;
    historyState.limit = body.limit;
    historyState.available = true;
    return true;
  } catch (_err) {
    historyState.available = false;
    return false;
  }
}

/**
 * Store one capture and its prediction.
 *
 * @returns {Promise<{stored:number, limit:number, full:boolean, saved:boolean}>}
 */
async function storeCaptureInHistory(dataUrl, prediction, source) {
  const ready = await ensureHistorySession(source);
  if (!ready) {
    return { stored: 0, limit: historyState.limit, full: false, saved: false };
  }

  try {
    const response = await apiFetch(
      `${HISTORY_CLIENT_API}/sessions/${encodeURIComponent(historyState.sessionId)}/images`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "include",
        body: JSON.stringify({
          image: dataUrl,
          prediction: prediction && prediction.prediction,
          score: prediction && prediction.score,
          confidence: prediction && prediction.confidence,
          latency_ms: prediction && prediction.inference_time_ms,
          model_version: prediction && prediction.model_version,
        }),
      }
    );

    if (response.status === 409) {
      // The session is full. Worth telling the user, since it changes what
      // happens to their next capture.
      historyState.stored = historyState.limit;
      return { stored: historyState.limit, limit: historyState.limit, full: true, saved: false };
    }
    if (!response.ok) {
      return { stored: historyState.stored, limit: historyState.limit, full: false, saved: false };
    }

    const body = await response.json();
    historyState.stored = body.stored;
    historyState.limit = body.limit;
    return { stored: body.stored, limit: body.limit, full: body.stored >= body.limit, saved: true };
  } catch (_err) {
    return { stored: historyState.stored, limit: historyState.limit, full: false, saved: false };
  }
}

/** Begin a fresh session, e.g. after the previous one filled up. */
function resetHistorySession() {
  historyState.sessionId = null;
  historyState.stored = 0;
}

window.HistoryClient = {
  ensureHistorySession,
  storeCaptureInHistory,
  resetHistorySession,
  get state() {
    return { ...historyState };
  },
};
