"use strict";

/**
 * Capture history.
 *
 * Every request here is credentialed and every response is the caller's own
 * data - the server enforces that, and this page never tries to work around
 * a 401 by guessing. A signed-out visitor is shown the sign-in state rather
 * than an error, because not being signed in is a normal condition, not a
 * failure.
 */

const HISTORY_API = "/api/history";

const els = {
  signedOut: document.getElementById("history-signed-out"),
  unavailable: document.getElementById("history-unavailable"),
  unavailableDetail: document.getElementById("history-unavailable-detail"),
  panel: document.getElementById("history-panel"),
  summary: document.getElementById("history-summary"),
  clearBtn: document.getElementById("history-clear-btn"),
  empty: document.getElementById("history-empty"),
  skeleton: document.getElementById("history-skeleton"),
  list: document.getElementById("history-list"),
  toastContainer: document.getElementById("toast-container"),
};

const SOURCE_LABELS = {
  desktop_webcam: "Desktop webcam",
  mobile_qr: "Mobile QR",
  upload: "File upload",
};

function showToast(message) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  els.toastContainer.appendChild(toast);
  setTimeout(() => toast.remove(), 3200);
}

function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

function show(section) {
  [els.signedOut, els.unavailable, els.panel].forEach((el) =>
    el.classList.toggle("hidden", el !== section)
  );
}

/**
 * Adjust the signed-out panel to what this deployment can actually do.
 *
 * Sign-in requires Google OAuth credentials. Where they are absent the
 * button cannot work, so it is replaced by an explanation rather than left
 * to fail on click.
 */
async function describeSignInAvailability() {
  const button = els.signedOut.querySelector(".primary-button");
  try {
    const response = await apiFetch("/api/auth/status", { credentials: "include" });
    if (!response.ok) return;
    const status = await response.json();
    if (status.google_configured) return;

    button.classList.add("hidden");
    const note = document.createElement("p");
    note.className = "report-note";
    note.textContent =
      "Sign-in is not configured on this deployment, so capture history is unavailable here. " +
      "Capture and prediction work normally without an account.";
    els.signedOut.appendChild(note);
  } catch (_err) {
    // Leave the default sign-in button in place.
  }
}

async function loadHistory() {
  els.skeleton.classList.remove("hidden");
  try {
    const response = await apiFetch(`${HISTORY_API}/sessions`, { credentials: "include" });

    if (response.status === 401) {
      show(els.signedOut);
      // A deployment without Google credentials cannot offer sign-in at all.
      // Showing a button that 503s would be worse than saying so plainly.
      await describeSignInAvailability();
      return;
    }
    if (!response.ok) {
      throw new Error(`Request failed with status ${response.status}`);
    }

    const body = await response.json();

    if (!body.storage_available) {
      els.unavailableDetail.textContent = body.detail || "No database is configured.";
      show(els.unavailable);
      return;
    }

    show(els.panel);
    renderEntries(body.entries || [], body.limit);
  } catch (err) {
    els.unavailableDetail.textContent = err.message;
    show(els.unavailable);
  } finally {
    els.skeleton.classList.add("hidden");
  }
}

function renderEntries(entries, limit) {
  els.list.innerHTML = "";
  els.empty.classList.toggle("hidden", entries.length > 0);
  els.clearBtn.classList.toggle("hidden", entries.length === 0);

  const totalImages = entries.reduce((sum, e) => sum + e.image_count, 0);
  els.summary.textContent = entries.length
    ? `${entries.length} session${entries.length === 1 ? "" : "s"}, ${totalImages} image${
        totalImages === 1 ? "" : "s"
      } stored.`
    : "";

  entries.forEach((entry) => els.list.appendChild(buildEntry(entry, limit)));
}

function buildEntry(entry, limit) {
  const li = document.createElement("li");
  li.className = "history-entry";
  li.dataset.sessionId = entry.session_id;

  const head = document.createElement("div");
  head.className = "history-entry-head";

  const heading = document.createElement("div");
  const title = document.createElement("p");
  title.className = "history-entry-title";
  title.textContent = formatDateTime(entry.created_at);

  const meta = document.createElement("p");
  meta.className = "history-entry-meta";
  meta.textContent = `${SOURCE_LABELS[entry.source] || entry.source} · ${entry.image_count} of ${
    limit || entry.limit
  } images stored`;

  heading.append(title, meta);

  const actions = document.createElement("div");
  actions.className = "history-entry-actions";

  const viewBtn = document.createElement("button");
  viewBtn.type = "button";
  viewBtn.className = "secondary-button";
  viewBtn.textContent = "View details";

  const deleteBtn = document.createElement("button");
  deleteBtn.type = "button";
  deleteBtn.className = "link-button";
  deleteBtn.textContent = "Delete";

  actions.append(viewBtn, deleteBtn);
  head.append(heading, actions);

  const details = document.createElement("div");
  details.className = "history-entry-details hidden";

  // Session id shown in full: it is the identifier a user would quote when
  // asking about a specific capture, and it is already theirs.
  const idLine = document.createElement("p");
  idLine.className = "history-entry-id";
  idLine.textContent = `Session ${entry.session_id}`;

  details.appendChild(idLine);

  li.append(head, details);

  viewBtn.addEventListener("click", () => toggleDetails(entry, details, viewBtn));
  deleteBtn.addEventListener("click", () => deleteEntry(entry.session_id, li));

  return li;
}

/**
 * Thumbnails are fetched only when a session is expanded.
 *
 * The list response deliberately omits image payloads, so opening a session
 * is the one request that carries stored biometric thumbnails - keeping the
 * default page load free of them.
 */
async function toggleDetails(entry, container, button) {
  const isOpen = !container.classList.contains("hidden");
  if (isOpen) {
    container.classList.add("hidden");
    button.textContent = "View details";
    return;
  }

  button.disabled = true;
  button.textContent = "Loading…";
  try {
    const response = await apiFetch(`${HISTORY_API}/sessions/${encodeURIComponent(entry.session_id)}`, {
      credentials: "include",
    });
    if (!response.ok) throw new Error(`Could not load session (${response.status})`);
    renderDetails(await response.json(), container);
    container.classList.remove("hidden");
    button.textContent = "Hide details";
  } catch (err) {
    showToast(err.message);
    button.textContent = "View details";
  } finally {
    button.disabled = false;
  }
}

function renderDetails(entry, container) {
  container.innerHTML = "";

  const idLine = document.createElement("p");
  idLine.className = "history-entry-id";
  idLine.textContent = `Session ${entry.session_id}`;
  container.appendChild(idLine);

  if (!entry.images.length) {
    const none = document.createElement("p");
    none.className = "report-detail";
    none.textContent = "This session has no stored images.";
    container.appendChild(none);
    return;
  }

  const grid = document.createElement("div");
  grid.className = "history-thumbs";

  entry.images.forEach((image) => {
    const figure = document.createElement("figure");
    figure.className = "history-thumb";

    if (image.thumbnail) {
      const img = document.createElement("img");
      img.src = image.thumbnail;
      img.alt = `Capture ${image.index + 1} from this session`;
      img.loading = "lazy";
      img.decoding = "async";
      figure.appendChild(img);
    }

    const caption = document.createElement("figcaption");
    const verdict = document.createElement("span");
    verdict.className =
      "history-verdict " + (image.prediction === "LIVE" ? "history-verdict--live" : "history-verdict--spoof");
    verdict.textContent = image.prediction || "—";

    const detail = document.createElement("span");
    const bits = [];
    if (image.confidence != null) bits.push(`${(image.confidence * 100).toFixed(1)}% confidence`);
    if (image.latency_ms != null) bits.push(`${image.latency_ms.toFixed(0)} ms`);
    if (image.model_version) bits.push(`v${image.model_version}`);
    detail.textContent = bits.join(" · ");

    caption.append(verdict, detail);
    figure.appendChild(caption);
    grid.appendChild(figure);
  });

  container.appendChild(grid);

  const report = document.createElement("button");
  report.type = "button";
  report.className = "link-button";
  report.textContent = "Download session report (JSON)";
  report.addEventListener("click", () => downloadReport(entry));
  container.appendChild(report);
}

/**
 * Export the session's metadata.
 *
 * Deliberately excludes the thumbnails: a report is for the numbers, and
 * writing stored biometric images to the user's downloads folder is not
 * something to do as a side effect of clicking "report".
 */
function downloadReport(entry) {
  const payload = {
    session_id: entry.session_id,
    source: entry.source,
    created_at: entry.created_at,
    image_count: entry.image_count,
    images: entry.images.map((i) => ({
      index: i.index,
      prediction: i.prediction,
      score: i.score,
      confidence: i.confidence,
      latency_ms: i.latency_ms,
      model_version: i.model_version,
      captured_at: i.captured_at,
    })),
    note: "Thumbnails are intentionally excluded from this export.",
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `capture-session-${entry.session_id.slice(0, 8)}.json`;
  link.click();
  URL.revokeObjectURL(url);
}

async function deleteEntry(sessionId, li) {
  if (!window.confirm("Delete this capture session and its stored images? This cannot be undone.")) {
    return;
  }
  try {
    const response = await apiFetch(`${HISTORY_API}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
      credentials: "include",
    });
    if (!response.ok) throw new Error(`Delete failed (${response.status})`);
    li.remove();
    showToast("Session deleted");
    if (!els.list.children.length) loadHistory();
  } catch (err) {
    showToast(err.message);
  }
}

els.clearBtn.addEventListener("click", async () => {
  if (!window.confirm("Delete every capture session and all stored images? This cannot be undone.")) {
    return;
  }
  try {
    const response = await apiFetch(`${HISTORY_API}/sessions`, {
      method: "DELETE",
      credentials: "include",
    });
    if (!response.ok) throw new Error(`Clear failed (${response.status})`);
    const body = await response.json();
    showToast(`Deleted ${body.deleted} session${body.deleted === 1 ? "" : "s"}`);
    loadHistory();
  } catch (err) {
    showToast(err.message);
  }
});

loadHistory();
