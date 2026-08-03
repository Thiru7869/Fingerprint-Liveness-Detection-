"use strict";

/**
 * Analytics dashboard: consumes /api/analytics/* and renders it.
 *
 * The `is_demo` flag from the API drives a persistent banner. That's the
 * central honesty requirement here - without a database connected the
 * numbers are illustrative, and a dashboard that presents invented traffic
 * as measured traffic would repeat exactly the mistake this project called
 * out in outputs/PLACEHOLDER_RESULTS_WARNING.md.
 */

const WINDOW_OPTIONS = [7, 30, 90];
let currentWindow = 30;

const els = {};

function cacheElements() {
  [
    "demo-banner",
    "stat-total",
    "stat-live",
    "stat-spoof",
    "stat-confidence",
    "stat-latency",
    "stat-spoof-rate",
    "trend-chart",
    "trend-skeleton",
    "donut-chart",
    "donut-skeleton",
    "confidence-chart",
    "recent-table-body",
    "recent-skeleton",
    "window-picker",
    "attacks-demo-note",
    "export-btn",
  ].forEach((id) => {
    els[id] = document.getElementById(id);
  });
}

function setText(node, value) {
  if (node) node.textContent = value;
}

function show(node) {
  node?.classList.remove("hidden");
}

function hide(node) {
  node?.classList.add("hidden");
}

async function getJson(path) {
  const response = await apiFetch(path);
  if (!response.ok) throw new Error(`${path} -> ${response.status}`);
  return response.json();
}

function renderSummary(summary) {
  setText(els["stat-total"], summary.total_detections.toLocaleString());
  setText(els["stat-live"], summary.live_count.toLocaleString());
  setText(els["stat-spoof"], summary.spoof_count.toLocaleString());
  setText(els["stat-confidence"], `${(summary.avg_confidence * 100).toFixed(1)}%`);
  setText(els["stat-latency"], `${summary.avg_latency_ms.toFixed(0)} ms`);
  setText(els["stat-spoof-rate"], `${(summary.spoof_rate * 100).toFixed(1)}%`);
}

/**
 * Confidence bands are derived from the trend series rather than requested
 * separately: the API doesn't expose a per-detection histogram, and
 * inventing one client-side would be fabrication. This buckets the daily
 * averages, which is a real (if coarse) view of the same data.
 */
function confidenceBands(series) {
  const bands = [
    { label: "≥ 95%", value: 0, className: "bar-fill--live" },
    { label: "90–95%", value: 0, className: "bar-fill--live" },
    { label: "80–90%", value: 0, className: "bar-fill--warn" },
    { label: "< 80%", value: 0, className: "bar-fill--spoof" },
  ];
  series.forEach((day) => {
    const c = day.avg_confidence;
    if (c >= 0.95) bands[0].value += day.total;
    else if (c >= 0.9) bands[1].value += day.total;
    else if (c >= 0.8) bands[2].value += day.total;
    else bands[3].value += day.total;
  });
  return bands;
}

function renderRecent(items) {
  const body = els["recent-table-body"];
  if (!body) return;
  body.innerHTML = "";

  if (!items.length) {
    body.innerHTML = '<tr><td colspan="5" class="table-empty">No detections recorded yet.</td></tr>';
    return;
  }

  items.forEach((item) => {
    const row = document.createElement("tr");
    const when = item.created_at ? new Date(item.created_at) : null;
    const isLive = item.prediction === "LIVE";
    row.innerHTML =
      `<td><span class="pill ${isLive ? "pill--live" : "pill--spoof"}">${item.prediction}</span></td>` +
      `<td>${(item.confidence * 100).toFixed(1)}%</td>` +
      `<td>${item.score.toFixed(4)}</td>` +
      `<td>${item.latency_ms.toFixed(0)} ms</td>` +
      `<td>${when ? when.toLocaleString() : "—"}</td>`;
    body.appendChild(row);
  });
}

function renderDemoBanner(isDemo, statusDetail) {
  const banner = els["demo-banner"];
  if (!banner) return;
  if (!isDemo) {
    hide(banner);
    return;
  }
  banner.innerHTML =
    "<strong>Demo data.</strong> No database is connected, so these figures are illustrative — " +
    "not measurements. Set <code>MONGODB_URI</code> to record and chart real detections. " +
    `<span class="banner-detail">${statusDetail || ""}</span>`;
  show(banner);
}

function exportCsv(series) {
  const header = "date,total,live_count,spoof_count,avg_confidence,avg_latency_ms";
  const rows = series.map(
    (d) => `${d.date},${d.total},${d.live_count},${d.spoof_count},${d.avg_confidence},${d.avg_latency_ms}`
  );
  const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `pad-analytics-${currentWindow}d.csv`;
  link.click();
  URL.revokeObjectURL(url);
}

async function loadDashboard() {
  [els["trend-skeleton"], els["donut-skeleton"], els["recent-skeleton"]].forEach(show);

  try {
    const [status, summary, trend, attacks, recent] = await Promise.all([
      getJson("/api/analytics/status"),
      getJson(`/api/analytics/summary?days=${currentWindow}`),
      getJson(`/api/analytics/trend?days=${currentWindow}`),
      getJson("/api/analytics/attacks"),
      getJson("/api/analytics/recent?limit=10"),
    ]);

    renderDemoBanner(summary.is_demo, status.detail);
    renderSummary(summary);

    padCharts.renderTrendChart(els["trend-chart"], trend.series, { label: "Detections over time" });
    padCharts.renderDonutChart(
      els["donut-chart"],
      [
        { label: "LIVE", value: summary.live_count, className: "chart-donut-slice--live" },
        { label: "SPOOF", value: summary.spoof_count, className: "chart-donut-slice--spoof" },
      ],
      { label: "Verdict split" }
    );
    padCharts.renderBarChart(els["confidence-chart"], confidenceBands(trend.series), {
      label: "Confidence bands",
    });
    renderRecent(recent.items);

    // Attack split stays demo-shaped even with a live database: the model
    // outputs LIVE/SPOOF, not which spoof, so a print/screen breakdown
    // cannot be derived from real detections without a labelled feedback loop.
    if (els["attacks-demo-note"] && attacks.is_demo) show(els["attacks-demo-note"]);

    els["export-btn"]?.addEventListener("click", () => exportCsv(trend.series), { once: true });
  } catch (err) {
    renderDemoBanner(true, `Could not load analytics: ${err.message}`);
  } finally {
    [els["trend-skeleton"], els["donut-skeleton"], els["recent-skeleton"]].forEach(hide);
  }
}

function initWindowPicker() {
  const picker = els["window-picker"];
  if (!picker) return;
  WINDOW_OPTIONS.forEach((days) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `window-option${days === currentWindow ? " active" : ""}`;
    button.textContent = `${days}d`;
    button.setAttribute("aria-pressed", String(days === currentWindow));
    button.addEventListener("click", () => {
      currentWindow = days;
      picker.querySelectorAll(".window-option").forEach((node) => {
        const active = node === button;
        node.classList.toggle("active", active);
        node.setAttribute("aria-pressed", String(active));
      });
      loadDashboard();
    });
    picker.appendChild(button);
  });
}

document.addEventListener("DOMContentLoaded", () => {
  cacheElements();
  initWindowPicker();
  loadDashboard();
});
