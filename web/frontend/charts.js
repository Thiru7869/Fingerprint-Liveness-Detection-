"use strict";

/**
 * Minimal SVG chart primitives.
 *
 * Hand-rolled rather than pulling in Chart.js/D3 deliberately: this project
 * ships zero external frontend dependencies and has no build step or CDN
 * allowance, and the three chart types the dashboard needs are a few dozen
 * lines each. Inline SVG also inherits the theme's CSS custom properties,
 * so light/dark switching is free - a canvas-based library would need
 * re-rendering on every theme change.
 *
 * All charts are responsive via viewBox + preserveAspectRatio, and are
 * marked role="img" with a text summary so they aren't opaque to screen
 * readers.
 */

const CHART_NS = "http://www.w3.org/2000/svg";

function el(name, attrs = {}) {
  const node = document.createElementNS(CHART_NS, name);
  Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
  return node;
}

function niceCeil(value) {
  if (value <= 0) return 1;
  const magnitude = Math.pow(10, Math.floor(Math.log10(value)));
  return Math.ceil(value / magnitude) * magnitude;
}

/**
 * Stacked area/line chart of LIVE vs SPOOF over time.
 * @param {Array<{date:string,total:number,live_count:number,spoof_count:number}>} series
 */
function renderTrendChart(container, series, { label = "Detections over time" } = {}) {
  container.innerHTML = "";
  if (!series || series.length === 0) {
    container.innerHTML = '<p class="chart-empty">No data for this window yet.</p>';
    return;
  }

  const width = 720;
  const height = 260;
  const pad = { top: 16, right: 12, bottom: 28, left: 40 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const maxY = niceCeil(Math.max(...series.map((d) => d.total), 1));

  const svg = el("svg", {
    viewBox: `0 0 ${width} ${height}`,
    preserveAspectRatio: "xMidYMid meet",
    class: "chart chart--trend",
    role: "img",
  });
  const total = series.reduce((sum, d) => sum + d.total, 0);
  svg.appendChild(
    Object.assign(el("title"), { textContent: `${label}: ${total} detections across ${series.length} days` })
  );

  // Horizontal gridlines + y labels
  for (let i = 0; i <= 4; i++) {
    const y = pad.top + (plotH / 4) * i;
    svg.appendChild(el("line", { x1: pad.left, y1: y, x2: width - pad.right, y2: y, class: "chart-grid" }));
    const labelNode = el("text", { x: pad.left - 8, y: y + 4, class: "chart-axis-label", "text-anchor": "end" });
    labelNode.textContent = String(Math.round(maxY - (maxY / 4) * i));
    svg.appendChild(labelNode);
  }

  const xAt = (i) => pad.left + (series.length === 1 ? plotW / 2 : (plotW / (series.length - 1)) * i);
  const yAt = (v) => pad.top + plotH - (v / maxY) * plotH;

  const buildPath = (accessor) =>
    series.map((d, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${yAt(accessor(d)).toFixed(1)}`).join(" ");

  const areaFor = (accessor) =>
    `${buildPath(accessor)} L ${xAt(series.length - 1).toFixed(1)} ${pad.top + plotH} L ${pad.left} ${
      pad.top + plotH
    } Z`;

  svg.appendChild(el("path", { d: areaFor((d) => d.total), class: "chart-area chart-area--total" }));
  svg.appendChild(el("path", { d: buildPath((d) => d.total), class: "chart-line chart-line--total" }));
  svg.appendChild(el("path", { d: buildPath((d) => d.spoof_count), class: "chart-line chart-line--spoof" }));

  // Only a few x labels, else they collide on narrow screens.
  const step = Math.max(1, Math.floor(series.length / 5));
  series.forEach((d, i) => {
    if (i % step !== 0 && i !== series.length - 1) return;
    const t = el("text", { x: xAt(i), y: height - 8, class: "chart-axis-label", "text-anchor": "middle" });
    t.textContent = d.date.slice(5); // MM-DD
    svg.appendChild(t);
  });

  container.appendChild(svg);
}

/** Donut chart for a small set of shares. */
function renderDonutChart(container, slices, { label = "Distribution" } = {}) {
  container.innerHTML = "";
  const total = slices.reduce((sum, s) => sum + s.value, 0);
  if (!total) {
    container.innerHTML = '<p class="chart-empty">Nothing to show yet.</p>';
    return;
  }

  const size = 200;
  const radius = 70;
  const thickness = 26;
  const centre = size / 2;
  const circumference = 2 * Math.PI * radius;

  const svg = el("svg", {
    viewBox: `0 0 ${size} ${size}`,
    preserveAspectRatio: "xMidYMid meet",
    class: "chart chart--donut",
    role: "img",
  });
  svg.appendChild(
    Object.assign(el("title"), {
      textContent: `${label}: ${slices.map((s) => `${s.label} ${Math.round((s.value / total) * 100)}%`).join(", ")}`,
    })
  );

  let offset = 0;
  slices.forEach((slice) => {
    const fraction = slice.value / total;
    const arc = el("circle", {
      cx: centre,
      cy: centre,
      r: radius,
      fill: "none",
      "stroke-width": thickness,
      "stroke-dasharray": `${(fraction * circumference).toFixed(2)} ${circumference.toFixed(2)}`,
      "stroke-dashoffset": (-offset * circumference).toFixed(2),
      transform: `rotate(-90 ${centre} ${centre})`,
      class: `chart-donut-slice ${slice.className || ""}`,
    });
    svg.appendChild(arc);
    offset += fraction;
  });

  const centreValue = el("text", { x: centre, y: centre - 2, class: "chart-donut-value", "text-anchor": "middle" });
  centreValue.textContent = String(total);
  svg.appendChild(centreValue);
  const centreLabel = el("text", { x: centre, y: centre + 16, class: "chart-donut-label", "text-anchor": "middle" });
  centreLabel.textContent = "total";
  svg.appendChild(centreLabel);

  container.appendChild(svg);
}

/** Horizontal bars, used for the confidence-band breakdown. */
function renderBarChart(container, bars, { label = "Breakdown" } = {}) {
  container.innerHTML = "";
  if (!bars || bars.length === 0) {
    container.innerHTML = '<p class="chart-empty">Nothing to show yet.</p>';
    return;
  }
  const max = Math.max(...bars.map((b) => b.value), 1);

  const list = document.createElement("div");
  list.className = "bar-chart";
  list.setAttribute("role", "img");
  list.setAttribute("aria-label", `${label}: ${bars.map((b) => `${b.label} ${b.value}`).join(", ")}`);

  bars.forEach((bar) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML =
      `<span class="bar-label">${bar.label}</span>` +
      `<span class="bar-track"><span class="bar-fill ${bar.className || ""}" style="width:${
        (bar.value / max) * 100
      }%"></span></span>` +
      `<span class="bar-value">${bar.value}</span>`;
    list.appendChild(row);
  });

  container.appendChild(list);
}

window.padCharts = { renderTrendChart, renderDonutChart, renderBarChart };
