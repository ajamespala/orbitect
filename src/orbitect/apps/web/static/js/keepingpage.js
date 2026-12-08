// Keep station: fly station-keeping on an unstable orbit as a Monte Carlo, and
// see what staying costs a year, with the orbit drifting away without burns.

import { formatElapsed } from "./format.js";
import { histogram, keepingLeg, keepingLines, speed } from "./keeping.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function svg(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

/** The trials' delta-v a year as bars, with the mean and 95th percentile marked. */
function drawChart(doc) {
  const chart = $("keep-chart");
  const width = 320;
  const height = 150;
  const pad = { left: 28, right: 8, top: 8, bottom: 30 };
  chart.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const values = doc.rows.map((row) => row.delta_v_per_year_ms);
  const bins = histogram(values, 8);
  const most = Math.max(1, ...bins.map((bin) => bin.count));
  const low = bins.length ? bins[0].low : 0;
  const high = bins.length ? bins[bins.length - 1].high : 1;
  const span = high > low ? high - low : 1;
  const x = (v) => pad.left + ((v - low) / span) * (width - pad.left - pad.right);
  const y = (n) => height - pad.bottom - (n / most) * (height - pad.top - pad.bottom);
  const nodes = [];
  const barWidth = (width - pad.left - pad.right) / Math.max(1, bins.length);
  bins.forEach((bin, i) => {
    const left = bins.length === 1 ? pad.left : x(bin.low);
    nodes.push(
      svg("rect", {
        class: "bar",
        x: left + 1,
        y: y(bin.count),
        width: Math.max(1, (bins.length === 1 ? width - pad.left - pad.right : barWidth) - 2),
        height: height - pad.bottom - y(bin.count),
        "data-count": bin.count,
      }),
    );
    if (i === 0 || i === bins.length - 1) {
      nodes.push(svg("text", { x: i === 0 ? pad.left : width - pad.right, y: height - 16, "text-anchor": i === 0 ? "start" : "end" }, speed(i === 0 ? bin.low : bin.high)));
    }
  });
  const marks = [
    ["mean", doc.summary.mean_per_year_ms],
    ["95th", doc.summary.p95_per_year_ms],
  ];
  for (const [label, value] of marks) {
    if (!Number.isFinite(value) || bins.length === 1) continue;
    nodes.push(svg("line", { class: `mark ${label === "mean" ? "mean" : "p95"}`, x1: x(value), x2: x(value), y1: pad.top, y2: height - pad.bottom }));
    nodes.push(svg("text", { x: x(value), y: height - 4, "text-anchor": "middle" }, label));
  }
  nodes.push(svg("text", { x: 4, y: pad.top + 8 }, `${most}`));
  chart.replaceChildren(...nodes);
}

/** Build the page. api answers keeping(); viewer is the 3D view (or null); orbits as [{ id, label }]. */
export function createKeepingPage({ api, viewer, orbits, onAddLeg }) {
  const state = { document: null, pending: null };
  $("keep-orbit").replaceChildren(
    ...orbits.map((o) => new Option(o.label, o.id, false, o.id === "nrho_9_2_l2_southern")),
  );

  function readRequest() {
    return {
      orbit: $("keep-orbit").value,
      trials: Number($("keep-trials").value),
      revolutions: Number($("keep-revolutions").value),
      nav_position_km: Number($("keep-nav-position").value),
      nav_velocity_ms: Number($("keep-nav-velocity").value),
      execution_pct: Number($("keep-execution").value),
      mass_kg: Number($("keep-mass").value),
      exhaust_velocity_ms: Number($("keep-exhaust").value),
      sun_phase_deg: $("keep-sun").checked ? Number($("keep-sun-angle").value) : null,
    };
  }

  function showStatus(message, fraction = null) {
    $("keep-status").textContent = message;
    $("keep-status").hidden = !message;
    $("keep-progress").hidden = !message || fraction === null;
    $("keep-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function draw() {
    if (!viewer || !state.document) return;
    const doc = state.document;
    viewer.setDesign({
      from: doc.reference.position_km,
      fromLabel: "The orbit",
      ...(doc.sun && doc.sun.carried_path ? { to: doc.sun.carried_path.position_km, toLabel: "With the Sun" } : {}),
      route: doc.drift.position_km,
    });
    viewer.fit("design");
  }

  function show(doc) {
    state.document = doc;
    const lines = keepingLines(doc);
    $("keep-badge").className = `badge ${lines.passed ? "pass" : "fail"}`;
    $("keep-mark").textContent = lines.passed ? "PASS" : "FAIL";
    $("keep-verdict").textContent = lines.verdict;
    $("keep-lines").replaceChildren(
      ...[lines.sun, lines.perYear, lines.perRevolution, lines.propellant, lines.uncontrolled].filter(Boolean).map((text) => element("li", "", text)),
    );
    drawChart(doc);
    $("keep-result").hidden = false;
    draw();
  }

  async function go() {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    $("keep-error").hidden = true;
    $("keep-go").disabled = true;
    const started = performance.now();
    showStatus("Sending the orbit to the station-keeping run");
    try {
      const doc = await api.keeping(readRequest(), {
        signal: pending.signal,
        onUpdate: (job) => {
          if (job.progress) {
            showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`, job.progress.fraction);
          }
        },
      });
      if (state.pending !== pending) return;
      show(doc);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      $("keep-error").textContent = error.message;
      $("keep-error").hidden = false;
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("keep-go").disabled = false;
      }
    }
  }

  $("keep-go").addEventListener("click", go);
  $("keep-to-budget").addEventListener("click", () => {
    if (!state.document) return;
    const years = Number($("keep-years").value);
    if (!(years > 0)) {
      $("keep-error").textContent = "Give the years on station as a number above zero.";
      $("keep-error").hidden = false;
      return;
    }
    $("keep-error").hidden = true;
    onAddLeg(keepingLeg(state.document, years));
  });

  return {
    enter() {
      draw();
    },
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("keep-go").disabled = false;
      if (viewer) viewer.setDesign(null);
    },
  };
}
