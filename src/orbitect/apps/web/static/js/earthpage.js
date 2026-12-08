// The Earth-orbit page: pick two circular orbits, see every way between them in
// a table and drawn Earth-centered, and a porkchop plot for meeting a target.

import {
  burnsText,
  previewLine,
  EARTH_DEFAULTS,
  EARTH_ORBITS,
  describeEarth,
  earthScale,
  formatDuration,
  heatColor,
  nearest,
  optionVerdict,
  pathData,
  porkchopCells,
} from "./earth.js";
import { formatElapsed } from "./format.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const CUSTOM = "custom";
const PREVIEW = -1; // the Q-law preview, when it is the one drawn bright

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function shape(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

const grouped = (value) => (Number.isFinite(value) ? Math.round(value).toLocaleString("en-US") : "");

/** Build the Earth-orbit page. api: the client; it answers earth() and earthSolve(). */
export function createEarthPage({ api }) {
  const state = { document: null, chosen: 0, pending: null };

  for (const [select, chosen] of [
    ["earth-from", "leo"],
    ["earth-to", "geo"],
  ]) {
    $(select).replaceChildren(
      ...EARTH_ORBITS.map((orbit) => new Option(orbit.label, orbit.id, false, orbit.id === chosen)),
      new Option("Another height, set under advanced settings", CUSTOM),
    );
  }
  // A named orbit fills in its height; a height typed in makes the choice "another".
  for (const [select, input] of [
    ["earth-from", "earth-from-km"],
    ["earth-to", "earth-to-km"],
  ]) {
    $(select).addEventListener("change", () => {
      const orbit = EARTH_ORBITS.find((o) => o.id === $(select).value);
      if (orbit) $(input).value = String(orbit.altitude_km);
      else $("earth-advanced").open = true;
    });
    $(input).addEventListener("input", () => {
      const orbit = EARTH_ORBITS.find((o) => o.altitude_km === Number($(input).value));
      $(select).value = orbit ? orbit.id : CUSTOM;
    });
  }

  function readTrip() {
    return {
      from_altitude_km: Number($("earth-from-km").value),
      to_altitude_km: Number($("earth-to-km").value),
      mass_kg: Number($("earth-mass").value),
      chemical_isp_s: Number($("earth-chemical").value || EARTH_DEFAULTS.chemical_isp_s),
      electric_isp_s: Number($("earth-electric").value || EARTH_DEFAULTS.electric_isp_s),
      lead_deg: Number($("earth-lead").value || 0),
    };
  }

  function showStatus(message, fraction = null) {
    $("earth-status").textContent = message;
    $("earth-status").hidden = !message;
    $("earth-progress").hidden = !message || fraction === null;
    $("earth-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function showError(message) {
    $("earth-error").textContent = message;
    $("earth-error").hidden = !message;
  }

  function drawView() {
    const doc = state.document;
    const view = $("earth-view");
    const box = view.getBoundingClientRect();
    const half = Math.max(80, Math.min(box.width || 600, box.height || 400) / 2 - 12);
    const scale = earthScale(doc, half);
    view.setAttribute("viewBox", `${-half - 12} ${-half - 12} ${2 * half + 24} ${2 * half + 24}`);
    const parts = [
      shape("circle", { class: "orbit", r: doc.r1_km * scale }),
      shape("circle", { class: "orbit", r: doc.r2_km * scale }),
      shape("circle", { class: "earth", r: Math.max(2, doc.body.radius_km * scale) }),
    ];
    if (doc.preview) {
      const line = shape("path", {
        class: state.chosen === PREVIEW ? "route chosen" : "route",
        d: pathData(doc.preview.position_km, scale),
      });
      line.dataset.name = doc.preview.name;
      parts.push(line);
    }
    doc.paths.options.forEach((path, index) => {
      const chosen = index === state.chosen;
      const line = shape("path", { class: chosen ? "route chosen" : "route", d: pathData(path.position_km, scale) });
      line.dataset.name = path.name;
      parts.push(line);
    });
    const chosen = state.chosen === PREVIEW ? doc.preview : doc.paths.options[state.chosen];
    const revolutions = chosen.revolutions >= 2 ? `, ${grouped(chosen.revolutions)} times round` : "";
    parts.push(shape("text", { class: "caption", x: -half, y: half }, `${chosen.name}${revolutions}`));
    view.replaceChildren(...parts);
  }

  function drawPorkchop() {
    const chart = state.document.porkchop;
    const svg = $("earth-porkchop");
    const rows = chart.departure_days.length;
    const columns = chart.flight_days.length;
    const size = 6;
    const left = 46;
    const bottom = 30;
    svg.setAttribute("viewBox", `0 0 ${left + rows * size + 8} ${columns * size + bottom + 8}`);
    const parts = [];
    for (const cell of porkchopCells(chart)) {
      const rect = shape("rect", {
        x: left + cell.i * size,
        y: (columns - 1 - cell.j) * size + 4,
        width: size,
        height: size,
        fill: heatColor(cell.share),
      });
      rect.append(shape("title", {}, `${grouped(cell.value)} m/s`));
      parts.push(rect);
    }
    const best = chart.best;
    const i = nearest(chart.departure_days, best.departure_days);
    const j = nearest(chart.flight_days, best.flight_days);
    {
      parts.push(
        shape("circle", {
          class: "best",
          cx: left + (i + 0.5) * size,
          cy: (columns - 1 - j) * size + 4 + size / 2,
          r: size,
        }),
      );
    }
    const hours = (days) => `${(24 * days).toFixed(1)} h`;
    const last = (values) => values[values.length - 1];
    parts.push(
      shape("text", { class: "axis", x: left, y: columns * size + 20 }, `Wait before leaving: 0 to ${hours(last(chart.departure_days))}`),
      shape("text", { class: "axis", x: 2, y: 12 }, hours(last(chart.flight_days))),
      shape("text", { class: "axis", x: 2, y: columns * size + 4 }, hours(chart.flight_days[0])),
    );
    svg.replaceChildren(...parts);
    $("earth-porkchop-said").textContent =
      `A target starts ${grouped(chart.lead_deg)} degrees ahead on the second orbit. ` +
      `Each cell is the delta-v of two burns that meet it, by how long to wait and how long to fly (up the side). ` +
      `The cheapest, ringed: ${grouped(best.delta_v_ms)} m/s, after waiting ${formatDuration(best.departure_days)} ` +
      `and flying ${formatDuration(best.flight_days)}. Lighter is cheaper.`;
  }

  function choose(index) {
    state.chosen = index;
    $("earth-table")
      .querySelectorAll("tbody tr")
      .forEach((row, i) => row.setAttribute("aria-selected", String(i === index)));
    const option = state.document.options[index];
    const verdict = optionVerdict(option);
    const mark = verdict.passed === null ? "" : verdict.passed ? "PASS · " : "FAIL · ";
    const burns = burnsText(option);
    $("earth-verdict").textContent = `${option.name}: ${mark}${verdict.text}${burns ? ` ${burns}` : ""}`;
    $("earth-verdict").dataset.passed = String(verdict.passed);
    drawView();
  }

  function show(doc) {
    state.document = doc;
    $("earth-headline").replaceChildren(...describeEarth(doc).map((line) => element("li", "", line)));
    $("earth-table")
      .querySelector("tbody")
      .replaceChildren(
        ...doc.options.map((option, index) => {
          const row = element("tr");
          row.tabIndex = 0;
          row.dataset.name = option.name;
          const verdict = optionVerdict(option);
          const name = element("th", "", option.name);
          name.scope = "row";
          if (verdict.passed !== null) name.append(element("span", `mark ${verdict.passed ? "pass" : "fail"}`, verdict.passed ? " PASS" : " FAIL"));
          row.append(
            name,
            element("td", "", `${grouped(option.solved_delta_v_ms ?? option.delta_v_ms)} m/s`),
            element("td", "", formatDuration(option.solved_flight_days ?? option.flight_days)),
            element("td", "", option.propellant_kg == null ? "" : `${grouped(option.solved_propellant_kg ?? option.propellant_kg)} kg`),
          );
          row.addEventListener("click", () => choose(index));
          row.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              choose(index);
            }
          });
          return row;
        }),
      );
    $("earth-preview").textContent = previewLine(doc.preview);
    $("earth-preview-field").hidden = !doc.preview;
    $("earth-result").hidden = false;
    $("earth-card").hidden = false;
    choose(0);
    drawPorkchop();
  }

  async function go(solve) {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    showError("");
    $("earth-go").disabled = true;
    $("earth-solve").disabled = true;
    const started = performance.now();
    showStatus(solve ? "Sending the options to the solver" : "Working out the options");
    try {
      const trip = readTrip();
      const doc = solve
        ? await api.earthSolve(trip, {
            signal: pending.signal,
            onUpdate: (job) => {
              if (!job.progress) return;
              const seconds = formatElapsed((performance.now() - started) / 1000);
              showStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
            },
          })
        : await api.earth(trip, { signal: pending.signal });
      if (state.pending !== pending) return;
      show(doc);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      showError(error.message);
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("earth-go").disabled = false;
        $("earth-solve").disabled = false;
      }
    }
  }

  $("earth-preview-draw").addEventListener("click", () => {
    if (!state.document || !state.document.preview) return;
    state.chosen = PREVIEW;
    $("earth-table")
      .querySelectorAll("tbody tr")
      .forEach((row) => row.setAttribute("aria-selected", "false"));
    $("earth-verdict").textContent = previewLine(state.document.preview);
    drawView();
  });
  $("earth-go").addEventListener("click", () => go(false));
  $("earth-solve").addEventListener("click", () => go(true));
  addEventListener("resize", () => state.document && !$("earth-card").hidden && drawView());

  return {
    /** Show the page; the first visit lays out the default trip at once. */
    enter() {
      if (state.document) {
        $("earth-card").hidden = false;
        drawView();
      } else go(false);
    },

    /** Put the drawing away. What is on show is kept for the way back. */
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("earth-go").disabled = false;
      $("earth-solve").disabled = false;
      $("earth-card").hidden = true;
    },
  };
}
