// Wiring: the form poses a mission, the API solves it, the panel and the 3D view show
// it. A second tab hands the panel and the view to the orbit browser.

import { createApi, createStaticApi } from "./api.js";
import { createBrowser } from "./browse.js";
import { createComparer } from "./compare.js";
import { createEarthPage } from "./earthpage.js";
import { createProblemsPage } from "./problemspage.js";
import { createDesignPage } from "./designpage.js";
import { createLeavePage } from "./leavepage.js";
import { createKeepingPage } from "./keepingpage.js";
import { createBudgetPage } from "./budgetpage.js";
import { baselineLine, offerLonger, searchVerdict } from "./search.js";
import { sunlightLine } from "./sunlight.js";

import { createLearnPage } from "./learnpage.js";
import {
  formatElapsed,
  formatLimit,
  formatMeasured,
  formatNumber,
  electricThrust,
  formatDate,
  formatUnit,
  ispWords,
  propellantBasis,
  splitUnit,
  tankHint,
} from "./format.js";
import { ephemerisView, leastThrustNote, moonFieldView, onOffView, realSystemView, robustView } from "./ephemeris.js";
import { describeHill } from "./hill.js";
import { parseView, viewKey } from "./ribbon.js";
import { Viewer } from "./scene.js";
import { describeStops, stopLabel, stopRows } from "./stops.js";
import { describeSweep, shortDate, sweepMarks } from "./sweep.js";
import { burnIntervals, burnTime } from "./track.js";

const $ = (id) => document.getElementById(id);
const REVEAL_SECONDS = 3.2;
const PLAY_SECONDS = 14;
const VEHICLE_FIELDS = [
  "mass_kg",
  "thrust_n",
  "exhaust_velocity_ms",
  "propellant_on_board_kg",
  "power_w",
  "isp_min_s",
  "isp_max_s",
];
const STANDARD_GRAVITY = 9.80665;
const OPTION_FIELDS = ["keepout_km", "max_days"];
const PLAY_ICON = "M4 2.5v11l9-5.5z";
const PAUSE_ICON = "M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z";

// A page exported as a demo carries a tag that says so; see orbitect.apps.web.demo.
const demo = document.querySelector('meta[name="orbitect-mode"][content="demo"]') !== null;
const api = demo ? createStaticApi() : createApi();
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const form = $("mission");

const state = {
  mode: "mission", // "mission" plans a flight, "orbits" browses families, "routes" compares
  browser: null,
  comparer: null,
  options: null,
  solve: null, // the orbitect.solve/1 document on show
  pending: null, // AbortController of the solve being waited for
  orbitRequest: 0,
  time: 0,
  playing: false,
  revealing: false,
};

let viewer = null;
try {
  viewer = new Viewer($("view"), $("labels"), { reducedMotion });
} catch (cause) {
  console.error(cause);
  showError("This browser could not start the 3D view. The numbers still work.");
}

// --- Form ------------------------------------------------------------------------------

function fillSelect(select, entries, chosen) {
  select.replaceChildren(
    ...entries.map(({ id, label }) => {
      const option = new Option(label, id);
      option.selected = id === chosen;
      return option;
    }),
  );
}

function applyDefaults() {
  const { defaults } = state.options;
  $("start").value = defaults.start;
  $("destination").value = defaults.destination;
  // Older documents have no propellant on board: that field then starts empty.
  for (const name of VEHICLE_FIELDS) $(name).value = defaults.vehicle[name] ?? "";
  // The share of power that reaches the jet is a fraction in the API, a percent here.
  const efficiency = defaults.vehicle.efficiency;
  $("efficiency_pct").value = efficiency === undefined ? "" : String(Math.round(efficiency * 1000) / 10);
  describeImpulse();
  for (const name of OPTION_FIELDS) $(name).value = defaults.options[name];
  $("free_departure").value = String(defaults.options.free_departure);
  if (state.options.engines) {
    $("engine").value = defaults.options.engine;
    $("minimize").value = defaults.options.minimize;
    $("track_mass").checked = Boolean(defaults.options.track_mass);
    $("cross_check").checked = Boolean(defaults.options.cross_check);
    settleEngine();
  }
  if (state.options.moon_field_degrees) $("moon_field_degree").value = String(defaults.options.moon_field_degree ?? 0);
  // Older documents have no model switch: those fields stay hidden.
  const models = state.options.models;
  $("model").closest(".field").hidden = !models;
  $("departure_date").closest(".field").hidden = !models;
  if (models) {
    $("model").value = defaults.options.model;
    $("departure_date").value = String(defaults.options.departure_utc).slice(0, 10);
    describeModel();
  }
}

function describeChoices() {
  const start = state.options.starts.find((entry) => entry.id === $("start").value);
  const destination = state.options.destinations.find(
    (entry) => entry.id === $("destination").value,
  );
  $("start-hint").textContent = start ? start.description : "";
  $("destination-hint").textContent = destination ? destination.description : "";
}

/** The vehicle's numbers as the API takes them, the jet's share of power as a fraction. */
function vehicleFields() {
  const vehicle = Object.fromEntries(VEHICLE_FIELDS.map((name) => [name, Number($(name).value)]));
  if (state.options.defaults.vehicle.efficiency !== undefined) {
    vehicle.efficiency = Number($("efficiency_pct").value) / 100;
  } else {
    // An older server knows nothing of the electric engine.
    for (const name of ["power_w", "isp_min_s", "isp_max_s"]) delete vehicle[name];
  }
  return vehicle;
}

function readMission() {
  const number = (name) => Number($(name).value);
  return {
    start: $("start").value,
    destination: $("destination").value,
    vehicle: vehicleFields(),
    options: {
      ...Object.fromEntries(OPTION_FIELDS.map((name) => [name, number(name)])),
      free_departure: $("free_departure").value === "true",
      engine: $("engine").value,
      track_mass: $("track_mass").checked,
      minimize: $("minimize").value,
      cross_check: $("cross_check").checked,
      ...(state.options.real_system_available !== undefined
        ? { hold_band: $("engine").value === "electric" && !$("hold-band-field").hidden && $("hold_band").checked }
        : {}),
      // Always sent, false where it is not offered: the demo matches answers on every option.
      ...(state.options.real_system_available !== undefined
        ? { real_system: !$("real-system-field").hidden && $("real_system").checked }
        : {}),
      // Always sent where offered, false where hidden: the demo matches answers on every option.
      ...(state.options.defaults.options.on_off !== undefined
        ? { on_off: !$("on-off-field").hidden && $("on_off").checked }
        : {}),
      // The spread of errors: always sent where offered, so the demo can match on it.
      ...(state.options.defaults.options.robust !== undefined
        ? {
            robust: !$("robust-field").hidden && $("robust").checked,
            robust_thrust_pct: Number($("robust_thrust_pct").value),
            robust_pointing_deg: Number($("robust_pointing_deg").value),
            robust_delay_hours: Number($("robust_delay_hours").value),
            robust_outage_hours: Number($("robust_outage_hours").value),
          }
        : {}),
      ...(state.options.moon_field_degrees
        ? { moon_field_degree: $("moon-field-field").hidden ? 0 : Number($("moon_field_degree").value) }
        : {}),
      ...(state.options.models
        ? { model: $("model").value, departure_utc: `${$("departure_date").value}T00:00:00` }
        : {}),
    },
  };
}

/**
 * Keep the engine choices consistent: only thrusters minimize something other than
 * propellant, and the mass is carried for any engine but instant burns, minimizing
 * propellant or flight time. Says what is chosen.
 */
/** The exhaust velocity as a specific impulse, which is how engines are often sold. */
function describeImpulse() {
  const ve = Number($("exhaust_velocity_ms").value);
  $("isp-hint").textContent = ve > 0 ? `A specific impulse of ${formatNumber(ve / STANDARD_GRAVITY, 0)} s` : "";
}

/** Say what the chosen model is. */
function describeModel() {
  const model = (state.options.models ?? []).find((entry) => entry.id === $("model").value);
  $("model-hint").textContent = model ? model.description : "";
}

/** What the electric engine's power and band of specific impulse give in thrust. */
function describeElectric() {
  const number = (id) => Number($(id).value);
  const range = electricThrust(
    number("power_w"),
    number("efficiency_pct") / 100,
    number("isp_min_s"),
    number("isp_max_s"),
  );
  $("electric-hint").textContent = range
    ? `A typical Hall thruster fires at 1,500 to 3,000 s. At this power and band it pushes ` +
      `${formatNumber(range.low_n, 3)} to ${formatNumber(range.high_n, 3)} N, ` +
      `and never more than the thrust above.`
    : "";
}

function settleEngine() {
  const thrusters = $("engine").value === "thrusters";
  const instant = $("engine").value === "instant";
  const electric = $("engine").value === "electric";
  if (!thrusters) $("minimize").value = "propellant";
  $("minimize").disabled = !thrusters;
  // Thrust energy is not a cost for a spacecraft that gets lighter; flight time is.
  const massAllowed = !instant && $("minimize").value !== "energy";
  if (!massAllowed) $("track_mass").checked = false;
  // The electric engine always carries the mass.
  if (electric) $("track_mass").checked = true;
  $("track_mass").disabled = !massAllowed || electric;
  // Power is the electric engine's; it picks its own exhaust velocity.
  $("power-field").hidden = !electric;
  $("efficiency-field").hidden = !electric;
  $("isp-min-field").hidden = !electric;
  $("isp-max-field").hidden = !electric;
  $("electric-hint").hidden = !electric;
  if (electric) describeElectric();
  $("exhaust-field").hidden = electric;
  // A robust plan: thrusters or one engine, with the Earth and the Moon alone.
  $("robust-field").hidden = !(state.options.defaults.options.robust !== undefined && ["thrusters", "single"].includes($("engine").value));
  // An engine that cannot throttle: one engine that points anywhere, live only.
  $("on-off-field").hidden = !(api && api.mode === "live" && $("engine").value === "single");
  $("tank-hint").textContent = tankHint($("track_mass").checked);
  const find = (list, id) => list.find((entry) => entry.id === id);
  const engine = find(state.options.engines ?? [], $("engine").value);
  const goal = find(state.options.minimize ?? [], $("minimize").value);
  $("engine-hint").textContent = [engine && engine.description, thrusters && goal && goal.description]
    .filter(Boolean)
    .join(" ");
}

function showError(message, details = {}) {
  $("error").textContent = message;
  $("error").hidden = !message;
  // Where no trajectory was found, the least thrust the flight needs can be drawn.
  const least = message ? details.least_thrust : null;
  state.leastThrust = least && least.path ? least : null;
  $("least-thrust").hidden = !state.leastThrust;
  $("least-thrust-note").textContent = state.leastThrust ? leastThrustNote(state.leastThrust) : "";
}

function showStatus(message) {
  $("status").textContent = message;
  $("status").hidden = !message;
}

// --- Scene that follows the form ---------------------------------------------------------

function moonCenter() {
  return state.options.system.bodies.find((body) => body.name === "Moon").position_km;
}

function drawKeepout() {
  if (!viewer) return;
  const radius = Number($("keepout_km").value);
  viewer.setKeepout(moonCenter(), Number.isFinite(radius) ? radius : 0);
}

async function drawStartOrbit({ refit }) {
  if (!viewer) return;
  const request = ++state.orbitRequest;
  try {
    const orbit = await api.orbit($("start").value);
    if (request !== state.orbitRequest) return; // a newer choice has taken over
    viewer.setStartOrbit(orbit);
    if (refit) viewer.fit("system", { animate: refit === "animate" });
  } catch (error) {
    if (request === state.orbitRequest) showError(error.message);
  }
}

/** Anything on screen from an earlier solve no longer matches the form: clear it. */
/**
 * Draw the forbidden region at the flight's own energy: as it leaves ("start"),
 * once its last burn is done ("end"), or not at all ("off"). After the last burn
 * it shows whether the way back in is open.
 */
async function showFlightHill(when) {
  for (const name of ["off", "start", "end"]) {
    $(`flight-hill-${name}`).setAttribute("aria-pressed", String(name === when));
  }
  const said = $("flight-hill-said");
  const jacobi = state.solve && state.solve.jacobi_nd ? state.solve.jacobi_nd[when] : undefined;
  if (when === "off" || jacobi === undefined) {
    said.hidden = true;
    if (viewer) viewer.setHill(null);
    return;
  }
  try {
    const hill = await api.hill(jacobi);
    if (!state.solve) return;
    const words = describeHill(hill);
    said.textContent = `${words.headline}. ${words.reach} ${words.lines.slice(0, 3).join(". ")}.` +
      (words.note ? ` ${words.note}` : "");
    said.hidden = false;
    if (viewer) viewer.setHill(hill);
  } catch (error) {
    said.textContent = error.message;
    said.hidden = false;
  }
}

function clearResult() {
  showFlightHill("off");
  if (state.pending) state.pending.abort();
  state.pending = null;
  state.solve = null;
  state.playing = false;
  state.revealing = false;
  $("result").hidden = true;
  $("timeline").hidden = true;
  $("fit-flight").disabled = true;
  $("solve").disabled = false;
  showStatus("");
  showError("");
  if (viewer) {
    viewer.setTrajectory(null);
    viewer.setSun(null);
    viewer.setTarget(0, "");
    measurePanel();
  }
}

// --- Result ------------------------------------------------------------------------------

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** One report: a question, its pass or fail answer, and the checks behind it. */
function reportElement(report) {
  const failed = report.checks.filter((check) => !check.passed).length;
  const details = element("details", `checks report ${report.passed ? "pass" : "fail"}`);
  details.dataset.report = report.id;
  details.open = failed > 0;
  const count = failed
    ? `${failed} of ${report.checks.length} checks failed`
    : `${report.checks.length} checks`;
  const summary = element("summary");
  summary.append(
    element("span", "title", report.title),
    element("span", "count", count),
    element("span", "mark", report.passed ? "Pass" : "Fail"),
  );
  const list = element("ul", "check-list");
  list.append(
    ...report.checks.map((check) => {
      const { label, unit } = splitUnit(check.name);
      const tail = unit ? ` ${unit}` : "";
      const item = element("li", check.passed ? "pass" : "fail");
      item.append(
        element("span", "name", label),
        element("span", "mark", check.passed ? "Pass" : "Fail"),
        element(
          "span",
          "detail",
          `Measured ${formatMeasured(check.value)}${tail}; needs ${formatLimit(check.desired)}${tail}`,
        ),
      );
      return item;
    }),
  );
  details.append(summary, element("p", "hint", report.method), list);
  return details;
}

/** The engine behind the propellant, in a few words ending in a full stop and a space. */
function engineWords(request, tanks) {
  const { vehicle, options } = request;
  if (options.engine === "electric") {
    const effective = tanks && tanks.effective_exhaust_velocity_ms;
    const average = effective
      ? `, on average ${formatNumber(effective, 0)} m/s exhaust velocity ` +
        `(${formatNumber(effective / STANDARD_GRAVITY, 0)} s specific impulse)`
      : "";
    return `with an electric engine of ${formatNumber(vehicle.power_w, 0)} W${average}${ispWords(tanks)}. `;
  }
  return `with ${formatNumber(vehicle.exhaust_velocity_ms, 0)} m/s exhaust velocity. `;
}

/** A list item with a PASS or FAIL mark, for a coast's verdict. */
function verdictRow({ model, passed, text }) {
  const row = element("li", passed ? "pass" : "fail");
  row.dataset.model = model;
  row.append(element("span", "mark", passed ? "PASS" : "FAIL"), element("span", "", text));
  return row;
}

/** When to leave: a month of departure dates in the real solar system, drawn and said. */
function showSweep(doc) {
  const svg = $("sweep-chart");
  const width = 320;
  const height = 180;
  const { marks, gaps, reference_y: ref, cheapest, low, high } = sweepMarks(doc, width, height);
  const NS = "http://www.w3.org/2000/svg";
  const shape = (tag, attributes, text) => {
    const node = document.createElementNS(NS, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const parts = [shape("line", { class: "reference", x1: 20, x2: width - 20, y1: ref, y2: ref })];
  marks.forEach((mark, i) => {
    const dot = shape("circle", { class: mark.passed ? "pass" : "fail", cx: mark.x, cy: mark.y, r: i === cheapest ? 6 : 4 });
    dot.dataset.date = mark.date;
    dot.append(shape("title", {}, `${shortDate(mark.date)}: ${Math.round(mark.value)} m/s`));
    parts.push(dot);
    parts.push(shape("text", { class: "axis", x: mark.x, y: height - 6, "text-anchor": "middle" }, shortDate(mark.date)));
  });
  if (cheapest >= 0) {
    const best = marks[cheapest];
    parts.push(shape("circle", { class: "best", cx: best.x, cy: best.y, r: 9 }));
  }
  for (const gap of gaps) {
    const cross = shape("text", { class: "gap", x: gap.x, y: height - 22, "text-anchor": "middle" }, "×");
    cross.dataset.date = gap.date;
    parts.push(cross, shape("text", { class: "axis", x: gap.x, y: height - 6, "text-anchor": "middle" }, shortDate(gap.date)));
  }
  parts.push(
    shape("text", { class: "axis", x: 2, y: 12 }, `${Math.round(high)} m/s`),
    shape("text", { class: "axis", x: 2, y: height - 30 }, `${Math.round(low)} m/s`),
  );
  svg.replaceChildren(...parts);
  svg.removeAttribute("hidden"); // an SVG element has no hidden property to set
  $("sweep-said").replaceChildren(...describeSweep(doc).map((line) => element("li", "", line)));
}

async function loadSweep(job) {
  $("sweep-error").hidden = true;
  $("sweep-status").hidden = false;
  $("sweep-status").textContent = job ? "Sweeping a month of dates: about an hour" : "Loading the month";
  try {
    const doc = job
      ? await api.sweepJob(readMission(), {
          onUpdate: (update) => {
            if (update.progress) $("sweep-status").textContent = update.progress.message;
          },
        })
      : await api.sweep();
    showSweep(doc);
  } catch (error) {
    $("sweep-error").textContent = error.message;
    $("sweep-error").hidden = false;
  } finally {
    $("sweep-status").hidden = true;
  }
}

/** If the engine stopped early: a summary per model, a stop to choose and its coasts. */
function showStops(stops) {
  $("stops").hidden = stops.length === 0;
  $("stop-summary").replaceChildren(...describeStops(stops).map(verdictRow));
  const choose = (index) => {
    $("stop-choices")
      .querySelectorAll("button")
      .forEach((button, i) => button.setAttribute("aria-pressed", String(i === index)));
    $("stop-rows").replaceChildren(...stopRows(stops[index]).map(verdictRow));
    viewer?.showStop(index < 0 ? null : stops[index].coasts[0].path);
  };
  $("stop-choices").replaceChildren(
    ...stops.map((stop, index) => {
      const button = element("button", "", stopLabel(stop));
      button.type = "button";
      button.addEventListener("click", () => choose(index));
      return button;
    }),
  );
  choose(-1);
}

function showResult(solve, { reveal = true } = {}) {
  const { summary, reports, prices, measures, solver, request, control } = solve;
  $("badge").className = `badge ${summary.passed ? "pass" : "fail"}`;
  $("badge-mark").textContent = summary.passed ? "PASS" : "FAIL";
  $("verdict").textContent = summary.verdict;
  $("delta-v").textContent = formatNumber(summary.delta_v_ms, 1);
  $("propellant").textContent = formatNumber(summary.propellant_kg, 1);
  $("duration").textContent = formatNumber(summary.duration_days, 1);
  // Hours in shadow beside the delta-v and days, where the document says.
  $("shadow-metric").hidden = !solve.sunlight;
  $("shadow-hours").textContent = solve.sunlight ? formatNumber(solve.sunlight.shadow_hours, 1) : "";

  const burns = burnIntervals(control.t_days, control.acceleration_ms2, control.limit_ms2);
  const count = burns.length === 1 ? "one burn" : `${burns.length} burns`;
  const shift = summary.departure_days;
  const leaves =
    Math.abs(shift) < 0.005
      ? ""
      : ` Leaves the orbit ${formatNumber(Math.abs(shift), 1)} days ` +
        `${shift < 0 ? "before" : "after"} the marked start.`;
  $("burn-summary").textContent =
    `Thrusting for ${formatNumber(burnTime(burns), 1)} of ${formatNumber(summary.duration_days, 1)} days, ` +
    `in ${count}.${leaves} Propellant is for a ${formatNumber(request.vehicle.mass_kg, 0)} kg spacecraft ` +
    engineWords(request, solve.propellant) +
    propellantBasis(request.options, measures);
  // The indirect method's second opinion, when it was asked for.
  const second = solve.cross_check;
  $("cross-check").hidden = !second;
  if (second) $("cross-check").textContent = `Indirect cross-check: ${second.note}`;
  // The electric engine held to its band inside the solve: what it reached, in plain words.
  const band = solve.band;
  $("band-held").hidden = !band;
  if (band) {
    const steps = band.steps
      .map((step) => `${Math.round(step.ceiling_ms).toLocaleString("en-US")} m/s ${step.converged ? "settled" : "did not settle"}`)
      .join(", ");
    $("band-held").textContent = `${band.held ? "PASS" : "FAIL"} · ${band.note} Steps: ${steps}.`;
  }
  // The answer solved again in the real solar system, beside this one, and drawn on request.
  const real = realSystemView(solve.real_system, solve.summary);
  $("real-system").hidden = !real;
  $("real-system-row").replaceChildren(
    ...(real
      ? [
          (() => {
            const row = verdictRow({ model: "real", ...real });
            if (solve.real_system.path) {
              const draw = element("button", "draw", "Draw");
              draw.type = "button";
              draw.addEventListener("click", () => viewer?.showStop(solve.real_system.path));
              row.append(draw);
            }
            return row;
          })(),
        ]
      : []),
  );
  // Beside every direct answer, the low-energy baseline; and a fresh search area.
  $("sunlight").textContent = sunlightLine(solve.sunlight);
  $("sunlight").hidden = !solve.sunlight;
  $("baseline").textContent = baselineLine(solve.baseline);
  $("baseline").hidden = !solve.baseline;
  $("search-result").hidden = true;
  $("search-error").hidden = true;
  // A plan that survives the spread of errors, beside this one, with each test case.
  const sturdy = robustView(solve.robust);
  $("robust-result").hidden = !sturdy;
  $("robust-row").replaceChildren(...(sturdy ? [verdictRow({ model: "robust", ...sturdy })] : []));
  const cases = (solve.robust && solve.robust.cases) || [];
  $("robust-draw").hidden = !(solve.robust && solve.robust.plan_path);
  $("robust-cases-box").hidden = cases.length === 0;
  $("robust-cases")
    .querySelector("tbody")
    .replaceChildren(
      ...cases.map((c) => {
        const row = element("tr", c.passed ? "pass" : "fail");
        row.append(
          element("td", "", c.case),
          element("td", c.nominal_passed ? "pass" : "fail", c.nominal_passed ? "PASS" : "FAIL"),
          element("td", c.passed ? "pass" : "fail", c.passed ? "PASS" : "FAIL"),
        );
        return row;
      }),
    );
  // The answer solved again with the engine only on or off, beside this one.
  const switched = onOffView(solve.on_off);
  $("on-off").hidden = !switched;
  $("on-off-row").replaceChildren(
    ...(switched
      ? [
          (() => {
            const row = verdictRow({ model: "on-off", ...switched });
            if (solve.on_off.path) {
              const draw = element("button", "draw", "Draw");
              draw.type = "button";
              draw.addEventListener("click", () => viewer?.showStop(solve.on_off.path));
              row.append(draw);
            }
            return row;
          })(),
        ]
      : []),
  );
  // The answer solved again with the Moon's measured gravity, beside this one.
  const lumpy = moonFieldView(solve.moon_field);
  $("field-solve").hidden = !lumpy;
  $("field-solve-row").replaceChildren(
    ...(lumpy
      ? [
          (() => {
            const row = verdictRow({ model: "moon-field", ...lumpy });
            if (solve.moon_field.path) {
              const draw = element("button", "draw", "Draw");
              draw.type = "button";
              draw.addEventListener("click", () => viewer?.showStop(solve.moon_field.path));
              row.append(draw);
            }
            return row;
          })(),
        ]
      : []),
  );
  // After the engine is off: each coast's pass or fail, in plain words, with
  // the full ephemeris as a third when the extra is installed. Each can be drawn.
  const dated = ephemerisView(solve.ephemeris);
  const coasts = [...(solve.coasts ?? []), ...(solve.ephemeris?.coast ? [solve.ephemeris.coast] : [])];
  $("coasts").hidden = coasts.length === 0;
  $("coast-rows").replaceChildren(
    ...coasts.map((coast) => {
      const text = coast.model === "ephemeris" ? dated.coast.text : `${coast.label}: ${coast.verdict}.`;
      const row = verdictRow({ model: coast.model, passed: coast.passed, text });
      const draw = element("button", "draw", "Draw");
      draw.type = "button";
      draw.setAttribute("aria-label", `Draw the coast: ${coast.label}`);
      draw.addEventListener("click", () => viewer?.showStop(coast.path));
      row.append(draw);
      return row;
    }),
  );
  $("ephemeris-note").textContent = dated.note;
  $("ephemeris-note").hidden = !dated.note;
  $("moon-field").replaceChildren(...(dated.field ? [verdictRow(dated.field)] : []));
  $("moon-field").hidden = !dated.field;
  showStops(solve.stops ?? []);
  // The tanks: what is left at arrival, or a plain fail when there is too little.
  const tanks = solve.propellant;
  $("propellant-left").hidden = !tanks;
  if (tanks) {
    $("propellant-left").className = `tanks ${tanks.passed ? "pass" : "fail"}`;
    $("propellant-left").textContent = tanks.passed
      ? `${formatNumber(tanks.left_kg, 1)} kg of the ${formatNumber(tanks.on_board_kg, 0)} kg on board is left at arrival.`
      : `Fail: the flight needs ${formatNumber(tanks.burned_kg, 1)} kg, ` +
        `${formatNumber(-tanks.left_kg, 1)} kg more than the ${formatNumber(tanks.on_board_kg, 0)} kg on board. ` +
        "This was checked after the solve; let the spacecraft get lighter as it burns to make the tanks a limit.";
    if (tanks.passed && tanks.enforced) $("propellant-left").textContent += " The solver kept to the tanks.";
  }

  $("reports").replaceChildren(...reports.map(reportElement));
  $("prices").hidden = prices.length === 0;
  $("price-rows").replaceChildren(
    ...prices.map((price) => {
      const reached = price.value > 0;
      const item = element("li", reached ? "priced" : "free");
      item.append(
        element("span", "name", price.name),
        element("span", "price", `${formatMeasured(price.value)} ${formatUnit(price.unit)}`),
        element("span", "detail", reached ? `On the limit: ${price.active}` : "Not reached"),
      );
      return item;
    }),
  );
  $("measure-rows").replaceChildren(
    ...[
      ["Minimized", measures.minimized, ""],
      ["Delta-v", formatNumber(measures.delta_v_ms, 1), "m/s"],
      ["Per-axis thrust effort", formatNumber(measures.per_axis_effort_ms, 1), "m/s"],
      ["Thrust energy", formatMeasured(measures.thrust_energy_m2s3), "m²/s³"],
      ["Flight time", formatNumber(measures.flight_days, 1), "days"],
    ].flatMap(([name, value, unit]) => [
      element("dt", "", name),
      element("dd", "", unit ? `${value} ${unit}` : value),
    ]),
  );
  $("solver-line").textContent =
    `${solver.method} · ${formatNumber(solver.nodes, 0)} points · ` +
    `${solver.converged ? "converged" : `stopped: ${solver.status}`}`;
  $("result").hidden = false;
  if (reveal) {
    $("result").scrollIntoView({ block: "nearest", behavior: reducedMotion ? "auto" : "smooth" });
  }

  // Timeline: burns as blocks along the scrubber.
  const end = summary.duration_days;
  $("time").max = end;
  $("burns").replaceChildren(
    ...burns.map(([from, to]) => {
      const block = document.createElement("i");
      block.style.left = `${(100 * from) / end}%`;
      block.style.width = `${(100 * (to - from)) / end}%`;
      return block;
    }),
  );
  $("timeline").hidden = false;
  $("fit-flight").disabled = false;

  if (viewer) {
    measurePanel();
    viewer.setTarget(
      solve.scene.target.radius_km,
      `${formatNumber(solve.scene.target.radius_km / 1e6, 1)} million km`,
    );
    viewer.setTrajectory(solve);
    viewer.setSun(solve.model?.sun ?? null);
    viewer.fit("flight");
  }
  // Watch it appear: the path draws itself from the start, then waits at the end.
  if (reducedMotion || !reveal) {
    setTime(end);
  } else {
    state.revealing = true;
    setTime(0);
    if (viewer) viewer.setReveal(0);
  }
}

function setTime(tDays) {
  const end = state.solve ? state.solve.summary.duration_days : 0;
  state.time = Math.min(end, Math.max(0, tDays));
  $("time").value = state.time;
  const burning = viewer ? viewer.setTime(state.time) : false;
  const clock = $("clock");
  clock.replaceChildren();
  const day = document.createElement("b");
  day.textContent = `Day ${formatNumber(state.time, 1)}`;
  const phase = document.createElement("span");
  phase.className = burning ? "burning" : "";
  phase.textContent = burning ? "thrusting" : "coasting";
  const date = state.solve && state.solve.dates ? `${formatDate(state.solve.dates.departure_utc, state.time)} · ` : "";
  clock.append(day, ` of ${formatNumber(end, 1)} · ${date}`, phase);
}

function setPlaying(playing) {
  state.playing = playing;
  $("play-icon").setAttribute("d", playing ? PAUSE_ICON : PLAY_ICON);
  $("play").setAttribute("aria-label", playing ? "Pause the flight" : "Play the flight");
}

function tick(dt) {
  if (!state.solve) return;
  const end = state.solve.summary.duration_days;
  if (state.revealing) {
    const next = state.time + (dt * end) / REVEAL_SECONDS;
    setTime(next);
    viewer.setReveal(state.time);
    if (next >= end) {
      state.revealing = false;
      viewer.setReveal(end);
    }
  } else if (state.playing) {
    const next = state.time + (dt * end) / PLAY_SECONDS;
    setTime(next);
    if (next >= end) setPlaying(false);
  }
}

function stopReveal() {
  if (!state.revealing) return;
  state.revealing = false;
  if (viewer) viewer.setReveal(Infinity);
}

// --- Solve -------------------------------------------------------------------------------

async function solve() {
  clearResult();
  if (!form.reportValidity()) return;
  const pending = new AbortController();
  state.pending = pending;
  $("solve").disabled = true;
  showStatus(demo ? "Loading the answer" : "Sending the mission to the solver");
  const started = performance.now();
  try {
    const result = await api.solve(readMission(), {
      signal: pending.signal,
      onUpdate: (job) => {
        const seconds = formatElapsed((performance.now() - started) / 1000);
        const message = job.progress ? job.progress.message : "Waiting for the solver";
        showStatus(`${message} · ${seconds}`);
      },
    });
    if (state.pending !== pending) return;
    state.pending = null;
    state.solve = result;
    showStatus("");
    $("solve").disabled = false;
    // An answer that arrives while the orbit browser is open waits for the way back.
    if (state.mode === "mission") showResult(result);
  } catch (error) {
    if (error.name === "AbortError" || state.pending !== pending) return;
    state.pending = null;
    showStatus("");
    $("solve").disabled = false;
    showError(error.message, error.details ?? {});
  }
}

/** Look for a cheaper route for the mission on the form: a job of up to half an hour. */
async function searchRoutes({ longer = false } = {}) {
  const pending = new AbortController();
  state.searching = pending;
  $("search-go").disabled = true;
  $("search-longer").disabled = true;
  $("search-error").hidden = true;
  const started = performance.now();
  const status = (message) => {
    $("search-status").textContent = message;
    $("search-status").hidden = !message;
  };
  status("Sending the flight to the search");
  try {
    const doc = await api.search(readMission(), {
      longer,
      signal: pending.signal,
      onUpdate: (job) => {
        if (job.progress) status(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`);
      },
    });
    if (state.searching !== pending) return;
    const verdict = searchVerdict(doc);
    $("search-badge").className = `badge ${verdict.passed ? "pass" : "fail"}`;
    $("search-mark").textContent = verdict.passed ? "PASS" : "FAIL";
    $("search-verdict").textContent = verdict.text;
    $("search-longer-box").hidden = !offerLonger(doc.effort);
    const td = (text, className) => element("td", className ?? "", text);
    $("search-answers")
      .querySelector("tbody")
      .replaceChildren(
        ...doc.answers.map((answer, i) => {
          const row = element("tr");
          const draw = element("button", "draw", "Draw");
          draw.type = "button";
          draw.addEventListener("click", () => viewer?.showStop({ t_days: answer.path.position_km.map((_, k) => k), position_km: answer.path.position_km }));
          const cell = element("td");
          cell.append(draw);
          row.append(
            td(answer.is_local_answer ? "The answer above" : `${i + 1}`),
            td(`${answer.delta_v_ms.toFixed(1)} m/s`),
            td(answer.flight_days.toFixed(1)),
            td(answer.found === 1 ? "once" : `${answer.found} times`),
            cell,
          );
          return row;
        }),
      );
    $("search-solves")
      .querySelector("tbody")
      .replaceChildren(
        ...doc.solves.map((row) => {
          const tr = element("tr");
          tr.append(
            td(String(row.run)),
            td(row.kind),
            td(row.converged ? "PASS" : "FAIL", row.converged ? "pass" : "fail"),
            td(row.flies ? "PASS" : "FAIL", row.flies ? "pass" : "fail"),
            td(row.delta_v_ms === null || row.delta_v_ms === undefined ? "n/a" : `${row.delta_v_ms.toFixed(1)} m/s`),
            td(`${Math.round(row.time_s)} s`),
          );
          return tr;
        }),
      );
    $("search-result").hidden = false;
  } catch (error) {
    if (error.name === "AbortError" || state.searching !== pending) return;
    $("search-error").textContent = error.message;
    $("search-error").hidden = false;
  } finally {
    if (state.searching === pending) {
      state.searching = null;
      status("");
      $("search-go").disabled = false;
      $("search-longer").disabled = false;
    }
  }
}

// --- Start up ------------------------------------------------------------------------------

/** Tell the view how much of the screen the panel and the bar along the bottom cover. */
function measurePanel() {
  if (!viewer) return;
  const panel = $("panel").getBoundingClientRect();
  // Docked at the side on wide screens, a sheet along the bottom on narrow ones.
  const side = panel.width < window.innerWidth * 0.7;
  const bar = [$("timeline"), $("along")].find((element) => !element.hidden);
  const barTop = bar ? bar.getBoundingClientRect().top : window.innerHeight;
  viewer.setInsets({
    left: side ? panel.right : 0,
    bottom: window.innerHeight - (side ? barTop : Math.min(barTop, panel.top)),
  });
}

// --- Two modes -----------------------------------------------------------------------------

/** The address says which tab is open, so a link can point at a family. */
function modeFromAddress() {
  if (window.location.hash === "#routes") return { mode: "routes", view: null };
  const match = /^#orbits(?:\/(.+))?$/.exec(window.location.hash);
  return match ? { mode: "orbits", view: parseView(match[1]) } : { mode: "mission", view: null };
}

function writeAddress(view = null) {
  const orbits = `#orbits${view ? `/${viewKey(view)}` : ""}`;
  const hash = { orbits, routes: "#routes" }[state.mode] ?? "";
  if (hash !== window.location.hash) {
    window.history.replaceState(null, "", hash || window.location.pathname + window.location.search);
  }
}

async function setMode(mode, view = null) {
  const before = state.mode;
  state.mode = mode;
  document.body.dataset.mode = mode;
  for (const name of ["mission", "orbits", "routes", "earth", "problems", "design", "leave", "keep", "budget"]) {
    $(`tab-${name}`).setAttribute("aria-selected", String(name === mode));
    $(`${name}-pane`).hidden = name !== mode;
  }
  if (before === "orbits" && mode !== "orbits") state.browser.leave();
  if (before === "mission" && mode !== "mission") showFlightHill("off");
  if (before === "routes" && mode !== "routes") state.comparer.leave();
  if (before === "earth" && mode !== "earth") state.earth.leave();
  if (before === "problems" && mode !== "problems") {
    state.problems.leave();
    state.learn.leave();
  }
  if (before === "design" && mode !== "design") state.design.leave();
  if (before === "leave" && mode !== "leave") state.leave.leave();
  if (before === "keep" && mode !== "keep") state.keep.leave();
  if (before === "budget" && mode !== "budget") state.budget.leave();
  if (mode === "leave" || mode === "design" || mode === "keep") {
    // The 3D view stays: the two orbits and a route are drawn in it.
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    if (viewer) {
      viewer.setTrajectory(null);
      viewer.setSun(null);
      viewer.setTarget(0, "");
      viewer.setStartOrbit(null);
    }
    writeAddress();
    ({ leave: state.leave, design: state.design, keep: state.keep })[mode].enter();
  } else if (mode === "budget") {
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    writeAddress();
    state.budget.enter();
  } else if (mode === "problems") {
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    writeAddress();
    state.problems.enter();
  } else if (mode === "earth") {
    // An Earth-centered drawing, not the Earth-Moon scene.
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    writeAddress();
    state.earth.enter();
  } else if (mode === "routes") {
    // A chart, not a scene: the flight on show waits for the way back.
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    writeAddress();
    state.comparer.enter();
  } else if (mode === "orbits") {
    // Hand the view over: the flight and its start orbit come back with the other tab.
    setPlaying(false);
    stopReveal();
    $("timeline").hidden = true;
    if (viewer) {
      viewer.setTrajectory(null);
      viewer.setSun(null);
      viewer.setTarget(0, "");
      viewer.setStartOrbit(null);
    }
    writeAddress(view ?? state.browser.view);
    await state.browser.enter(view);
  } else {
    writeAddress();
    drawKeepout();
    if (state.solve) showResult(state.solve, { reveal: false });
    await drawStartOrbit({ refit: state.solve ? false : "animate" });
    measurePanel();
  }
}

async function start() {
  try {
    state.options = await api.options();
  } catch (error) {
    showError(error.message);
    $("solve").disabled = true;
    return;
  }
  const { options } = state;
  fillSelect($("start"), options.starts, options.defaults.start);
  fillSelect($("destination"), options.destinations, options.defaults.destination);
  // Older documents have no engine choices: those fields stay at thrusters.
  fillSelect($("engine"), options.engines ?? [{ id: "thrusters", label: "Thrusters on each axis" }], "thrusters");
  if (options.models) fillSelect($("model"), options.models, "cr3bp");
  // The Moon's measured gravity: a point by default, else a degree.
  if (options.moon_field_degrees) {
    fillSelect(
      $("moon_field_degree"),
      [
        { id: "0", label: "A point (the usual model)" },
        ...options.moon_field_degrees.map((degree) => ({ id: String(degree), label: `Measured, to degree ${degree}` })),
      ],
      "0",
    );
  }
  $("moon-field-field").hidden = !options.moon_field_degrees;
  // Solving again in the real solar system: live only, where the extra is installed.
  $("real-system-field").hidden = !(options.real_system_available && api.mode === "live");
  $("sweep-run").hidden = $("real-system-field").hidden;
  // Holding the band inside the solve: live only, with an engine whose band it is.
  const bandOffered = () => {
    $("hold-band-field").hidden = !(api.mode === "live" && $("engine").value === "electric");
  };
  $("engine").addEventListener("change", bandOffered);
  bandOffered();
  fillSelect($("minimize"), options.minimize ?? [{ id: "propellant", label: "Propellant" }], "propellant");
  $("keepout_km").min = options.limits.keepout_km.min;
  $("max_days").min = options.limits.max_days.min;
  $("max_days").max = options.limits.max_days.max;
  applyDefaults();
  describeChoices();
  if (demo) {
    // Answers exist only for the default spacecraft and limits.
    $("demo-note").hidden = false;
    $("settings").disabled = true;
    $("reset").hidden = true;
  }
  if (viewer) {
    viewer.setSystem(options.system);
    viewer.onTick = tick;
    measurePanel();
  }
  state.browser = createBrowser({
    api,
    viewer,
    options,
    onChange: (view) => writeAddress(view),
    onLayout: measurePanel,
  });
  state.comparer = createComparer({
    api,
    readMission,
    locked: demo,
    describeTrip: () => {
      const name = (select) => select.options[select.selectedIndex].textContent;
      return `From the ${name($("start"))}. Destination: ${name($("destination"))}.`;
    },
  });
  state.earth = createEarthPage({ api });
  state.problems = createProblemsPage({ api });
  state.leave = createLeavePage({
    api,
    viewer,
    orbits: state.options.starts.map((start) => ({ id: start.id, label: start.label })),
  });
  state.budget = createBudgetPage({ api });
  state.learn = createLearnPage({ api });
  state.keep = createKeepingPage({
    api,
    viewer,
    orbits: state.options.keeping_orbits ?? [],
    onAddLeg: (leg) => {
      state.budget.addLeg(leg);
      setMode("budget");
    },
  });
  $("tab-keep").hidden = !state.options.keeping_orbits;
  $("tab-budget").hidden = !state.options.keeping_orbits;
  state.design = createDesignPage({
    api,
    viewer,
    orbits: state.options.starts.map((start) => ({ id: start.id, label: start.label })),
  });
  const opening = modeFromAddress();
  if (opening.mode === "routes") {
    drawKeepout();
    await drawStartOrbit({ refit: "jump" });
    setMode("routes");
  } else if (opening.mode === "orbits") {
    if (viewer) viewer.fit("system", { animate: false });
    // The page is ready before the family is: a computed one can take a minute.
    setMode("orbits", opening.view);
  } else {
    drawKeepout();
    await drawStartOrbit({ refit: "jump" });
  }
  $("tab-mission").addEventListener("click", () => state.mode !== "mission" && setMode("mission"));
  $("tab-orbits").addEventListener("click", () => state.mode !== "orbits" && setMode("orbits"));
  $("tab-routes").addEventListener("click", () => state.mode !== "routes" && setMode("routes"));
  $("tab-earth").addEventListener("click", () => state.mode !== "earth" && setMode("earth"));
  $("tab-problems").addEventListener("click", () => state.mode !== "problems" && setMode("problems"));
  $("tab-design").addEventListener("click", () => state.mode !== "design" && setMode("design"));
  $("tab-leave").addEventListener("click", () => state.mode !== "leave" && setMode("leave"));
  $("least-thrust-draw").addEventListener("click", () => {
    if (viewer && state.leastThrust) {
      viewer.setTrajectory(null);
      viewer.showStop(state.leastThrust.path);
    }
  });
  $("search-go").addEventListener("click", () => searchRoutes());
  $("search-longer").addEventListener("click", () => searchRoutes({ longer: true }));
  $("tab-keep").addEventListener("click", () => state.mode !== "keep" && setMode("keep"));
  $("tab-budget").addEventListener("click", () => state.mode !== "budget" && setMode("budget"));
  $("sweep-show").addEventListener("click", () => loadSweep(false));
  $("sweep-run").addEventListener("click", () => loadSweep(true));

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    solve();
  });
  form.addEventListener("input", (event) => {
    clearResult();
    describeChoices();
    if (event.target.id === "start") drawStartOrbit({ refit: "animate" });
    if (event.target.id === "keepout_km") drawKeepout();
    if (["engine", "minimize", "track_mass"].includes(event.target.id)) settleEngine();
    if (["power_w", "efficiency_pct", "isp_min_s", "isp_max_s"].includes(event.target.id)) describeElectric();
    if (event.target.id === "exhaust_velocity_ms") describeImpulse();
    if (event.target.id === "model") describeModel();
  });
  for (const when of ["off", "start", "end"]) {
    $(`flight-hill-${when}`).addEventListener("click", () => showFlightHill(when));
  }
  $("reset").addEventListener("click", () => {
    const startBefore = $("start").value;
    applyDefaults();
    clearResult();
    describeChoices();
    drawKeepout();
    if ($("start").value !== startBefore) drawStartOrbit({ refit: "animate" });
  });

  $("play").addEventListener("click", () => {
    stopReveal();
    const end = state.solve.summary.duration_days;
    if (!state.playing && state.time >= end) setTime(0);
    setPlaying(!state.playing);
  });
  $("time").addEventListener("input", () => {
    stopReveal();
    setPlaying(false);
    setTime(Number($("time").value));
  });

  const frames = { rotating: $("frame-rotating"), inertial: $("frame-inertial") };
  for (const [mode, button] of Object.entries(frames)) {
    button.addEventListener("click", () => {
      for (const [other, element] of Object.entries(frames)) {
        element.setAttribute("aria-pressed", String(other === mode));
      }
      if (viewer) viewer.setFrame(mode);
    });
  }
  $("fit-system").addEventListener("click", () => viewer && viewer.fit("system"));
  $("fit-flight").addEventListener("click", () => viewer && viewer.fit("flight"));
  window.addEventListener("resize", measurePanel);
  document.documentElement.dataset.ready = "true";
}

start();
