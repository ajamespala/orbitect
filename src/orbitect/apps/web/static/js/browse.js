// The orbit browser: pick a family, see it as a ribbon of orbits, slide along it.

import { formatElapsed, formatNumber } from "./format.js";
import {
  branchMarks,
  branchPointsAt,
  countMembers,
  cssColor,
  describeBranchPoint,
  describeStability,
  groupFamilies,
  insertMembers,
  nearestMember,
  parentView,
  sliderCells,
  stabilityColor,
  staysOutside,
  viewKey,
} from "./ribbon.js";
import {
  describeHill,
  fromSlider,
  gatewayMarks,
  hillKey,
  sliderSpan,
  toSlider,
} from "./hill.js";
import {
  PARTNERS,
  describeTransfers,
  sectionBounds,
  sectionScale,
  transfersKey,
} from "./transfers.js";
import { countEndings, cssEndingColor, describePush, tubesKey } from "./tubes.js";
import { carriedVerdict } from "./carry.js";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** One check: a requirement, a pass or fail, and the numbers behind it. */
function checkElement(name, passed, detail) {
  const item = element("li", passed ? "pass" : "fail");
  item.append(
    element("span", "name", name),
    element("span", "mark", passed ? "Pass" : "Fail"),
    element("span", "detail", detail),
  );
  return item;
}

/**
 * Build the browser.
 *
 * api: the client to load families with. viewer: the 3D view, or null if it
 * could not start. options: the orbitect.options/1 document, for the Moon and the
 * default keep-out zone. onChange(view): called when the family on show changes.
 * onLayout(): called when the bar along the bottom appears or goes.
 *
 * A view says which family is on show: { id, source, branch }. source is
 * "catalog" or "computed"; branch lists the branch points taken from the family
 * named by id to reach the one on show.
 */
export function createBrowser({ api, viewer, options, onChange = () => {}, onLayout = () => {} }) {
  const moon = options.system.bodies.find((body) => body.name === "Moon");
  const state = {
    active: false,
    menu: null, // the orbitect.families/1 document
    loaded: new Map(), // view key -> orbitect.family/1 document
    view: null, // the view asked for
    family: null, // the family on show
    backdrop: null, // the family it left, if it left one
    chosen: 0, // index of the member on show
    pending: null, // AbortController of the family being waited for
    tubes: null, // the orbitect.manifold/1 document on show
    tubesKind: "unstable",
    tubesPending: null, // AbortController of the tubes being waited for
    tubesLoaded: new Map(), // tubes key -> orbitect.manifold/1 document
    // The forbidden region: on show or not, the request in flight, regions seen.
    hill: { on: false, pending: null, timer: null, gateways: null, loaded: new Map() },
    // Free transfers across the Moon: the document on show, the transfer chosen.
    transfers: { doc: null, chosen: 0, pending: null, loaded: new Map() },
    radius: options.defaults.options.keepout_km,
  };

  function showStatus(message, fraction = null) {
    $("family-status").textContent = message;
    $("family-status").hidden = !message;
    $("family-progress").hidden = !message || fraction === null;
    $("family-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function showError(message) {
    $("family-error").textContent = message;
    $("family-error").hidden = !message;
  }

  function drawKeepout() {
    if (viewer) viewer.setKeepout(moon.position_km, state.radius);
  }

  /** Show nothing: no family is loaded, or the one asked for is on its way. */
  function clear() {
    hideTubes();
    hideHill();
    hideTransfers();
    state.family = null;
    state.backdrop = null;
    $("member").hidden = true;
    $("along").hidden = true;
    $("fit-family").disabled = true;
    if (viewer) viewer.setRibbon(null);
    onLayout();
  }

  // --- One orbit ------------------------------------------------------------------------

  function describeMember() {
    const { members } = state.family;
    const member = members[state.chosen];
    const total = members.length;
    $("member-title").textContent =
      `Orbit ${state.chosen + 1} of ${total}` + (member.between ? ", found between the walk's orbits" : "");
    $("member-period").textContent = formatNumber(member.period_days, member.period_days < 10 ? 2 : 1);
    $("member-closest").textContent = formatNumber(member.moon_closest_km, 0);

    const stability = describeStability(member);
    $("member-swatch").style.background = cssColor(stabilityColor(member));
    $("member-verdict").textContent = stability.verdict;
    $("member-detail").textContent = stability.detail;
    $("member-stability").dataset.kind = stability.kind;

    // On an orbit where another family leaves, say so and offer to follow it.
    const here = branchPointsAt(state.family, state.chosen);
    $("member-branch").hidden = here.length === 0;
    $("member-branch").replaceChildren(
      ...here.map((point) => {
        const row = element("p", "", `${point.title}. ${describeBranchPoint(point).leaves}`);
        if (point.request) row.append(followButton(point));
        return row;
      }),
    );

    const closest = `${formatNumber(member.moon_closest_km, 0)} km`;
    const outside = staysOutside(member, state.radius);
    const height = member.moon_closest_km - moon.radius_km;
    $("member-checks").replaceChildren(
      checkElement(
        "Stays outside the keep-out zone",
        outside,
        `Closest pass ${closest} from the Moon's center; the zone reaches ${formatNumber(state.radius, 0)} km`,
      ),
      checkElement(
        "Clears the Moon's surface",
        height > 0,
        height > 0
          ? `Lowest point ${formatNumber(height, 0)} km above the surface`
          : `Lowest point ${formatNumber(-height, 0)} km below the surface: it would hit the Moon`,
      ),
    );
    // Its own check: flown in the model for one period, it comes back to where it began.
    if (member.closure_km !== undefined && state.family.closure_limit_km !== undefined) {
      const limit = state.family.closure_limit_km;
      const gap = member.closure_km;
      let said = `${formatNumber(gap, 1)} km from`;
      if (gap < 1e-5) said = "within 1 cm of";
      else if (gap < 1) said = `${formatNumber(gap * 1000, gap < 0.01 ? 2 : 0)} m from`;
      $("member-checks").append(
        checkElement(
          "Comes back to its start after one period",
          gap <= limit,
          `Ends ${said} where it began, flown in the model; the limit is ${formatNumber(limit, 0)} km`,
        ),
      );
    }

    const count = countMembers(members, state.radius);
    const stable = count.stable === 1 ? "1 is stable" : `${count.stable} are stable`;
    $("family-count").textContent =
      `${count.outside} of ${count.total} orbits in this family stay outside the keep-out zone, ` +
      `and ${stable}.`;

    const growth = member.stability.growth_per_revolution;
    const rows = [
      ["Jacobi constant", formatNumber(member.jacobi_nd, 4)],
      ["Stability index", formatNumber(member.stability.stability_index, 3)],
      ["An error grows, each lap", `${formatNumber(growth, growth < 100 ? 2 : 0)} times`],
      ["Along the family", `${formatNumber(member.arclength_nd, 3)} of ${formatNumber(state.family.summary.arclength_nd, 3)}`],
    ];
    $("member-numbers").replaceChildren(
      ...rows.flatMap(([name, value]) => [element("dt", "", name), element("dd", "", value)]),
    );
    $("along-readout").replaceChildren(
      element("b", "", `Orbit ${state.chosen + 1}`),
      ` of ${total} · ${formatNumber(member.period_days, 1)} days`,
    );
  }

  // --- Where an orbit leads ---------------------------------------------------------------

  function tubesStatus(message, fraction = null) {
    $("tubes-status").textContent = message;
    $("tubes-status").hidden = !message;
    $("tubes-progress").hidden = !message || fraction === null;
    $("tubes-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function tubesError(message) {
    $("tubes-error").textContent = message;
    $("tubes-error").hidden = !message;
  }

  /** Put the tubes away: another orbit was chosen, or the person asked. */
  // --- The orbit carried into the real solar system -------------------------------------

  function carryStatus(message) {
    $("carry-status").textContent = message;
    $("carry-status").hidden = !message;
  }

  function hideCarry() {
    if (state.carryPending) state.carryPending.abort();
    state.carryPending = null;
    carryStatus("");
    $("carry-error").hidden = true;
    $("carry-badge").hidden = true;
    $("carry-go").disabled = false;
    if (viewer) viewer.setDesign(null);
  }

  async function carry() {
    hideCarry();
    const member = state.family && state.family.members[state.chosen];
    if (!member) return;
    const pending = new AbortController();
    state.carryPending = pending;
    $("carry-go").disabled = true;
    const started = performance.now();
    carryStatus("Carrying the orbit into the new model");
    try {
      const doc = await api.carry(
        {
          state_nd: member.state_nd,
          period_days: member.period_days,
          model: $("carry-model").value,
          departure_utc: `${$("carry-date").value}T00:00:00`,
          revolutions: 6,
          name: `${state.family.label}, orbit ${state.chosen + 1}`,
        },
        {
          signal: pending.signal,
          onUpdate: (job) => {
            if (job.progress) carryStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`);
          },
        },
      );
      if (state.carryPending !== pending) return;
      const verdict = carriedVerdict(doc);
      $("carry-badge").className = `badge ${verdict.passed ? "pass" : "fail"}`;
      $("carry-mark").textContent = verdict.passed ? "PASS" : "FAIL";
      $("carry-verdict").textContent = verdict.text;
      $("carry-badge").hidden = false;
      if (viewer) {
        viewer.setDesign({
          from: doc.original.position_km,
          fromLabel: "Earth and Moon alone",
          to: doc.carried.position_km,
          toLabel: doc.model === "sun" ? "With the Sun" : "Real solar system",
        });
        viewer.fit("design");
      }
    } catch (error) {
      if (error.name === "AbortError" || state.carryPending !== pending) return;
      $("carry-error").textContent = error.message;
      $("carry-error").hidden = false;
    } finally {
      if (state.carryPending === pending) {
        state.carryPending = null;
        carryStatus("");
        $("carry-go").disabled = false;
      }
    }
  }

  function hideTubes() {
    hideCarry();
    if (state.tubesPending) state.tubesPending.abort();
    state.tubesPending = null;
    state.tubes = null;
    $("tubes-panel").hidden = true;
    $("tubes-show").hidden = false;
    document.body.removeAttribute("data-tubes");
    tubesStatus("");
    tubesError("");
    if (viewer) viewer.setTubes(null);
  }

  function drawTubes() {
    const tubes = state.tubes;
    const leaving = tubes.kind === "unstable";
    const total = tubes.trajectories.length;
    $("tubes-lead").textContent = leaving
      ? `${total} trajectories that drift off this orbit on their own, each flown for up to ` +
        `${formatNumber(tubes.days, 0)} days.`
      : `${total} trajectories that drift onto this orbit on their own, each followed back ` +
        `${formatNumber(tubes.days, 0)} days.`;
    const cell = (count) => element("td", count ? "" : "none", count ? String(count) : "–");
    $("tubes-endings")
      .querySelector("tbody")
      .replaceChildren(
        ...countEndings(tubes, state.radius).map(({ id, label, withZone, without }) => {
          const row = element("tr");
          row.dataset.ending = id;
          const name = element("td", "", label);
          name.style.setProperty("--dot", cssEndingColor(id));
          row.append(name, cell(withZone), cell(without));
          return row;
        }),
      );
    $("tubes-push").textContent = describePush(tubes);
    $("tubes-result").hidden = false;
    document.body.setAttribute("data-tubes", "");
    if (viewer) viewer.setTubes(tubes, { radiusKm: $("tubes-zone").checked ? state.radius : null });
  }

  async function showTubes(kind = state.tubesKind) {
    hideTransfers();
    if (state.tubesPending) state.tubesPending.abort();
    const pending = new AbortController();
    state.tubesPending = pending;
    state.tubesKind = kind;
    state.tubes = null;
    $("tubes-show").hidden = true;
    $("tubes-panel").hidden = false;
    $("tubes-result").hidden = true;
    $("tubes-unstable").setAttribute("aria-pressed", String(kind === "unstable"));
    $("tubes-stable").setAttribute("aria-pressed", String(kind === "stable"));
    tubesError("");
    if (viewer) viewer.setTubes(null);
    const member = state.family.members[state.chosen];
    const key = tubesKey(viewKey(state.view), state.chosen, kind);
    try {
      let tubes = state.tubesLoaded.get(key);
      if (!tubes) {
        tubesStatus(kind === "unstable" ? "Finding the ways off this orbit" : "Finding the ways onto this orbit");
        const started = performance.now();
        tubes = await api.tubes(
          {
            state_nd: member.state_nd,
            period_days: member.period_days,
            kind,
            name: `${state.family.label}, orbit ${state.chosen + 1}`,
          },
          {
            key,
            signal: pending.signal,
            onUpdate: (job) => {
              if (!job.progress) return;
              const seconds = formatElapsed((performance.now() - started) / 1000);
              tubesStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
            },
          },
        );
        state.tubesLoaded.set(key, tubes);
      }
      if (state.tubesPending !== pending) return;
      state.tubesPending = null;
      state.tubes = tubes;
      tubesStatus("");
      drawTubes();
      if (viewer) viewer.fit("tubes");
    } catch (error) {
      if (error.name === "AbortError" || state.tubesPending !== pending) return;
      state.tubesPending = null;
      tubesStatus("");
      tubesError(error.message);
    }
  }

  // --- Free transfers across the Moon ---------------------------------------------------

  function transfersStatus(message, fraction = null) {
    $("transfers-status").textContent = message;
    $("transfers-status").hidden = !message;
    $("transfers-progress").hidden = !message || fraction === null;
    $("transfers-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function transfersError(message) {
    $("transfers-error").textContent = message;
    $("transfers-error").hidden = !message;
  }

  /** Offer the search only on a family with a partner across the Moon. */
  function offerTransfers() {
    const view = state.view;
    const partner = view && view.branch.length === 0 ? PARTNERS[view.id] : undefined;
    $("transfers").hidden = !partner;
    if (!partner || !state.menu) return;
    const entry = state.menu.families.find((item) => item.id === partner);
    $("transfers-show").textContent = `Find free transfers to the ${entry ? entry.label : "other side"}`;
  }

  function hideTransfers() {
    const found = state.transfers;
    if (found.pending) found.pending.abort();
    state.transfers = { ...found, doc: null, chosen: 0, pending: null };
    $("transfers-panel").hidden = true;
    $("transfers-show").hidden = false;
    document.body.removeAttribute("data-transfers");
    transfersStatus("");
    transfersError("");
    if (viewer) viewer.setTransfer(null);
  }

  const SVG = "http://www.w3.org/2000/svg";
  function svg(tag, attributes = {}, text = "") {
    const node = document.createElementNS(SVG, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    return node;
  }

  /** The Poincaré section: both cuts as curves, each transfer as a ring where they meet. */
  function drawSection(doc) {
    const plot = { left: 46, top: 10, width: 264, height: 168 };
    const bounds = sectionBounds(doc);
    const scale = sectionScale(bounds, plot.width, plot.height);
    const at = (point) => {
      const [x, y] = scale(point);
      return [plot.left + x, plot.top + y];
    };
    const parts = [svg("rect", { class: "frame", x: plot.left, y: plot.top, width: plot.width, height: plot.height })];
    const ticks = (range) => [range[0], 0.5 * (range[0] + range[1]), range[1]];
    for (const value of ticks(bounds.x)) {
      const [x] = at([value, bounds.y[0]]);
      parts.push(svg("text", { class: "tick", x, y: plot.top + plot.height + 13, "text-anchor": "middle" }, formatNumber(value / 1000, 0)));
    }
    for (const value of ticks(bounds.y)) {
      const [, y] = at([bounds.x[0], value]);
      parts.push(svg("text", { class: "tick", x: plot.left - 5, y: y + 3, "text-anchor": "end" }, formatNumber(value, 0)));
    }
    parts.push(
      svg("text", { class: "axis", x: plot.left + plot.width / 2, y: 216, "text-anchor": "middle" }, "Where it crosses: thousand km from the Moon"),
      svg("text", { class: "axis", x: 10, y: plot.top + plot.height / 2, "text-anchor": "middle", transform: `rotate(-90 10 ${plot.top + plot.height / 2})` }, "Speed along the Moon's path, m/s"),
    );
    // Each crossing as a dot: joined up, points from different laps would draw false lines.
    for (const [name, points] of [["leaving", doc.cuts.leaving], ["arriving", doc.cuts.arriving]]) {
      for (const [x, y] of points.map(at)) parts.push(svg("circle", { class: `crossing ${name}`, cx: x, cy: y, r: 2.2 }));
    }
    doc.transfers.forEach((transfer, index) => {
      const [x, y] = at(transfer.section_point);
      const ring = svg("circle", {
        class: `meet${index === state.transfers.chosen ? " chosen" : ""}${transfer.free ? "" : " near"}`,
        cx: x,
        cy: y,
        r: 6,
        tabindex: 0,
        role: "button",
        "aria-label": `Transfer ${index + 1}`,
      });
      ring.addEventListener("click", () => chooseTransfer(index));
      parts.push(ring);
    });
    $("transfers-section").replaceChildren(...parts);
    $("transfers-caption").textContent =
      `${doc.section.label}. Teal: crossings of the trajectories leaving this orbit; ` +
      `pink: those arriving at the ${doc.arrival.label.replace(/ orbits$/, " orbit")}. ` +
      "Each ring is a transfer.";
  }

  function chooseTransfer(index) {
    state.transfers.chosen = index;
    drawTransfers();
  }

  function drawTransfers() {
    const { doc, chosen } = state.transfers;
    const said = describeTransfers(doc, state.radius);
    $("transfers-headline").textContent = said.headline;
    drawSection(doc);
    $("transfers-list").replaceChildren(
      ...said.rows.map((row) => {
        const item = checkElement(row.title, row.passed, row.detail);
        item.classList.add("pickable");
        if (row.index === chosen) item.classList.add("chosen");
        item.addEventListener("click", () => chooseTransfer(row.index));
        return item;
      }),
    );
    $("transfers-result").hidden = false;
    document.body.setAttribute("data-transfers", "");
    if (viewer) viewer.setTransfer(doc, chosen);
  }

  async function showTransfers() {
    const member = state.family.members[state.chosen];
    const family = state.view.id;
    const source = state.view.source;
    const key = transfersKey(family, state.chosen, source);
    hideTubes();
    $("transfers-show").hidden = true;
    $("transfers-panel").hidden = false;
    $("transfers-result").hidden = true;
    transfersError("");
    if (state.transfers.pending) state.transfers.pending.abort();
    const pending = new AbortController();
    state.transfers.pending = pending;
    try {
      let doc = state.transfers.loaded.get(key);
      if (!doc) {
        transfersStatus("Looking for free transfers");
        const started = performance.now();
        doc = await api.transfers(
          { state_nd: member.state_nd, period_days: member.period_days, family, member: state.chosen, source },
          {
            key,
            signal: pending.signal,
            onUpdate: (job) => {
              if (!job.progress) return;
              const seconds = formatElapsed((performance.now() - started) / 1000);
              transfersStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
            },
          },
        );
      }
      if (state.transfers.pending !== pending) return;
      state.transfers.pending = null;
      state.transfers.loaded.set(key, doc);
      state.transfers.doc = doc;
      state.transfers.chosen = 0;
      transfersStatus("");
      drawTransfers();
    } catch (error) {
      if (error.name === "AbortError" || state.transfers.pending !== pending) return;
      state.transfers.pending = null;
      transfersStatus("");
      let message = error.message;
      if (error.code === "not_in_demo" && api.transfersOffered) {
        // Point to an orbit of this family the demo does carry, from either source.
        const offered = (await api.transfersOffered()).filter((entry) => entry.family === family);
        const best = offered.find((entry) => entry.source === source) ?? offered[0];
        if (best) {
          const from = best.source === "computed" ? "computed from the model" : "from the catalog";
          message += ` In this demo, try orbit ${best.member + 1} of this family ${from}.`;
        }
      }
      transfersError(message);
    }
  }

  function betweenStatus(message) {
    $("between-status").textContent = message;
    $("between-status").hidden = !message;
  }

  /** Ask the engine for orbits between the walk's own, and put them in the family. */
  async function findBetween(where, waiting) {
    const family = state.family;
    const view = state.view;
    betweenStatus(waiting);
    try {
      const found = await api.member({ family: family.request, ...where });
      if (state.family !== family || state.view !== view) return;
      betweenStatus("");
      const { members, at } = insertMembers(family.members, found.orbits);
      if (at < 0) return;
      family.members = members;
      family.summary = { ...family.summary, members: members.length };
      if (viewer) viewer.setRibbon(family, { backdrop: state.backdrop });
      drawStrip();
      drawBranchPoints();
      choose(at);
    } catch (error) {
      if (error.name === "AbortError") return;
      betweenStatus(error.message);
    }
  }

  function choose(index, { moveSlider = true } = {}) {
    if (index !== state.chosen || !state.family) {
      hideTubes();
      hideTransfers();
    }
    const moved = index !== state.chosen;
    state.chosen = index;
    if (moveSlider) $("along-slider").value = state.family.members[index].arclength_nd;
    describeMember();
    if (viewer) viewer.styleRibbon(index, state.radius);
    // The forbidden region follows the chosen orbit's energy.
    if (state.hill.on && moved) showHill();
  }

  // --- Where it can never go ------------------------------------------------------------

  function hillError(message) {
    $("hill-error").textContent = message;
    $("hill-error").hidden = !message;
  }

  function hideHill() {
    if (state.hill.pending) state.hill.pending.abort();
    clearTimeout(state.hill.timer);
    state.hill = { ...state.hill, on: false, pending: null, document: null };
    $("hill-panel").hidden = true;
    $("hill-show").hidden = false;
    document.body.removeAttribute("data-hill");
    hillError("");
    if (viewer) viewer.setHill(null);
  }

  function drawHill(hill) {
    const orbit = state.family.members[state.chosen].jacobi_nd;
    const said = describeHill(hill, orbit);
    $("hill-headline").textContent = said.headline;
    $("hill-reach").textContent = said.reach;
    $("hill-lines").replaceChildren(...said.lines.map((line) => element("li", "", line)));
    $("hill-jacobi").textContent = said.jacobi;
    $("hill-note").textContent = said.note;
    $("hill-note").hidden = !said.note;
    $("hill-result").hidden = false;
    document.body.setAttribute("data-hill", "");
    if (viewer) viewer.setHill(hill);
  }

  /** Trace the region at a Jacobi constant: the chosen orbit's, unless one is given. */
  async function showHill(jacobi = null) {
    const member = state.family.members[state.chosen];
    const at = jacobi ?? member.jacobi_nd;
    state.hill.on = true;
    $("hill-show").hidden = true;
    $("hill-panel").hidden = false;
    hillError("");
    // The slider spans every gateway and this orbit's energy.
    const slider = $("hill-energy");
    const gateways = state.hill.gateways;
    if (gateways) {
      const span = sliderSpan(gateways, member.jacobi_nd);
      slider.min = toSlider(span.high);
      slider.max = toSlider(span.low);
      $("hill-marks").replaceChildren(
        ...gatewayMarks(gateways, span).map(({ name, at: where }) => {
          const mark = element("span", "", name);
          mark.style.left = `${100 * where}%`;
          return mark;
        }),
      );
    }
    if (jacobi === null) slider.value = toSlider(at);
    if (state.hill.pending) state.hill.pending.abort();
    const pending = new AbortController();
    state.hill.pending = pending;
    try {
      const key = hillKey(at);
      const hill = state.hill.loaded.get(key) ?? (await api.hill(at, { signal: pending.signal }));
      if (state.hill.pending !== pending || !state.hill.on) return;
      state.hill.pending = null;
      state.hill.loaded.set(key, hill);
      if (!state.hill.gateways) {
        // The gateways arrive with the first region; now the slider can be laid out.
        state.hill.gateways = hill.gateways_nd;
        showHill(jacobi);
        return;
      }
      drawHill(hill);
    } catch (error) {
      if (error.name === "AbortError" || state.hill.pending !== pending) return;
      state.hill.pending = null;
      hillError(error.message);
    }
  }

  // --- One family -----------------------------------------------------------------------

  function drawStrip() {
    const { members } = state.family;
    $("along-strip").replaceChildren(
      ...sliderCells(members).map(({ from, to }, i) => {
        const cell = element("i", staysOutside(members[i], state.radius) ? "" : "inside");
        cell.style.left = `${100 * from}%`;
        cell.style.width = `${100 * (to - from)}%`;
        cell.style.background = cssColor(stabilityColor(members[i]));
        return cell;
      }),
    );
  }

  function followButton(point) {
    const follow = element("button", "link follow", "Show this family");
    follow.type = "button";
    follow.addEventListener("click", () =>
      show({ id: point.request.id, source: "computed", branch: point.request.branch }),
    );
    return follow;
  }

  function goTo(arclength) {
    choose(nearestMember(state.family.members, arclength));
  }

  /** The branch points of the family on show: diamonds on the bar, rows in the panel. */
  function drawBranchPoints() {
    const family = state.family;
    $("along-marks").replaceChildren(
      ...branchMarks(family).map(({ index, at, leaves, title }) => {
        const mark = element("button", leaves ? "" : "dead");
        mark.type = "button";
        mark.style.left = `${100 * at}%`;
        mark.title = leaves ? `${title}: ${leaves}` : title;
        mark.setAttribute("aria-label", `Go to the ${title.toLowerCase()}`);
        mark.addEventListener("click", () => goTo(family.bifurcations[index].arclength_nd));
        return mark;
      }),
    );
    $("branches").hidden = family.bifurcations.length === 0;
    $("branch-list").replaceChildren(
      ...family.bifurcations.map((point) => {
        const { where, leaves } = describeBranchPoint(point);
        const item = element("li", "branch");
        item.dataset.kind = point.kind;
        const actions = element("span", "actions");
        const there = element("button", "link", "Go there");
        there.type = "button";
        there.addEventListener("click", () => goTo(point.arclength_nd));
        actions.append(there);
        if (point.request) actions.append(followButton(point));
        item.append(
          element("span", "name", point.title),
          element("span", "mark", ""),
          element("span", "detail", `${where}. ${leaves}`),
          actions,
        );
        return item;
      }),
    );
  }

  /** What is being looked at: the menu's family, or one that branched off it. */
  function describeView(view, family = null) {
    const entry = state.menu.families.find((item) => item.id === view.id);
    $("family").value = view.id;
    $("family-hint").textContent = entry ? entry.description : "";
    offerTransfers();
    const branched = view.branch.length > 0;
    // A family that left another has its own way back; the choice of source is its parent's.
    $("source-field").hidden = branched || !(entry && entry.computable);
    $("source-catalog").setAttribute("aria-pressed", String(view.source === "catalog"));
    $("source-computed").setAttribute("aria-pressed", String(view.source === "computed"));
    document.body.dataset.source = view.source;
    document.body.toggleAttribute("data-branched", branched);
    $("family-trail").hidden = !branched;
    if (branched) {
      const from = state.loaded.get(viewKey(parentView(view)));
      $("family-back").textContent = `‹ Back to ${from ? from.label : "the family it left"}`;
      $("branch-title").textContent = family ? family.label : "A family that branches off";
      $("branch-hint").textContent = family ? family.description : "";
    }
  }

  function draw(family, backdrop = null) {
    hideTubes();
    hideHill();
    hideTransfers();
    state.family = family;
    state.backdrop = backdrop;
    showStatus("");
    describeView(state.view, family);
    $("along-slider").max = family.summary.arclength_nd;
    $("family-source").textContent =
      family.source === "catalog"
        ? "Orbits from JPL's Three-Body Periodic Orbits catalog, measured by Orbitect."
        : "Orbits computed by Orbitect from the model alone.";
    $("member").hidden = false;
    $("along").hidden = false;
    $("fit-family").disabled = false;
    drawStrip();
    drawBranchPoints();
    if (viewer) viewer.setRibbon(family, { backdrop });
    // A family that left another opens where it left, at its first orbit.
    choose(0);
    onLayout();
    if (viewer) viewer.fit("family");
  }

  /** Load one family, from memory if it has been seen. Reports progress while it waits. */
  async function load(view, pending, waiting) {
    const key = viewKey(view);
    if (state.loaded.has(key)) return state.loaded.get(key);
    showStatus(waiting);
    const started = performance.now();
    const family = await api.family(view.id, {
      source: view.source,
      branch: view.branch,
      signal: pending.signal,
      onUpdate: (job) => {
        if (!job.progress) return;
        const seconds = formatElapsed((performance.now() - started) / 1000);
        showStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
      },
    });
    state.loaded.set(key, family);
    return family;
  }

  async function show(view) {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    state.view = view;
    describeView(view);
    showError("");
    onChange(view);
    const parent = parentView(view);
    const ready =
      state.loaded.has(viewKey(view)) && (!parent || state.loaded.has(viewKey(parent)));
    if (!ready) clear();
    try {
      // A family that left another is drawn against the one it left.
      const backdrop = parent ? await load(parent, pending, "Loading the family it leaves") : null;
      const family = await load(view, pending, "Loading the family");
      if (state.pending !== pending) return;
      state.pending = null;
      if (state.active) draw(family, backdrop);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      state.pending = null;
      showStatus("");
      showError(error.message);
    }
  }

  function fillMenu() {
    $("family").replaceChildren(
      ...groupFamilies(state.menu.families).map(({ group, families }) => {
        const heading = document.createElement("optgroup");
        heading.label = group;
        heading.append(...families.map(({ id, label }) => new Option(label, id)));
        return heading;
      }),
    );
  }

  // --- Controls -------------------------------------------------------------------------

  const named = (id, source = "catalog") => ({ id, source, branch: [] });
  $("family").addEventListener("change", () => show(named($("family").value)));
  $("source-catalog").addEventListener("click", () => show(named(state.view.id)));
  $("source-computed").addEventListener("click", () => show(named(state.view.id, "computed")));
  $("family-back").addEventListener("click", () => show(parentView(state.view)));

  const slider = $("along-slider");
  slider.addEventListener("input", () => {
    if (!state.family) return;
    // Follow the nearest orbit while the handle moves; the handle itself stays free.
    choose(nearestMember(state.family.members, Number(slider.value)), { moveSlider: false });
  });
  slider.addEventListener("change", () => {
    if (!state.family) return;
    choose(state.chosen);
    // A computed family has an orbit at every place along it: find the one under
    // the handle when it is let go well away from the orbits already found.
    const at = Number(slider.value);
    const gap = Math.abs(state.family.members[state.chosen].arclength_nd - at);
    if (state.view.source === "computed" && gap > 0.005 * state.family.summary.arclength_nd) {
      findBetween({ arclength_nd: at }, "Finding the orbit at this place along the family");
    }
  });
  $("jump-go").addEventListener("click", () => {
    const days = Number($("jump-period").value);
    if (state.family && days > 0) {
      findBetween({ period_days: days }, `Finding the orbits with a period of ${formatNumber(days, 2)} days`);
    }
  });
  slider.addEventListener("keydown", (event) => {
    if (!state.family) return;
    const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
    const last = state.family.members.length - 1;
    const to = { Home: 0, End: last }[event.key] ?? state.chosen + (step ?? 0);
    if (step === undefined && event.key !== "Home" && event.key !== "End") return;
    event.preventDefault();
    choose(Math.min(last, Math.max(0, to)));
  });

  $("browse-keepout").value = state.radius;
  $("browse-keepout").min = moon.radius_km;
  $("browse-keepout").addEventListener("input", () => {
    const radius = Number($("browse-keepout").value);
    if (!(radius > 0)) return;
    state.radius = radius;
    drawKeepout();
    if (!state.family) return;
    drawStrip();
    choose(state.chosen);
    if (state.tubes) drawTubes();
    if (state.transfers.doc) drawTransfers();
  });

  $("transfers-show").addEventListener("click", () => showTransfers());
  $("transfers-hide").addEventListener("click", hideTransfers);

  $("hill-show").addEventListener("click", () => showHill());
  $("hill-hide").addEventListener("click", hideHill);
  $("hill-reset").addEventListener("click", () => showHill());
  $("hill-energy").addEventListener("input", () => {
    // Traced as the handle moves, a few times a second at most.
    clearTimeout(state.hill.timer);
    state.hill.timer = setTimeout(() => showHill(fromSlider($("hill-energy").value)), 60);
  });

  $("tubes-show").addEventListener("click", () => showTubes());
  $("carry-go").addEventListener("click", carry);
  if (options.real_system_available) {
    $("carry-model").append(new Option("The real solar system (JPL's DE440)", "ephemeris"));
  }
  $("tubes-unstable").addEventListener("click", () => showTubes("unstable"));
  $("tubes-stable").addEventListener("click", () => showTubes("stable"));
  $("tubes-hide").addEventListener("click", hideTubes);
  $("tubes-zone").addEventListener("change", () => state.tubes && drawTubes());
  $("fit-tubes").addEventListener("click", () => viewer && viewer.fit("tubes"));

  $("fit-family").addEventListener("click", () => viewer && viewer.fit("family"));

  return {
    /** The view on show or asked for, or null before the first. */
    get view() {
      return state.view;
    },

    /** Show the browser, opening on a view or on where it was left. */
    async enter(view = null) {
      state.active = true;
      drawKeepout();
      try {
        state.menu ??= await api.families();
      } catch (error) {
        showError(error.message);
        return;
      }
      if ($("family").options.length === 0) fillMenu();
      const known = view && state.menu.families.some((family) => family.id === view.id);
      await show(known ? view : (state.view ?? named(state.menu.default)));
    },

    /** Put the browser away and take its orbits out of the view. */
    leave() {
      hideTubes();
      hideHill();
      hideTransfers();
      state.active = false;
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("along").hidden = true;
      if (viewer) viewer.setRibbon(null);
      onLayout();
    },
  };
}
