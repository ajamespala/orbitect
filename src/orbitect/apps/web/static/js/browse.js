// The orbit browser: pick a family, see it as a ribbon of orbits, slide along it.

import { formatElapsed, formatNumber } from "./format.js";
import {
  countMembers,
  cssColor,
  describeStability,
  groupFamilies,
  nearestMember,
  sliderCells,
  stabilityColor,
  staysOutside,
} from "./ribbon.js";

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
 * default keep-out zone. onChange(familyId): called when the family on show
 * changes. onLayout(): called when the bar along the bottom appears or goes.
 */
export function createBrowser({ api, viewer, options, onChange = () => {}, onLayout = () => {} }) {
  const moon = options.system.bodies.find((body) => body.name === "Moon");
  const state = {
    active: false,
    menu: null, // the orbitect.families/1 document
    loaded: new Map(), // family id -> orbitect.family/1 document
    family: null, // the family on show
    chosen: 0, // index of the member on show
    pending: null, // AbortController of the family being waited for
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
    state.family = null;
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
    $("member-title").textContent = `Orbit ${state.chosen + 1} of ${total}`;
    $("member-period").textContent = formatNumber(member.period_days, member.period_days < 10 ? 2 : 1);
    $("member-closest").textContent = formatNumber(member.moon_closest_km, 0);

    const stability = describeStability(member);
    $("member-swatch").style.background = cssColor(stabilityColor(member));
    $("member-verdict").textContent = stability.verdict;
    $("member-detail").textContent = stability.detail;
    $("member-stability").dataset.kind = stability.kind;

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

  function choose(index, { moveSlider = true } = {}) {
    state.chosen = index;
    if (moveSlider) $("along-slider").value = state.family.members[index].arclength_nd;
    describeMember();
    if (viewer) viewer.styleRibbon(index, state.radius);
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

  function draw(family) {
    state.family = family;
    showStatus("");
    $("along-slider").max = family.summary.arclength_nd;
    $("family-source").textContent =
      family.source === "catalog"
        ? "Orbits from JPL's Three-Body Periodic Orbits catalog, measured by Orbitect."
        : "Orbits computed by Orbitect from the model alone.";
    $("member").hidden = false;
    $("along").hidden = false;
    $("fit-family").disabled = false;
    drawStrip();
    if (viewer) viewer.setRibbon(family);
    choose(0);
    onLayout();
    if (viewer) viewer.fit("family");
  }

  function describeFamily(id) {
    const entry = state.menu.families.find((family) => family.id === id);
    $("family-hint").textContent = entry ? entry.description : "";
  }

  async function show(id) {
    if (state.pending) state.pending.abort();
    state.pending = null;
    $("family").value = id;
    describeFamily(id);
    showError("");
    onChange(id);
    if (state.loaded.has(id)) {
      draw(state.loaded.get(id));
      return;
    }
    clear();
    const pending = new AbortController();
    state.pending = pending;
    showStatus("Loading the family");
    const started = performance.now();
    try {
      const family = await api.family(id, {
        signal: pending.signal,
        onUpdate: (job) => {
          if (!job.progress) return;
          const seconds = formatElapsed((performance.now() - started) / 1000);
          showStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
        },
      });
      state.loaded.set(id, family);
      if (state.pending !== pending) return;
      state.pending = null;
      if (state.active) draw(family);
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

  $("family").addEventListener("change", () => show($("family").value));

  const slider = $("along-slider");
  slider.addEventListener("input", () => {
    if (!state.family) return;
    // Follow the nearest orbit while the handle moves; the handle itself stays free.
    choose(nearestMember(state.family.members, Number(slider.value)), { moveSlider: false });
  });
  slider.addEventListener("change", () => {
    if (state.family) choose(state.chosen);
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
  });

  $("fit-family").addEventListener("click", () => viewer && viewer.fit("family"));

  return {
    /** The family on show or asked for, or null before the first. */
    get familyId() {
      return state.menu ? $("family").value : null;
    },

    /** Show the browser, opening on a family id or on where it was left. */
    async enter(id = null) {
      state.active = true;
      drawKeepout();
      try {
        state.menu ??= await api.families();
      } catch (error) {
        showError(error.message);
        return;
      }
      if ($("family").options.length === 0) fillMenu();
      const known = (wanted) => state.menu.families.some((family) => family.id === wanted);
      const first = known(id) ? id : state.family ? state.family.id : state.menu.default;
      if (state.family && state.family.id === first) draw(state.family);
      else await show(first);
    },

    /** Put the browser away and take its orbits out of the view. */
    leave() {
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
