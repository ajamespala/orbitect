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
  nearestMember,
  parentView,
  sliderCells,
  stabilityColor,
  staysOutside,
  viewKey,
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
    $("member-title").textContent = `Orbit ${state.chosen + 1} of ${total}`;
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
