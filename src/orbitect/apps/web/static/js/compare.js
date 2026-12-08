// The trade view: every kind of answer for one trip on one chart, with the keep-out
// zone and without it.

import { ROUTE_COLORS, drawTrade, formatDeltaV, formatPropellant, tradePoints } from "./chart.js";
import { GROWTH_CHOICES, arcSpans, describeArcs } from "./arcs.js";
import { formatElapsed, formatNumber } from "./format.js";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** A point in a line: what it costs, how long it takes, pass or fail. */
function pointLine(point) {
  return (
    `${formatDeltaV(point.delta_v_ms)} m/s · ${formatPropellant(point.propellant_kg)} · ` +
    `${formatNumber(point.flight_days, 1)} days`
  );
}

/**
 * Build the trade view.
 *
 * api: the client to ask for trades. readMission(): the trip as the form has it.
 * describeTrip(): the trip in a sentence.
 */
export function createComparer({ api, readMission, describeTrip, locked = false }) {
  $("shooting_growth").replaceChildren(
    ...GROWTH_CHOICES.map(({ value, label }) => new Option(label, String(value))),
  );
  // The demo holds the answers for the standard arcs only.
  $("shooting_growth").disabled = locked;
  const state = {
    trade: null, // the orbitect.trade/1 document on show
    chosen: -1, // index of the chosen point among the trade's points
    pending: null, // AbortController of the trade being waited for
  };

  function showStatus(message, fraction = null) {
    $("routes-status").textContent = message;
    $("routes-status").hidden = !message;
    $("routes-progress").hidden = !message || fraction === null;
    $("routes-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function showError(message) {
    $("routes-error").textContent = message;
    $("routes-error").hidden = !message;
  }

  function clear() {
    if (state.pending) state.pending.abort();
    state.pending = null;
    state.trade = null;
    state.chosen = -1;
    $("routes-result").hidden = true;
    $("chart-card").hidden = true;
    $("compare").disabled = false;
    showStatus("");
    showError("");
  }

  /** The chosen point, spelled out: numbers, pass or fail, and how it is flown. */
  function describeChosen() {
    const detail = $("route-detail");
    const all = tradePoints(state.trade);
    detail.hidden = state.chosen < 0;
    if (state.chosen < 0) return;
    const { series, point } = all[state.chosen];
    const zone = series.zone ? "With the keep-out zone" : "Without the keep-out zone";
    const badge = element("div", `badge ${point.passed ? "pass" : "fail"}`);
    badge.append(
      element("span", "mark", point.passed ? "PASS" : "FAIL"),
      element("span", "verdict", point.verdict),
    );
    const numbers = element("dl", "metrics");
    for (const [name, value, unit] of [
      ["Delta-v", formatDeltaV(point.delta_v_ms), "m/s"],
      ["Propellant", ...formatPropellant(point.propellant_kg).split(" ")],
      ["Flight time", formatNumber(point.flight_days, 1), "days"],
    ]) {
      const tile = element("div");
      const figure = element("dd");
      figure.append(element("span", "", value), element("small", "", unit));
      tile.append(element("dt", "", name), figure);
      numbers.append(tile);
    }
    // An aimed burn flown again with the Sun at the trip's date.
    const sun = point.with_sun;
    const withSun = [];
    if (sun) {
      const line = element("div", `badge sun-check ${sun.passed ? "pass" : "fail"}`);
      line.append(element("span", "mark", sun.passed ? "PASS" : "FAIL"), element("span", "verdict", `${sun.verdict}.`));
      withSun.push(line);
    }
    detail.replaceChildren(
      element("h2", "", `${series.label} · ${zone}`),
      badge,
      ...withSun,
      numbers,
      element("p", "hint", `${point.detail}. ${series.description}`),
      ...arcStrip(point),
    );
  }

  /** Where multiple shooting cut the flight: a strip of arcs and a sentence. */
  function arcStrip(point) {
    const spans = arcSpans(point.arc_starts_days ?? [], point.flight_days);
    if (spans.length === 0) return [];
    const strip = element("div", "arc-strip");
    strip.setAttribute("role", "img");
    strip.setAttribute("aria-label", describeArcs(spans));
    for (const span of spans) {
      const arc = element("i");
      arc.style.flexGrow = String(span.share);
      arc.title = `Day ${formatNumber(span.start, 1)} to ${formatNumber(span.end, 1)}`;
      strip.append(arc);
    }
    return [strip, element("p", "hint arc-words", describeArcs(spans))];
  }

  function choose(index) {
    state.chosen = index;
    drawTrade($("trade-chart"), state.trade, { chosen: index, onChoose: (mark) => choose(mark.index) });
    describeChosen();
    for (const row of $("routes-list").querySelectorAll("button[data-point]")) {
      row.setAttribute("aria-pressed", String(Number(row.dataset.point) === index));
    }
  }

  /** Every kind of answer as a list: with the zone, without, and a reason where there is none. */
  function listSeries() {
    const all = tradePoints(state.trade);
    const kinds = [...new Set(state.trade.series.map((series) => series.kind))];
    $("routes-list").replaceChildren(
      ...kinds.map((kind) => {
        const pair = state.trade.series.filter((series) => series.kind === kind);
        const item = element("li", "route");
        item.dataset.kind = kind;
        const title = element("h3", "", pair[0].label);
        title.style.setProperty("--dot", ROUTE_COLORS[kind]);
        item.append(title);
        for (const series of pair) {
          const block = element("div", `variant ${series.zone ? "zone" : "free"}`);
          block.dataset.zone = String(series.zone);
          block.append(element("span", "which", series.zone ? "With the zone" : "Without it"));
          if (series.points.length === 0) {
            block.append(element("span", "none", "No answer"));
          }
          for (const point of series.points) {
            const index = all.findIndex((entry) => entry.point === point);
            const row = element("button", `point ${point.passed ? "pass" : "fail"}`);
            row.type = "button";
            row.dataset.point = String(index);
            row.setAttribute("aria-pressed", "false");
            row.append(
              element("span", "numbers", pointLine(point)),
              element("span", "mark", point.passed ? "Pass" : "Fail"),
            );
            row.addEventListener("click", () => choose(index));
            block.append(row);
          }
          if (series.note) block.append(element("span", "note", series.note));
          item.append(block);
        }
        return item;
      }),
    );
  }

  function show(trade) {
    state.trade = trade;
    const { cheapest, zone } = trade;
    const tile = (id, best) => {
      $(id).textContent = best ? formatDeltaV(best.delta_v_ms) : "–";
      $(`${id}-days`).textContent = best
        ? `m/s in ${formatNumber(best.flight_days, 0)} days`
        : "no checked answer";
    };
    tile("cheapest-zone", cheapest.with_zone);
    tile("cheapest-free", cheapest.without_zone);
    $("routes-zone").textContent =
      `The keep-out zone reaches ${formatNumber(zone.radius_km, 0)} km from the Moon's center. ` +
      "Filled points obey it; hollow ones ignore it. Press a point for its checks.";
    listSeries();
    $("chart-title").textContent = `From the ${trade.start.label}: ${trade.destination.label}`;
    $("routes-result").hidden = false;
    $("chart-card").hidden = false;
    // Open on the cheapest answer that obeys the zone, or the cheapest of all.
    const all = tradePoints(trade);
    const best = cheapest.with_zone ?? cheapest.without_zone;
    const first = best
      ? all.findIndex(
          ({ point }) => point.delta_v_ms === best.delta_v_ms && point.flight_days === best.flight_days,
        )
      : -1;
    choose(first);
  }

  async function run() {
    clear();
    const pending = new AbortController();
    state.pending = pending;
    $("compare").disabled = true;
    showStatus("Sending the trip to the solver");
    const started = performance.now();
    try {
      const request = { ...readMission(), shooting_growth: Number($("shooting_growth").value) };
      const trade = await api.trade(request, {
        signal: pending.signal,
        onUpdate: (job) => {
          if (!job.progress) return;
          const seconds = formatElapsed((performance.now() - started) / 1000);
          showStatus(`${job.progress.message} · ${seconds}`, job.progress.fraction);
        },
      });
      if (state.pending !== pending) return;
      state.pending = null;
      showStatus("");
      $("compare").disabled = false;
      show(trade);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      state.pending = null;
      showStatus("");
      $("compare").disabled = false;
      showError(error.message);
    }
  }

  $("compare").addEventListener("click", run);

  return {
    /** Show the view for the trip as the form has it now. */
    enter() {
      const trip = describeTrip();
      if ($("routes-trip").textContent !== trip) clear();
      $("routes-trip").textContent = trip;
      if (state.trade) $("chart-card").hidden = false;
    },

    /** Put the chart away. A finished trade is kept for the way back. */
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      $("compare").disabled = false;
      showStatus("");
      $("chart-card").hidden = true;
    },
  };
}
