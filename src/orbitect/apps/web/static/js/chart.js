// The trade chart: delta-v and propellant against flight time, for every kind of
// answer, with the keep-out zone and without it. Works on orbitect.trade/1 documents.
//
// Delta-v runs over six orders of magnitude, from a direct exit of hundreds of m/s to
// an aimed burn of under a millimetre per second, so its axis is logarithmic.

import { formatNumber } from "./format.js";

// One color for each kind of answer, as CSS. With the zone a point is filled; without
// it, hollow.
export const ROUTE_COLORS = {
  direct: "#ffb347",
  instant: "#ff8fb8",
  scanned: "#6fd3ff",
  shooting: "#e8e27a",
  aimed: "#3fd08f",
};

const SVG = "http://www.w3.org/2000/svg";

/** A delta-v as a person reads it: 264.6, 4.10, 0.095, 0.0007. */
export function formatDeltaV(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "–";
  if (ms >= 10) return formatNumber(ms, 1);
  if (ms >= 1) return formatNumber(ms, 2);
  return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 2 }).format(ms);
}

/** A power of ten on the delta-v axis, with no digits it does not need: 1,000, 1, 0.001. */
export function formatTick(ms) {
  return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 1 }).format(ms);
}

/** A propellant mass as a person reads it, with its unit: 84.4 kg, 32 g, 0.2 g. */
export function formatPropellant(kg) {
  if (kg === null || kg === undefined || !Number.isFinite(kg)) return "–";
  if (kg >= 10) return `${formatNumber(kg, 1)} kg`;
  if (kg >= 1) return `${formatNumber(kg, 2)} kg`;
  const grams = 1000 * kg;
  if (grams >= 10) return `${formatNumber(grams, 0)} g`;
  return `${new Intl.NumberFormat("en-US", { maximumSignificantDigits: 2 }).format(grams)} g`;
}

/** Propellant for a delta-v, from the rocket equation, in kg. */
export function propellantFor(deltaVms, vehicle) {
  return vehicle.mass_kg * (1 - Math.exp(-deltaVms / vehicle.exhaust_velocity_ms));
}

/** Every point of a trade, each with its series: [{ series, point }]. */
export function tradePoints(trade) {
  return trade.series.flatMap((series) => series.points.map((point) => ({ series, point })));
}

/** The powers of ten that bracket a set of positive values: { min, max, ticks }. */
export function decades(values) {
  const low = Math.floor(Math.log10(Math.min(...values)));
  const high = Math.ceil(Math.log10(Math.max(...values)));
  const top = high === low ? low + 1 : high;
  // Written as text and read back, a power of ten is exact; 10 ** -4 is not quite.
  const ten = (power) => Number(`1e${power}`);
  const ticks = [];
  for (let power = low; power <= top; power += 1) ticks.push(ten(power));
  return { min: ten(low), max: ten(top), ticks };
}

/** A time axis from zero to past the longest flight, in steps of 10, 20 or 30 days. */
export function dayAxis(days) {
  const longest = Math.max(...days, 10);
  const step = longest > 180 ? 30 : longest > 80 ? 20 : 10;
  const max = step * Math.ceil((longest * 1.04) / step);
  const ticks = [];
  for (let day = 0; day <= max; day += step) ticks.push(day);
  return { min: 0, max, ticks };
}

/**
 * Where everything goes on a chart of the given size: the two axes with their
 * ticks, a mark for each point and a line through each series of two or more.
 * Positions are in pixels from the top left. Null if the trade has no points.
 */
export function layoutTrade(trade, { width = 640, height = 420, margin = {} } = {}) {
  const pad = { top: 36, right: 78, bottom: 46, left: 62, ...margin };
  const all = tradePoints(trade);
  if (all.length === 0) return null;
  const x = dayAxis(all.map(({ point }) => point.flight_days));
  const y = decades(all.map(({ point }) => point.delta_v_ms));
  const inner = { width: width - pad.left - pad.right, height: height - pad.top - pad.bottom };
  const px = (days) => pad.left + (inner.width * (days - x.min)) / (x.max - x.min);
  const py = (ms) =>
    pad.top + inner.height * (1 - (Math.log10(ms) - Math.log10(y.min)) / (Math.log10(y.max) - Math.log10(y.min)));
  const vehicle = trade.request.vehicle;
  return {
    width,
    height,
    pad,
    x: { ...x, ticks: x.ticks.map((days) => ({ value: days, at: px(days) })) },
    y: {
      ...y,
      ticks: y.ticks.map((ms) => ({ value: ms, at: py(ms), propellant_kg: propellantFor(ms, vehicle) })),
    },
    marks: all.map(({ series, point }, index) => ({
      index,
      kind: series.kind,
      zone: series.zone,
      series,
      point,
      cx: px(point.flight_days),
      cy: py(point.delta_v_ms),
    })),
    lines: trade.series
      .filter((series) => series.points.length > 1)
      .map((series) => ({
        kind: series.kind,
        zone: series.zone,
        path: series.points.map((point) => [px(point.flight_days), py(point.delta_v_ms)]),
      })),
  };
}

/** A point of the chart in a sentence, for a tooltip and for screen readers. */
export function describeMark({ series, point }) {
  const zone = series.zone ? "with the keep-out zone" : "without the keep-out zone";
  return (
    `${series.label}, ${zone}: ${formatDeltaV(point.delta_v_ms)} m/s and ` +
    `${formatPropellant(point.propellant_kg)} in ${formatNumber(point.flight_days, 1)} days. ` +
    `${point.passed ? "Pass" : "Fail"}.`
  );
}

function node(tag, attributes = {}, text) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

/**
 * Draw a trade into an <svg>. onChoose(mark) is called when a point is pressed.
 * Returns the layout, or null if there was nothing to draw.
 */
export function drawTrade(svg, trade, { onChoose = () => {}, chosen = -1 } = {}) {
  const layout = layoutTrade(trade, { width: 640, height: 420 });
  svg.replaceChildren();
  if (!layout) return null;
  const { width, height, pad } = layout;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const right = width - pad.right;
  const bottom = height - pad.bottom;

  for (const tick of layout.y.ticks) {
    svg.append(
      node("line", { class: "grid", x1: pad.left, x2: right, y1: tick.at, y2: tick.at }),
      node("text", { class: "tick", x: pad.left - 8, y: tick.at + 4, "text-anchor": "end" }, formatTick(tick.value)),
      node("text", { class: "tick", x: right + 8, y: tick.at + 4 }, formatPropellant(tick.propellant_kg)),
    );
  }
  for (const tick of layout.x.ticks) {
    svg.append(
      node("line", { class: "grid faint", x1: tick.at, x2: tick.at, y1: pad.top, y2: bottom }),
      node("text", { class: "tick", x: tick.at, y: bottom + 18, "text-anchor": "middle" }, String(tick.value)),
    );
  }
  svg.append(
    node("text", { class: "axis", x: (pad.left + right) / 2, y: height - 8, "text-anchor": "middle" }, "Flight time, days"),
    node("text", { class: "axis", x: 8, y: 14 }, "Delta-v, m/s"),
    // Exact for one engine or instant burns. Thrusters on each axis burn on each
    // axis they fire, so each of their points carries its own, larger, propellant.
    node("text", { class: "axis", x: width - 6, y: 14, "text-anchor": "end" }, "Propellant, one engine"),
  );

  for (const line of layout.lines) {
    svg.append(
      node("polyline", {
        class: "series",
        points: line.path.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "),
        stroke: ROUTE_COLORS[line.kind],
      }),
    );
  }
  for (const mark of layout.marks) {
    const color = ROUTE_COLORS[mark.kind];
    const dot = node("circle", {
      class: `mark${mark.point.passed ? "" : " failed"}${mark.index === chosen ? " chosen" : ""}`,
      cx: mark.cx.toFixed(1),
      cy: mark.cy.toFixed(1),
      r: 6,
      fill: mark.zone ? color : "var(--bg)",
      stroke: color,
      tabindex: 0,
      role: "button",
      "data-kind": mark.kind,
      "data-zone": String(mark.zone),
      "aria-label": describeMark(mark),
    });
    dot.append(node("title", {}, describeMark(mark)));
    dot.addEventListener("click", () => onChoose(mark));
    dot.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        onChoose(mark);
      }
    });
    svg.append(dot);
  }
  return layout;
}
