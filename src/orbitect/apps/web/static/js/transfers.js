// Free transfers across the Moon and the Poincaré section that finds them. Works on
// orbitect.transfers/1 documents. The section is a plot of two numbers for every
// trajectory that crosses the plane through the Moon: where it crosses (km from the
// Moon along the Moon's path) and how fast it moves along that path (m/s). Each tube
// is a closed curve there, and where the two curves meet a spacecraft can coast
// from one orbit to the other.

import { formatNumber } from "./format.js";

/** The families that come in L1 and L2 pairs, each with its partner across the Moon. */
export const PARTNERS = {
  "lyapunov-l1": "lyapunov-l2",
  "lyapunov-l2": "lyapunov-l1",
  "halo-l1-n": "halo-l2-n",
  "halo-l2-n": "halo-l1-n",
  "halo-l1-s": "halo-l2-s",
  "halo-l2-s": "halo-l1-s",
};

/**
 * The demo's name for one orbit's transfers: its family, whether the family was
 * computed from the model, and the orbit's place in it.
 */
export function transfersKey(family, member, source = "catalog") {
  return source === "computed" ? `${family}.computed.m${member}` : `${family}.m${member}`;
}

/**
 * The plot's ranges, with a margin, covering both cuts and every transfer:
 * { x: [low, high], y: [low, high] } in the section's own units (km, m/s).
 */
export function sectionBounds(doc, margin = 0.06) {
  const points = [...doc.cuts.leaving, ...doc.cuts.arriving, ...doc.transfers.map((t) => t.section_point)];
  if (points.length === 0) return { x: [-1, 1], y: [-1, 1] };
  const span = (values) => {
    let low = Math.min(...values);
    let high = Math.max(...values);
    if (high - low < 1e-9) {
      low -= 1;
      high += 1;
    }
    const pad = margin * (high - low);
    return [low - pad, high + pad];
  };
  return { x: span(points.map((p) => p[0])), y: span(points.map((p) => p[1])) };
}

/** A map from section units to a box of width by height pixels, y upward. */
export function sectionScale(bounds, width, height) {
  const [x0, x1] = bounds.x;
  const [y0, y1] = bounds.y;
  return ([x, y]) => [((x - x0) / (x1 - x0)) * width, height - ((y - y0) / (y1 - y0)) * height];
}

/** Whether a transfer passes inside a keep-out zone of radiusKm around the Moon. */
export function entersZone(transfer, radiusKm) {
  return transfer.moon_closest_km <= radiusKm;
}

/**
 * What the search found, in plain words, with the zone and without it:
 * { headline, rows }, one row per transfer with its numbers and verdict.
 */
export function describeTransfers(doc, radiusKm) {
  const to = doc.arrival.label.replace(/ orbits$/, " orbit");
  const free = doc.transfers.filter((t) => t.free && t.passed);
  const clear = free.filter((t) => !entersZone(t, radiusKm));
  let headline;
  if (free.length === 0) {
    headline = `No free transfer to the ${to} at this energy within ${formatNumber(doc.days, 0)} days a leg.`;
  } else {
    // Shortest first, whatever order the search refined them in.
    const days = free.map((t) => t.flight_days).sort((a, b) => a - b).map((d) => formatNumber(d, 1));
    const list = days.length === 1 ? days[0] : `${days.slice(0, -1).join(", ")} and ${days.at(-1)}`;
    const count = free.length === 1 ? "One free transfer" : `${free.length} free transfers`;
    headline = `${count} to the ${to} with the same energy: ${list} days, for no propellant at all.`;
    if (clear.length < free.length) {
      headline +=
        clear.length === 0
          ? ` With the ${formatNumber(radiusKm, 0)} km keep-out zone, none: every one passes inside it.`
          : ` With the ${formatNumber(radiusKm, 0)} km keep-out zone, ${clear.length} of them.`;
    }
  }
  const rows = doc.transfers.map((transfer, index) => ({
    index,
    title: transfer.free ? `Free transfer, ${formatNumber(transfer.flight_days, 1)} days` : `Closest approach, ${formatNumber(transfer.delta_v_ms, 2)} m/s`,
    passed: transfer.passed && !entersZone(transfer, radiusKm),
    detail:
      `Closest pass ${formatNumber(transfer.moon_closest_km, 0)} km from the Moon's center` +
      (entersZone(transfer, radiusKm) ? ", inside the keep-out zone" : "") +
      `; crosses the plane after ${formatNumber(transfer.days_to_section, 1)} days`,
  }));
  return { headline, rows };
}
