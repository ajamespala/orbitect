// The Hill region: where a spacecraft with a given Jacobi constant can never go, and
// which gateways past the libration points are open. Works on orbitect.hill/1
// documents. A higher Jacobi constant means less energy, so the energy slider runs
// on the Jacobi constant reversed: more energy to the right.

import { formatNumber } from "./format.js";

/** The five shapes of the forbidden region, from least energy to most. */
export const REGIMES = [
  {
    id: "closed",
    gate: "L1",
    title: "Every gateway shut",
    reach: "Only the region around the Earth, or the one around the Moon, whichever the spacecraft is in.",
  },
  {
    id: "L1",
    gate: "L2",
    title: "Earth and Moon joined",
    reach: "The space around the Earth and the Moon together, but not beyond.",
  },
  {
    id: "L2",
    gate: "L3",
    title: "Open past the Moon",
    reach: "Around the Earth and the Moon, and out past the Moon to beyond Earth-Moon space.",
  },
  {
    id: "L3",
    gate: "L4",
    title: "Open on both sides",
    reach: "Everywhere but two regions around L4 and L5, out past either side.",
  },
  {
    id: "L4",
    gate: null,
    title: "Nothing in the plane forbidden",
    reach: "Everywhere in the plane of the Moon's orbit; only some space above and below it is shut.",
  },
];

/**
 * Which shape the region has at a Jacobi constant: the id of the last gateway
 * that has opened, or "closed". gateways maps "L1" to "L5" to the Jacobi
 * constant at which each opens; a spacecraft below that value can pass.
 */
export function regimeOf(jacobi, gateways) {
  if (jacobi >= gateways.L1) return "closed";
  if (jacobi >= gateways.L2) return "L1";
  if (jacobi >= gateways.L3) return "L2";
  if (jacobi >= gateways.L4) return "L3";
  return "L4";
}

/** The regime's entry in REGIMES. */
export function regime(jacobi, gateways) {
  const id = regimeOf(jacobi, gateways);
  return REGIMES.find((item) => item.id === id);
}

/**
 * The span of the energy slider, as Jacobi constants: every gateway with some room
 * on either side, and the orbit's own value however far out it lies.
 */
export function sliderSpan(gateways, jacobi = null) {
  const values = Object.values(gateways);
  const room = 0.25 * (Math.max(...values) - Math.min(...values));
  let low = Math.min(...values) - room;
  let high = Math.max(...values) + room;
  if (jacobi !== null && Number.isFinite(jacobi)) {
    low = Math.min(low, jacobi - 0.01);
    high = Math.max(high, jacobi + 0.01);
  }
  return { low, high };
}

/**
 * Where each gateway sits along the energy slider, from 0 at the left (least
 * energy, the highest Jacobi constant) to 1 at the right. L4 and L5 open together
 * and share one mark.
 */
export function gatewayMarks(gateways, span) {
  return ["L1", "L2", "L3", "L4"].map((name) => ({
    name: name === "L4" ? "L4, L5" : name,
    at: (span.high - gateways[name]) / (span.high - span.low),
  }));
}

/** A Jacobi constant as the slider holds it, and back: more energy to the right. */
export const toSlider = (jacobi) => -jacobi;
export const fromSlider = (value) => -Number(value);

/**
 * What the region says, in plain words: a headline and one line for each way out.
 * With orbitJacobi given, the headline says how this energy compares with the orbit's.
 */
export function describeHill(hill, orbitJacobi = null) {
  const { title, reach } = regime(hill.jacobi_nd, hill.gateways_nd);
  let compared = "";
  if (orbitJacobi !== null) {
    const gap = orbitJacobi - hill.jacobi_nd;
    if (Math.abs(gap) < 5e-5) compared = "at the orbit's own energy";
    else compared = gap > 0 ? "with more energy than the orbit" : "with less energy than the orbit";
  }
  const headline = compared ? `${title}, ${compared}` : title;
  const note = hill.exact
    ? ""
    : "The demo shows one shape for each range between two gateways; the live viewer traces this exact energy.";
  return {
    headline,
    reach: `Reachable without adding energy: ${reach.charAt(0).toLowerCase()}${reach.slice(1)}`,
    lines: hill.labels,
    jacobi: `Jacobi constant ${formatNumber(hill.jacobi_nd, 4)}`,
    note,
  };
}

/** A Jacobi constant to the precision a live request is cached at. */
export function hillKey(jacobi) {
  return Number(jacobi).toFixed(4);
}
