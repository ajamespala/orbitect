// The transfer designer: every route found between two orbits, by flight time,
// direct and low-energy. Works on orbitect.orbit-transfer/1.

export const LOW_LUNAR = "low_lunar";

export const DESIGN_DEFAULTS = {
  departure: "halo_l2_southern",
  arrival: "butterfly_northern",
  low_lunar_altitude_km: 100,
  flight_days: [3, 6, 10],
  mass_kg: 1000,
  isp_s: 320,
};

const grouped = (value) => Math.round(value).toLocaleString("en-US");
const days = (value) => `${Number(value).toFixed(value < 10 ? 1 : 0)} days`;

/** The headline: the cheapest route of each kind, with its propellant. */
export function describeDesign(doc) {
  const s = doc.summary;
  const lines = [];
  if (s.direct_delta_v_ms !== undefined && s.direct_delta_v_ms !== null) {
    const kg = s.direct_propellant_kg == null ? "" : `, ${grouped(s.direct_propellant_kg)} kg`;
    lines.push(`Cheapest direct route: ${grouped(s.direct_delta_v_ms)} m/s in ${days(s.direct_flight_days)}${kg}.`);
  }
  if (s.low_energy_delta_v_ms !== undefined && s.low_energy_delta_v_ms !== null) {
    const kg = s.low_energy_propellant_kg == null ? "" : `, ${grouped(s.low_energy_propellant_kg)} kg`;
    lines.push(
      `Cheapest low-energy route: ${grouped(s.low_energy_delta_v_ms)} m/s in ${days(s.low_energy_flight_days)}${kg}.`,
    );
  }
  if (lines.length === 0) lines.push("No route was found in the time allowed.");
  if (doc.complete === false) lines.push("The search ran out of time; routes not reached are left out.");
  return lines;
}

/** One route's checks in plain words. */
export function routeVerdict(option) {
  const parts = [];
  if (option.flyable === true) parts.push(option.kind === "low-energy" ? "its legs meet" : "it can be flown");
  if (option.flyable === false) parts.push(option.kind === "low-energy" ? "its legs do not meet" : "it cannot be flown");
  if (option.optimal === true) parts.push("it is a local optimum");
  if (option.optimal === false) parts.push("it is not shown to be a local optimum");
  const checked = [option.flyable, option.optimal].filter((v) => v !== null && v !== undefined);
  const passed = checked.length ? checked.every(Boolean) : null;
  const text = parts.length ? `${parts.join(" and ")[0].toUpperCase()}${parts.join(" and ").slice(1)}.` : "Not checked.";
  return { passed, text: option.note ? `${text} ${option.note}` : text };
}

/** A route's row in the table: [kind, delta-v, time, burns, propellant]. */
export function routeCells(option) {
  return [
    option.kind === "direct" ? "Direct" : "Low-energy",
    `${grouped(option.delta_v_ms)} m/s`,
    days(option.flight_days),
    String(option.burns),
    option.propellant_kg == null ? "" : `${grouped(option.propellant_kg)} kg`,
  ];
}

/** The demo's key for a request, or null if anything but the two orbits differs from its default. */
export function designDemoKey(request) {
  const asked = { ...DESIGN_DEFAULTS, ...request };
  for (const key of ["low_lunar_altitude_km", "mass_kg", "isp_s"]) {
    if (Number(asked[key]) !== DESIGN_DEFAULTS[key]) return null;
  }
  if (asked.flight_days.map(Number).join(",") !== DESIGN_DEFAULTS.flight_days.join(",")) return null;
  return `${asked.departure}--${asked.arrival}`;
}

/**
 * One flight time of the three-body porkchop as cells: { i, j, value, share },
 * i along the first orbit, j along the second, share 0 at the layer's cheapest
 * and 1 at twice its cost or more. Also the layer's cheapest value, or null.
 */
export function scanLayer(scan, flight) {
  if (!scan || !scan.delta_v_ms[flight]) return { cells: [], best: null };
  const values = scan.delta_v_ms[flight].flat().filter((v) => v !== null && v !== undefined);
  if (values.length === 0) return { cells: [], best: null };
  const best = Math.min(...values);
  const cells = [];
  scan.delta_v_ms[flight].forEach((row, i) =>
    row.forEach((value, j) => {
      if (value === null || value === undefined) return;
      cells.push({ i, j, value, share: Math.min(1, Math.max(0, value / best - 1)) });
    }),
  );
  return { cells, best };
}

/** The layer in a sentence: how many coasts were found and the cheapest. */
export function scanLine(scan, flight) {
  const { cells, best } = scanLayer(scan, flight);
  const total = scan.departure_days.length * scan.arrival_days.length;
  const days = Number(scan.flight_days[flight]).toFixed(1);
  if (best === null) return `In ${days} days: no coast was found on this grid.`;
  return (
    `In ${days} days: ${cells.length} of ${total} pairs of places have a coast; the cheapest ` +
    `costs ${grouped(best)} m/s before refinement. Blank cells are not ruled out, only not found.`
  );
}
