// The Earth-orbit page: every way between two circular orbits, an Earth-centered
// drawing in the orbits' plane, and a porkchop plot. Works on orbitect.earth/1.

/** Orbits a person can pick by name; the server keeps the same list. */
export const EARTH_ORBITS = [
  { id: "leo", label: "Low Earth orbit, 400 km up", altitude_km: 400 },
  { id: "meo", label: "Navigation satellites' orbit, 20,200 km up", altitude_km: 20200 },
  { id: "geo", label: "Geostationary orbit, 35,786 km up", altitude_km: 35786 },
];

/** The settings a trip takes, with their defaults. */
export const EARTH_DEFAULTS = {
  from_altitude_km: 400,
  to_altitude_km: 35786,
  mass_kg: 1000,
  chemical_isp_s: 320,
  electric_isp_s: 1800,
  lead_deg: 0,
};

/** A flight time in the unit a person would use: hours, days or years. */
export function formatDuration(days) {
  if (!Number.isFinite(days)) return "";
  if (days < 2) return `${(24 * days).toFixed(1)} hours`;
  if (days < 730) return `${days.toFixed(days < 20 ? 1 : 0)} days`;
  return `${(days / 365.25).toFixed(1)} years`;
}

const grouped = (value) => Math.round(value).toLocaleString("en-US");

/** The trade's headline in plain words: least delta-v, least propellant, fastest. */
export function describeEarth(document) {
  const byName = Object.fromEntries(document.options.map((option) => [option.name, option]));
  const s = document.summary;
  const lines = [];
  const least = byName[s.least_delta_v];
  lines.push(`Least delta-v: ${least.name}, ${grouped(least.delta_v_ms)} m/s in ${formatDuration(least.flight_days)}.`);
  if (s.least_propellant) {
    const frugal = byName[s.least_propellant];
    lines.push(
      `Least propellant: ${frugal.name}, ${grouped(frugal.propellant_kg)} kg in ${formatDuration(frugal.flight_days)}.`,
    );
  }
  const quick = byName[s.fastest];
  if (quick.name !== least.name) lines.push(`Fastest: ${quick.name}, ${formatDuration(quick.flight_days)}.`);
  return lines;
}

/** An option's checks in plain words, with a pass or fail where it was solved. */
export function optionVerdict(option) {
  if (option.solved_delta_v_ms === null || option.solved_delta_v_ms === undefined) {
    if (option.flyable === null || option.flyable === undefined) {
      return { passed: null, text: option.note || "Closed form: not solved." };
    }
  }
  const checks = [option.flyable, option.optimal].filter((value) => value !== null && value !== undefined);
  const passed = checks.every(Boolean);
  const parts = [];
  if (option.flyable !== null && option.flyable !== undefined) {
    parts.push(option.flyable ? "it can be flown" : "it cannot be flown");
  }
  if (option.optimal !== null && option.optimal !== undefined) {
    parts.push(option.optimal ? "it is a local optimum" : "it is not shown to be a local optimum");
  }
  let text = parts.length ? `Solved: ${parts.join(" and ")}.` : "Solved.";
  if (Number.isFinite(option.agreement)) {
    text += ` Within ${(100 * Math.abs(option.agreement)).toFixed(1)}% of the formula.`;
  }
  return { passed, text };
}

/**
 * An SVG path through points in km, scaled to `scale` px per km about the
 * Earth's center at the origin, with y up.
 */
export function pathData(positions, scale) {
  return positions
    .map(([x, y], i) => `${i === 0 ? "M" : "L"}${(x * scale).toFixed(1)} ${(-y * scale).toFixed(1)}`)
    .join(" ");
}

/** Pixels per km so that the farthest point of every path fits in `half` px. */
export function earthScale(document, half) {
  let far = document.r2_km;
  for (const path of document.paths.options) {
    for (const [x, y] of path.position_km) far = Math.max(far, Math.hypot(x, y));
  }
  return half / far;
}

/**
 * The porkchop as cells: { i, j, value, share } where share is 0 for the
 * cheapest cell and 1 at `ceiling` times its cost or more. Cells without a
 * transfer are left out.
 */
export function porkchopCells(chart, ceiling = 2) {
  const best = chart.best.delta_v_ms;
  const cells = [];
  chart.delta_v_ms.forEach((row, i) =>
    row.forEach((value, j) => {
      if (value === null || value === undefined) return;
      const share = Math.min(1, Math.max(0, (value / best - 1) / (ceiling - 1)));
      cells.push({ i, j, value, share });
    }),
  );
  return cells;
}

/** A sequential color for a share from 0 (cheapest, light) to 1 (dear, dark). */
export function heatColor(share) {
  const light = [255, 236, 179];
  const dark = [92, 32, 96];
  const mix = light.map((c, k) => Math.round(c + (dark[k] - c) * share));
  return `rgb(${mix.join(", ")})`;
}

/** The demo's key for a trip, or null if a setting other than the two orbits differs from its default. */
export function earthDemoKey(trip) {
  const settings = { ...EARTH_DEFAULTS, ...trip };
  for (const key of ["mass_kg", "chemical_isp_s", "electric_isp_s", "lead_deg"]) {
    if (Number(settings[key]) !== EARTH_DEFAULTS[key]) return null;
  }
  const named = (altitude) => EARTH_ORBITS.find((orbit) => orbit.altitude_km === Number(altitude));
  const from = named(settings.from_altitude_km);
  const to = named(settings.to_altitude_km);
  return from && to ? `${from.id}--${to.id}` : null;
}

/** The index of the value in `values` nearest `target`. */
export function nearest(values, target) {
  let best = 0;
  values.forEach((value, i) => {
    if (Math.abs(value - target) < Math.abs(values[best] - target)) best = i;
  });
  return best;
}

/** The Q-law preview in a sentence, or "" without one. */
export function previewLine(preview) {
  if (!preview) return "";
  const kg = Number.isFinite(preview.propellant_kg) ? `, ${grouped(preview.propellant_kg)} kg` : "";
  const reached = preview.converged ? "" : " It stopped short of the target.";
  return (
    `A quick preview by the ${preview.name}: ${grouped(preview.delta_v_ms)} m/s in ` +
    `${formatDuration(preview.flight_days)}${kg}, ${grouped(preview.revolutions)} times round. ` +
    `A steering law, not an optimum: a starting guess for a solve.${reached}`
  );
}

/** A closed-form transfer's burns in words, or "" for one without separate burns. */
export function burnsText(option) {
  const burns = option.burns_ms;
  if (!Array.isArray(burns) || burns.length === 0) return "";
  const listed = burns.map((b) => `${grouped(b)}`);
  const joined = listed.length === 2 ? listed.join(" and ") : `${listed.slice(0, -1).join(", ")} and ${listed.at(-1)}`;
  return `Burns of ${joined} m/s.`;
}
