// Sizing the escape's engine: propellant against exhaust velocity for every
// solve, the choice and its check. Works on orbitect.sizing/1.

export const SIZING_LEVELS = [2700, 3300, 4000];

const grouped = (value) => Math.round(value).toLocaleString("en-US");

const ROLE_WORDS = {
  level: "fixed level",
  free: "the free choice",
  below: "3% below, to confirm",
  above: "3% above, to confirm",
};

/** Every solve as a line of the table: [what, exhaust velocity, propellant, flight]. */
export function sizingRows(doc) {
  return doc.solves.map((solve) => [
    ROLE_WORDS[solve.role] ?? solve.role,
    `${grouped(solve.exhaust_velocity_ms)} m/s`,
    solve.converged ? `${solve.propellant_kg.toFixed(2)} kg` : "did not converge",
    solve.converged && solve.flight_days !== null ? `${solve.flight_days.toFixed(1)} days` : "",
  ]);
}

/** The choice in plain words, with its check. */
export function describeSizing(doc) {
  const s = doc.summary;
  if (s.chosen_ms === null) return { passed: false, text: "The free solve did not converge: no choice was made." };
  const text =
    `The least propellant: ${grouped(s.chosen_ms)} m/s, ${s.propellant_kg.toFixed(2)} kg. ` +
    (s.passed
      ? "Confirmed: 3% either side spends more, and no fixed level spends less."
      : "Not confirmed: a solve either side, or a fixed level, did not spend more.");
  return { passed: Boolean(s.passed), text };
}

/** The chart's points in a box: { x, y, role, value, kg } for converged solves, the choice's index. */
export function sizingMarks(doc, width, height, pad = 28) {
  const done = doc.solves.filter((s) => s.converged);
  const xs = done.map((s) => s.exhaust_velocity_ms);
  const ys = done.map((s) => s.propellant_kg);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const x = (v) => pad + ((v - x0) / (x1 - x0 || 1)) * (width - 2 * pad);
  const y = (v) => height - pad - ((v - y0) / (y1 - y0 || 1)) * (height - 2 * pad);
  const marks = done.map((s) => ({ x: x(s.exhaust_velocity_ms), y: y(s.propellant_kg), role: s.role, value: s.exhaust_velocity_ms, kg: s.propellant_kg }));
  return { marks, chosen: marks.findIndex((m) => m.role === "free"), low: y0, high: y1, left: x0, right: x1 };
}

/** The demo's key for a sizing request, or null if the levels are not the default. */
export function sizingDemoKey(levels) {
  const asked = [...levels].map(Number).sort((a, b) => a - b);
  return asked.join(",") === SIZING_LEVELS.join(",") ? "escape" : null;
}
