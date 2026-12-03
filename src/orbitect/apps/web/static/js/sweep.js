// When to leave: the same escape solved in the real solar system for a month of
// departure dates. Works on orbitect.sweep/1.

const grouped = (value) => Math.round(value).toLocaleString("en-US");

/** A date as the page writes it: "5 Jan". */
export function shortDate(iso) {
  const [year, month, day] = iso.split("-").map(Number);
  const name = new Date(Date.UTC(year, month - 1, day)).toLocaleString("en-GB", { month: "short", timeZone: "UTC" });
  return `${day} ${name}`;
}

/**
 * The chart's marks in a box of width by height px: converged dates as points
 * { x, y, date, value, passed }, the rest as gaps { x, date }, the answer
 * without the real system as a line at reference_y, and the cheapest point's index.
 */
export function sweepMarks(doc, width, height, pad = 28) {
  const points = doc.points;
  const values = points.filter((p) => p.converged).map((p) => p.delta_v_ms);
  const all = [...values, doc.reference.delta_v_ms];
  const low = Math.min(...all);
  const high = Math.max(...all);
  const span = high - low || 1;
  const x = (i) => pad + (points.length === 1 ? 0.5 : i / (points.length - 1)) * (width - 2 * pad);
  const y = (v) => height - pad - ((v - low) / span) * (height - 2 * pad);
  const marks = [];
  const gaps = [];
  points.forEach((point, i) => {
    if (point.converged) marks.push({ x: x(i), y: y(point.delta_v_ms), date: point.date, value: point.delta_v_ms, passed: point.passed });
    else gaps.push({ x: x(i), date: point.date });
  });
  let cheapest = -1;
  marks.forEach((mark, i) => {
    if (cheapest < 0 || mark.value < marks[cheapest].value) cheapest = i;
  });
  return { marks, gaps, reference_y: y(doc.reference.delta_v_ms), cheapest, low, high };
}

/** The sweep in plain words: the cheapest and dearest dates, the spread, and what did not converge. */
export function describeSweep(doc) {
  const done = doc.points.filter((p) => p.converged);
  if (done.length === 0) return ["No date converged."];
  const cheapest = done.reduce((a, b) => (b.delta_v_ms < a.delta_v_ms ? b : a));
  const dearest = done.reduce((a, b) => (b.delta_v_ms > a.delta_v_ms ? b : a));
  const reference = doc.reference.delta_v_ms;
  const lines = [
    `Cheapest: ${shortDate(cheapest.date)}, ${grouped(cheapest.delta_v_ms)} m/s in ${Math.round(cheapest.flight_days)} days, ` +
      `${grouped(Math.abs(cheapest.delta_v_ms - reference))} m/s ${cheapest.delta_v_ms < reference ? "less" : "more"} than without the real system.`,
    `Dearest: ${shortDate(dearest.date)}, ${grouped(dearest.delta_v_ms)} m/s. The date moves the cost by ${grouped(dearest.delta_v_ms - cheapest.delta_v_ms)} m/s.`,
  ];
  const missed = doc.points.filter((p) => !p.converged).map((p) => shortDate(p.date));
  if (missed.length) lines.push(`Not converged: ${missed.join(", ")}. A gap is not a cost, only an answer not found.`);
  if (doc.complete === false) lines.push("The sweep ran out of time; later dates are left out.");
  return lines;
}
