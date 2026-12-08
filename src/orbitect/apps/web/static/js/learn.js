// Learned warm starts: the shipped comparison of kinds of start, and a trajectory
// found from learned starts, in plain words.

const LABELS = {
  cold: "Usual first guess",
  nearest: "Nearest solved example",
  interpolant: "Interpolated between examples",
  network: "Neural network",
};

/** A plain name for a kind of start, "as it stands" where the proposal's own grid is kept. */
export function startLabel(name) {
  const [base, ...rest] = String(name).split(" ");
  const label = LABELS[base] ?? name;
  return rest.length ? `${label}, ${rest.join(" ")}` : label;
}

/** The comparison's rows for a table: start, solved, median and total seconds, share saved. */
export function comparisonRows(doc) {
  const saved = doc.time_saved_against_cold ?? {};
  return doc.rows.map((row) => ({
    start: startLabel(row.start),
    solved: `${row.solved} of ${row.problems}`,
    median: row.time_median_s === null || row.time_median_s === undefined ? "n/a" : `${row.time_median_s.toFixed(1)} s`,
    total: `${Math.round(row.time_total_s)} s`,
    saved: saved[row.start] === undefined || saved[row.start] === null ? "" : `${Math.round(100 * saved[row.start])}% less`,
  }));
}

/** The found trajectory's verdict in plain words. */
export function learnedVerdict(doc) {
  const kept = doc.candidates.filter((c) => c.converged && c.flies);
  if (!doc.best) {
    return { passed: false, text: `None of the ${doc.candidates.length} starts led to a trajectory that flies.` };
  }
  const fastest = kept.reduce((a, b) => (a.time_s <= b.time_s ? a : b));
  return {
    passed: true,
    text:
      `${doc.best.delta_v_ms.toFixed(1)} m/s in ${doc.best.flight_days.toFixed(1)} days. ` +
      `${kept.length} of ${doc.candidates.length} starts led to a trajectory that flies; ` +
      `the quickest, ${startLabel(fastest.start).toLowerCase()}, took ${fastest.time_s.toFixed(1)} s.`,
  };
}
