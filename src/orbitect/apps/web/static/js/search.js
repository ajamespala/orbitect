// The low-energy baseline under an answer, and a search for a cheaper route, in plain words.

/** One line under a direct answer: the smallest burn that gets there by coasting, or that none does. */
export function baselineLine(baseline) {
  if (!baseline) return "";
  if (!baseline.found) return `Low-energy baseline: ${baseline.label}.`;
  return `Low-energy baseline: ${baseline.delta_v_ms.toFixed(1)} m/s in ${baseline.flight_days.toFixed(1)} days, one burn and then coasting.`;
}

/** The search's verdict: PASS when it found a cheaper answer, or showed there is none nearby. */
export function searchVerdict(doc) {
  const s = doc.summary;
  const passed = Boolean(s.complete);
  const found = `${s.converged_and_fly} of ${s.solves} solves converged to a trajectory that flies, ${s.distinct_answers} distinct ${s.distinct_answers === 1 ? "answer" : "answers"}.`;
  const outcome = s.improved
    ? `Cheaper route found: ${s.best_delta_v_ms.toFixed(1)} m/s in ${s.best_flight_days.toFixed(1)} days, ${s.gain_percent.toFixed(1)}% less than the answer above.`
    : "No cheaper route found nearby: the answer above is the cheapest the search found.";
  return { passed, text: `${outcome} ${found}${passed ? "" : " The time limit cut the search short."}` };
}
