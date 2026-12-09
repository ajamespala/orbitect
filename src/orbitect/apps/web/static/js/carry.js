// An orbit carried into a model with the Sun or the real solar system, in plain words.

import { formatNumber } from "./format.js";

/** The carried orbit's verdict: continuous or not, and how far it moved to stay so. */
export function carriedVerdict(doc) {
  const s = doc.summary;
  const days = formatNumber(s.span_days, 0);
  if (!s.passed) return { passed: false, text: `Not carried into ${doc.label.toLowerCase()}: ${s.verdict}.` };
  return {
    passed: true,
    text:
      `Carried over ${days} days ${doc.model === "sun" ? "with the Sun" : "in the real solar system"}: ` +
      `it moved up to ${formatNumber(s.moved_km, 0)} km from the orbit with the Earth and the Moon alone, ` +
      `and its arcs join to ${formatNumber(s.defect_km * 1e6, 1)} mm.`,
  };
}
