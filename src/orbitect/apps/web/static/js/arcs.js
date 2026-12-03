// Multiple shooting cuts a flight into arcs, each short enough for the solver to
// trust: where the flight is most sensitive the arcs are shortest.

/**
 * Each arc as {start, end, share}: its start and end in days and its share of the
 * flight. starts: when each arc starts, in days, the first at zero.
 */
export function arcSpans(starts, flightDays) {
  if (!Array.isArray(starts) || starts.length === 0 || !(flightDays > 0)) return [];
  const ends = [...starts.slice(1), flightDays];
  return starts.map((start, i) => ({ start, end: ends[i], share: (ends[i] - start) / flightDays }));
}

/** The arcs in one plain sentence. */
export function describeArcs(spans) {
  if (spans.length === 0) return "";
  const lengths = spans.map((span) => span.end - span.start);
  const days = (value) => (value < 10 ? value.toFixed(1) : value.toFixed(0));
  const shortest = Math.min(...lengths);
  const longest = Math.max(...lengths);
  const count = spans.length === 1 ? "one arc" : `${spans.length} arcs`;
  const range =
    spans.length === 1 ? `${days(longest)} days long` : `from ${days(shortest)} to ${days(longest)} days long`;
  return `Cut into ${count}, ${range}: shortest where the flight is most sensitive.`;
}

/** The arc growth choices on offer, plainest first: a label and the value the engine takes. */
export const GROWTH_CHOICES = [
  { value: 1000, label: "Standard: a change may grow a thousandfold over one arc" },
  { value: 100, label: "Finer: a hundredfold, more and shorter arcs" },
  { value: 10000, label: "Coarser: ten thousandfold, fewer and longer arcs" },
];
