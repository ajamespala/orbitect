// The answer flown again in the full ephemeris: a third coast, and for starts
// near the Moon the start orbit with the Moon's measured gravity.

/**
 * What to show for a solve document's `ephemeris` block:
 * { note, coast: { model, passed, text } | null, field: { model, passed, text } | null }.
 * Without the block (older documents) everything is empty.
 */
export function ephemerisView(ephemeris) {
  if (!ephemeris) return { note: "", coast: null, field: null };
  const coast = ephemeris.coast
    ? { model: "ephemeris", passed: Boolean(ephemeris.coast.passed), text: `Full ephemeris: ${ephemeris.coast.verdict}.` }
    : null;
  const moon = ephemeris.moon_field;
  const field = moon
    ? {
        model: "moon-field",
        passed: Boolean(moon.passed),
        text:
          `The start orbit with the Moon's measured gravity (${moon.field ?? "measured field"} to degree ${moon.degree}, ` +
          `turned by ${moon.orientation}): ${moon.verdict}.`,
      }
    : null;
  return { note: ephemeris.note ?? "", coast, field };
}

/**
 * The answer solved again in the real solar system, beside the one without it:
 * { passed, text } or null when it was not asked for.
 */
export function realSystemView(real, summary) {
  if (!real) return null;
  if (!real.found) return { passed: false, text: real.note };
  const more = real.delta_v_ms - summary.delta_v_ms;
  const sign = more >= 0 ? "more" : "less";
  return {
    passed: Boolean(real.passed),
    text:
      `In the real solar system: ${real.delta_v_ms.toFixed(1)} m/s in ${real.flight_days.toFixed(1)} days, ` +
      `${Math.abs(more).toFixed(1)} m/s ${sign} than without it. ${real.verdict}.`,
  };
}
