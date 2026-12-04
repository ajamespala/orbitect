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
