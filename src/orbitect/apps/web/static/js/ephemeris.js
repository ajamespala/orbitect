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

/**
 * One line for the answer solved again with the Moon's measured gravity, or null if not asked.
 *
 * Says how much the field changes the delta-v and the closest pass, and says so
 * plainly when the solve settled on another route, whose change is not the field's.
 */
export function moonFieldView(field) {
  if (!field) return null;
  if (!field.found) return { passed: false, text: field.note };
  const point = field.point_moon;
  const change = field.delta_v_ms - point.delta_v_ms;
  const size = Math.abs(change) < 0.05 ? "within 0.1 m/s of" : `${Math.abs(change).toFixed(1)} m/s ${change >= 0 ? "more" : "less"} than`;
  const route = field.same_route
    ? ""
    : ` It settled on another route, passing ${Math.round(field.lowest_altitude_km).toLocaleString("en-US")} km above the Moon instead of ${Math.round(point.lowest_altitude_km).toLocaleString("en-US")} km, so the change is not the field's alone.`;
  return {
    passed: Boolean(field.passed),
    text:
      `With the Moon's measured gravity (degree ${field.degree}): ${field.delta_v_ms.toFixed(1)} m/s, ` +
      `${size} with the Moon as a point. Closest pass ${Math.round(field.lowest_altitude_km).toLocaleString("en-US")} km above the surface. ` +
      `${field.verdict}.${route}`,
  };
}

/**
 * One line for the answer solved again with the engine only on or off, or null if not asked.
 *
 * Says the switched delta-v beside the throttled one, which is a lower bound,
 * how many times the engine switches and for how long it burns.
 */
export function onOffView(asked) {
  if (!asked) return null;
  if (!asked.found) return { passed: false, text: asked.note };
  const change = asked.change_ms;
  const cost =
    Math.abs(change) < 0.05
      ? "the same as throttled, within 0.1 m/s: the throttled answer already switches"
      : `${Math.abs(change).toFixed(1)} m/s ${change > 0 ? "more" : "less"} than throttled (${asked.gap_pct.toFixed(2)}% over the bound)`;
  const times = asked.switches === 1 ? "once" : `${asked.switches} times`;
  return {
    passed: Boolean(asked.passed),
    text:
      `On or off: ${asked.delta_v_ms.toFixed(1)} m/s, ${cost}. ` +
      `The engine switches ${times} and burns for ${asked.burn_days.toFixed(2)} days in all. ${asked.verdict}.`,
  };
}

/**
 * The robust plan in plain words, or null if not asked: how many test cases each plan
 * survives, what robustness costs, and the worst case's smallest margin.
 */
export function robustView(robust) {
  if (!robust) return null;
  if (!robust.found) return { passed: false, text: robust.note };
  const s = robust.summary;
  const margins = s.robust_smallest_margins ?? {};
  const keepout = margins["Lunar keepout"];
  const worst =
    keepout === undefined || keepout === null
      ? ""
      : ` Its worst case${s.robust_worst_case ? `, ${s.robust_worst_case.toLowerCase()},` : ""} still clears the keep-out zone by ${Math.round(keepout).toLocaleString("en-US")} km.`;
  return {
    passed: Boolean(robust.passed),
    text:
      `Robust: survives ${s.robust_cases_passed} of ${s.test_cases} test cases, against ${s.nominal_cases_passed} for the plan as solved. ` +
      `It costs ${s.price_percent.toFixed(1)}% more: ${s.robust_delta_v_ms.toFixed(1)} m/s in ${s.robust_flight_days.toFixed(1)} days, ` +
      `against ${s.nominal_delta_v_ms.toFixed(1)} m/s in ${s.nominal_flight_days.toFixed(1)} days.${worst}`,
  };
}

/** A line under the least-thrust flight: amber where it runs flat out, and both checks. */
export function leastThrustNote(least) {
  const checks = least.check === "pass" ? "both checks pass" : "its checks do not both pass";
  return `At ${least.least_thrust_n.toFixed(2)} N, amber where it runs flat out (${least.full_throttle_days.toFixed(1)} days); ${checks}.`;
}
