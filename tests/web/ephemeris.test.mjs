import assert from "node:assert/strict";
import test from "node:test";

import { ephemerisView, leastThrustNote, moonFieldView, onOffView, robustView } from "../../src/orbitect/apps/web/static/js/ephemeris.js";

test("ephemerisView gives the third coast and the Moon's field in plain words", () => {
  const view = ephemerisView({
    available: true,
    note: "A flight of the answer, not a new answer.",
    coast: { model: "ephemeris", passed: true, verdict: "Stays away for 10.0 years" },
    moon_field: {
      passed: true,
      degree: 20,
      field: "GRGM1200A",
      orientation: "the IAU rotation model, offline, within about 100 m at the surface of the Moon's true orientation",
      verdict: "Stays above the surface for 30 days",
    },
  });
  assert.equal(view.note, "A flight of the answer, not a new answer.");
  assert.deepEqual(view.coast, { model: "ephemeris", passed: true, text: "Full ephemeris: Stays away for 10.0 years." });
  assert.equal(view.field.passed, true);
  assert.match(view.field.text, /^The start orbit with the Moon's measured gravity \(GRGM1200A to degree 20, turned by the IAU rotation model, offline, within about 100 m/);
});

test("without the extra only the note is left, and older documents show nothing", () => {
  const view = ephemerisView({ available: false, note: "Needs the extra.", coast: null, moon_field: null });
  assert.deepEqual(view, { note: "Needs the extra.", coast: null, field: null });
  assert.deepEqual(ephemerisView(undefined), { note: "", coast: null, field: null });
});

import { realSystemView } from "../../src/orbitect/apps/web/static/js/ephemeris.js";

test("realSystemView compares the answer in the real solar system with the one without it", () => {
  const real = { found: true, passed: true, delta_v_ms: 253.51, flight_days: 49.6, verdict: "It can be flown and is a local optimum" };
  assert.deepEqual(realSystemView(real, { delta_v_ms: 228.95 }), {
    passed: true,
    text: "In the real solar system: 253.5 m/s in 49.6 days, 24.6 m/s more than without it. It can be flown and is a local optimum.",
  });
  assert.deepEqual(realSystemView({ found: false, note: "Not solved." }, {}), { passed: false, text: "Not solved." });
  assert.equal(realSystemView(null, {}), null);
});

test("moonFieldView says what the Moon's measured gravity changes", () => {
  const base = {
    found: true,
    degree: 4,
    passed: true,
    verdict: "It can be flown and is a local optimum",
    delta_v_ms: 264.5725,
    lowest_altitude_km: 60374.6,
    same_route: true,
    point_moon: { delta_v_ms: 264.5726, lowest_altitude_km: 60374.6 },
  };
  const view = moonFieldView(base);
  assert.equal(view.passed, true);
  assert.match(view.text, /^With the Moon's measured gravity \(degree 4\): 264\.6 m\/s, within 0\.1 m\/s of with the Moon as a point\. Closest pass 60,375 km/);
  assert.doesNotMatch(view.text, /another route/);
  const moved = moonFieldView({ ...base, delta_v_ms: 227.8, lowest_altitude_km: 44626, same_route: false, point_moon: { delta_v_ms: 39.2, lowest_altitude_km: 3262 } });
  assert.match(moved.text, /188\.6 m\/s more than/);
  assert.match(moved.text, /another route, passing 44,626 km above the Moon instead of 3,262 km/);
});

test("moonFieldView shows nothing when not asked, and the note when not solved", () => {
  assert.equal(moonFieldView(null), null);
  assert.equal(moonFieldView(undefined), null);
  assert.deepEqual(moonFieldView({ found: false, degree: 8, note: "Not solved." }), { passed: false, text: "Not solved." });
});

test("onOffView says what an engine that cannot throttle costs", () => {
  const base = {
    found: true,
    passed: true,
    verdict: "It can be flown and is a local optimum",
    throttled_delta_v_ms: 228.95,
    delta_v_ms: 228.96,
    change_ms: 0.01,
    gap_pct: -0.0017,
    switches: 1,
    burn_days: 1.874,
  };
  const same = onOffView(base);
  assert.equal(same.passed, true);
  assert.equal(
    same.text,
    "On or off: 229.0 m/s, the same as throttled, within 0.1 m/s: the throttled answer already switches. " +
      "The engine switches once and burns for 1.87 days in all. It can be flown and is a local optimum.",
  );
  const dearer = onOffView({ ...base, delta_v_ms: 231.2, change_ms: 2.25, gap_pct: 0.98, switches: 7 });
  assert.match(dearer.text, /2\.3 m\/s more than throttled \(0\.98% over the bound\)\. The engine switches 7 times/);
  assert.equal(onOffView(null), null);
  assert.deepEqual(onOffView({ found: false, note: "Not converged." }), { passed: false, text: "Not converged." });
});

test("robustView says how many cases each plan survives and what it costs", () => {
  const robust = {
    found: true,
    passed: true,
    summary: {
      test_cases: 112,
      robust_cases_passed: 112,
      nominal_cases_passed: 5,
      price_percent: 7.14,
      robust_delta_v_ms: 274.5,
      robust_flight_days: 46.74,
      nominal_delta_v_ms: 264.57,
      nominal_flight_days: 42.49,
      robust_worst_case: "Late start, thrust low",
      robust_smallest_margins: { "Lunar keepout": 255.9 },
    },
  };
  assert.deepEqual(robustView(robust), {
    passed: true,
    text:
      "Robust: survives 112 of 112 test cases, against 5 for the plan as solved. " +
      "It costs 7.1% more: 274.5 m/s in 46.7 days, against 264.6 m/s in 42.5 days. " +
      "Its worst case, late start, thrust low, still clears the keep-out zone by 256 km.",
  });
  assert.equal(robustView(null), null);
  assert.deepEqual(robustView({ found: false, note: "None found." }), { passed: false, text: "None found." });
});

test("leastThrustNote says the least thrust, how long it runs flat out and the checks", () => {
  assert.equal(
    leastThrustNote({ least_thrust_n: 0.526, full_throttle_days: 5.7, check: "pass" }),
    "At 0.53 N, amber where it runs flat out (5.7 days); both checks pass.",
  );
  assert.match(leastThrustNote({ least_thrust_n: 0.4, full_throttle_days: 6.5, check: "fail" }), /do not both pass/);
});
