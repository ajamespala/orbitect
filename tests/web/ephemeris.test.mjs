import assert from "node:assert/strict";
import test from "node:test";

import { ephemerisView } from "../../src/orbitect/apps/web/static/js/ephemeris.js";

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
