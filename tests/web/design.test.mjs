import assert from "node:assert/strict";
import test from "node:test";

import { describeDesign, designDemoKey, routeCells, routeVerdict } from "../../src/orbitect/apps/web/static/js/design.js";

test("describeDesign names the cheapest of each kind, or says none was found", () => {
  const doc = {
    complete: true,
    summary: {
      direct_delta_v_ms: 376.1,
      direct_flight_days: 5,
      direct_propellant_kg: 112.9,
      low_energy_delta_v_ms: 0,
      low_energy_flight_days: 28.2,
      low_energy_propellant_kg: 0,
    },
  };
  assert.deepEqual(describeDesign(doc), [
    "Cheapest direct route: 376 m/s in 5.0 days, 113 kg.",
    "Cheapest low-energy route: 0 m/s in 28 days, 0 kg.",
  ]);
  assert.deepEqual(describeDesign({ complete: false, summary: {} }), [
    "No route was found in the time allowed.",
    "The search ran out of time; routes not reached are left out.",
  ]);
});

test("routeVerdict says what was checked, for each kind", () => {
  assert.deepEqual(routeVerdict({ kind: "direct", flyable: true, optimal: true, note: "" }), {
    passed: true,
    text: "It can be flown and it is a local optimum.",
  });
  const free = routeVerdict({ kind: "low-energy", flyable: true, optimal: null, note: "Along the manifolds" });
  assert.deepEqual(free, { passed: true, text: "Its legs meet. Along the manifolds" });
  assert.equal(routeVerdict({ kind: "direct", flyable: null, optimal: null, note: "" }).passed, null);
});

test("routeCells and designDemoKey", () => {
  assert.deepEqual(routeCells({ kind: "direct", delta_v_ms: 411.6, flight_days: 3, burns: 2, propellant_kg: 122.9 }), [
    "Direct",
    "412 m/s",
    "3.0 days",
    "2",
    "123 kg",
  ]);
  assert.equal(designDemoKey({ departure: "nrho_9_2_l2_southern", arrival: "low_lunar" }), "nrho_9_2_l2_southern--low_lunar");
  assert.equal(designDemoKey({ flight_days: [3, 6] }), null);
  assert.equal(designDemoKey({ mass_kg: 500 }), null);
});
