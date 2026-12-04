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

import { scanLayer, scanLine } from "../../src/orbitect/apps/web/static/js/design.js";

test("scanLayer shades each flight time from its cheapest coast, and scanLine says it", () => {
  const scan = {
    flight_days: [3, 6],
    departure_days: [0, 3],
    arrival_days: [0, 3],
    delta_v_ms: [
      [
        [442.9, null],
        [885.8, 600],
      ],
      [
        [null, null],
        [null, null],
      ],
    ],
  };
  const { cells, best } = scanLayer(scan, 0);
  assert.equal(best, 442.9);
  assert.deepEqual(cells[0], { i: 0, j: 0, value: 442.9, share: 0 });
  assert.equal(cells[1].share, 1);
  assert.equal(scanLine(scan, 0), "In 3.0 days: 3 of 4 pairs of places have a coast; the cheapest costs 443 m/s before refinement. Blank cells are not ruled out, only not found.");
  assert.equal(scanLine(scan, 1), "In 6.0 days: no coast was found on this grid.");
  assert.deepEqual(scanLayer(null, 0), { cells: [], best: null });
});
