import assert from "node:assert/strict";
import test from "node:test";

import {
  describeEarth,
  earthDemoKey,
  earthScale,
  formatDuration,
  heatColor,
  nearest,
  optionVerdict,
  pathData,
  porkchopCells,
} from "../../src/orbitect/apps/web/static/js/earth.js";

const option = (name, delta_v_ms, flight_days, propellant_kg, extra = {}) => ({
  name,
  delta_v_ms,
  flight_days,
  propellant_kg,
  solved_delta_v_ms: null,
  flyable: null,
  optimal: null,
  agreement: null,
  note: "",
  ...extra,
});

const document = {
  r1_km: 6778.137,
  r2_km: 42164.137,
  summary: { least_delta_v: "Hohmann", least_propellant: "Spiral at 10 mm/s^2", fastest: "Hohmann" },
  options: [option("Hohmann", 3853.96, 0.2205, 707.2), option("Spiral at 10 mm/s^2", 4594, 5.32, 229.1)],
  paths: {
    options: [
      { name: "Hohmann", position_km: [[6778.137, 0], [-42164.137, 0]] },
      { name: "Bi-elliptic", position_km: [[6778.137, 0], [-84328.3, 0]] },
    ],
  },
  porkchop: {
    best: { delta_v_ms: 3856 },
    delta_v_ms: [
      [3856, 5000],
      [null, 7712],
    ],
  },
};

test("formatDuration picks hours, days or years", () => {
  assert.equal(formatDuration(0.2205), "5.3 hours");
  assert.equal(formatDuration(5.32), "5.3 days");
  assert.equal(formatDuration(531.7), "532 days");
  assert.equal(formatDuration(5317), "14.6 years");
});

test("describeEarth gives the headline in plain words", () => {
  assert.deepEqual(describeEarth(document), [
    "Least delta-v: Hohmann, 3,854 m/s in 5.3 hours.",
    "Least propellant: Spiral at 10 mm/s^2, 229 kg in 5.3 days.",
  ]);
});

test("optionVerdict says what was checked, or that it is a closed form", () => {
  assert.deepEqual(optionVerdict(option("Hohmann", 1, 1, 1)), { passed: null, text: "Closed form: not solved." });
  const solved = option("Hohmann", 1, 1, 1, { solved_delta_v_ms: 3855, flyable: true, optimal: true, agreement: 0.0004 });
  assert.deepEqual(optionVerdict(solved), {
    passed: true,
    text: "Solved: it can be flown and it is a local optimum. Within 0.0% of the formula.",
  });
  const failed = option("Spiral", 1, 1, 1, { solved_delta_v_ms: 4600, flyable: false, optimal: null });
  assert.equal(optionVerdict(failed).passed, false);
  assert.match(optionVerdict(failed).text, /cannot be flown/);
});

test("earthScale fits the farthest point, and pathData draws with y up", () => {
  const scale = earthScale(document, 200);
  assert.ok(Math.abs(84328.3 * scale - 200) < 1e-9);
  assert.equal(pathData([[1000, 2000], [-1000, 0]], 0.01), "M10.0 -20.0 L-10.0 0.0");
});

test("porkchopCells shades from the cheapest cell and skips empty ones", () => {
  const cells = porkchopCells(document.porkchop);
  assert.equal(cells.length, 3);
  assert.deepEqual(cells[0], { i: 0, j: 0, value: 3856, share: 0 });
  assert.equal(cells[2].share, 1);
  assert.equal(heatColor(0), "rgb(255, 236, 179)");
  assert.equal(heatColor(1), "rgb(92, 32, 96)");
});

test("earthDemoKey names the preset trips, and nothing else", () => {
  assert.equal(earthDemoKey({ from_altitude_km: 400, to_altitude_km: 35786 }), "leo--geo");
  assert.equal(earthDemoKey({ from_altitude_km: "20200", to_altitude_km: "35786" }), "meo--geo");
  assert.equal(earthDemoKey({ from_altitude_km: 500, to_altitude_km: 35786 }), null);
  assert.equal(earthDemoKey({ from_altitude_km: 400, to_altitude_km: 35786, mass_kg: 500 }), null);
});

test("nearest finds the grid value closest to a time that was rounded differently", () => {
  assert.equal(nearest([0, 0.0123457, 0.0246914], 0.012345679), 1);
  assert.equal(nearest([5], 100), 0);
});

import { burnsText, previewLine } from "../../src/orbitect/apps/web/static/js/earth.js";

test("previewLine and burnsText say the Q-law's preview and a transfer's burns", () => {
  const preview = {
    name: "Q-law at 10 mm/s^2",
    delta_v_ms: 4752.4,
    flight_days: 8.51,
    revolutions: 37.6,
    propellant_kg: 236.0,
    converged: true,
  };
  assert.equal(
    previewLine(preview),
    "A quick preview by the Q-law at 10 mm/s^2: 4,752 m/s in 8.5 days, 236 kg, 38 times round. " +
      "A steering law, not an optimum: a starting guess for a solve.",
  );
  assert.equal(previewLine(null), "");
  assert.equal(burnsText({ burns_ms: [2397.5, 1456.5] }), "Burns of 2,398 and 1,457 m/s.");
  assert.equal(burnsText({ burns_ms: [2765.2, 936.5, 475.7] }), "Burns of 2,765, 937 and 476 m/s.");
  assert.equal(burnsText({ burns_ms: null }), "");
});
