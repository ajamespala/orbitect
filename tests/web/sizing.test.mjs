import assert from "node:assert/strict";
import test from "node:test";

import { describeSizing, sizingDemoKey, sizingMarks, sizingRows } from "../../src/orbitect/apps/web/static/js/sizing.js";

const doc = {
  summary: { chosen_ms: 3193, propellant_kg: 102.35, passed: true },
  solves: [
    { role: "level", exhaust_velocity_ms: 2700, converged: true, propellant_kg: 105.65, flight_days: 42.8 },
    { role: "level", exhaust_velocity_ms: 3300, converged: true, propellant_kg: 102.55, flight_days: 43.1 },
    { role: "level", exhaust_velocity_ms: 4000, converged: false, propellant_kg: null, flight_days: null },
    { role: "free", exhaust_velocity_ms: 3193, converged: true, propellant_kg: 102.35, flight_days: 42.9 },
  ],
};

test("sizingRows and describeSizing say every solve and the choice", () => {
  assert.deepEqual(sizingRows(doc)[2], ["fixed level", "4,000 m/s", "did not converge", ""]);
  assert.deepEqual(sizingRows(doc)[3], ["the free choice", "3,193 m/s", "102.35 kg", "42.9 days"]);
  assert.deepEqual(describeSizing(doc), {
    passed: true,
    text: "The least propellant: 3,193 m/s, 102.35 kg. Confirmed: 3% either side spends more, and no fixed level spends less.",
  });
  assert.equal(describeSizing({ summary: { chosen_ms: null } }).passed, false);
});

test("sizingMarks places converged solves and finds the choice; sizingDemoKey names the default", () => {
  const { marks, chosen } = sizingMarks(doc, 328, 228, 28);
  assert.equal(marks.length, 3);
  assert.equal(marks[chosen].value, 3193);
  assert.equal(marks[0].x, 28);
  assert.equal(marks[0].y, 28); // the dearest at the top
  assert.equal(sizingDemoKey([4000, 2700, 3300]), "escape");
  assert.equal(sizingDemoKey([2700, 3300]), null);
});
