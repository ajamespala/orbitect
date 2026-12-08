import assert from "node:assert/strict";
import test from "node:test";

import { describeSweep, shortDate, sweepMarks } from "../../src/orbitect/apps/web/static/js/sweep.js";

const doc = {
  complete: true,
  reference: { delta_v_ms: 229.0, flight_days: 39.9 },
  points: [
    { date: "2027-01-01", converged: true, delta_v_ms: 212.9, flight_days: 49.3, passed: true },
    { date: "2027-01-05", converged: true, delta_v_ms: 203.8, flight_days: 37.9, passed: true },
    { date: "2027-01-17", converged: true, delta_v_ms: 287.6, flight_days: 37.5, passed: true },
    { date: "2027-01-21", converged: false, delta_v_ms: null, flight_days: null, passed: null },
  ],
};

test("sweepMarks places converged dates as points, the rest as gaps, and finds the cheapest", () => {
  const { marks, gaps, cheapest, reference_y: ref } = sweepMarks(doc, 428, 228, 28);
  assert.equal(marks.length, 3);
  assert.deepEqual(gaps, [{ x: 400, date: "2027-01-21" }]);
  assert.equal(marks[cheapest].date, "2027-01-05");
  // The cheapest sits at the bottom of the box, the dearest at the top.
  assert.equal(marks[1].y, 200);
  assert.equal(marks[2].y, 28);
  assert.ok(ref > 28 && ref < 200);
});

test("describeSweep says the cheapest, the dearest, the spread and the gaps", () => {
  assert.equal(shortDate("2027-01-05"), "5 Jan");
  assert.deepEqual(describeSweep(doc), [
    "Cheapest: 5 Jan, 204 m/s in 38 days, 25 m/s less than without the real system.",
    "Dearest: 17 Jan, 288 m/s. The date moves the cost by 84 m/s.",
    "Not converged: 21 Jan. A gap is not a cost, only an answer not found.",
  ]);
});
