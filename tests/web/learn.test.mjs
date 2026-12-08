import assert from "node:assert/strict";
import test from "node:test";

import { comparisonRows, learnedVerdict, startLabel } from "../../src/orbitect/apps/web/static/js/learn.js";

test("kinds of start have plain names", () => {
  assert.equal(startLabel("cold"), "Usual first guess");
  assert.equal(startLabel("nearest"), "Nearest solved example");
  assert.equal(startLabel("interpolant as it stands"), "Interpolated between examples, as it stands");
  assert.equal(startLabel("something"), "something");
});

test("the comparison reads as a table, with the share saved against the usual guess", () => {
  const rows = comparisonRows({
    rows: [
      { start: "cold", problems: 12, solved: 11, time_median_s: 10.6, time_total_s: 317.2 },
      { start: "nearest", problems: 12, solved: 12, time_median_s: 9.6, time_total_s: 130.4 },
      { start: "interpolant", problems: 12, solved: 0, time_median_s: null, time_total_s: 40 },
    ],
    time_saved_against_cold: { nearest: 0.37, interpolant: null },
  });
  assert.deepEqual(rows[0], { start: "Usual first guess", solved: "11 of 12", median: "10.6 s", total: "317 s", saved: "" });
  assert.deepEqual(rows[1], { start: "Nearest solved example", solved: "12 of 12", median: "9.6 s", total: "130 s", saved: "37% less" });
  assert.equal(rows[2].median, "n/a");
  assert.equal(rows[2].saved, "");
});

test("the found escape says its cost and which start got there first", () => {
  const doc = {
    best: { delta_v_ms: 250.04, flight_days: 44.12 },
    candidates: [
      { start: "nearest", converged: true, flies: true, time_s: 9.1 },
      { start: "interpolant", converged: true, flies: true, time_s: 8.4 },
      { start: "cold", converged: false, flies: false, time_s: 30 },
    ],
  };
  assert.deepEqual(learnedVerdict(doc), {
    passed: true,
    text: "250.0 m/s in 44.1 days. 2 of 3 starts led to a trajectory that flies; the quickest, interpolated between examples, took 8.4 s.",
  });
  assert.deepEqual(learnedVerdict({ best: null, candidates: doc.candidates }), {
    passed: false,
    text: "None of the 3 starts led to a trajectory that flies.",
  });
});
