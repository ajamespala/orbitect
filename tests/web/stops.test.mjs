import assert from "node:assert/strict";
import test from "node:test";

import { describeStops, stopLabel, stopRows } from "../../src/orbitect/apps/web/static/js/stops.js";

const coast = (model, passed, verdict) => ({
  model,
  label: model === "cr3bp" ? "Earth and Moon alone, as solved" : "With the Sun",
  passed,
  verdict,
});

// The reference escape: back from every stop without the Sun, away from each with it.
const stops = [10.0, 18.1, 26.3, 34.4].map((d, i) => ({
  day: d,
  distance_km: 473610 + 280000 * i,
  coasts: [coast("cr3bp", false, "Returns after 524 days"), coast("sun", true, "Stays away for 10.0 years")],
}));

test("describeStops gives each model's earliest stop that stays away, in plain words", () => {
  assert.deepEqual(describeStops(stops), [
    { model: "cr3bp", passed: false, text: "Earth and Moon alone: it comes back from every early stop." },
    { model: "sun", passed: true, text: "With the Sun: stopping on day 10.0 already stays away." },
  ]);
  const later = stops.map((stop, i) => ({
    ...stop,
    coasts: [coast("cr3bp", i >= 2, "x"), stop.coasts[1]],
  }));
  assert.equal(describeStops(later)[0].text, "Earth and Moon alone: it stays away if the engine runs to day 26.3.");
});

test("describeStops and stopRows are empty without stops", () => {
  assert.deepEqual(describeStops([]), []);
  assert.deepEqual(describeStops(undefined), []);
  assert.deepEqual(stopRows(undefined), []);
});

test("stopRows spells out the chosen stop, and stopLabel names it", () => {
  assert.deepEqual(stopRows(stops[0]), [
    { model: "cr3bp", passed: false, text: "Earth and Moon alone: Returns after 524 days." },
    { model: "sun", passed: true, text: "With the Sun: Stays away for 10.0 years." },
  ]);
  assert.equal(stopLabel(stops[0]), "Day 10.0 · 474 thousand km");
});
