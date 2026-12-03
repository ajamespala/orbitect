import assert from "node:assert/strict";
import test from "node:test";

import { GROWTH_CHOICES, arcSpans, describeArcs } from "../../src/orbitect/apps/web/static/js/arcs.js";

test("arcSpans turns arc starts into spans that fill the flight", () => {
  const spans = arcSpans([0, 1.5, 2, 50], 100);
  assert.deepEqual(
    spans.map(({ start, end }) => [start, end]),
    [
      [0, 1.5],
      [1.5, 2],
      [2, 50],
      [50, 100],
    ],
  );
  const total = spans.reduce((sum, span) => sum + span.share, 0);
  assert.ok(Math.abs(total - 1) < 1e-12);
  assert.equal(spans[0].share, 0.015);
});

test("arcSpans has nothing to say about a point without arcs", () => {
  assert.deepEqual(arcSpans(null, 100), []);
  assert.deepEqual(arcSpans([], 100), []);
  assert.deepEqual(arcSpans([0, 1], 0), []);
});

test("describeArcs says how many arcs and how long", () => {
  assert.equal(
    describeArcs(arcSpans([0, 1.5, 2, 50], 100)),
    "Cut into 4 arcs, from 0.5 to 50 days long: shortest where the flight is most sensitive.",
  );
  assert.match(describeArcs(arcSpans([0], 7.25)), /^Cut into one arc, 7\.3 days long/);
  assert.equal(describeArcs([]), "");
});

test("the standard growth comes first and is the engine's default", () => {
  assert.equal(GROWTH_CHOICES[0].value, 1000);
  assert.deepEqual(
    GROWTH_CHOICES.map((choice) => choice.value).sort((a, b) => a - b),
    [100, 1000, 10000],
  );
});
