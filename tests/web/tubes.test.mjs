import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ENDING_COLORS,
  angleToTravel,
  countEndings,
  cssEndingColor,
  describePush,
  ending,
  endingColor,
  pointsToDraw,
  pushArrows,
  tubesKey,
} from "../../src/orbitect/apps/web/static/js/tubes.js";

/** A trajectory of an orbitect.manifold/1 document, with only what the page logic reads. */
function trajectory(outcome, closestKm, path = [[0, 0, 0]]) {
  return { outcome, moon_closest_km: closestKm, position_km: path };
}

const tubes = {
  outcomes: [
    { id: "reached", label: "Leaves the Earth-Moon system", count: 2 },
    { id: "timeout", label: "Still nearby after 120 days", count: 3 },
    { id: "keepout", label: "Enters the keep-out zone", count: 0 },
    { id: "Moon surface", label: "Hits the Moon", count: 1 },
    { id: "failed", label: "Could not be flown", count: 0 },
  ],
  trajectories: [
    trajectory("reached", 70000),
    trajectory("reached", 30000),
    trajectory("timeout", 90000),
    trajectory("timeout", 5000),
    trajectory("timeout", 62112),
    trajectory("Moon surface", 1737.4),
  ],
};

test("a trajectory ends in the keep-out zone if its closest pass is not outside it", () => {
  const [far, near, , , onIt] = tubes.trajectories;
  assert.equal(ending(far), "reached");
  assert.equal(ending(far, 62112), "reached");
  assert.equal(ending(near, 62112), "keepout");
  assert.equal(ending(near, null), "reached");
  // On the zone's edge counts as inside it, as the adapter counts it.
  assert.equal(ending(onIt, 62112), "keepout");
  assert.equal(ending(onIt, 62111), "timeout");
});

test("endings are counted with the zone and without, side by side", () => {
  assert.deepEqual(countEndings(tubes, 62112), [
    { id: "timeout", label: "Still nearby after 120 days", withZone: 1, without: 3 },
    { id: "keepout", label: "Enters the keep-out zone", withZone: 4, without: 0 },
    { id: "reached", label: "Leaves the Earth-Moon system", withZone: 1, without: 2 },
    { id: "Moon surface", label: "Hits the Moon", withZone: 0, without: 1 },
  ]);
  // A zone nothing reaches costs nothing: the two columns agree, and the zone has no row.
  const free = countEndings(tubes, 100);
  assert.ok(free.every((row) => row.withZone === row.without));
  assert.ok(!free.some((row) => row.id === "keepout"));
  const total = (rows, key) => rows.reduce((sum, row) => sum + row[key], 0);
  assert.equal(total(countEndings(tubes, 62112), "withZone"), 6);
  assert.equal(total(countEndings(tubes, 62112), "without"), 6);
});

test("every ending has a color, and one the page has not met gets a neutral one", () => {
  assert.equal(endingColor("reached"), ENDING_COLORS.reached);
  assert.equal(endingColor("somewhere new"), ENDING_COLORS.failed);
  assert.equal(cssEndingColor("keepout"), "#ff7a7a");
  assert.notEqual(ENDING_COLORS.reached, ENDING_COLORS.timeout);
});

test("with a zone, a path is drawn up to where it enters", () => {
  const moon = [100, 0, 0];
  const path = [[0, 0, 0], [50, 0, 0], [80, 0, 0], [95, 0, 0], [200, 0, 0]];
  const inward = trajectory("timeout", 5, path);
  assert.equal(pointsToDraw(inward, moon), 5);
  assert.equal(pointsToDraw(inward, moon, null), 5);
  // Thirty from the Moon: the third point is the first inside.
  assert.equal(pointsToDraw(inward, moon, 30), 3);
  // A zone the path never reaches leaves it whole.
  assert.equal(pointsToDraw(trajectory("reached", 400, path), moon, 30), 5);
  // The closest pass fell between two drawn points: stop at the nearest one.
  assert.equal(pointsToDraw(trajectory("timeout", 1, path), moon, 2), 4);
});

const push = {
  best: { phase_days: 3.2164, moon_distance_km: 2613.5, direction: [0, -1, 0] },
  rows: Array.from({ length: 120 }, (_, k) => ({
    phase_days: (k * 6.43) / 120,
    position_km: [k, 0, 0],
    velocity_kms: [0, -1.5, 0],
    direction: k === 60 ? [0, -1, 0] : [1, 0, 0],
    gain: k === 60 ? 1 : 0.35,
  })),
};

test("arrows are a few of the push rows, and always the best one", () => {
  const { arrows, best } = pushArrows({ push }, 30);
  assert.equal(arrows.length, 30);
  assert.equal(arrows[best].gain, 1);
  // A count that would step over the best row still shows it.
  const sparse = pushArrows({ push }, 7);
  assert.equal(sparse.arrows[sparse.best].gain, 1);
  assert.ok(sparse.arrows.length <= 9);
});

test("the angle between a burn and the direction of travel ignores which way round", () => {
  assert.ok(angleToTravel([0, 1, 0], [0, 2, 0]) < 1e-6);
  assert.ok(angleToTravel([0, -1, 0], [0, 2, 0]) < 1e-6);
  assert.ok(Math.abs(angleToTravel([1, 0, 0], [0, 2, 0]) - 90) < 1e-9);
  assert.ok(Math.abs(angleToTravel([1, 1, 0], [0, 3, 0]) - 45) < 1e-9);
});

test("the best push is said in a sentence", () => {
  assert.equal(
    describePush({ push }),
    "A small burn does most 2,614 km from the Moon, 3.2 days into the lap, pointed along " +
      "the direction of travel, forward or backward. It does 2.9 times what the worst place does.",
  );
  const across = structuredClone(push);
  across.rows[60].direction = [1, 0, 0];
  assert.match(describePush({ push: across }), /pointed 90 degrees off the direction of travel/);
});

test("an orbit's tubes have a name in the demo", () => {
  assert.equal(tubesKey("halo-l2-s", 32, "unstable"), "halo-l2-s.m32.unstable");
  assert.equal(tubesKey("halo-l2-s/computed/2", 0, "stable"), "halo-l2-s.computed.2.m0.stable");
});
