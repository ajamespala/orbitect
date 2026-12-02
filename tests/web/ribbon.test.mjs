import assert from "node:assert/strict";
import { test } from "node:test";

import {
  insertMembers,
  STABLE_COLOR,
  UNSTABLE_RAMP,
  branchMarks,
  branchPointsAt,
  countMembers,
  cssColor,
  describeBranchPoint,
  describeStability,
  farthestPoint,
  groupFamilies,
  instability,
  lapsToDraw,
  nearestMember,
  parentView,
  parseView,
  repeatPath,
  sliderCells,
  stabilityColor,
  staysOutside,
  viewKey,
} from "../../src/orbitect/apps/web/static/js/ribbon.js";

/** A member of an orbitect.family/1 document, with only what the page logic reads. */
function member(arclength, closestKm, tenfoldDays = null) {
  return {
    arclength_nd: arclength,
    moon_closest_km: closestKm,
    stability: { stable: tenfoldDays === null, tenfold_days: tenfoldDays },
  };
}

const family = [
  member(0, 51650, 4.9),
  member(1.0, 17000, 140),
  member(1.2, 15500),
  member(2.0, 70000, 3000),
  member(4.0, 80000),
];

test("the slider lands on the nearest member", () => {
  assert.equal(nearestMember(family, 0), 0);
  assert.equal(nearestMember(family, 0.49), 0);
  assert.equal(nearestMember(family, 0.51), 1);
  assert.equal(nearestMember(family, 1.11), 2);
  assert.equal(nearestMember(family, 3.5), 4);
  // Past either end it stays on the end.
  assert.equal(nearestMember(family, -3), 0);
  assert.equal(nearestMember(family, 99), 4);
});

test("an orbit stays outside a sphere it never reaches", () => {
  assert.equal(staysOutside(family[0], 62112), false);
  assert.equal(staysOutside(family[3], 62112), true);
  // On the sphere is not outside it: the same rule as the engine's family.outside.
  assert.equal(staysOutside(family[3], 70000), false);
  assert.deepEqual(countMembers(family, 62112), { total: 5, outside: 2, stable: 2 });
  assert.deepEqual(countMembers(family, 1000), { total: 5, outside: 5, stable: 2 });
});

test("stable orbits are green and unstable ones run from yellow to magenta", () => {
  assert.equal(stabilityColor(family[2]), STABLE_COLOR);
  // Slower than the slow end and faster than the fast end sit on the ends.
  assert.equal(stabilityColor(member(0, 1, 5000)), UNSTABLE_RAMP[0]);
  assert.equal(stabilityColor(member(0, 1, 300)), UNSTABLE_RAMP[0]);
  assert.equal(stabilityColor(member(0, 1, 3)), UNSTABLE_RAMP[2]);
  assert.equal(stabilityColor(member(0, 1, 0.5)), UNSTABLE_RAMP[2]);
  // Thirty days is halfway on a logarithmic scale: the middle color.
  assert.equal(stabilityColor(member(0, 1, 30)), UNSTABLE_RAMP[1]);
  assert.ok(instability(member(0, 1, 10)) > instability(member(0, 1, 100)));
  assert.equal(instability(family[2]), 0);
  assert.equal(cssColor(0x00ff0a), "#00ff0a");
  assert.equal(cssColor(STABLE_COLOR), "#3fd08f");
});

test("stability is said in plain words", () => {
  assert.deepEqual(describeStability(family[2]), {
    kind: "stable",
    verdict: "Stable",
    detail: "A small error stays small.",
  });
  assert.deepEqual(describeStability(family[0]), {
    kind: "unstable",
    verdict: "Unstable",
    detail: "A small error grows tenfold every 4.9 days.",
  });
  // Unstable by the numbers, but over years: say so.
  assert.deepEqual(describeStability(family[3]), {
    kind: "nearly",
    verdict: "Nearly stable",
    detail: "A small error takes 8 years to grow tenfold.",
  });
});

test("the slider's strip gives each member the stretch nearest to it", () => {
  const cells = sliderCells(family);
  assert.equal(cells.length, 5);
  assert.equal(cells[0].from, 0);
  assert.equal(cells[4].to, 1);
  for (let i = 1; i < cells.length; i += 1) assert.equal(cells[i].from, cells[i - 1].to);
  assert.ok(Math.abs(cells[0].to - 0.125) < 1e-12);
  assert.ok(Math.abs(cells[2].to - 0.4) < 1e-12);
  // A family of one fills the strip.
  assert.deepEqual(sliderCells([member(0, 1)]), [{ from: 0, to: 1 }]);
});

test("families are listed under their headings in the order they come", () => {
  const menu = [
    { id: "halo-l1-n", group: "Around L1" },
    { id: "halo-l2-s", group: "Around L2" },
    { id: "lyapunov-l1", group: "Around L1" },
    { id: "dro", group: "Around the Moon" },
  ];
  assert.deepEqual(
    groupFamilies(menu).map(({ group, families }) => [group, families.map((f) => f.id)]),
    [
      ["Around L1", ["halo-l1-n", "lyapunov-l1"]],
      ["Around L2", ["halo-l2-s"]],
      ["Around the Moon", ["dro"]],
    ],
  );
  assert.deepEqual(groupFamilies([]), []);
});

test("with the stars held still an orbit is drawn for a month", () => {
  const rate = (2 * Math.PI) / 27.28; // radians per day
  assert.equal(lapsToDraw(6.56, rate), 5);
  assert.equal(lapsToDraw(27.28, rate), 1);
  assert.equal(lapsToDraw(100, rate), 1);
  // A three-hour orbit is not drawn two hundred times.
  assert.equal(lapsToDraw(0.16, rate), 30);
  assert.equal(lapsToDraw(0.16, rate, 12), 12);
});

test("repeated laps retrace the path while the clock runs on", () => {
  const orbit = {
    period_days: 2,
    t_days: [0, 1, 2],
    position_km: [[1, 0, 0], [0, 1, 0], [1, 0, 0]],
  };
  assert.deepEqual(repeatPath(orbit, 1), { positions: orbit.position_km, times: [0, 1, 2] });
  const twice = repeatPath(orbit, 2);
  assert.deepEqual(twice.times, [0, 1, 2, 3, 4]);
  assert.deepEqual(twice.positions, [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0]]);
});

test("the far point of a path is the one furthest from the center", () => {
  const path = [[1, 0, 0], [0, 5, 0], [0, 0, -2]];
  assert.equal(farthestPoint(path, [0, 0, 0]), 1);
  assert.equal(farthestPoint(path, [0, 6, 0]), 2);
});

// --- Computed families and their branch points -------------------------------------------

const halos = { id: "halo-l2-s", source: "computed", branch: [] };
const butterflies = { id: "halo-l2-s", source: "computed", branch: [2] };

test("a view has a key that goes in the address and comes back out", () => {
  assert.equal(viewKey({ id: "dro" }), "dro");
  assert.equal(viewKey({ id: "dro", source: "catalog", branch: [] }), "dro");
  assert.equal(viewKey(halos), "halo-l2-s/computed");
  assert.equal(viewKey(butterflies), "halo-l2-s/computed/2");
  assert.equal(viewKey({ ...halos, branch: [2, 0] }), "halo-l2-s/computed/2/0");
  for (const view of [halos, butterflies, { id: "resonant-31", source: "catalog", branch: [] }]) {
    assert.deepEqual(parseView(viewKey(view)), view);
  }
  // Anything else is not a view.
  for (const junk of [undefined, "", "Halo L2", "dro/guessed", "dro/computed/x", "dro/computed/1/"]) {
    assert.equal(parseView(junk), null, String(junk));
  }
});

test("a family that left another knows the way back", () => {
  assert.deepEqual(parentView(butterflies), halos);
  assert.deepEqual(parentView({ ...halos, branch: [2, 0] }), butterflies);
  assert.equal(parentView(halos), null);
  assert.equal(parentView({ id: "dro", source: "catalog", branch: [] }), null);
});

const computed = {
  summary: { arclength_nd: 4 },
  members: family,
  bifurcations: [
    { index: 0, kind: "fold", title: "Turning point", arclength_nd: 1.05, period_days: 10.5593, leaves: null },
    {
      index: 1,
      kind: "period_doubling",
      title: "Period doubling",
      arclength_nd: 1.21,
      period_days: 9.6148,
      leaves: "A family of orbits that close after two laps",
    },
    {
      index: 2,
      kind: "period_doubling",
      title: "Period doubling",
      arclength_nd: 3.9,
      period_days: 6.0919,
      leaves: "Butterfly orbits, southern",
    },
  ],
};

test("branch points are marked along the slider", () => {
  const marks = branchMarks(computed);
  assert.deepEqual(marks.map((mark) => mark.index), [0, 1, 2]);
  assert.ok(Math.abs(marks[0].at - 0.2625) < 1e-12);
  assert.ok(Math.abs(marks[2].at - 0.975) < 1e-12);
  assert.equal(marks[0].leaves, null);
  assert.equal(marks[2].leaves, "Butterfly orbits, southern");
  assert.equal(marks[1].title, "Period doubling");
  // A family with none has no marks.
  assert.deepEqual(branchMarks({ summary: { arclength_nd: 1 }, bifurcations: [] }), []);
});

test("a branch point is described by where it is and what leaves", () => {
  assert.deepEqual(describeBranchPoint(computed.bifurcations[2]), {
    where: "Where one lap takes 6.09 days",
    leaves: "Leaves here: Butterfly orbits, southern.",
  });
  assert.deepEqual(describeBranchPoint(computed.bifurcations[1]), {
    where: "Where one lap takes 9.61 days",
    leaves: "Leaves here: a family of orbits that close after two laps.",
  });
  assert.deepEqual(describeBranchPoint(computed.bifurcations[0]), {
    where: "Where one lap takes 10.56 days",
    leaves: "Nothing leaves here: the family turns around.",
  });
});

test("a branch point belongs to the member nearest to it", () => {
  // Members sit at 0, 1.0, 1.2, 2.0 and 4.0 along the family.
  assert.deepEqual(branchPointsAt(computed, 1).map((point) => point.index), [0]);
  assert.deepEqual(branchPointsAt(computed, 2).map((point) => point.index), [1]);
  assert.deepEqual(branchPointsAt(computed, 4).map((point) => point.index), [2]);
  assert.deepEqual(branchPointsAt(computed, 0), []);
  assert.deepEqual(branchPointsAt(computed, 3), []);
});

test("orbits found between the members take their place along the family", () => {
  const members = [0, 1, 2].map((s) => ({ index: s, arclength_nd: s }));
  const { members: merged, at } = insertMembers(members, [{ arclength_nd: 1.5, index: null }]);
  assert.deepEqual(merged.map((m) => m.arclength_nd), [0, 1, 1.5, 2]);
  assert.deepEqual(merged.map((m) => m.index), [0, 1, 2, 3]);
  assert.equal(at, 2);
  assert.equal(merged[2].between, true);
  assert.equal(merged[1].between, undefined);
  assert.equal(insertMembers(members, []).at, -1);
});
