import assert from "node:assert/strict";
import { test } from "node:test";

import {
  PARTNERS,
  describeTransfers,
  entersZone,
  sectionBounds,
  sectionScale,
  transfersKey,
} from "../../src/orbitect/apps/web/static/js/transfers.js";

function transfer(days, closestKm, { free = true, passed = true } = {}) {
  return {
    free,
    passed,
    flight_days: days,
    days_to_section: 12.3,
    delta_v_ms: free ? 1e-9 : 4.2,
    moon_closest_km: closestKm,
    section_point: [-20000, 150],
  };
}

function doc(transfers) {
  return {
    days: 30,
    arrival: { label: "L2 Lyapunov orbits" },
    cuts: {
      leaving: [[-10000, 100], [-30000, 200], [-20000, 300]],
      arriving: [[-15000, 50], [-25000, 250]],
    },
    transfers,
  };
}

test("every family's partner is mutual, across the Moon", () => {
  for (const [family, partner] of Object.entries(PARTNERS)) assert.equal(PARTNERS[partner], family);
  assert.equal(transfersKey("lyapunov-l1", 7), "lyapunov-l1.m7");
  assert.equal(transfersKey("lyapunov-l1", 8, "computed"), "lyapunov-l1.computed.m8");
});

test("the plot covers both cuts and every transfer, with a margin", () => {
  const bounds = sectionBounds(doc([transfer(28.2, 30000)]));
  assert.ok(bounds.x[0] < -30000 && bounds.x[1] > -10000);
  assert.ok(bounds.y[0] < 50 && bounds.y[1] > 300);
  const scale = sectionScale(bounds, 200, 100);
  const [left, bottom] = scale([bounds.x[0], bounds.y[0]]);
  assert.deepEqual([left, bottom], [0, 100]);
  // Higher speeds sit higher on the plot.
  assert.ok(scale([-20000, 300])[1] < scale([-20000, 100])[1]);
});

test("a single point still gets a plot of some size", () => {
  const bounds = sectionBounds({ cuts: { leaving: [[5, 5]], arriving: [] }, transfers: [] });
  assert.ok(bounds.x[1] > bounds.x[0] && bounds.y[1] > bounds.y[0]);
});

test("the headline counts free transfers, and the zone's price", () => {
  const found = doc([transfer(28.22, 30418), transfer(28.28, 19146)]);
  const wide = describeTransfers(found, 62112);
  assert.equal(
    wide.headline,
    "2 free transfers to the L2 Lyapunov orbit with the same energy: 28.2 and 28.3 days, for no propellant at all. " +
      "With the 62,112 km keep-out zone, none: every one passes inside it.",
  );
  assert.ok(wide.rows.every((row) => !row.passed));
  assert.match(wide.rows[0].detail, /inside the keep-out zone/);
  // Listed shortest first, whatever order the search found them in.
  const swapped = doc([transfer(28.28, 19146), transfer(28.22, 30418)]);
  assert.match(describeTransfers(swapped, 1800).headline, /: 28\.2 and 28\.3 days,/);
  const narrow = describeTransfers(found, 20000);
  assert.match(narrow.headline, /With the 20,000 km keep-out zone, 1 of them\./);
  const none = describeTransfers(found, 1800);
  assert.doesNotMatch(none.headline, /keep-out/);
  assert.ok(none.rows.every((row) => row.passed));
  assert.equal(none.rows[0].title, "Free transfer, 28.2 days");
});

test("with none found it says so, and a near miss names its burn", () => {
  const found = doc([transfer(30, 25000, { free: false, passed: false })]);
  const said = describeTransfers(found, 1800);
  assert.equal(said.headline, "No free transfer to the L2 Lyapunov orbit at this energy within 30 days a leg.");
  assert.equal(said.rows[0].title, "Closest approach, 4.20 m/s");
  assert.ok(!said.rows[0].passed);
  assert.ok(entersZone(transfer(1, 100), 100));
});
