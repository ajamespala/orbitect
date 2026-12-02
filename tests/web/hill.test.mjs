import assert from "node:assert/strict";
import { test } from "node:test";

import {
  REGIMES,
  describeHill,
  fromSlider,
  gatewayMarks,
  hillKey,
  regime,
  regimeOf,
  sliderSpan,
  toSlider,
} from "../../src/orbitect/apps/web/static/js/hill.js";

// The Earth-Moon values, as the engine's gateways() gives them.
const GATES = { L1: 3.18834, L2: 3.17216, L3: 3.01215, L4: 2.988, L5: 2.988 };

function hill(jacobi, exact = true) {
  return {
    jacobi_nd: jacobi,
    gateways_nd: GATES,
    exact,
    labels: ["The way between the Earth and the Moon is open", "The way out past the Moon is open"],
  };
}

test("each range of energy has its own shape", () => {
  assert.equal(regimeOf(3.2, GATES), "closed");
  assert.equal(regimeOf(3.18, GATES), "L1");
  assert.equal(regimeOf(3.05, GATES), "L2");
  assert.equal(regimeOf(3.0, GATES), "L3");
  assert.equal(regimeOf(2.9, GATES), "L4");
  // At a gateway's own value the way is still shut: it opens just below it.
  assert.equal(regimeOf(GATES.L2, GATES), "L1");
  assert.equal(regime(3.05, GATES).title, "Open past the Moon");
  assert.equal(REGIMES.length, 5);
});

test("the slider spans every gateway, and the orbit's energy however far out", () => {
  const span = sliderSpan(GATES);
  assert.ok(span.low < GATES.L4 && span.high > GATES.L1);
  const far = sliderSpan(GATES, 2.9);
  assert.ok(far.low < 2.9 && far.high === span.high);
});

test("gateways sit left to right in the order they open", () => {
  const marks = gatewayMarks(GATES, sliderSpan(GATES));
  assert.deepEqual(
    marks.map((mark) => mark.name),
    ["L1", "L2", "L3", "L4, L5"],
  );
  const at = marks.map((mark) => mark.at);
  assert.deepEqual(at, [...at].sort((a, b) => a - b));
  assert.ok(at[0] > 0 && at[3] < 1);
});

test("the slider runs on the Jacobi constant reversed: more energy to the right", () => {
  assert.ok(toSlider(3.0) > toSlider(3.1));
  assert.equal(fromSlider(String(toSlider(3.05))), 3.05);
});

test("the region is described against the orbit's own energy", () => {
  assert.equal(describeHill(hill(3.05), 3.05).headline, "Open past the Moon, at the orbit's own energy");
  assert.match(describeHill(hill(3.0), 3.05).headline, /more energy than the orbit/);
  assert.match(describeHill(hill(3.1), 3.05).headline, /less energy than the orbit/);
  assert.equal(describeHill(hill(3.05)).headline, "Open past the Moon");
  assert.equal(describeHill(hill(3.05)).lines.length, 2);
  assert.equal(describeHill(hill(3.05)).note, "");
  assert.match(describeHill(hill(3.05, false)).note, /demo/);
  assert.equal(describeHill(hill(3.05)).jacobi, "Jacobi constant 3.0500");
  assert.equal(
    describeHill(hill(3.05)).reach,
    "Reachable without adding energy: around the Earth and the Moon, and out past the Moon to beyond Earth-Moon space.",
  );
  assert.match(describeHill(hill(3.2)).reach, /: only the region around the Earth, or the one around the Moon/);
  for (const item of REGIMES) assert.ok(item.reach.endsWith("."), item.id);
});

test("requests are cached to four decimals", () => {
  assert.equal(hillKey(3.051240453), "3.0512");
  assert.equal(hillKey("3.1"), "3.1000");
});
