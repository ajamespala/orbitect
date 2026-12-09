import assert from "node:assert/strict";
import test from "node:test";

import { inShadow, sunlightLine } from "../../src/orbitect/apps/web/static/js/sunlight.js";

test("sunlight along the flight is one plain line", () => {
  assert.equal(sunlightLine(null), "");
  assert.equal(
    sunlightLine({ passes: 0, shadow_hours: 0, longest_shadow_hours: 0, first_day: null }),
    "In sunlight for the whole flight: the Earth and the Moon never hide the Sun.",
  );
  assert.equal(
    sunlightLine({ passes: 5, shadow_hours: 3.28, longest_shadow_hours: 2.19, first_day: 6.7 }),
    "In shadow for 3.3 hours in all: 5 passes, the longest 2.2 hours, the first on day 6.7. A solar-powered engine has no power there.",
  );
  assert.match(sunlightLine({ passes: 1, shadow_hours: 1, longest_shadow_hours: 1, first_day: 2 }), /: one pass,/);
});

test("points below half the Sun's light are in shadow, and a mismatched count draws nothing", () => {
  assert.deepEqual(inShadow({ fraction: [1, 0.6, 0.4, 0] }, 4), [false, false, true, true]);
  assert.equal(inShadow({ fraction: [1, 0] }, 3), null);
  assert.equal(inShadow(null, 3), null);
});
