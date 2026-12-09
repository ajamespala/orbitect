import assert from "node:assert/strict";
import test from "node:test";

import { baselineLine, searchVerdict } from "../../src/orbitect/apps/web/static/js/search.js";

test("the low-energy baseline is one plain line, or nothing when there is none to say", () => {
  assert.equal(baselineLine(null), "");
  assert.equal(
    baselineLine({ found: false, label: "No single burn of 0.5 to 50 m/s reaches the goal by coasting within 120 days with every limit in force (112 tried)" }),
    "Low-energy baseline: No single burn of 0.5 to 50 m/s reaches the goal by coasting within 120 days with every limit in force (112 tried).",
  );
  assert.equal(
    baselineLine({ found: true, delta_v_ms: 0.5, flight_days: 94.2 }),
    "Low-energy baseline: 0.5 m/s in 94.2 days, one burn and then coasting.",
  );
});

test("the search says whether it found a cheaper route, and how many solves it took", () => {
  const none = searchVerdict({
    summary: { complete: true, improved: false, solves: 13, converged_and_fly: 9, distinct_answers: 3 },
  });
  assert.deepEqual(none, {
    passed: true,
    text: "No cheaper route found nearby: the answer above is the cheapest the search found. 9 of 13 solves converged to a trajectory that flies, 3 distinct answers.",
  });
  const cheaper = searchVerdict({
    summary: {
      complete: false,
      improved: true,
      best_delta_v_ms: 11.9,
      best_flight_days: 55.9,
      gain_percent: 92.0,
      solves: 13,
      converged_and_fly: 4,
      distinct_answers: 1,
    },
  });
  assert.equal(cheaper.passed, false);
  assert.match(cheaper.text, /^Cheaper route found: 11\.9 m\/s in 55\.9 days, 92\.0% less than the answer above\. 4 of 13 solves converged to a trajectory that flies, 1 distinct answer\. The time limit cut/);
});
