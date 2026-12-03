import assert from "node:assert/strict";
import test from "node:test";

import {
  answerRows,
  limitCost,
  phaseLines,
  priceLines,
  roundingLine,
  problemDemoKey,
  wholeLines,
} from "../../src/orbitect/apps/web/static/js/problems.js";

const free = { exhaust_velocity_kms: 15.82, propellant_kg: 135.0, propellant_fraction: 0.135, engine_on_hours: 0.303, prices: [] };
const limited = {
  exhaust_velocity_kms: 13.98,
  propellant_kg: 138.4,
  propellant_fraction: 0.1384,
  engine_on_hours: 0.242,
  prices: [{ name: "Engine-on time: highest allowed", value: 0.0123, unit: "of the initial mass per h" }],
};

test("answerRows gives the numbers a person reads, in km/s, kg, % and minutes", () => {
  assert.deepEqual(answerRows(free), [
    ["Exhaust velocity", "15.8", "km/s"],
    ["Propellant", "135", "kg"],
    ["Share of the mass", "13.50", "%"],
    ["Electric engine on", "18.2", "minutes"],
  ]);
  assert.equal(answerRows({ ...free, exhaust_velocity_kms: null, engine_on_hours: null }).length, 2);
});

test("the limit's price and cost are said plainly", () => {
  assert.deepEqual(priceLines(limited), ["Each extra hour of engine time would save 0.012 of the initial mass per h."]);
  assert.deepEqual(priceLines(free), []);
  assert.match(limitCost(free, limited), /^The limit costs 3\.4 kg of propellant/);
});

test("branch and bound and the phases read as sentences", () => {
  assert.deepEqual(
    wholeLines([
      { lowest_kms: 7.905, highest_kms: 15.81, propellant_fraction: 0.2398, kept: "split" },
      { lowest_kms: 7.905, highest_kms: 7.905, propellant_fraction: 0.2411, kept: "whole" },
      { lowest_kms: 15.81, highest_kms: 15.81, propellant_fraction: null, kept: "failed" },
    ]),
    [
      "Exhaust velocity between 7.9 and 15.8 km/s, 23.98% of the mass: not whole, so split in two.",
      "Exhaust velocity exactly 7.9 km/s, 24.11% of the mass: a whole answer, kept.",
      "Exhaust velocity exactly 15.8 km/s: no climb at all.",
    ],
  );
  assert.deepEqual(phaseLines([{ name: "Coast", hours: 0.00934 }]), ["Coast: 0.6 minutes"]);
  assert.deepEqual(phaseLines([{ name: "Coast", hours: 0.00934, flyable: true, optimal: true }]), [
    "Coast: 0.6 minutes, both checks pass",
  ]);
  assert.equal(
    roundingLine({ exhaust_velocity_kms: [7.905], rounding_fraction: 0.00134, problems_solved: 3 }, 1000),
    "Whole numbers cost 1.3 kg more than the free choice: 7.9 km/s is kept, after 3 problems solved.",
  );
  assert.match(roundingLine({ exhaust_velocity_kms: [15.81], rounding_fraction: 5e-10, problems_solved: 1 }, 1000), /cost nothing here/);
  assert.equal(roundingLine(null, 1000), "");
});

test("problemDemoKey names the precomputed questions only", () => {
  assert.equal(problemDemoKey({ question: "whole", power: "lower" }), "whole--lower");
  assert.equal(problemDemoKey({ question: "budget", power: "standard", budget_share: 0.7 }), null);
  assert.equal(problemDemoKey({ question: "choose", mass_kg: 500 }), null);
});
