import assert from "node:assert/strict";
import test from "node:test";

import { budgetVerdict, computeBudget } from "../../src/orbitect/apps/web/static/js/budget.js";
import { histogram, keepingLeg, keepingLines, speed } from "../../src/orbitect/apps/web/static/js/keeping.js";

const leg = (name, delta_v_ms, more = {}) => ({ name, delta_v_ms, margin_pct: 0, exhaust_velocity_ms: null, source: "given", check: null, note: "", ...more });

test("the page's budget matches the engine's mission_budget leg by leg", () => {
  // The engine's own numbers for these legs (orbitect.apps.budget.mission_budget).
  const { rows, summary } = computeBudget({
    legs: [
      leg("Transfer and insertion", 400),
      leg("Station-keeping", 6.85, { exhaust_velocity_ms: 2000 }),
      leg("Disposal", 163.6, { margin_pct: 10, check: "fail" }),
    ],
    mass_kg: 1000,
    exhaust_velocity_ms: 3000,
    propellant_kg: 250,
  });
  const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} against ${b}`);
  close(rows[0].propellant_kg, 124.82668095705253);
  close(rows[1].propellant_kg, 2.9923413080631462);
  close(rows[2].delta_v_ms, 179.96);
  close(rows[2].propellant_kg, 50.78091410950162);
  close(summary.final_mass_kg, 821.4000636253827);
  close(summary.propellant_left_kg, 71.4000636253827);
  assert.deepEqual(summary.legs_failing, ["Disposal"]);
  assert.equal(summary.check, "fail");
});

test("the budget's verdict says the totals and the tank in plain words", () => {
  const { summary } = computeBudget({ legs: [leg("Arrive", 237.6)], mass_kg: 1000, exhaust_velocity_ms: 3000, propellant_kg: 50 });
  const verdict = budgetVerdict(summary);
  assert.equal(verdict.passed, false);
  assert.match(verdict.text, /^237\.6 m\/s and 76\.1 kg of propellant in all\. 26\.1 kg more than the 50\.0 kg on board\.$/);
  const open = budgetVerdict(computeBudget({ legs: [leg("Arrive", 237.6)], mass_kg: 1000, exhaust_velocity_ms: 3000 }).summary);
  assert.equal(open.passed, true);
  assert.match(open.text, /No propellant on board given/);
});

test("a bad budget is refused in plain words", () => {
  assert.throws(() => computeBudget({ legs: [], mass_kg: 1000, exhaust_velocity_ms: 3000 }), /Add at least one leg/);
  assert.throws(() => computeBudget({ legs: [leg("Arrive", -1)], mass_kg: 1000, exhaust_velocity_ms: 3000 }), /Arrive: delta-v must be a number, not negative/);
  assert.throws(() => computeBudget({ legs: [leg("Arrive", 1)], mass_kg: 1000, exhaust_velocity_ms: 3000, propellant_kg: 2000 }), /less than the whole mass/);
});

const KEEPING = {
  summary: {
    trials: 10,
    held: 10,
    revolutions: 12,
    period_days: 6.56,
    mean_per_revolution_ms: 0.0174,
    p95_per_revolution_ms: 0.0246,
    mean_per_year_ms: 0.97,
    p95_per_year_ms: 1.37,
    mean_propellant_per_year_kg: 0.32,
    uncontrolled_median_revolutions: 10,
    complete: true,
    check: "pass",
  },
  rows: [],
};

test("station-keeping is said in plain words, small speeds in mm/s", () => {
  assert.equal(speed(0.0174), "17.4 mm/s");
  assert.equal(speed(1.37), "1.37 m/s");
  const lines = keepingLines(KEEPING);
  assert.equal(lines.passed, true);
  assert.equal(lines.verdict, "Held in all 10 trials for 12 revolutions (79 days)");
  assert.equal(lines.perYear, "0.97 m/s a year on average, 1.37 m/s at the 95th percentile");
  assert.match(lines.uncontrolled, /lost after about 10 revolutions \(66 days\)/);
  const failed = keepingLines({ ...KEEPING, summary: { ...KEEPING.summary, held: 7, check: "fail" } });
  assert.equal(failed.passed, false);
  assert.equal(failed.verdict, "Held in 7 of 10 trials");
});

test("the station-keeping leg is the delta-v a year times the years, as the engine makes it", () => {
  const made = keepingLeg(KEEPING, 5);
  assert.equal(made.name, "Station-keeping, 5 years");
  assert.ok(Math.abs(made.delta_v_ms - 6.85) < 1e-12);
  assert.equal(made.source, "Monte Carlo, 10 trials, p95 per year");
  assert.ok(Math.abs(keepingLeg(KEEPING, 2, "mean").delta_v_ms - 1.94) < 1e-12);
});

test("the histogram counts every trial once", () => {
  const bins = histogram([1, 1.1, 1.2, 2, 3], 4);
  assert.equal(bins.length, 4);
  assert.equal(bins.reduce((sum, bin) => sum + bin.count, 0), 5);
  assert.equal(bins[3].count, 1);
  assert.deepEqual(histogram([2, 2]), [{ low: 2, high: 2, count: 2 }]);
  assert.deepEqual(histogram([]), []);
});

test("station-keeping with the Sun says how far the carried orbit moved", () => {
  const sunny = {
    ...KEEPING,
    sun: { sun_phase_deg: 30, carried: { moved_km: 3674.2, largest_vx_ms: 1.2 }, carried_path: null },
  };
  assert.equal(
    keepingLines(sunny).sun,
    "With the Sun at 30 degrees: the orbit carried into that model moves up to 3,674 km from the original, and crosses its plane at up to 1.20 m/s along x",
  );
  assert.equal(keepingLines(KEEPING).sun, "");
});
