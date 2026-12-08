// Station-keeping: the Monte Carlo's numbers in plain words, a histogram over
// trials, and the leg it gives a mission budget.

import { formatNumber } from "./format.js";

/** Plain m/s: millimetres per second below 0.1 m/s, so a small budget stays readable. */
export function speed(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) return "n/a";
  return Math.abs(ms) < 0.1 ? `${formatNumber(ms * 1000, 1)} mm/s` : `${formatNumber(ms, 2)} m/s`;
}

/**
 * Count values into equal bins between their least and greatest.
 * Returns [{ low, high, count }]; one bin when every value is the same.
 */
export function histogram(values, bins = 8) {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return [];
  const low = Math.min(...finite);
  const high = Math.max(...finite);
  if (high === low) return [{ low, high, count: finite.length }];
  const width = (high - low) / bins;
  const counts = Array.from({ length: bins }, (_, i) => ({ low: low + i * width, high: low + (i + 1) * width, count: 0 }));
  for (const value of finite) counts[Math.min(bins - 1, Math.floor((value - low) / width))].count += 1;
  return counts;
}

/** The run's verdict and headline numbers, in plain words. */
export function keepingLines(doc) {
  const s = doc.summary;
  const passed = s.check === "pass";
  const days = s.period_days * s.revolutions;
  const lost = s.uncontrolled_median_revolutions;
  const sun = doc.sun;
  const carried = sun && sun.carried;
  return {
    passed,
    sun: carried
      ? `With the Sun at ${formatNumber(sun.sun_phase_deg, 0)} degrees: the orbit carried into that model moves up to ${formatNumber(carried.moved_km, 0)} km from the original, and crosses its plane at up to ${speed(carried.largest_vx_ms)} along x`
      : "",
    verdict: passed
      ? `Held in all ${s.trials} trials for ${s.revolutions} revolutions (${formatNumber(days, 0)} days)`
      : `Held in ${s.held} of ${s.trials} trials${s.complete ? "" : "; the time limit cut the run short"}`,
    perRevolution: `${speed(s.mean_per_revolution_ms)} a revolution on average, ${speed(s.p95_per_revolution_ms)} at the 95th percentile`,
    perYear: `${speed(s.mean_per_year_ms)} a year on average, ${speed(s.p95_per_year_ms)} at the 95th percentile`,
    propellant:
      s.mean_propellant_per_year_kg === undefined || s.mean_propellant_per_year_kg === null
        ? ""
        : `${formatNumber(s.mean_propellant_per_year_kg, 2)} kg of propellant a year on average`,
    uncontrolled: Number.isFinite(lost)
      ? `Without burns the same start is lost after about ${formatNumber(lost, 0)} revolutions (${formatNumber(lost * s.period_days, 0)} days)`
      : "",
  };
}

/**
 * The station-keeping leg of a budget, as the engine's station_keeping_leg makes it:
 * the delta-v a year at the mean or 95th percentile, times the years.
 */
export function keepingLeg(doc, years, percentile = "p95") {
  const perYear = doc.summary[`${percentile}_per_year_ms`];
  return {
    name: `Station-keeping, ${years} years`,
    delta_v_ms: perYear * years,
    margin_pct: 0,
    exhaust_velocity_ms: null,
    source: `Monte Carlo, ${doc.summary.trials} trials, ${percentile} per year`,
    check: null,
    note: "",
  };
}
