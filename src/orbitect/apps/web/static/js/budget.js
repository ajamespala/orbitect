// The mission budget: the rocket equation leg by leg, as the engine's
// mission_budget does it, for the demo (the live page asks the server).

import { formatNumber } from "./format.js";

/**
 * Budget the legs. Each leg: { name, delta_v_ms, margin_pct, exhaust_velocity_ms, source, check, note }.
 * Returns { rows, summary } with the engine's keys, or throws an Error in plain words.
 */
export function computeBudget({ legs, mass_kg, exhaust_velocity_ms, propellant_kg = null }) {
  if (!legs.length) throw new Error("Add at least one leg.");
  if (!(mass_kg > 0 && exhaust_velocity_ms > 0)) throw new Error("The mass and exhaust velocity must be positive.");
  if (propellant_kg !== null && !(propellant_kg > 0 && propellant_kg < mass_kg)) {
    throw new Error("The propellant on board must be more than nothing and less than the whole mass.");
  }
  let mass = mass_kg;
  const rows = legs.map((leg) => {
    if (!(Number.isFinite(leg.delta_v_ms) && leg.delta_v_ms >= 0)) throw new Error(`${leg.name}: delta-v must be a number, not negative.`);
    if (!(leg.margin_pct >= 0)) throw new Error(`${leg.name}: margin must not be negative.`);
    const exhaust = leg.exhaust_velocity_ms || exhaust_velocity_ms;
    const dv = leg.delta_v_ms * (1 + leg.margin_pct / 100);
    const after = mass * Math.exp(-dv / exhaust);
    const row = {
      name: leg.name,
      source: leg.source,
      delta_v_ms: dv,
      margin_fraction: leg.margin_pct / 100,
      exhaust_velocity_ms: exhaust,
      mass_before_kg: mass,
      propellant_kg: mass - after,
      mass_after_kg: after,
      check: leg.check ?? null,
      note: leg.note ?? "",
    };
    mass = after;
    return row;
  });
  const spent = rows.reduce((sum, row) => sum + row.propellant_kg, 0);
  const left = propellant_kg === null ? null : propellant_kg - spent;
  return {
    rows,
    summary: {
      legs: rows.length,
      delta_v_ms: rows.reduce((sum, row) => sum + row.delta_v_ms, 0),
      propellant_kg: spent,
      final_mass_kg: mass,
      propellant_fraction: spent / mass_kg,
      propellant_on_board_kg: propellant_kg,
      propellant_left_kg: left,
      legs_failing: rows.filter((row) => row.check === "fail").map((row) => row.name),
      check: (left === null || left >= 0) && rows.every((row) => row.check !== "fail") ? "pass" : "fail",
    },
  };
}

/** The budget's verdict in plain words. */
export function budgetVerdict(summary) {
  const total = `${formatNumber(summary.delta_v_ms, 1)} m/s and ${formatNumber(summary.propellant_kg, 1)} kg of propellant in all`;
  const failing = summary.legs_failing.length ? ` ${summary.legs_failing.join(", ")} failed its own check.` : "";
  if (summary.propellant_left_kg === null) {
    return { passed: summary.check === "pass", text: `${total}. No propellant on board given to check against.${failing}` };
  }
  const left = summary.propellant_left_kg;
  const tank =
    left >= 0
      ? `${formatNumber(left, 1)} kg of the ${formatNumber(summary.propellant_on_board_kg, 1)} kg on board is left.`
      : `${formatNumber(-left, 1)} kg more than the ${formatNumber(summary.propellant_on_board_kg, 1)} kg on board.`;
  return { passed: summary.check === "pass", text: `${total}. ${tank}${failing}` };
}
