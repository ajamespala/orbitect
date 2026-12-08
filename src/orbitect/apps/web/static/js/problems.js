// The problems page: one climb between two Earth orbits, four questions about
// it. Works on orbitect.problem/1.

/** The questions on offer, as the server names them. */
export const QUESTIONS = [
  { id: "choose", label: "Let the solver choose the exhaust velocity" },
  { id: "budget", label: "With a limit on engine-on time" },
  { id: "whole", label: "Only whole exhaust velocities" },
  { id: "phases", label: "A chemical burn, a coast, then an electric burn" },
];

/** The engine powers on offer, in words. */
export const POWERS = [
  { id: "lower", label: "Lower" },
  { id: "standard", label: "Standard" },
  { id: "higher", label: "Higher" },
];

export const PROBLEM_DEFAULTS = { question: "choose", power: "standard", budget_share: 0.8, mass_kg: 1000 };

const fixed = (value, digits) => (value === null || value === undefined ? "" : Number(value).toFixed(digits));

/** An answer's numbers as [name, value, unit] rows, leaving out what it does not have. */
export function answerRows(answer) {
  const rows = [];
  if (answer.exhaust_velocity_kms !== null && answer.exhaust_velocity_kms !== undefined) {
    rows.push(["Exhaust velocity", fixed(answer.exhaust_velocity_kms, 1), "km/s"]);
  }
  rows.push(["Propellant", Math.round(answer.propellant_kg).toLocaleString("en-US"), "kg"]);
  rows.push(["Share of the mass", fixed(100 * answer.propellant_fraction, 2), "%"]);
  if (answer.engine_on_hours !== null && answer.engine_on_hours !== undefined) {
    rows.push(["Electric engine on", fixed(60 * answer.engine_on_hours, 1), "minutes"]);
  }
  return rows;
}

/** The price of each limit in plain words: what loosening it would save. */
export function priceLines(answer) {
  return (answer.prices ?? [])
    .filter((row) => /^Engine-on time/.test(row.name))
    .map((row) => `Each extra hour of engine time would save ${Number(row.value).toPrecision(2)} ${row.unit}.`);
}

/** What the limit costs, comparing an answer with the free one, in kg. */
export function limitCost(free, limited) {
  const kg = limited.propellant_kg - free.propellant_kg;
  return `The limit costs ${kg.toFixed(1)} kg of propellant: the solver picks a lower exhaust velocity for more thrust.`;
}

/** Branch and bound's rows in plain words. */
export function wholeLines(rows) {
  const word = { whole: "a whole answer, kept", split: "not whole, so split in two", dearer: "dropped: no better than one kept", failed: "no climb at all" };
  return (rows ?? []).map((row) => {
    const range =
      Math.abs(row.lowest_kms - row.highest_kms) < 1e-6
        ? `exactly ${fixed(row.lowest_kms, 1)} km/s`
        : `between ${fixed(row.lowest_kms, 1)} and ${fixed(row.highest_kms, 1)} km/s`;
    const spent = row.propellant_fraction === null ? "" : `, ${fixed(100 * row.propellant_fraction, 2)}% of the mass`;
    return `Exhaust velocity ${range}${spent}: ${word[row.kept] ?? row.kept}.`;
  });
}

/** Each phase in a line, with its length in minutes and its own checks. */
export function phaseLines(phases) {
  return (phases ?? []).map((phase) => {
    const checked = phase.flyable === undefined ? "" : phase.flyable && phase.optimal ? ", both checks pass" : ", a check fails";
    return `${phase.name}: ${fixed(60 * phase.hours, 1)} minutes${checked}`;
  });
}

/** What whole numbers cost, in kg of propellant for the given mass. */
export function roundingLine(rounding, massKg) {
  if (!rounding) return "";
  const kg = rounding.rounding_fraction * massKg;
  const chosen = rounding.exhaust_velocity_kms.map((v) => `${fixed(v, 1)} km/s`).join(", ");
  const problems = rounding.problems_solved === 1 ? "one problem" : `${rounding.problems_solved} problems`;
  if (kg < 0.05) return `Whole numbers cost nothing here: the free answer, ${chosen}, is already whole (${problems} solved).`;
  return `Whole numbers cost ${kg.toFixed(1)} kg more than the free choice: ${chosen} is kept, after ${problems} solved.`;
}

/** The demo's key for a request, or null when a setting other than the question and the power differs. */
export function problemDemoKey(request) {
  const asked = { ...PROBLEM_DEFAULTS, ...request };
  if (Number(asked.budget_share) !== PROBLEM_DEFAULTS.budget_share) return null;
  if (Number(asked.mass_kg) !== PROBLEM_DEFAULTS.mass_kg) return null;
  return `${asked.question}--${asked.power}`;
}
