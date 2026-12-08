// Numbers as a person reads them: grouped thousands, fixed decimals, no surprises.

const DASH = "–";
const SUPERSCRIPT = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };

const superscript = (integer) => [...String(integer)].map((c) => SUPERSCRIPT[c]).join("");

/** Format a number with a fixed count of decimals and grouped thousands. */
export function formatNumber(value, decimals = 1) {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  // Avoid "-0.0" for tiny negative values that round to zero.
  const rounded = Number(value.toFixed(decimals));
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(Object.is(rounded, -0) ? 0 : rounded);
}

/** Format a measured value from a check: four significant figures, plain where possible. */
export function formatMeasured(value) {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH;
  if (value === 0) return "0";
  const size = Math.abs(value);
  if (size >= 1e6 || size < 1e-3) {
    const [mantissa, exponent] = value.toExponential(2).split("e");
    return `${Number(mantissa)} × 10${superscript(Number(exponent))}`;
  }
  return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 4 }).format(value);
}

/** Write a unit's powers as superscripts: "mm/s^2" becomes "mm/s²". */
export function formatUnit(unit) {
  return unit.replace(/\^(-?\d+)/g, (_, power) => superscript(power));
}

/** Split a check name such as "Lunar keepout: smallest margin [km]" into label and unit. */
export function splitUnit(name) {
  const match = /^(.*?)\s*\[([^\]]+)\]\s*$/.exec(name);
  if (!match) return { label: name, unit: "" };
  return { label: match[1], unit: formatUnit(match[2]) };
}

/** Rewrite a limit such as ">= -2.7e-10" as "at least -2.7 × 10⁻¹⁰". */
export function formatLimit(desired) {
  const match = /^(<=|>=)\s*(\S+)$/.exec(desired.trim());
  if (!match || !Number.isFinite(Number(match[2]))) return desired;
  return `${match[1] === "<=" ? "at most" : "at least"} ${formatMeasured(Number(match[2]))}`;
}

/** Seconds as "7 s" or "1 min 12 s". */
export function formatElapsed(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  if (whole < 60) return `${whole} s`;
  return `${Math.floor(whole / 60)} min ${whole % 60} s`;
}

/** A length of time as a person says it: "4.9 days", "5 months", "8 years". */
export function formatSpan(days) {
  if (days === null || days === undefined || !Number.isFinite(days)) return DASH;
  if (days < 100) return `${formatNumber(days, days < 10 ? 1 : 0)} days`;
  if (days < 730) return `${formatNumber(days / 30.44, 0)} months`;
  return `${formatNumber(days / 365.25, 0)} years`;
}

/** One plain sentence on what the propellant follows, for the chosen engine. */
export function propellantBasis(options, measures) {
  const engine = options.engine ?? "thrusters";
  if (engine === "electric") {
    return (
      "An electric engine at constant power spends propellant on thrust energy, so gentle " +
      "thrust is cheap; this is what the flight burned, the spacecraft getting lighter as it went."
    );
  }
  if (options.track_mass) return "It is what the flight burned, the spacecraft getting lighter as it went.";
  if (engine !== "thrusters") return "One engine spends propellant on the delta-v itself.";
  return (
    "A thruster on each axis burns on each axis it fires, so the propellant follows the " +
    `thruster effort, ${formatNumber(measures.per_axis_effort_ms, 1)} m/s, not the path's delta-v.`
  );
}

/** Whether the solver keeps to the tanks, in one sentence, for the vehicle settings. */
export function tankHint(massCarried) {
  return massCarried
    ? "A limit the solver keeps to: it finds no flight that needs more."
    : "Checked after the solve. Let the spacecraft get lighter as it burns to make it a limit.";
}

const G0 = 9.80665;

/**
 * The electric engine's thrust range from its power and band of specific
 * impulse: T = 2 eta P / (g0 Isp). Null if a number is missing.
 */
export function electricThrust(powerW, efficiency, ispMinS, ispMaxS) {
  if (!(powerW > 0 && efficiency > 0 && ispMinS > 0 && ispMaxS >= ispMinS)) return null;
  const thrust = (isp) => (2 * efficiency * powerW) / (G0 * isp);
  return { low_n: thrust(ispMaxS), high_n: thrust(ispMinS) };
}

/** The specific impulse an electric engine fired at, in words, from a solve's propellant block. */
export function ispWords(tanks) {
  const range = tanks && tanks.isp_range_s;
  if (!range) return "";
  const [low, high] = range;
  const span = Math.round(low) === Math.round(high)
    ? `${formatNumber(low, 0)} s`
    : `${formatNumber(low, 0)} to ${formatNumber(high, 0)} s`;
  return `, firing at ${span}`;
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/**
 * A date some days after a UTC date and time, as a person writes it: "13 Jan 2027".
 * startUtc is "YYYY-MM-DDTHH:MM:SS", read as UTC. Leap seconds are below a label's care.
 */
export function formatDate(startUtc, days) {
  const start = Date.parse(`${startUtc}Z`);
  if (!Number.isFinite(start) || !Number.isFinite(days)) return "";
  const when = new Date(start + days * 86400000);
  return `${when.getUTCDate()} ${MONTHS[when.getUTCMonth()]} ${when.getUTCFullYear()}`;
}
