import assert from "node:assert/strict";
import { test } from "node:test";

import {
  formatElapsed,
  formatLimit,
  formatMeasured,
  formatNumber,
  formatSpan,
  formatUnit,
  splitUnit,
  propellantBasis,
  tankHint,
  electricThrust,
  ispWords,
} from "../../src/orbitect/apps/web/static/js/format.js";

test("formatNumber groups thousands and fixes the decimals", () => {
  assert.equal(formatNumber(265.2431), "265.2");
  assert.equal(formatNumber(84.55, 1), "84.5"); // binary 84.55 is just below the half
  assert.equal(formatNumber(1500000, 0), "1,500,000");
  assert.equal(formatNumber(62112, 0), "62,112");
  assert.equal(formatNumber(42.849, 2), "42.85");
});

test("formatNumber never shows a negative zero or a non-number", () => {
  assert.equal(formatNumber(-0.04, 1), "0.0");
  assert.equal(formatNumber(NaN), "–");
  assert.equal(formatNumber(null), "–");
  assert.equal(formatNumber(undefined), "–");
  assert.equal(formatNumber(Infinity), "–");
});

test("formatMeasured keeps four significant figures", () => {
  assert.equal(formatMeasured(0.485675), "0.4857");
  assert.equal(formatMeasured(-0.339591), "-0.3396");
  assert.equal(formatMeasured(0.0201604), "0.02016");
  assert.equal(formatMeasured(1234.5678), "1,235");
  assert.equal(formatMeasured(0), "0");
  assert.equal(formatMeasured(null), "–");
});

test("formatMeasured switches to powers of ten for very small and very large values", () => {
  assert.equal(formatMeasured(-4.22459e-12), "-4.22 × 10⁻¹²");
  assert.equal(formatMeasured(5.77819e-5), "5.78 × 10⁻⁵");
  assert.equal(formatMeasured(2.71086e7), "2.71 × 10⁷");
  assert.equal(formatMeasured(1e-9), "1 × 10⁻⁹");
});

test("splitUnit separates a trailing unit in brackets", () => {
  assert.deepEqual(splitUnit("Lunar keepout: smallest margin [km]"), {
    label: "Lunar keepout: smallest margin",
    unit: "km",
  });
  assert.deepEqual(splitUnit("Control bounds: smallest margin [m/s^2]"), {
    label: "Control bounds: smallest margin",
    unit: "m/s²",
  });
  assert.deepEqual(splitUnit("Initial state error"), { label: "Initial state error", unit: "" });
});

test("formatElapsed reads as seconds, then minutes and seconds", () => {
  assert.equal(formatElapsed(0.4), "0 s");
  assert.equal(formatElapsed(7.9), "7 s");
  assert.equal(formatElapsed(72), "1 min 12 s");
  assert.equal(formatElapsed(-3), "0 s");
});

test("formatLimit says a bound in words", () => {
  assert.equal(formatLimit(">= -0.39"), "at least -0.39");
  assert.equal(formatLimit("<= 39"), "at most 39");
  assert.equal(formatLimit("<= 1e-09"), "at most 1 × 10⁻⁹");
  assert.equal(formatLimit(">= -2.7e-10"), "at least -2.7 × 10⁻¹⁰");
  assert.equal(formatLimit(">= 0"), "at least 0");
  // Anything it does not recognize is passed through untouched.
  assert.equal(formatLimit("0"), "0");
  assert.equal(formatLimit("between 1 and 2"), "between 1 and 2");
});

test("formatUnit writes powers as superscripts", () => {
  assert.equal(formatUnit("m/s per mm/s^2"), "m/s per mm/s²");
  assert.equal(formatUnit("m^2/s^3"), "m²/s³");
  assert.equal(formatUnit("s^-1"), "s⁻¹");
  assert.equal(formatUnit("m/s per km"), "m/s per km");
});

test("formatSpan says a length of time the way a person would", () => {
  assert.equal(formatSpan(4.91), "4.9 days");
  assert.equal(formatSpan(23.4), "23 days");
  assert.equal(formatSpan(99.4), "99 days");
  assert.equal(formatSpan(140), "5 months");
  assert.equal(formatSpan(2957), "8 years");
  assert.equal(formatSpan(null), "\u2013");
  assert.equal(formatSpan(Infinity), "\u2013");
});

test("the propellant line says what the chosen engine spends it on", () => {
  const measures = { per_axis_effort_ms: 337.04 };
  assert.match(propellantBasis({}, measures), /thruster effort, 337\.0 m\/s, not the path's delta-v/);
  assert.match(propellantBasis({ engine: "thrusters" }, measures), /burns on each axis it fires/);
  assert.equal(propellantBasis({ engine: "single" }, measures), "One engine spends propellant on the delta-v itself.");
  assert.equal(propellantBasis({ engine: "instant" }, measures), "One engine spends propellant on the delta-v itself.");
  assert.match(propellantBasis({ engine: "thrusters", track_mass: true }, measures), /getting lighter/);
});

test("the electric engine's propellant follows its thrust energy", () => {
  const measures = { per_axis_effort_ms: 337.0 };
  const said = propellantBasis({ engine: "electric", track_mass: false }, measures);
  assert.match(said, /constant power spends propellant on thrust energy/);
  assert.match(said, /getting lighter/);
});

test("the tanks are a limit only when the mass is carried, and the hint says which", () => {
  assert.match(tankHint(true), /limit the solver keeps to/);
  assert.match(tankHint(false), /Checked after the solve/);
  assert.match(tankHint(false), /get lighter as it burns/);
});

test("the electric engine's thrust follows from its power and band: T = 2 eta P / (g0 Isp)", () => {
  // 3 kW at 60 percent is 1,800 W of jet power: 0.122 N at 3,000 s, 0.245 N at 1,500 s.
  const range = electricThrust(3000, 0.6, 1500, 3000);
  assert.ok(Math.abs(range.low_n - 0.12236) < 1e-4);
  assert.ok(Math.abs(range.high_n - 0.24473) < 1e-4);
  assert.equal(electricThrust(3000, 0.6, 3000, 1500), null);
  assert.equal(electricThrust(0, 0.6, 1500, 3000), null);
});

test("an electric result says the specific impulse it fired at", () => {
  assert.equal(ispWords({ isp_range_s: [1500.2, 2999.6] }), ", firing at 1,500 to 3,000 s");
  assert.equal(ispWords({ isp_range_s: [1800.1, 1799.9] }), ", firing at 1,800 s");
  assert.equal(ispWords({ isp_range_s: null }), "");
  assert.equal(ispWords(undefined), "");
});

test("formatDate counts days on from a UTC date, as a person writes it", async () => {
  const { formatDate } = await import("../../src/orbitect/apps/web/static/js/format.js");
  assert.equal(formatDate("2027-01-01T00:00:00", 0), "1 Jan 2027");
  assert.equal(formatDate("2027-01-01T00:00:00", 42.5), "12 Feb 2027");
  assert.equal(formatDate("2026-12-31T18:00:00", 0.5), "1 Jan 2027");
  assert.equal(formatDate("soon", 1), "");
});
