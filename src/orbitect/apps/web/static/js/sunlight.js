// Sunlight along a flight: where the Earth or the Moon hides the Sun, in plain words.

import { formatNumber } from "./format.js";

/** One line under the answer: in sunlight throughout, or how long in shadow and when. */
export function sunlightLine(sunlight) {
  if (!sunlight) return "";
  if (sunlight.passes === 0) return "In sunlight for the whole flight: the Earth and the Moon never hide the Sun.";
  const passes = sunlight.passes === 1 ? "one pass" : `${sunlight.passes} passes`;
  return (
    `In shadow for ${formatNumber(sunlight.shadow_hours, 1)} hours in all: ${passes}, ` +
    `the longest ${formatNumber(sunlight.longest_shadow_hours, 1)} hours, the first on day ${formatNumber(sunlight.first_day, 1)}. ` +
    "A solar-powered engine has no power there."
  );
}

/** Whether each trajectory point is in shadow: below half the Sun's light. */
export function inShadow(sunlight, count) {
  if (!sunlight || !sunlight.fraction || sunlight.fraction.length !== count) return null;
  return sunlight.fraction.map((f) => f < 0.5);
}
