// An orbit's tubes: the trajectories that leave it or arrive at it without thrust,
// how each one ends with and without a keep-out zone, and where on the orbit a small
// burn does most. Works on orbitect.manifold/1 documents.

import { formatNumber } from "./format.js";

// Colors by ending, as 0xRRGGBB. Leaving the system is the one a person is looking for.
export const ENDING_COLORS = {
  reached: 0x6fd3ff,
  timeout: 0x8b93a6,
  keepout: 0xff7a7a,
  "Moon surface": 0xffb347,
  "Earth surface": 0xffb347,
  failed: 0x5c6677,
};

/** Color of an ending, with a neutral one for any the page has not met. */
export function endingColor(id) {
  return ENDING_COLORS[id] ?? ENDING_COLORS.failed;
}

/** The same color as CSS. */
export function cssEndingColor(id) {
  return `#${endingColor(id).toString(16).padStart(6, "0")}`;
}

/**
 * How one trajectory ends. With a keep-out zone of radiusKm around the Moon it
 * ends in the zone if its closest pass is not outside it; with radiusKm null
 * there is no zone.
 */
export function ending(trajectory, radiusKm = null) {
  if (radiusKm !== null && trajectory.moon_closest_km <= radiusKm) return "keepout";
  return trajectory.outcome;
}

/**
 * Every ending with how many trajectories end that way, with the zone and
 * without it: [{ id, label, withZone, without }], most common first. Endings
 * that never happen are left out.
 */
export function countEndings(tubes, radiusKm) {
  const tally = (radius) => {
    const counts = {};
    for (const trajectory of tubes.trajectories) {
      const id = ending(trajectory, radius);
      counts[id] = (counts[id] ?? 0) + 1;
    }
    return counts;
  };
  const withZone = tally(radiusKm);
  const without = tally(null);
  return tubes.outcomes
    .map(({ id, label }) => ({ id, label, withZone: withZone[id] ?? 0, without: without[id] ?? 0 }))
    .filter((row) => row.withZone + row.without > 0)
    .sort((a, b) => b.without + b.withZone - (a.without + a.withZone));
}

/**
 * How much of a trajectory's path to draw: the number of points up to and
 * including the first inside a zone of radiusKm around center. With no zone,
 * or if the path never enters it, all of them.
 */
export function pointsToDraw(trajectory, center, radiusKm = null) {
  const path = trajectory.position_km;
  if (radiusKm === null || trajectory.moon_closest_km > radiusKm) return path.length;
  const inside = path.findIndex(
    (point) => Math.hypot(...point.map((value, axis) => value - center[axis])) <= radiusKm,
  );
  // The closest pass can fall between two drawn points: then stop at the nearest one.
  if (inside >= 0) return inside + 1;
  let nearest = 0;
  let least = Infinity;
  path.forEach((point, k) => {
    const distance = Math.hypot(...point.map((value, axis) => value - center[axis]));
    if (distance < least) [nearest, least] = [k, distance];
  });
  return nearest + 1;
}

/** A few of the push rows, evenly round the orbit, and the index of the best among them. */
export function pushArrows(tubes, count = 30) {
  const { rows } = tubes.push;
  const stride = Math.max(1, Math.round(rows.length / count));
  const arrows = rows.filter((_, k) => k % stride === 0);
  // The best place for a burn is always shown, even if the stride would skip it.
  const best = rows.reduce((top, row) => (row.gain > top.gain ? row : top), rows[0]);
  if (!arrows.includes(best)) arrows.push(best);
  return { arrows, best: arrows.indexOf(best) };
}

/** Angle between a burn direction and the direction of travel, in degrees from 0 to 90. */
export function angleToTravel(direction, velocity) {
  const dot = direction.reduce((sum, value, axis) => sum + value * velocity[axis], 0);
  const cosine = Math.abs(dot) / (Math.hypot(...direction) * Math.hypot(...velocity));
  return (Math.acos(Math.min(1, cosine)) * 180) / Math.PI;
}

/** Where a small burn does most, and which way to point it, in a sentence or two. */
export function describePush(tubes) {
  const { rows, best } = tubes.push;
  const row = rows.reduce((top, item) => (item.gain > top.gain ? item : top), rows[0]);
  const least = rows.reduce((low, item) => Math.min(low, item.gain), Infinity);
  const angle = angleToTravel(row.direction, row.velocity_kms);
  const aim =
    angle < 10
      ? "along the direction of travel, forward or backward"
      : `${formatNumber(angle, 0)} degrees off the direction of travel`;
  const times = least > 0 ? ` It does ${formatNumber(row.gain / least, 1)} times what the worst place does.` : "";
  return (
    `A small burn does most ${formatNumber(best.moon_distance_km, 0)} km from the Moon, ` +
    `${formatNumber(best.phase_days, 1)} days into the lap, pointed ${aim}.${times}`
  );
}

/** A name for an orbit's tubes in a demo: the family on show, the member, the kind. */
export function tubesKey(viewKeyText, member, kind) {
  return `${viewKeyText.replaceAll("/", ".")}.m${member}.${kind}`;
}
