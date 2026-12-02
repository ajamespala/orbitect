// Reading a trajectory in time: where the spacecraft is, and when it is thrusting.

/** Index i with times[i] <= t <= times[i + 1], clamped to the ends. */
export function bracket(times, t) {
  let lo = 0;
  let hi = times.length - 1;
  if (t <= times[lo]) return 0;
  if (t >= times[hi]) return Math.max(0, hi - 1);
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (times[mid] <= t) lo = mid;
    else hi = mid;
  }
  return lo;
}

/** Linear interpolation of rows (arrays of numbers) at time t, held at the ends. */
export function interpolate(times, rows, t) {
  if (times.length !== rows.length || times.length === 0) {
    throw new Error("times and rows must have the same, nonzero length");
  }
  if (times.length === 1) return [...rows[0]];
  const i = bracket(times, t);
  const span = times[i + 1] - times[i];
  const f = span > 0 ? Math.min(1, Math.max(0, (t - times[i]) / span)) : 0;
  return rows[i].map((a, k) => a + f * (rows[i + 1][k] - a));
}

/** Thrust level at each control node: acceleration magnitude over the limit. */
export function thrustLevels(accelerations, limit) {
  return accelerations.map((u) => Math.hypot(...u) / limit);
}

/** Thrust level at arbitrary times, from the node values (linear in between). */
export function levelsAt(nodeTimes, accelerations, limit, times) {
  return times.map((t) => Math.hypot(...interpolate(nodeTimes, accelerations, t)) / limit);
}

/**
 * Burns as [start, end] time pairs. A stretch between two nodes counts as burning
 * when either end is above the threshold; adjoining stretches are merged.
 */
export function burnIntervals(nodeTimes, accelerations, limit, threshold = 0.01) {
  const on = thrustLevels(accelerations, limit).map((level) => level > threshold);
  const burns = [];
  for (let i = 0; i + 1 < nodeTimes.length; i += 1) {
    if (!(on[i] || on[i + 1])) continue;
    const last = burns[burns.length - 1];
    if (last && last[1] === nodeTimes[i]) last[1] = nodeTimes[i + 1];
    else burns.push([nodeTimes[i], nodeTimes[i + 1]]);
  }
  return burns;
}

/** Total time spent in the given burns. */
export function burnTime(burns) {
  return burns.reduce((sum, [start, end]) => sum + (end - start), 0);
}

/**
 * The Sun's direction in the rotating frame at a time, as a unit [x, y], from a
 * solve's model.sun block (angles in degrees at node times). Null without the Sun.
 */
export function sunDirection(sun, tDays) {
  if (!sun || !sun.t_days || sun.t_days.length === 0) return null;
  const [degrees] = interpolate(sun.t_days, sun.angle_deg.map((a) => [a]), tDays);
  const radians = (degrees * Math.PI) / 180;
  return [Math.cos(radians), Math.sin(radians)];
}
