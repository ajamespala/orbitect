// Frames. The solver works in the rotating frame, where the Earth and the Moon sit
// still on the x-axis. The inertial frame shares its origin (the barycenter) and
// its z-axis; the rotating frame turns about z at a steady rate, and the two
// coincide at time zero.

/** Angle the rotating frame has turned through after tDays, in radians. */
export function frameAngle(tDays, rateRadPerDay) {
  return tDays * rateRadPerDay;
}

/** Rotate a position [x, y, z] about the z-axis by angle (radians). */
export function rotateZ([x, y, z], angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * x - s * y, s * x + c * y, z];
}

/** Convert a rotating-frame path to the inertial frame, point by point in time. */
export function pathToInertial(positions, tDays, rateRadPerDay) {
  if (positions.length !== tDays.length) {
    throw new Error("positions and times must have the same length");
  }
  return positions.map((p, i) => rotateZ(p, frameAngle(tDays[i], rateRadPerDay)));
}
