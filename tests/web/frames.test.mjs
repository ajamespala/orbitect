import assert from "node:assert/strict";
import { test } from "node:test";

import {
  frameAngle,
  pathToInertial,
  rotateZ,
} from "../../src/orbitect/apps/web/static/js/frames.js";

const close = (actual, expected, tol = 1e-12) =>
  actual.forEach((value, i) => assert.ok(Math.abs(value - expected[i]) < tol, `${actual} vs ${expected}`));

// Earth-Moon rate from /api/options: one radian per time unit of 4.4327 days.
const RATE = 0.22559848862716994;

test("the frame turns one radian per time unit and a full turn in 27.85 days", () => {
  assert.ok(Math.abs(frameAngle(4.432653809364062, RATE) - 1) < 1e-15);
  assert.ok(Math.abs(frameAngle(27.8511852868099, RATE) - 2 * Math.PI) < 1e-12);
  assert.equal(frameAngle(0, RATE), 0);
});

test("rotateZ turns x toward y and leaves z alone", () => {
  close(rotateZ([1, 0, 0], Math.PI / 2), [0, 1, 0]);
  close(rotateZ([0, 1, 0], Math.PI / 2), [-1, 0, 0]);
  close(rotateZ([3, 4, 5], Math.PI), [-3, -4, 5]);
  close(rotateZ([3, 4, 5], 0), [3, 4, 5]);
});

test("rotateZ keeps lengths", () => {
  const p = [384968.1, -1234.5, 69670.2];
  const q = rotateZ(p, 1.2345);
  assert.ok(Math.abs(Math.hypot(...q) - Math.hypot(...p)) < 1e-9);
});

test("a point at rest in the rotating frame circles in the inertial frame", () => {
  // The Moon sits still on the rotating x-axis. Seen inertially it goes around the
  // barycenter: a quarter turn after a quarter of 27.85 days.
  const moon = [384968.14, 0, 0];
  const quarter = (2 * Math.PI) / RATE / 4;
  const path = pathToInertial([moon, moon, moon], [0, quarter, 2 * quarter], RATE);
  close(path[0], [384968.14, 0, 0], 1e-6);
  close(path[1], [0, 384968.14, 0], 1e-6);
  close(path[2], [-384968.14, 0, 0], 1e-6);
});

test("the two frames agree at time zero and mismatched input is refused", () => {
  close(pathToInertial([[1, 2, 3]], [0], RATE)[0], [1, 2, 3]);
  assert.throws(() => pathToInertial([[1, 2, 3]], [0, 1], RATE), /same length/);
});
