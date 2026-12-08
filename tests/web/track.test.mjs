import assert from "node:assert/strict";
import { test } from "node:test";

import {
  bracket,
  burnIntervals,
  burnTime,
  interpolate,
  levelsAt,
  thrustLevels,
} from "../../src/orbitect/apps/web/static/js/track.js";

const T = [0, 1, 2, 4];

test("bracket finds the interval holding a time and clamps at the ends", () => {
  assert.equal(bracket(T, -5), 0);
  assert.equal(bracket(T, 0), 0);
  assert.equal(bracket(T, 0.5), 0);
  assert.equal(bracket(T, 1), 1);
  assert.equal(bracket(T, 3.9), 2);
  assert.equal(bracket(T, 4), 2);
  assert.equal(bracket(T, 99), 2);
});

test("interpolate is linear between rows and held at the ends", () => {
  const rows = [[0, 0], [10, -2], [20, -4], [40, 0]];
  assert.deepEqual(interpolate(T, rows, 0.5), [5, -1]);
  assert.deepEqual(interpolate(T, rows, 3), [30, -2]);
  assert.deepEqual(interpolate(T, rows, 1), [10, -2]);
  assert.deepEqual(interpolate(T, rows, -1), [0, 0]);
  assert.deepEqual(interpolate(T, rows, 9), [40, 0]);
  assert.deepEqual(interpolate([3], [[7, 8]], 100), [7, 8]);
  assert.throws(() => interpolate([0, 1], [[1]], 0.5), /same, nonzero length/);
});

test("thrust level is the acceleration magnitude over the limit", () => {
  assert.deepEqual(thrustLevels([[0.001, 0, 0], [0, 0, 0], [0.0003, 0, -0.0004]], 0.001), [1, 0, 0.5]);
  // Two axes at full thrust together give 1.41 times one axis.
  const [both] = thrustLevels([[0.001, 0, -0.001]], 0.001);
  assert.ok(Math.abs(both - Math.SQRT2) < 1e-12);
});

test("levelsAt reads the level between nodes", () => {
  const levels = levelsAt([0, 2], [[0.001, 0, 0], [0, 0, 0]], 0.001, [0, 0.5, 1, 2, 3]);
  [1, 0.75, 0.5, 0, 0].forEach((want, i) => assert.ok(Math.abs(levels[i] - want) < 1e-12));
});

test("burnIntervals merges adjoining burning stretches", () => {
  const on = [0.001, 0, 0];
  const off = [0, 0, 0];
  // Burn from 0 to 2, coast, burn again from 5 to 6.
  const times = [0, 1, 2, 3, 4, 5, 6, 7];
  const u = [on, on, off, off, off, on, off, off];
  assert.deepEqual(burnIntervals(times, u, 0.001), [[0, 2], [4, 6]]);
  assert.equal(burnTime(burnIntervals(times, u, 0.001)), 4);
});

test("burnIntervals ignores numerical dust and handles all-coast and all-burn", () => {
  const dust = [1e-9, 0, 0];
  assert.deepEqual(burnIntervals([0, 1, 2], [dust, dust, dust], 0.001), []);
  const on = [0, 0.001, 0];
  assert.deepEqual(burnIntervals([0, 1, 2], [on, on, on], 0.001), [[0, 2]]);
  assert.equal(burnTime([]), 0);
});

test("sunDirection turns with the Sun's angle and is null without the Sun", async () => {
  const { sunDirection } = await import("../../src/orbitect/apps/web/static/js/track.js");
  const sun = { t_days: [0, 10], angle_deg: [90, 0] };
  const [x0, y0] = sunDirection(sun, 0);
  assert.ok(Math.abs(x0) < 1e-12 && Math.abs(y0 - 1) < 1e-12);
  const [x, y] = sunDirection(sun, 5);
  assert.ok(Math.abs(x - Math.SQRT1_2) < 1e-12 && Math.abs(y - Math.SQRT1_2) < 1e-12);
  assert.equal(sunDirection(null, 3), null);
});
