import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ROUTE_COLORS,
  dayAxis,
  decades,
  describeMark,
  formatDeltaV,
  formatPropellant,
  formatTick,
  layoutTrade,
  propellantFor,
  tradePoints,
} from "../../src/orbitect/apps/web/static/js/chart.js";

const vehicle = { mass_kg: 1000, thrust_n: 1, exhaust_velocity_ms: 3000 };
const point = (flight_days, delta_v_ms, passed = true) => ({
  flight_days,
  delta_v_ms,
  propellant_kg: propellantFor(delta_v_ms, vehicle),
  passed,
  verdict: passed ? "It can be flown" : "It cannot",
  detail: "One burn",
  limit_days: null,
});
const series = (kind, zone, points) => ({
  kind,
  zone,
  label: { direct: "Direct, thrusting", aimed: "A small burn, aimed" }[kind],
  description: "",
  note: "",
  points,
});

const trade = {
  request: { vehicle },
  series: [
    series("direct", true, [point(42.5, 264.6)]),
    series("direct", false, [point(57.6, 227.8)]),
    series("aimed", true, []),
    series("aimed", false, [point(99.5, 0.0948), point(117.7, 0.0136), point(149.8, 0.00068)]),
  ],
};

test("delta-v reads naturally across six orders of magnitude", () => {
  assert.equal(formatDeltaV(264.62), "264.6");
  assert.equal(formatDeltaV(4.104), "4.10");
  assert.equal(formatDeltaV(0.0948), "0.095");
  assert.equal(formatDeltaV(0.00068), "0.00068");
  assert.equal(formatDeltaV(1000), "1,000.0");
  assert.equal(formatDeltaV(null), "–");
  // Axis ticks are powers of ten and carry no spare digits.
  assert.deepEqual([1000, 100, 1, 0.1, 0.0001].map(formatTick), ["1,000", "100", "1", "0.1", "0.0001"]);
});

test("propellant comes from the rocket equation and switches to grams when small", () => {
  // 264.6 m/s on 1,000 kg at 3,000 m/s: 84.4 kg, the viewer's own answer.
  assert.ok(Math.abs(propellantFor(264.6, vehicle) - 84.4) < 0.05);
  assert.equal(formatPropellant(84.43), "84.4 kg");
  assert.equal(formatPropellant(1.234), "1.23 kg");
  assert.equal(formatPropellant(0.0316), "32 g");
  assert.equal(formatPropellant(0.00023), "0.23 g");
  assert.equal(formatPropellant(Number.NaN), "–");
});

test("the delta-v axis runs over whole powers of ten", () => {
  assert.deepEqual(decades([0.00068, 264.6]), {
    min: 1e-4,
    max: 1e3,
    ticks: [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000],
  });
  // One value, or values in one decade, still get an axis with room.
  assert.deepEqual(decades([200, 300]).ticks, [100, 1000]);
  assert.deepEqual(decades([100]).ticks, [100, 1000]);
});

test("the time axis starts at zero and ends past the longest flight", () => {
  assert.deepEqual(dayAxis([42.5, 149.8]), { min: 0, max: 160, ticks: [0, 20, 40, 60, 80, 100, 120, 140, 160] });
  assert.deepEqual(dayAxis([42.5]).ticks, [0, 10, 20, 30, 40, 50]);
  assert.equal(dayAxis([300]).max, 330);
});

test("every point of every series is on the chart, in order", () => {
  const all = tradePoints(trade);
  assert.equal(all.length, 5);
  assert.equal(all[0].series.kind, "direct");
  assert.equal(all[4].point.delta_v_ms, 0.00068);
  assert.deepEqual(tradePoints({ series: [] }), []);
});

test("the layout puts cheap answers low and long flights to the right", () => {
  const layout = layoutTrade(trade, { width: 640, height: 420 });
  assert.equal(layout.marks.length, 5);
  const [direct, free, ...aimed] = layout.marks;
  // Higher delta-v is higher on the chart, which is a smaller y.
  assert.ok(direct.cy < free.cy && free.cy < aimed[0].cy && aimed[0].cy < aimed[2].cy);
  assert.ok(direct.cx < free.cx && free.cx < aimed[0].cx && aimed[0].cx < aimed[2].cx);
  for (const mark of layout.marks) {
    assert.ok(mark.cx >= layout.pad.left && mark.cx <= 640 - layout.pad.right);
    assert.ok(mark.cy >= layout.pad.top && mark.cy <= 420 - layout.pad.bottom);
  }
  // A decade of delta-v is the same height everywhere on a logarithmic axis.
  const ticks = layout.y.ticks.map((tick) => tick.at);
  const gaps = ticks.slice(1).map((at, i) => ticks[i] - at);
  assert.ok(gaps.every((gap) => Math.abs(gap - gaps[0]) < 1e-9 && gap > 0));
  // The right-hand axis is the same axis in propellant.
  const hundred = layout.y.ticks.find((tick) => tick.value === 100);
  assert.ok(Math.abs(hundred.propellant_kg - propellantFor(100, vehicle)) < 1e-12);
  // Only a series of two or more points gets a line.
  assert.equal(layout.lines.length, 1);
  assert.equal(layout.lines[0].kind, "aimed");
  assert.equal(layout.lines[0].path.length, 3);
  assert.equal(direct.zone, true);
  assert.equal(free.zone, false);
});

test("a trade with no answers has no chart", () => {
  assert.equal(layoutTrade({ request: { vehicle }, series: [series("aimed", true, [])] }), null);
});

test("a point is described in a sentence", () => {
  const [first] = tradePoints(trade);
  assert.equal(
    describeMark(first),
    "Direct, thrusting, with the keep-out zone: 264.6 m/s and 84.4 kg in 42.5 days. Pass.",
  );
  const failing = { series: trade.series[3], point: point(120, 0.0136, false) };
  assert.match(describeMark(failing), /without the keep-out zone: 0\.014 m\/s and 4\.5 g in 120\.0 days\. Fail\./);
  // One color for each kind of answer the engine's trade gives.
  assert.deepEqual(Object.keys(ROUTE_COLORS), ["direct", "instant", "scanned", "shooting", "aimed"]);
});
