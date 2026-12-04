import assert from "node:assert/strict";
import test from "node:test";

import { angleLines, disposalDemoKey, marginWords, optionLine } from "../../src/orbitect/apps/web/static/js/disposal.js";

const away = { coast: "stayed away", sun_phase_deg: 0, return_days: null, gateway_margin: -1.9e-4 };
const back = { coast: "came back", sun_phase_deg: 135, return_days: 61.6, gateway_margin: -0.8e-4 };

test("optionLine says the cost and how the coasts ended, without a verdict on the gateway", () => {
  const direct = { name: "Chemical, instant burns", found: true, delta_v_ms: 163.6, propellant_kg: 53.1, flight_days: 37.5, coasts: [away, away] };
  assert.equal(optionLine(direct), "Chemical, instant burns: 164 m/s, 53.1 kg, 38 days; stays away for ten years at all 2 Sun angles.");
  const slow = { ...direct, name: "Low-energy", delta_v_ms: 0.5, propellant_kg: 0.17, flight_days: 94, coasts: [away, back] };
  assert.match(optionLine(slow), /comes back at 1 of 2 Sun angles/);
  assert.equal(optionLine({ name: "Low-energy", found: false }), "Low-energy: none found.");
});

test("each Sun angle's coast and the gateway margin as a measure", () => {
  assert.equal(marginWords(-1.9e-4), "open by 1.9e-4");
  assert.equal(marginWords(2.7e-3), "shut by 2.7e-3");
  assert.deepEqual(angleLines({ coasts: [back] }), [
    { back: true, text: "Sun at 135°: comes back after 62 days; Sun-Earth gateway open by 8.0e-5." },
  ]);
  assert.equal(disposalDemoKey({ orbit: "halo_l2_southern", keepout_km: 62112, mass_kg: 1000 }), "halo_l2_southern");
  assert.equal(disposalDemoKey({ orbit: "halo_l2_southern", keepout_km: null, mass_kg: 1000 }), null);
});
