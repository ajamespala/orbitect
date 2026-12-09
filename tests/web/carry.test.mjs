import assert from "node:assert/strict";
import test from "node:test";

import { carriedVerdict } from "../../src/orbitect/apps/web/static/js/carry.js";

test("a carried orbit says how far it moved and how well its arcs join", () => {
  const doc = {
    model: "sun",
    label: "With the Sun",
    summary: { passed: true, span_days: 90.84, moved_km: 9102.7, defect_km: 2.6e-9, verdict: "Continuous" },
  };
  assert.deepEqual(carriedVerdict(doc), {
    passed: true,
    text: "Carried over 91 days with the Sun: it moved up to 9,103 km from the orbit with the Earth and the Moon alone, and its arcs join to 0.0 mm.",
  });
  const real = carriedVerdict({ ...doc, model: "ephemeris", label: "The real solar system", summary: { ...doc.summary, defect_km: 3.8e-6 } });
  assert.match(real.text, /in the real solar system: .* join to 3\.8 mm\.$/);
  const failed = carriedVerdict({ ...doc, summary: { ...doc.summary, passed: false, verdict: "Not continuous after 100 corrections" } });
  assert.deepEqual(failed, { passed: false, text: "Not carried into with the sun: Not continuous after 100 corrections." });
});
