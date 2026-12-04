// Leaving for good: every way out of the Earth-Moon system from one orbit, each
// ending coasted ten years with the Sun at eight angles. Works on orbitect.disposal/1.
// The Sun-Earth gateway margin is shown as a measure: the disposal criterion is
// not settled, so it carries no pass or fail of its own.

const grouped = (value) => Math.round(value).toLocaleString("en-US");

/** A way out in one line: cost, time, and how its coasts ended. */
export function optionLine(option) {
  if (!option.found) return `${option.name}: none found.`;
  const cost = `${grouped(option.delta_v_ms)} m/s, ${option.propellant_kg.toFixed(1)} kg, ${option.flight_days.toFixed(0)} days`;
  if (!option.coasts) return `${option.name}: ${cost}. Its ending was not coasted.`;
  const total = option.coasts.length;
  const back = option.coasts.filter((c) => c.coast === "came back").length;
  const ending = back === 0 ? `stays away for ten years at all ${total} Sun angles` : `comes back at ${back} of ${total} Sun angles`;
  return `${option.name}: ${cost}; ${ending}.`;
}

/** The gateway margin as a measure, in words: shut (positive) or open (negative), and by how much. */
export function marginWords(margin) {
  if (margin === null || margin === undefined) return "not measured";
  const size = Math.abs(margin).toExponential(1);
  return margin > 0 ? `shut by ${size}` : `open by ${size}`;
}

/** One line per Sun angle: the coast's ending, and the gateway margin as a measure. */
export function angleLines(option) {
  return (option.coasts ?? []).map((c) => {
    const ending =
      c.coast === "came back"
        ? `comes back after ${grouped(c.return_days)} days`
        : c.coast === "stayed away"
          ? "stays away"
          : c.coast;
    return { back: c.coast === "came back", text: `Sun at ${grouped(c.sun_phase_deg)}°: ${ending}; Sun-Earth gateway ${marginWords(c.gateway_margin)}.` };
  });
}

/** The demo's key for a request, or null when it is not the shipped plan. */
export function disposalDemoKey(request) {
  const keep = request.keepout_km === null ? null : Number(request.keepout_km);
  if (keep !== 62112 || Number(request.mass_kg) !== 1000) return null;
  return request.orbit === "halo_l2_southern" ? "halo_l2_southern" : null;
}
