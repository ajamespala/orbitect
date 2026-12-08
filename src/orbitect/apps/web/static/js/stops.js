// The engine stopped early: a solve's flight coasted on from points before its
// end, each in the model it was solved in and in the other. Does it still leave?

/** A coast's model in plain words, without the "as solved" note. */
function modelName(coast) {
  return String(coast.label ?? coast.model).replace(/, as solved$/, "");
}

/** A day as the page writes it: one decimal. */
function day(value) {
  return Number(value).toFixed(1);
}

/**
 * One sentence per model: the earliest stop from which the flight stays away,
 * or that none does. stops: a solve document's `stops`. Returns [] without any.
 */
export function describeStops(stops) {
  if (!Array.isArray(stops) || stops.length === 0) return [];
  const models = stops[0].coasts.map((coast) => coast.model);
  return models.map((model) => {
    const coasts = stops.map((stop) => stop.coasts.find((coast) => coast.model === model));
    const name = modelName(coasts[0]);
    const first = stops.findIndex((_, i) => coasts[i] && coasts[i].passed);
    if (first < 0) return { model, passed: false, text: `${name}: it comes back from every early stop.` };
    const text =
      first === 0
        ? `${name}: stopping on day ${day(stops[0].day)} already stays away.`
        : `${name}: it stays away if the engine runs to day ${day(stops[first].day)}.`;
    return { model, passed: true, text };
  });
}

/** The chosen stop's coasts as rows: [{ model, passed, text }]. */
export function stopRows(stop) {
  if (!stop) return [];
  return stop.coasts.map((coast) => ({
    model: coast.model,
    passed: Boolean(coast.passed),
    text: `${modelName(coast)}: ${coast.verdict}.`,
  }));
}

/** A stop's button label: the day and how far out the vehicle is then. */
export function stopLabel(stop) {
  const thousand = Math.round(Number(stop.distance_km) / 1000).toLocaleString("en-US");
  return `Day ${day(stop.day)} · ${thousand} thousand km`;
}
