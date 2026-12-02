// The transfer designer: pick two orbits, find every route across, and draw the
// chosen one in the 3D view between the two orbits.

import { DESIGN_DEFAULTS, LOW_LUNAR, describeDesign, routeCells, routeVerdict } from "./design.js";
import { formatElapsed } from "./format.js";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * Build the transfer designer. api answers design(); viewer is the 3D view (or
 * null); orbits lists the shipped orbits as [{ id, label }].
 */
export function createDesignPage({ api, viewer, orbits }) {
  const state = { document: null, chosen: 0, pending: null };
  $("design-from").replaceChildren(
    ...orbits.map((o) => new Option(o.label, o.id, false, o.id === DESIGN_DEFAULTS.departure)),
  );
  $("design-to").replaceChildren(
    ...orbits.map((o) => new Option(o.label, o.id, false, o.id === DESIGN_DEFAULTS.arrival)),
    new Option("Low lunar orbit", LOW_LUNAR),
  );

  function readRequest() {
    const days = $("design-days")
      .value.split(/[,\s]+/)
      .filter(Boolean)
      .map(Number);
    return {
      departure: $("design-from").value,
      arrival: $("design-to").value,
      low_lunar_altitude_km: Number($("design-llo").value),
      flight_days: days,
      mass_kg: Number($("design-mass").value),
      isp_s: Number($("design-isp").value),
    };
  }

  function showStatus(message, fraction = null) {
    $("design-status").textContent = message;
    $("design-status").hidden = !message;
    $("design-progress").hidden = !message || fraction === null;
    $("design-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function showError(message) {
    $("design-error").textContent = message;
    $("design-error").hidden = !message;
  }

  function draw() {
    const doc = state.document;
    if (!viewer || !doc) return;
    const option = doc.options[state.chosen];
    viewer.setDesign({
      from: doc.departure.position_km,
      to: doc.arrival.position_km,
      route: option && option.path ? option.path.position_km : null,
    });
    viewer.fit("design");
  }

  function choose(index) {
    state.chosen = index;
    $("design-table")
      .querySelectorAll("tbody tr")
      .forEach((row, i) => row.setAttribute("aria-selected", String(i === index)));
    const option = state.document.options[index];
    if (option) {
      const verdict = routeVerdict(option);
      const mark = verdict.passed === null ? "" : verdict.passed ? "PASS · " : "FAIL · ";
      $("design-verdict").textContent = `${option.name}: ${mark}${verdict.text}`;
    } else $("design-verdict").textContent = "";
    draw();
  }

  function show(doc) {
    state.document = doc;
    $("design-title").textContent = `From the ${doc.departure.label} to the ${doc.arrival.label}`;
    $("design-headline").replaceChildren(...describeDesign(doc).map((line) => element("li", "", line)));
    $("design-low-energy").textContent = `Low-energy routes: ${doc.low_energy}`;
    $("design-table")
      .querySelector("tbody")
      .replaceChildren(
        ...doc.options.map((option, index) => {
          const row = element("tr");
          row.tabIndex = 0;
          row.dataset.kind = option.kind;
          const [kind, ...cells] = routeCells(option);
          const verdict = routeVerdict(option);
          const name = element("th", "", kind);
          name.scope = "row";
          if (verdict.passed !== null) {
            name.append(element("span", `mark ${verdict.passed ? "pass" : "fail"}`, verdict.passed ? " PASS" : " FAIL"));
          }
          row.append(name, ...cells.map((cell) => element("td", "", cell)));
          row.addEventListener("click", () => choose(index));
          row.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              choose(index);
            }
          });
          return row;
        }),
      );
    $("design-result").hidden = false;
    choose(0);
  }

  async function go() {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    showError("");
    $("design-go").disabled = true;
    const started = performance.now();
    showStatus("Sending the two orbits to the solver");
    try {
      const doc = await api.design(readRequest(), {
        signal: pending.signal,
        onUpdate: (job) => {
          if (!job.progress) return;
          showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`, job.progress.fraction);
        },
      });
      if (state.pending !== pending) return;
      show(doc);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      showError(error.message);
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("design-go").disabled = false;
      }
    }
  }

  $("design-go").addEventListener("click", go);

  return {
    /** Show the page; a route already found is drawn again. Nothing starts on its own: it takes minutes. */
    enter() {
      draw();
    },
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("design-go").disabled = false;
      if (viewer) viewer.setDesign(null);
    },
  };
}
