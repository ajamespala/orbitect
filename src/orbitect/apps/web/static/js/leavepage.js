// Leave for good: plan every way out of the Earth-Moon system from one orbit,
// and see each ending coasted with the Sun at eight angles.

import { angleLines, optionLine } from "./disposal.js";
import { formatElapsed } from "./format.js";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Build the page. api answers disposal(); viewer is the 3D view (or null); orbits as [{ id, label }]. */
export function createLeavePage({ api, viewer, orbits }) {
  const state = { document: null, chosen: 0, pending: null };
  $("leave-orbit").replaceChildren(
    ...orbits.map((o) => new Option(o.label, o.id, false, o.id === "halo_l2_southern")),
  );

  function readRequest() {
    return {
      orbit: $("leave-orbit").value,
      keepout_km: $("leave-keepout").checked ? 62112 : null,
      mass_kg: Number($("leave-mass").value),
    };
  }

  function showStatus(message, fraction = null) {
    $("leave-status").textContent = message;
    $("leave-status").hidden = !message;
    $("leave-progress").hidden = !message || fraction === null;
    $("leave-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  function choose(index) {
    state.chosen = index;
    const option = state.document.options[index];
    $("leave-options")
      .querySelectorAll("li")
      .forEach((row, i) => row.setAttribute("aria-selected", String(i === index)));
    $("leave-chosen").textContent = option.coasts ? `${option.name}: each Sun angle` : "";
    $("leave-angles").replaceChildren(
      ...angleLines(option).map((line) => element("li", line.back ? "back" : "away", line.text)),
    );
    if (viewer) {
      viewer.setDesign(option.path ? { route: option.path.position_km } : null);
      if (option.path) viewer.fit("design");
    }
  }

  function show(doc) {
    state.document = doc;
    $("leave-options").replaceChildren(
      ...doc.options.map((option, index) => {
        const row = element("li", option.found ? "" : "none", optionLine(option));
        row.dataset.kind = option.kind;
        row.tabIndex = 0;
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
    $("leave-result").hidden = false;
    choose(Math.max(0, doc.options.findIndex((o) => o.found)));
  }

  async function go() {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    $("leave-error").hidden = true;
    $("leave-go").disabled = true;
    const started = performance.now();
    showStatus("Sending the orbit to the planner");
    try {
      const doc = await api.disposal(readRequest(), {
        signal: pending.signal,
        onUpdate: (job) => {
          if (job.progress) {
            showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`, job.progress.fraction);
          }
        },
      });
      if (state.pending !== pending) return;
      show(doc);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      $("leave-error").textContent = error.message;
      $("leave-error").hidden = false;
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("leave-go").disabled = false;
      }
    }
  }

  $("leave-go").addEventListener("click", go);

  return {
    enter() {
      if (state.document) choose(state.chosen);
    },
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("leave-go").disabled = false;
      if (viewer) viewer.setDesign(null);
    },
  };
}
