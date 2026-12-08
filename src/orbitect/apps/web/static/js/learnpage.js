// Start from learned answers, on the Size the engine tab: how much learned starts
// save, and the escape for a new thrust and keep-out zone found from them.

import { formatElapsed } from "./format.js";
import { comparisonRows, learnedVerdict, startLabel } from "./learn.js";

const $ = (id) => document.getElementById(id);

function cell(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function mark(value) {
  if (value === null || value === undefined) return cell("td", "n/a");
  return cell("td", value ? "PASS" : "FAIL", value ? "pass" : "fail");
}

/** Build the section. api answers learn() and learned(). */
export function createLearnPage({ api }) {
  const state = { pending: null };

  async function load() {
    try {
      const doc = await api.learn();
      $("learn-comparison")
        .querySelector("tbody")
        .replaceChildren(
          ...comparisonRows(doc).map((row) => {
            const tr = document.createElement("tr");
            tr.append(cell("td", row.start), cell("td", row.solved), cell("td", row.median), cell("td", row.total), cell("td", row.saved));
            return tr;
          }),
        );
      $("learn-network").textContent = doc.network_available
        ? ""
        : 'The neural network needs the optional extra: pip install "orbitect[learn]". The nearest example and the interpolant work without it.';
      $("learn").hidden = false;
    } catch {
      $("learn").hidden = true; // Nothing shipped here: the section stays out of the way.
    }
  }

  function showStatus(message) {
    $("learn-status").textContent = message;
    $("learn-status").hidden = !message;
  }

  function show(doc) {
    const verdict = learnedVerdict(doc);
    $("learn-badge").className = `badge ${verdict.passed ? "pass" : "fail"}`;
    $("learn-mark").textContent = verdict.passed ? "PASS" : "FAIL";
    $("learn-verdict").textContent = verdict.text;
    $("learn-candidates")
      .querySelector("tbody")
      .replaceChildren(
        ...doc.candidates.map((c) => {
          const tr = document.createElement("tr");
          tr.append(cell("td", startLabel(c.start)), mark(c.converged), mark(c.flies), mark(c.optimal), cell("td", `${c.time_s.toFixed(1)} s`));
          return tr;
        }),
      );
    if (doc.network_note) $("learn-network").textContent = doc.network_note;
    $("learn-result").hidden = false;
  }

  async function go() {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    $("learn-error").hidden = true;
    $("learn-go").disabled = true;
    const started = performance.now();
    showStatus("Sending the escape to the solver");
    try {
      const doc = await api.learned(
        { thrust_mms2: Number($("learn-thrust").value), keepout_km: Number($("learn-keepout").value) },
        {
          signal: pending.signal,
          onUpdate: (job) => {
            if (job.progress) showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`);
          },
        },
      );
      if (state.pending !== pending) return;
      show(doc);
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      $("learn-error").textContent = error.message;
      $("learn-error").hidden = false;
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("learn-go").disabled = false;
      }
    }
  }

  $("learn-go").addEventListener("click", go);
  load();
  return {
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("learn-go").disabled = false;
    },
  };
}
