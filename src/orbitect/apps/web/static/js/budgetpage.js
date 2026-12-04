// Mission budget: legs as rows, delta-v and propellant per leg, the totals and a
// plain pass or fail against the propellant on board.

import { budgetVerdict } from "./budget.js";
import { formatElapsed, formatNumber } from "./format.js";

const $ = (id) => document.getElementById(id);

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function numberInput(value, { step = "any", min = "0", label }) {
  const input = document.createElement("input");
  input.type = "number";
  input.step = step;
  input.min = min;
  input.value = String(value);
  input.setAttribute("aria-label", label);
  return input;
}

/** Build the page. api answers budget(), insertion() and gateway(). */
export function createBudgetPage({ api }) {
  const state = {
    legs: [
      { name: "Transfer and insertion", delta_v_ms: 400, margin_pct: 0, exhaust_velocity_ms: null, source: "given", check: null, note: "" },
      { name: "Disposal", delta_v_ms: 163.6, margin_pct: 10, exhaust_velocity_ms: null, source: "given", check: null, note: "" },
    ],
    rows: [],
    pending: null,
    asked: 0,
  };

  function body() {
    const tank = $("budget-tank").value === "" ? null : Number($("budget-tank").value);
    return {
      legs: state.legs,
      mass_kg: Number($("budget-mass").value),
      exhaust_velocity_ms: Number($("budget-exhaust").value),
      propellant_kg: tank,
    };
  }

  function showError(message) {
    $("budget-error").textContent = message;
    $("budget-error").hidden = !message;
  }

  function render() {
    const rows = state.legs.map((leg, index) => {
      const tr = element("tr");
      const computed = state.rows[index];
      if (leg.check) tr.className = leg.check;
      const name = document.createElement("input");
      name.type = "text";
      name.value = leg.name;
      name.setAttribute("aria-label", "Leg name");
      name.addEventListener("change", () => {
        leg.name = name.value || "Leg";
        recompute();
      });
      const dv = numberInput(Math.round(leg.delta_v_ms * 1000) / 1000, { label: `${leg.name}: delta-v, m/s` });
      dv.addEventListener("change", () => {
        leg.delta_v_ms = Number(dv.value);
        leg.source = "given";
        recompute();
      });
      const margin = numberInput(leg.margin_pct, { step: "1", label: `${leg.name}: margin, percent` });
      margin.addEventListener("change", () => {
        leg.margin_pct = Number(margin.value);
        recompute();
      });
      const remove = element("button", "link", "Remove");
      remove.type = "button";
      remove.addEventListener("click", () => {
        state.legs.splice(index, 1);
        recompute();
      });
      const where = element("td", "source", leg.source);
      if (leg.check) where.append(element("span", "mark", leg.check === "pass" ? " PASS" : " FAIL"));
      if (leg.note) where.title = leg.note;
      const cells = [
        Object.assign(element("td"), {}),
        element("td"),
        element("td"),
        element("td", "kg", computed ? formatNumber(computed.propellant_kg, 2) : ""),
        where,
        element("td"),
      ];
      cells[0].append(name);
      cells[1].append(dv);
      cells[2].append(margin);
      cells[5].append(remove);
      tr.append(...cells);
      return tr;
    });
    $("budget-legs").querySelector("tbody").replaceChildren(...rows);
  }

  async function recompute() {
    const asked = ++state.asked;
    showError("");
    if (state.legs.length === 0) {
      state.rows = [];
      $("budget-badge").hidden = true;
      render();
      return;
    }
    try {
      const doc = await api.budget(body());
      if (asked !== state.asked) return;
      state.rows = doc.rows;
      const verdict = budgetVerdict(doc.summary);
      $("budget-badge").className = `badge ${verdict.passed ? "pass" : "fail"}`;
      $("budget-badge").hidden = false;
      $("budget-mark").textContent = verdict.passed ? "PASS" : "FAIL";
      $("budget-verdict").textContent = verdict.text;
    } catch (error) {
      if (asked !== state.asked) return;
      state.rows = [];
      $("budget-badge").hidden = true;
      showError(error.message);
    }
    render();
  }

  function addLeg(leg) {
    state.legs.push({ margin_pct: 0, exhaust_velocity_ms: null, check: null, note: "", source: "given", ...leg });
    recompute();
  }

  function showStatus(message, fraction = null) {
    $("budget-status").textContent = message;
    $("budget-status").hidden = !message;
    $("budget-progress").hidden = !message || fraction === null;
    $("budget-progress-bar").style.width = `${Math.round(100 * (fraction ?? 0))}%`;
  }

  $("budget-add").addEventListener("click", () => addLeg({ name: "New leg", delta_v_ms: 0 }));
  for (const id of ["budget-mass", "budget-exhaust", "budget-tank"]) $(id).addEventListener("change", recompute);
  $("budget-arrive").addEventListener("click", async () => {
    showError("");
    try {
      addLeg(await api.insertion("nrho_9_2_l2_southern", Number($("budget-vinf").value)));
    } catch (error) {
      showError(error.message);
    }
  });
  $("budget-gateway").addEventListener("click", async () => {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    showError("");
    $("budget-gateway").disabled = true;
    const started = performance.now();
    showStatus("Flying station-keeping on the Gateway's orbit, then finding the way out");
    try {
      const doc = await api.gateway(
        { v_infinity_kms: 0.9, years: 1, percentile: "p95", mass_kg: Number($("budget-mass").value), exhaust_velocity_ms: Number($("budget-exhaust").value) },
        {
          signal: pending.signal,
          onUpdate: (job) => {
            if (job.progress) showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`, job.progress.fraction);
          },
        },
      );
      if (state.pending !== pending) return;
      state.legs = doc.legs.map((leg) => ({ ...leg }));
      recompute();
    } catch (error) {
      if (error.name === "AbortError" || state.pending !== pending) return;
      showError(error.message);
    } finally {
      if (state.pending === pending) {
        state.pending = null;
        showStatus("");
        $("budget-gateway").disabled = false;
      }
    }
  });

  return {
    addLeg,
    enter() {
      if (state.rows.length === 0 && state.legs.length) recompute();
    },
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("budget-gateway").disabled = false;
    },
  };
}
