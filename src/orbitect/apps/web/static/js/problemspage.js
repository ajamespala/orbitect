// The problems page: four questions about one climb, each answered as a job and
// drawn Earth-centered.

import { pathData } from "./earth.js";
import { POWERS, QUESTIONS, answerRows, limitCost, phaseLines, priceLines, roundingLine, wholeLines } from "./problems.js";
import { formatElapsed } from "./format.js";
import { describeSizing, sizingMarks, sizingRows } from "./sizing.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const BURNING = 0.05;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function shape(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
  if (text !== undefined) node.textContent = text;
  return node;
}

/** Split a piece into runs where the engine pushes and runs where it coasts. */
function runs(piece) {
  const out = [];
  piece.position_km.forEach((point, i) => {
    const on = piece.throttle[i] > BURNING;
    const last = out[out.length - 1];
    if (last && last.on === on) last.points.push(point);
    else out.push({ on, points: last ? [last.points[last.points.length - 1], point] : [point] });
  });
  return out;
}

/** Build the problems page. api: the client; it answers problem(). */
export function createProblemsPage({ api }) {
  const state = { document: null, pending: null };
  $("problem-question").replaceChildren(...QUESTIONS.map((q) => new Option(q.label, q.id)));
  $("problem-power").replaceChildren(...POWERS.map((p) => new Option(p.label, p.id, false, p.id === "standard")));
  const said = {
    choose: "The solver picks the exhaust velocity that spends least propellant.",
    budget: "The same, with the engine allowed to run for only part of the time the free answer runs it.",
    whole: "The same choice from two engines only, 7.9 or 15.8 km/s, by branch and bound. Try the lower power to see it branch.",
    phases: "Two engines on one tank: a strong chemical burn, a coast, and a gentle electric burn.",
  };
  const pick = () => {
    const question = $("problem-question").value;
    $("problem-said").textContent = said[question];
    $("problem-budget-field").hidden = question !== "budget";
  };
  $("problem-question").addEventListener("change", pick);
  pick();

  function readRequest() {
    return {
      question: $("problem-question").value,
      power: $("problem-power").value,
      budget_share: Number($("problem-budget").value) / 100,
      mass_kg: Number($("problem-mass").value),
    };
  }

  function showStatus(message) {
    $("problem-status").textContent = message;
    $("problem-status").hidden = !message;
  }

  function showError(message) {
    $("problem-error").textContent = message;
    $("problem-error").hidden = !message;
  }

  function draw() {
    const doc = state.document;
    const view = $("problem-view");
    const box = view.getBoundingClientRect();
    const half = Math.max(80, Math.min(box.width || 600, box.height || 400) / 2 - 12);
    const scale = half / (1.05 * doc.r2_km);
    view.setAttribute("viewBox", `${-half - 12} ${-half - 12} ${2 * half + 24} ${2 * half + 24}`);
    const parts = [
      shape("circle", { class: "orbit", r: doc.r1_km * scale }),
      shape("circle", { class: "orbit", r: doc.r2_km * scale }),
      shape("circle", { class: "earth", r: (doc.r1_km / 1.1) * scale }),
    ];
    doc.answers.forEach((answer, index) => {
      for (const piece of answer.pieces) {
        for (const run of runs(piece)) {
          const line = shape("path", { class: `route ${run.on ? "on" : "off"}`, d: pathData(run.points, scale) });
          line.dataset.answer = String(index);
          line.dataset.piece = piece.name;
          parts.push(line);
        }
      }
    });
    view.replaceChildren(...parts);
  }

  function show(doc) {
    state.document = doc;
    $("problem-title").textContent = doc.question.label;
    $("problem-answers").replaceChildren(
      ...doc.answers.map((answer) => {
        const card = element("div", "problem-answer");
        card.dataset.label = answer.label;
        const badge = element("div", `badge ${answer.passed ? "pass" : "fail"}`);
        badge.append(element("span", "mark", answer.passed ? "PASS" : "FAIL"), element("span", "verdict", answer.verdict));
        const numbers = element("dl", "metrics");
        for (const [name, value, unit] of answerRows(answer)) {
          const tile = element("div");
          const figure = element("dd");
          figure.append(element("span", "", value), element("small", "", unit));
          tile.append(element("dt", "", name), figure);
          numbers.append(tile);
        }
        card.append(element("h3", "", answer.label), badge, numbers);
        return card;
      }),
    );
    const lines = [];
    if (doc.question.id === "budget" && doc.answers.length === 2) {
      lines.push(limitCost(doc.answers[0], doc.answers[1]), ...priceLines(doc.answers[1]));
    }
    lines.push(...wholeLines(doc.whole), ...phaseLines(doc.phases));
    const rounded = roundingLine(doc.rounding, doc.request.mass_kg);
    if (rounded) lines.push(rounded);
    lines.push(`Engine power: ${Math.round(doc.power_wkg / 100) / 10} kW per kilogram of spacecraft, a short climb's worth.`);
    $("problem-lines").replaceChildren(...lines.map((line) => element("li", "", line)));
    $("problem-result").hidden = false;
    $("problem-card").hidden = false;
    draw();
  }

  async function go() {
    if (state.pending) state.pending.abort();
    const pending = new AbortController();
    state.pending = pending;
    showError("");
    $("problem-go").disabled = true;
    const started = performance.now();
    showStatus("Solving");
    try {
      const doc = await api.problem(readRequest(), {
        signal: pending.signal,
        onUpdate: (job) => {
          if (!job.progress) return;
          showStatus(`${job.progress.message} · ${formatElapsed((performance.now() - started) / 1000)}`);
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
        $("problem-go").disabled = false;
      }
    }
  }

  function showSizing(doc) {
    const said = describeSizing(doc);
    $("sizing-badge").className = `badge ${said.passed ? "pass" : "fail"}`;
    $("sizing-mark").textContent = said.passed ? "PASS" : "FAIL";
    $("sizing-verdict").textContent = said.text;
    const width = 320;
    const height = 180;
    const { marks, chosen, low, high, left, right } = sizingMarks(doc, width, height);
    const svg = $("sizing-chart");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const parts = marks.map((mark, i) => {
      const dot = shape("circle", { class: `role-${mark.role}`, cx: mark.x, cy: mark.y, r: i === chosen ? 6 : 4 });
      dot.append(shape("title", {}, `${Math.round(mark.value)} m/s: ${mark.kg.toFixed(2)} kg`));
      return dot;
    });
    if (chosen >= 0) parts.push(shape("circle", { class: "best", cx: marks[chosen].x, cy: marks[chosen].y, r: 9 }));
    parts.push(
      shape("text", { class: "axis", x: 2, y: 12 }, `${high.toFixed(1)} kg`),
      shape("text", { class: "axis", x: 2, y: height - 30 }, `${low.toFixed(1)} kg`),
      shape("text", { class: "axis", x: 28, y: height - 6 }, `${Math.round(left)} m/s`),
      shape("text", { class: "axis", x: width - 28, y: height - 6, "text-anchor": "end" }, `${Math.round(right)} m/s`),
    );
    svg.replaceChildren(...parts);
    $("sizing-table")
      .querySelector("tbody")
      .replaceChildren(
        ...sizingRows(doc).map((cells) => {
          const row = element("tr");
          const [first, ...rest] = cells;
          const head = element("th", "", first);
          head.scope = "row";
          row.append(head, ...rest.map((cell) => element("td", "", cell)));
          return row;
        }),
      );
    $("sizing-result").hidden = false;
  }

  async function size() {
    $("sizing-error").hidden = true;
    $("sizing-go").disabled = true;
    $("sizing-status").hidden = false;
    $("sizing-status").textContent = "Sizing the engine";
    const levels = $("sizing-levels")
      .value.split(/[,\s]+/)
      .filter(Boolean)
      .map(Number);
    try {
      const doc = await api.sizing(levels, {
        onUpdate: (job) => {
          if (job.progress) $("sizing-status").textContent = job.progress.message;
        },
      });
      showSizing(doc);
    } catch (error) {
      $("sizing-error").textContent = error.message;
      $("sizing-error").hidden = false;
    } finally {
      $("sizing-status").hidden = true;
      $("sizing-go").disabled = false;
    }
  }

  $("sizing-go").addEventListener("click", size);
  $("problem-go").addEventListener("click", go);
  addEventListener("resize", () => state.document && !$("problem-card").hidden && draw());

  return {
    enter() {
      if (state.document) {
        $("problem-card").hidden = false;
        draw();
      } else go();
    },
    leave() {
      if (state.pending) state.pending.abort();
      state.pending = null;
      showStatus("");
      $("problem-go").disabled = false;
      $("problem-card").hidden = true;
    },
  };
}
