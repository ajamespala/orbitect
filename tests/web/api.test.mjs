import assert from "node:assert/strict";
import { test } from "node:test";

import { ApiError, createApi } from "../../src/orbitect/apps/web/static/js/api.js";

/** A fetch stand-in that answers from a script and records what was asked. */
function scripted(answers) {
  const calls = [];
  const fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method ?? "GET", body: init.body });
    const next = answers.shift();
    if (next instanceof Error) throw next;
    const { status = 200, body } = next;
    return { ok: status >= 200 && status < 300, status, json: async () => body };
  };
  return { fetch, calls };
}

const noSleep = async () => {};

test("options and orbit fetch from the API base", async () => {
  const { fetch, calls } = scripted([{ body: { schema: "orbitect.options/1" } }, { body: { id: "a b" } }]);
  const api = createApi({ fetch, base: "api/" });
  assert.deepEqual(await api.options(), { schema: "orbitect.options/1" });
  await api.orbit("a b");
  assert.deepEqual(calls.map((c) => c.url), ["api/options", "api/orbits/a%20b"]);
});

test("solve posts the mission, polls and returns the result", async () => {
  const { fetch, calls } = scripted([
    { status: 202, body: { id: "j1", status: "queued" } },
    { body: { id: "j1", status: "running", progress: { message: "Optimizing" } } },
    { body: { id: "j1", status: "done", result: { summary: { delta_v_ms: 265.2 } } } },
  ]);
  const seen = [];
  const api = createApi({ fetch, sleep: noSleep });
  const result = await api.solve({ start: "halo_l2_southern" }, { onUpdate: (job) => seen.push(job.status) });
  assert.equal(result.summary.delta_v_ms, 265.2);
  assert.deepEqual(seen, ["queued", "running", "done"]);
  assert.deepEqual(calls.map((c) => `${c.method} ${c.url}`), [
    "POST api/solves",
    "GET api/solves/j1",
    "GET api/solves/j1",
  ]);
  assert.deepEqual(JSON.parse(calls[0].body), { start: "halo_l2_southern" });
});

test("an answer already known comes back without polling", async () => {
  const { fetch, calls } = scripted([{ status: 202, body: { id: "j1", status: "done", result: { ok: 1 } } }]);
  const api = createApi({ fetch, sleep: noSleep });
  assert.deepEqual(await api.solve({}), { ok: 1 });
  assert.equal(calls.length, 1);
});

test("a failed solve rejects with the server's plain reason", async () => {
  const { fetch } = scripted([
    { status: 202, body: { id: "j1", status: "running" } },
    { body: { id: "j1", status: "failed", error: { code: "no_trajectory", message: "No trajectory was found." } } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  await assert.rejects(api.solve({}), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.code, "no_trajectory");
    assert.equal(error.message, "No trajectory was found.");
    return true;
  });
});

test("a refused request rejects with the server's code and message", async () => {
  const { fetch } = scripted([
    { status: 422, body: { error: { code: "start_in_keepout", message: "This orbit starts inside." } } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  await assert.rejects(api.solve({}), { code: "start_in_keepout", message: "This orbit starts inside." });
});

test("an unreachable server and a non-JSON error both read plainly", async () => {
  const down = createApi({ fetch: scripted([new TypeError("fetch failed")]).fetch });
  await assert.rejects(down.options(), { code: "offline", message: /could not be reached/ });
  const broken = createApi({
    fetch: async () => ({ ok: false, status: 502, json: async () => { throw new SyntaxError("x"); } }),
  });
  await assert.rejects(broken.options(), { code: "http_error", message: /error \(502\)/ });
});

test("aborting stops the polling with an AbortError", async () => {
  const controller = new AbortController();
  const { fetch, calls } = scripted([
    { status: 202, body: { id: "j1", status: "running" } },
    { body: { id: "j1", status: "running" } },
    { body: { id: "j1", status: "running" } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  const waiting = api.solve({}, { signal: controller.signal, onUpdate: () => calls.length === 2 && controller.abort() });
  await assert.rejects(waiting, { name: "AbortError" });
  assert.equal(calls.length, 2);
});
