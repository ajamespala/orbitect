import assert from "node:assert/strict";
import { test } from "node:test";

import {
  ApiError,
  computedKey,
  createApi,
  createStaticApi,
  familyRequest,
} from "../../src/orbitect/apps/web/static/js/api.js";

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

// --- The demo client: precomputed files ---------------------------------------------------

const DEFAULTS = {
  start: "halo_l2_southern",
  destination: "leave_earth_moon",
  vehicle: { mass_kg: 1000, thrust_n: 1, exhaust_velocity_ms: 3000 },
  options: {
    keepout_km: 62112,
    max_days: 120,
    free_departure: false,
    engine: "thrusters",
    track_mass: false,
    minimize: "propellant",
  },
};

/** A fetch stand-in serving a small demo folder, recording what was read. */
function demoFiles(extra = {}) {
  const files = {
    "demo/options.json": { schema: "orbitect.options/1", defaults: DEFAULTS },
    "demo/manifest.json": {
      schema: "orbitect.demo/1",
      solves: {
        "halo_l2_southern|leave_earth_moon": { file: "solves/halo_l2_southern--leave_earth_moon.json" },
        "butterfly_northern|leave_earth_moon": {
          error: { code: "no_trajectory", message: "No trajectory was found." },
        },
      },
    },
    "demo/solves/halo_l2_southern--leave_earth_moon.json": { summary: { delta_v_ms: 264.6 } },
    "demo/orbits/distant_retrograde.json": { id: "distant_retrograde" },
    ...extra,
  };
  const calls = [];
  const fetch = async (url) => {
    calls.push(url);
    const body = files[url];
    return { ok: body !== undefined, status: body === undefined ? 404 : 200, json: async () => body };
  };
  return { fetch, calls };
}

test("the two clients say which they are", () => {
  assert.equal(createApi({ fetch: async () => ({}) }).mode, "live");
  assert.equal(createStaticApi({ fetch: async () => ({}) }).mode, "demo");
});

test("the demo reads options and orbits from files", async () => {
  const { fetch, calls } = demoFiles();
  const demo = createStaticApi({ fetch });
  assert.equal((await demo.options()).schema, "orbitect.options/1");
  assert.equal((await demo.orbit("distant_retrograde")).id, "distant_retrograde");
  await demo.options();
  // Options are read once.
  assert.deepEqual(calls, ["demo/options.json", "demo/orbits/distant_retrograde.json"]);
});

test("the demo answers a precomputed mission at once", async () => {
  const { fetch, calls } = demoFiles();
  const seen = [];
  const demo = createStaticApi({ fetch });
  const result = await demo.solve(structuredClone(DEFAULTS), { onUpdate: (job) => seen.push(job.status) });
  assert.equal(result.summary.delta_v_ms, 264.6);
  assert.deepEqual(seen, ["done"]);
  assert.ok(calls.includes("demo/solves/halo_l2_southern--leave_earth_moon.json"));
});

test("the demo passes on the reason a mission has no trajectory", async () => {
  const demo = createStaticApi({ fetch: demoFiles().fetch });
  const mission = { ...structuredClone(DEFAULTS), start: "butterfly_northern" };
  await assert.rejects(demo.solve(mission), { code: "no_trajectory", message: "No trajectory was found." });
});

test("the demo says so when a mission was not precomputed", async () => {
  const demo = createStaticApi({ fetch: demoFiles().fetch });
  const elsewhere = { ...structuredClone(DEFAULTS), start: "lyapunov_l1" };
  await assert.rejects(demo.solve(elsewhere), { code: "not_in_demo", message: /not part of the demo/ });
  // Changed settings were not precomputed either, even for a start that was.
  const stronger = structuredClone(DEFAULTS);
  stronger.vehicle.thrust_n = 2;
  await assert.rejects(demo.solve(stronger), { code: "not_in_demo" });
  const longer = structuredClone(DEFAULTS);
  longer.options.max_days = 60;
  await assert.rejects(demo.solve(longer), { code: "not_in_demo" });
  const freed = structuredClone(DEFAULTS);
  freed.options.free_departure = true;
  await assert.rejects(demo.solve(freed), { code: "not_in_demo" });
  // Nor were other engines, other costs, or the mass tracked.
  for (const [key, value] of [["engine", "instant"], ["minimize", "time"], ["track_mass", true]]) {
    const other = structuredClone(DEFAULTS);
    other.options[key] = value;
    await assert.rejects(demo.solve(other), { code: "not_in_demo" });
  }
});

test("a demo with missing files fails in plain words", async () => {
  const gone = createStaticApi({ fetch: async () => ({ ok: false, status: 404, json: async () => ({}) }) });
  await assert.rejects(gone.options(), { code: "http_error", message: /could not be loaded/ });
  const down = createStaticApi({ fetch: async () => { throw new TypeError("fetch failed"); } });
  await assert.rejects(down.options(), { code: "offline", message: /could not be loaded/ });
});

test("families fetch the menu, and a family is a job to wait for", async () => {
  const { fetch, calls } = scripted([
    { body: { schema: "orbitect.families/1" } },
    { status: 202, body: { id: "j7", kind: "family", status: "queued" } },
    { body: { id: "j7", status: "running", progress: { message: "Measuring orbit 3 of 8", fraction: 0.25 } } },
    { body: { id: "j7", status: "done", result: { schema: "orbitect.family/1", id: "dro" } } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  assert.deepEqual(await api.families(), { schema: "orbitect.families/1" });
  const fractions = [];
  const family = await api.family("dro", {
    onUpdate: (job) => fractions.push(job.progress ? job.progress.fraction : null),
  });
  assert.equal(family.id, "dro");
  assert.deepEqual(fractions, [null, 0.25, null]);
  assert.deepEqual(calls.map((c) => `${c.method} ${c.url}`), [
    "GET api/families",
    "POST api/jobs",
    "GET api/jobs/j7",
    "GET api/jobs/j7",
  ]);
  assert.deepEqual(JSON.parse(calls[1].body), { kind: "family", request: { id: "dro" } });
});

test("a family that cannot be measured rejects with the server's reason", async () => {
  const { fetch } = scripted([
    { status: 422, body: { error: { code: "unknown_family", message: "There is no orbit family named 'x'." } } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  await assert.rejects(api.family("x"), (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.code, "unknown_family");
    return true;
  });
});

test("the demo reads families from files, or says a family is not in it", async () => {
  const manifest = {
    solves: {},
    families: {
      dro: { file: "families/dro.json" },
      "short-l5": { error: { code: "time_limit", message: "It took too long." } },
    },
  };
  const { fetch, calls } = scripted([
    { body: { schema: "orbitect.families/1" } },
    { body: manifest },
    { body: { schema: "orbitect.family/1", id: "dro" } },
  ]);
  const api = createStaticApi({ fetch });
  assert.deepEqual(await api.families(), { schema: "orbitect.families/1" });
  const seen = [];
  const family = await api.family("dro", { onUpdate: (job) => seen.push(job.status) });
  assert.equal(family.id, "dro");
  assert.deepEqual(seen, ["done"]);
  assert.deepEqual(calls.map((c) => c.url), ["demo/families.json", "demo/manifest.json", "demo/families/dro.json"]);
  // The manifest is read once. A family left out, or one that failed, says why.
  await assert.rejects(api.family("halo-l1-n"), (error) => error.code === "not_in_demo");
  await assert.rejects(api.family("short-l5"), (error) => error.message === "It took too long.");
  assert.equal(calls.length, 3);
});

test("a demo exported before families existed still says so plainly", async () => {
  const { fetch } = scripted([{ body: { solves: {} } }]);
  const api = createStaticApi({ fetch });
  await assert.rejects(api.family("dro"), (error) => error.code === "not_in_demo");
});

test("a computed family is asked for with the branch points taken", async () => {
  assert.deepEqual(familyRequest("dro"), { id: "dro" });
  assert.deepEqual(familyRequest("dro", "catalog", [3]), { id: "dro" });
  assert.deepEqual(familyRequest("halo-l2-s", "computed"), { id: "halo-l2-s", source: "computed", branch: [] });
  assert.equal(computedKey("halo-l2-s"), "halo-l2-s");
  assert.equal(computedKey("halo-l2-s", [2, 0]), "halo-l2-s.2.0");

  const { fetch, calls } = scripted([
    { status: 202, body: { id: "j9", status: "done", result: { label: "Butterfly orbits, southern" } } },
  ]);
  const api = createApi({ fetch, sleep: noSleep });
  const family = await api.family("halo-l2-s", { source: "computed", branch: [2] });
  assert.equal(family.label, "Butterfly orbits, southern");
  assert.deepEqual(JSON.parse(calls[0].body), {
    kind: "family",
    request: { id: "halo-l2-s", source: "computed", branch: [2] },
  });
});

test("the demo keeps computed families apart from the catalog's", async () => {
  const manifest = {
    families: { "halo-l2-s": { file: "families/halo-l2-s.json" } },
    computed: {
      "halo-l2-s": { file: "computed/halo-l2-s.json" },
      "halo-l2-s.2": { file: "computed/halo-l2-s.2.json" },
    },
  };
  const { fetch, calls } = scripted([
    { body: manifest },
    { body: { source: "catalog" } },
    { body: { source: "computed" } },
    { body: { label: "Butterfly orbits, southern" } },
  ]);
  const api = createStaticApi({ fetch });
  assert.equal((await api.family("halo-l2-s")).source, "catalog");
  assert.equal((await api.family("halo-l2-s", { source: "computed" })).source, "computed");
  const branch = await api.family("halo-l2-s", { source: "computed", branch: [2] });
  assert.equal(branch.label, "Butterfly orbits, southern");
  assert.deepEqual(calls.map((c) => c.url), [
    "demo/manifest.json",
    "demo/families/halo-l2-s.json",
    "demo/computed/halo-l2-s.json",
    "demo/computed/halo-l2-s.2.json",
  ]);
  // A branch the demo does not carry says so.
  await assert.rejects(
    api.family("halo-l2-s", { source: "computed", branch: [1] }),
    (error) => error.code === "not_in_demo",
  );
  await assert.rejects(api.family("dro", { source: "computed" }), (error) => error.code === "not_in_demo");
});

test("an orbit's tubes are a job, and the demo reads them by name", async () => {
  const request = { state_nd: [1, 0, 0, 0, 0.1, 0], period_days: 6.4, kind: "unstable" };
  const live = scripted([
    { status: 202, body: { id: "j3", kind: "manifold", status: "running", progress: { message: "Flying trajectory 3 of 48", fraction: 0.1 } } },
    { body: { id: "j3", status: "done", result: { schema: "orbitect.manifold/1" } } },
  ]);
  const api = createApi({ fetch: live.fetch, sleep: noSleep });
  const tubes = await api.tubes(request, { key: "halo-l2-s.m32.unstable" });
  assert.equal(tubes.schema, "orbitect.manifold/1");
  // The demo's name for them stays in the page: the live API is sent the orbit itself.
  assert.deepEqual(JSON.parse(live.calls[0].body), { kind: "manifold", request });
  assert.deepEqual(live.calls.map((c) => `${c.method} ${c.url}`), ["POST api/jobs", "GET api/jobs/j3"]);

  const files = scripted([
    { body: { tubes: { "halo-l2-s.m32.unstable": { file: "tubes/halo-l2-s.m32.unstable.json" } } } },
    { body: { schema: "orbitect.manifold/1", kind: "unstable" } },
  ]);
  const demo = createStaticApi({ fetch: files.fetch });
  assert.deepEqual(await demo.tubesKeys(), ["halo-l2-s.m32.unstable"]);
  assert.equal((await demo.tubes(request, { key: "halo-l2-s.m32.unstable" })).kind, "unstable");
  assert.equal(files.calls[1].url, "demo/tubes/halo-l2-s.m32.unstable.json");
  await assert.rejects(
    demo.tubes(request, { key: "halo-l2-s.m5.unstable" }),
    (error) => error.code === "not_in_demo" && /tubes are not part of the demo/.test(error.message),
  );
});

test("a trade set aside is cancelled on the server; a solve is left to finish", async () => {
  const waiting = () =>
    scripted([
      { status: 202, body: { id: "j5", status: "running" } },
      { body: { id: "j5", status: "failed", error: { code: "cancelled", message: "Set aside." } } },
    ]);
  const trade = waiting();
  const control = new AbortController();
  const api = createApi({ fetch: trade.fetch, sleep: async () => control.abort() });
  await assert.rejects(api.trade({}, { signal: control.signal }), (error) => error.name === "AbortError");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(trade.calls.map((c) => `${c.method} ${c.url}`), ["POST api/jobs", "DELETE api/jobs/j5"]);

  const solve = waiting();
  const other = new AbortController();
  const again = createApi({ fetch: solve.fetch, sleep: async () => other.abort() });
  await assert.rejects(again.solve({}, { signal: other.signal }), (error) => error.name === "AbortError");
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(solve.calls.map((c) => `${c.method} ${c.url}`), ["POST api/solves"]);
});
