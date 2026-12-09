// Where answers come from. Two clients with the same calls:
//
//   createApi        the live API: queue a solve or a family and wait for its answer.
//   createStaticApi  a demo: precomputed answers read from files beside the page.

import { earthDemoKey } from "./earth.js";
import { problemDemoKey } from "./problems.js";
import { designDemoKey } from "./design.js";
import { sizingDemoKey } from "./sizing.js";
import { computeBudget } from "./budget.js";
import { disposalDemoKey } from "./disposal.js";
import { regimeOf } from "./hill.js";

/** A failure with a short code and a sentence fit to show a person. */
export class ApiError extends Error {
  /** details: anything else the failure carries, such as the least thrust it found. */
  constructor(code, message, details = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.details = details;
  }
}

const SEARCH_LONGER_NOT_IN_DEMO =
  "A longer search is not part of the demo. Install Orbitect and run orbitect-web to search for longer.";
const SEARCH_NOT_IN_DEMO =
  "Only the search for the default mission is in the demo. Install Orbitect and run orbitect-web to search others.";

const LEARNED_NOT_IN_DEMO =
  "Only the escape at 1.2 mm/s² and a 60,000 km keep-out zone is in the demo. Install Orbitect and run orbitect-web to find others.";
const CARRY_NOT_IN_DEMO =
  "Only the first orbit of the family the browser opens on, carried with the Sun from 1 Jan 2027, is in the demo. Install Orbitect and run orbitect-web to carry others.";
const KEEPING_NOT_IN_DEMO =
  "Only station-keeping on the Gateway's orbit with the default settings is in the demo. Install Orbitect and run orbitect-web to fly others.";
const GATEWAY_NOT_IN_DEMO =
  "Only the Gateway mission with the default settings is in the demo. Install Orbitect and run orbitect-web to budget others; the legs below can still be edited here.";
const INSERTION_NOT_IN_DEMO =
  "Only the shipped arrival, at 0.9 km/s on the Gateway's orbit, is in the demo. Type the delta-v in a leg instead, or install Orbitect.";
const OFFLINE = "The solver could not be reached. Check that orbitect-web is still running.";
const NOT_IN_DEMO =
  "This mission is not part of the demo. Install Orbitect and run orbitect-web to solve it.";
const FAMILY_NOT_IN_DEMO =
  "This family is not part of the demo. Install Orbitect and run orbitect-web to see it.";
const TRADE_NOT_IN_DEMO =
  "This trip's comparison is not part of the demo. Install Orbitect and run orbitect-web to make it.";
const TUBES_NOT_IN_DEMO =
  "This orbit's tubes are not part of the demo. Install Orbitect and run orbitect-web to fly them.";
const TRANSFERS_NOT_IN_DEMO =
  "The transfers from this orbit are not part of the demo. Install Orbitect and run orbitect-web to look for them.";
const MEMBER_NOT_IN_DEMO =
  "Orbits between the ones shown are found live. Install Orbitect and run orbitect-web to look for them.";
const EARTH_NOT_IN_DEMO =
  "This trip is not part of the demo, which has the named orbits with the standard spacecraft. Install Orbitect and run orbitect-web to see it.";
const EARTH_SOLVE_NOT_IN_DEMO =
  "Only the trip from low Earth orbit to geostationary orbit is solved in the demo. Install Orbitect and run orbitect-web to solve this one.";
const PROBLEM_NOT_IN_DEMO =
  "This demo has each question at each engine power for the standard spacecraft and limit. Install Orbitect and run orbitect-web to ask this one.";
const DESIGN_NOT_IN_DEMO =
  "This pair of orbits is not designed in the demo, which has the halo to the butterfly and the 9:2 NRHO to a low lunar orbit with the standard settings. Install Orbitect and run orbitect-web to design it.";
const HILL_NOT_IN_DEMO = "This demo was made without the forbidden regions.";
const DEMO_BROKEN = "The demo's files could not be loaded. Try reloading the page.";

/** What to ask for: a catalog family by its id, a computed one with the branches taken. */
export function familyRequest(id, source = "catalog", branch = []) {
  return source === "catalog" ? { id } : { id, source, branch: [...branch] };
}

/** A computed family's name in a demo: its id, then each branch point taken. */
export function computedKey(id, branch = []) {
  return [id, ...branch].join(".");
}

function abortError() {
  const error = new Error("The solve was set aside.");
  error.name = "AbortError";
  return error;
}

/**
 * Build an API client.
 *
 * base: where the API lives, relative to the page. fetch, sleep: injectable for
 * tests. pollMs: how often to ask a running solve for news.
 */
export function createApi({
  base = "api/",
  fetch = globalThis.fetch.bind(globalThis),
  sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms)),
  pollMs = 400,
} = {}) {
  async function request(path, init) {
    let response;
    try {
      response = await fetch(base + path, init);
    } catch (cause) {
      if (cause && cause.name === "AbortError") throw cause;
      throw new ApiError("offline", OFFLINE);
    }
    let body = null;
    try {
      body = await response.json();
    } catch {
      // Not JSON: fall through to the generic message below.
    }
    if (!response.ok) {
      const error = body && body.error;
      throw new ApiError(
        error ? error.code : "http_error",
        error ? error.message : `The server answered with an error (${response.status}).`,
      );
    }
    return body;
  }

  /**
   * Post a job and wait for it. Calls onUpdate with each job snapshot. Resolves
   * with the result document; rejects with an ApiError if the job fails, or with
   * an AbortError if signal aborts. The server then keeps working and remembers
   * the answer, unless cancel is set: then the job is set aside on the server too.
   */
  async function run(path, body, { onUpdate = () => {}, signal, cancel = false } = {}) {
    const aborted = () => {
      if (signal && signal.aborted) throw abortError();
    };
    let job = null;
    // Long work nobody is waiting for should not hold up the queue. The request is
    // sent the moment the wait is set aside, and outlives the page if it is closing.
    const setAside = () => {
      if (job) request(`jobs/${job.id}`, { method: "DELETE", keepalive: true }).catch(() => {});
    };
    if (cancel && signal) signal.addEventListener("abort", setAside, { once: true });
    try {
      job = await request(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      });
      for (;;) {
        aborted();
        onUpdate(job);
        if (job.status === "done") return job.result;
        if (job.status === "failed") throw new ApiError(job.error.code, job.error.message, job.error);
        await sleep(pollMs);
        aborted();
        job = await request(`${path}/${job.id}`, { signal });
      }
    } finally {
      if (cancel && signal) signal.removeEventListener("abort", setAside);
    }
  }

  return {
    mode: "live",
    options: () => request("options"),
    orbit: (id) => request(`orbits/${encodeURIComponent(id)}`),
    families: () => request("families"),

    /** Queue a solve and wait for its orbitect.solve/1 document. */
    solve: (mission, watch) => run("solves", mission, watch),

    /**
     * Queue a family of orbits and wait for its orbitect.family/1 document.
     * source "computed" follows the family from the model and finds its branch
     * points; branch then lists the branch points to leave by, in turn.
     */
    family: (id, { source = "catalog", branch = [], ...watch } = {}) =>
      run("jobs", { kind: "family", request: familyRequest(id, source, branch) }, watch),

    /**
     * Queue the comparison of every route for a trip and wait for its
     * orbitect.trade/1 document. This is several solves and searches: minutes.
     */
    trade: (mission, watch) => run("jobs", { kind: "trade", request: mission }, { ...watch, cancel: true }),

    /**
     * Queue an orbit's tubes and wait for their orbitect.manifold/1 document.
     * request gives state_nd, period_days and kind ("unstable" or "stable").
     * key is the demo's name for them; the live API has no use for it.
     */
    tubes: (request, { key, ...watch } = {}) => run("jobs", { kind: "manifold", request }, watch),

    /**
     * Queue the search for an orbit's free transfers across the Moon and wait for
     * its orbitect.transfers/1 document. request gives state_nd, period_days and
     * family; key is the demo's name for it.
     */
    transfers: (request, { key, ...watch } = {}) => run("jobs", { kind: "transfers", request }, watch),

    /**
     * Orbits of a computed family between the members its walk found, as an
     * orbitect.member/1 document: at a place along the family (arclength_nd), or
     * every orbit with a period (period_days).
     */
    member: (request, watch = {}) => run("jobs", { kind: "member", request }, watch),

    /**
     * The forbidden region at a Jacobi constant, as an orbitect.hill/1 document.
     * Traced at once (about 0.05 s), so it is a plain request, not a job.
     */
    hill: (jacobi, { signal } = {}) =>
      request(`hill?jacobi_nd=${encodeURIComponent(Number(jacobi).toFixed(6))}`, { signal }),

    /**
     * Every way between two circular Earth orbits, as an orbitect.earth/1
     * document: the closed forms and a porkchop plot, at once (a fraction of a second).
     */
    earth: (trip, { signal } = {}) => request(`earth?${new URLSearchParams(trip)}`, { signal }),

    /** The same with every option solved and checked: a job of a few minutes. */
    earthSolve: (trip, watch) => run("jobs", { kind: "earth", request: trip }, { ...watch, cancel: true }),

    /** Every way out from an orbit, each ending judged, as an orbitect.disposal/1 document: minutes. */
    disposal: (request, watch) => run("jobs", { kind: "disposal", request }, { ...watch, cancel: true }),

    /** The escape's engine sized for the least propellant, as an orbitect.sizing/1 document: a minute. */
    sizing: (levels, watch) => run("jobs", { kind: "sizing", request: { levels_ms: levels } }, { ...watch, cancel: true }),

    /** The shipped month of departure dates for the one-engine escape, as an orbitect.sweep/1 document. */
    sweep: ({ signal } = {}) => request("sweep", { signal }),

    /** A month of departure dates for this flight: a job of about an hour. */
    sweepJob: (mission, watch) => run("jobs", { kind: "sweep", request: mission }, { ...watch, cancel: true }),

    /** Routes between two orbits, as an orbitect.orbit-transfer/1 document: a job of minutes. */
    design: (request, watch) => run("jobs", { kind: "design", request }, { ...watch, cancel: true }),

    /** One question about the problems page's climb, as an orbitect.problem/1 document: seconds. */
    problem: (request, watch) => run("jobs", { kind: "problem", request }, { ...watch, cancel: true }),

    /** A mission solved, then searched for a cheaper route, as an orbitect.search/1 document: half an hour. */
    search: (mission, { longer = false, ...watch } = {}) =>
      run("jobs", { kind: "search", request: mission, longer }, { ...watch, cancel: true }),

    /** The same escapes solved from each kind of start, as an orbitect.start-comparison/1 document. */
    learn: ({ signal } = {}) => request("learn", { signal }),

    /** The escape found from learned starts, as an orbitect.learned/1 document: half a minute. */
    learned: (request, watch) => run("jobs", { kind: "learned", request }, { ...watch, cancel: true }),

    /** An orbit carried into a model with the Sun or the real solar system, as an orbitect.carried/1 document: seconds. */
    carry: (request, watch) => run("jobs", { kind: "carry", request }, { ...watch, cancel: true }),

    /** Station-keeping on an orbit as a Monte Carlo, as an orbitect.keeping/1 document: minutes. */
    keeping: (request, watch) => run("jobs", { kind: "keeping", request }, { ...watch, cancel: true }),

    /** The Gateway-orbit mission budgeted, station-keeping first, as an orbitect.budget/1 document: minutes. */
    gateway: (request, watch) => run("jobs", { kind: "gateway", request }, { ...watch, cancel: true }),

    /** A mission's legs budgeted by the rocket equation, as an orbitect.budget/1 document: at once. */
    budget: (body, { signal } = {}) =>
      request("budget", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal }),

    /** The arrival burn at an orbit's perilune, as one leg: under a second. */
    insertion: (orbit, vInfinityKms, { signal } = {}) =>
      request(`insertion?${new URLSearchParams({ orbit, v_infinity_kms: String(vInfinityKms) })}`, { signal }),
  };
}

/**
 * Build a client for a demo: a folder of precomputed documents written by
 * `python -m orbitect.apps.web.demo`. Only the missions solved for the demo, with
 * the default vehicle and limits, have an answer.
 */
export function createStaticApi({ base = "demo/", fetch = globalThis.fetch.bind(globalThis) } = {}) {
  async function read(path) {
    let response;
    try {
      response = await fetch(base + path);
    } catch {
      throw new ApiError("offline", DEMO_BROKEN);
    }
    if (!response.ok) throw new ApiError("http_error", DEMO_BROKEN);
    return response.json();
  }

  let options = null;
  let manifest = null;
  // Numbers and switches alike: a setting matches if it is the default's value.
  // A choice of words (an engine, what to minimize) matches as text.
  const same = (a, b) =>
    Object.keys(b).every((key) => String(a[key]) === String(b[key]) || Number(a[key]) === Number(b[key]));

  return {
    mode: "demo",
    options: async () => (options ??= await read("options.json")),
    orbit: (id) => read(`orbits/${encodeURIComponent(id)}.json`),
    families: () => read("families.json"),

    async trade(mission, { onUpdate = () => {}, signal } = {}) {
      options ??= await read("options.json");
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const { defaults } = options;
      const entry = (manifest.trades ?? {})[`${mission.start}|${mission.destination}`];
      const asSolved =
        same(mission.vehicle ?? {}, defaults.vehicle) && same(mission.options ?? {}, defaults.options);
      if (!entry || !asSolved) throw new ApiError("not_in_demo", TRADE_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The route search for the default mission, as shipped. */
    async search(mission, { onUpdate = () => {}, longer = false } = {}) {
      if (longer) throw new ApiError("not_in_demo", SEARCH_LONGER_NOT_IN_DEMO);
      options ??= await read("options.json");
      manifest ??= await read("manifest.json");
      const entry = manifest.search;
      const { defaults } = options;
      const asShipped =
        entry &&
        mission.start === entry.start &&
        mission.destination === entry.destination &&
        same(mission.vehicle ?? {}, defaults.vehicle) &&
        same(mission.options ?? {}, defaults.options);
      if (!asShipped) throw new ApiError("not_in_demo", SEARCH_NOT_IN_DEMO);
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The shipped comparison of kinds of start. */
    async learn() {
      manifest ??= await read("manifest.json");
      if (!manifest.learn) throw new ApiError("not_in_demo", LEARNED_NOT_IN_DEMO);
      return read(manifest.learn.comparison);
    },

    /** The escape found from learned starts: the shipped thrust and keep-out zone only. */
    async learned(request, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const entry = manifest.learn;
      if (!entry || !same(request, entry.request)) throw new ApiError("not_in_demo", LEARNED_NOT_IN_DEMO);
      const result = await read(entry.found);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** An orbit carried into another model: the one the demo ships. */
    async carry(request, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const key = `${request.model}|${Number(request.period_days).toFixed(4)}|${String(request.departure_utc).slice(0, 10)}`;
      const entry = (manifest.carried ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", CARRY_NOT_IN_DEMO);
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** Station-keeping, where the demo ships the run: the default settings only. */
    async keeping(request, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const sunny = request.sun_phase_deg !== null && request.sun_phase_deg !== undefined;
      const entry = (manifest.keeping ?? {})[sunny ? `${request.orbit}|sun` : request.orbit];
      const asShipped = entry && same(request, entry.request);
      if (!asShipped) throw new ApiError("not_in_demo", KEEPING_NOT_IN_DEMO);
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The Gateway-orbit mission as shipped: the default settings only. */
    async gateway(request, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const entry = manifest.gateway;
      if (!entry || !same(request, entry.request)) throw new ApiError("not_in_demo", GATEWAY_NOT_IN_DEMO);
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The rocket equation needs no solver: the demo budgets in the page, as the engine does. */
    async budget(body) {
      try {
        return { schema: "orbitect.budget/1", title: "Mission budget", legs: body.legs, ...computeBudget(body) };
      } catch (error) {
        throw new ApiError("invalid_value", error.message);
      }
    },

    /** The arrival burn: only the shipped mission's. */
    async insertion(orbit, vInfinityKms) {
      manifest ??= await read("manifest.json");
      const entry = manifest.gateway;
      if (!entry || orbit !== entry.insertion.orbit || Number(vInfinityKms) !== entry.insertion.v_infinity_kms) {
        throw new ApiError("not_in_demo", INSERTION_NOT_IN_DEMO);
      }
      return entry.insertion.leg;
    },

    /** The shipped departure and disposal plan, for the reference halo. */
    async disposal(request, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const key = disposalDemoKey(request);
      const entry = key && (manifest.disposals ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", "This demo has the plan from the southern L2 halo with the keep-out zone, for 1,000 kg. Install Orbitect and run orbitect-web to plan others.");
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The escape's engine sized, for the default levels. */
    async sizing(levels, { onUpdate = () => {} } = {}) {
      manifest ??= await read("manifest.json");
      const entry = sizingDemoKey(levels) && (manifest.sizings ?? {}).escape;
      if (!entry) throw new ApiError("not_in_demo", "This demo has the sizing for 2,700, 3,300 and 4,000 m/s only. Install Orbitect and run orbitect-web to try others.");
      const result = await read(entry.file);
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The month of departure dates the demo ships. */
    async sweep() {
      manifest ??= await read("manifest.json");
      const entry = (manifest.sweeps ?? {})["escape--single"];
      if (!entry) throw new ApiError("not_in_demo", "This demo was made without the month of departure dates.");
      return read(entry.file);
    },

    /** A precomputed transfer between two orbits, read from the demo. */
    async design(request, { onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      const key = designDemoKey(request);
      const entry = key && (manifest.designs ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", DESIGN_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** A precomputed climb question, read from the demo. */
    async problem(request, { onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      const key = problemDemoKey(request);
      const entry = key && (manifest.problems ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", PROBLEM_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** A preset trip's closed forms, read from the demo. */
    async earth(trip, { signal } = {}) {
      manifest ??= await read("manifest.json");
      const key = earthDemoKey(trip);
      const entry = key && (manifest.earth ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", EARTH_NOT_IN_DEMO);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      return result;
    },

    /** A preset trip solved and checked, where the demo carries it. */
    async earthSolve(trip, { onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      const key = earthDemoKey(trip);
      const entry = key && (manifest.earth ?? {})[key];
      if (!entry || !entry.solved) throw new ApiError("not_in_demo", EARTH_SOLVE_NOT_IN_DEMO);
      const result = await read(entry.solved);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    /** The keys of the tubes this demo carries. */
    async tubesKeys() {
      manifest ??= await read("manifest.json");
      return Object.keys(manifest.tubes ?? {});
    },

    /**
     * The demo ships one region for each range of energy between two gateways; the
     * one for the range jacobi falls in stands in for it, marked exact: false.
     */
    async hill(jacobi, { signal } = {}) {
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const hill = manifest.hill;
      if (!hill) throw new ApiError("not_in_demo", HILL_NOT_IN_DEMO);
      const entry = hill.regimes[regimeOf(Number(jacobi), hill.gateways_nd)];
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      return result;
    },

    /** The orbits whose transfers this demo carries: [{ family, source, member }]. */
    async transfersOffered() {
      manifest ??= await read("manifest.json");
      return Object.values(manifest.transfers ?? {})
        .filter((entry) => entry.file)
        .map(({ family, source, member }) => ({ family, source, member }));
    },

    async member() {
      throw new ApiError("not_in_demo", MEMBER_NOT_IN_DEMO);
    },

    async transfers(request, { key, onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const entry = (manifest.transfers ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", TRANSFERS_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    async tubes(request, { key, onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const entry = (manifest.tubes ?? {})[key];
      if (!entry) throw new ApiError("not_in_demo", TUBES_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    async family(id, { source = "catalog", branch = [], onUpdate = () => {}, signal } = {}) {
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const entry =
        source === "catalog"
          ? (manifest.families ?? {})[id]
          : (manifest.computed ?? {})[computedKey(id, branch)];
      if (!entry) throw new ApiError("not_in_demo", FAMILY_NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },

    async solve(mission, { onUpdate = () => {}, signal } = {}) {
      options ??= await read("options.json");
      manifest ??= await read("manifest.json");
      if (signal && signal.aborted) throw abortError();
      const { defaults } = options;
      // The default mission made robust, where shipped: matched on every option.
      const sturdy = manifest.robust;
      if (
        mission.options?.robust &&
        sturdy &&
        mission.start === sturdy.start &&
        mission.destination === sturdy.destination &&
        same(mission.vehicle ?? {}, defaults.vehicle) &&
        same(mission.options, sturdy.options)
      ) {
        const result = await read(sturdy.file);
        if (signal && signal.aborted) throw abortError();
        onUpdate({ status: "done", progress: null, result });
        return result;
      }
      // The default mission solved again with the Moon's measured gravity, where shipped.
      const lumpy = manifest.moon_field ?? {};
      const degree = Number(mission.options?.moon_field_degree ?? 0);
      const asLumpy =
        degree > 0 &&
        degree === lumpy.degree &&
        mission.start === lumpy.start &&
        mission.destination === lumpy.destination &&
        same(mission.vehicle ?? {}, defaults.vehicle) &&
        same({ ...mission.options, moon_field_degree: 0 }, defaults.options);
      if (asLumpy) {
        const result = await read(lumpy.file);
        if (signal && signal.aborted) throw abortError();
        onUpdate({ status: "done", progress: null, result });
        return result;
      }
      const entry = manifest.solves[`${mission.start}|${mission.destination}`];
      const asSolved =
        same(mission.vehicle ?? {}, defaults.vehicle) && same(mission.options ?? {}, defaults.options);
      if (!entry || !asSolved) throw new ApiError("not_in_demo", NOT_IN_DEMO);
      if (entry.error) throw new ApiError(entry.error.code, entry.error.message, entry.error);
      const result = await read(entry.file);
      if (signal && signal.aborted) throw abortError();
      onUpdate({ status: "done", progress: null, result });
      return result;
    },
  };
}
