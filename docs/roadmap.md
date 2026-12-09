# Roadmap

Architecture, phases, gates and the topic map. Decisions and status live in the [project brief](brief.md). The name is a placeholder.

The work runs on two tracks at once. The engine phases below build the
dynamics, the solvers and the checks. The [front end track](#front-end-track)
builds the viewer on top of them, in its own sessions, and never waits for an
engine phase to finish.

## Principles

Every module follows nine rules:

- **One model, many solvers.** Dynamics are written once and shared by the propagator, every solver and every check, so a solver comparison is never secretly a model comparison.
- **Verify before you trust.** Every solution ships with a feasibility report and, for optimal control, an automatic Pontryagin report. Adjoint equations come from the code, never derived by hand.
- **Mass-agnostic first, mass-aware on demand.** Acceleration and delta-v for early trades; thrust, Isp and mass flow when the vehicle matters.
- **Cislunar first, not cislunar only.** Two-body, J2 and Lambert sit beside the CR3BP, so LEO and GEO work uses the same tools.
- **Benchmarks are the backlog.** A solver or feature earns its place by scoring on a shared problem set with published numbers.
- **Dynamics before the engine.** Three-body motion is unstable and sensitive, and the cheapest trajectories ride that. Each tool looks for the least thrust the dynamics allow and reports the trade between delta-v, flight time and kind of engine, with the low-energy baseline beside any direct answer.
- **Show what each rule costs.** Results are run with and without constraints such as a keepout zone, so the price of the rule is visible.
- **General before specific.** A capability is built for any start, destination, vehicle and constraint. A reference problem checks it; it does not shape it.
- **Test both ends.** Every engine and feature is tested on a direct, high-thrust case and on a long, very-low-delta-v case that rides the dynamics, each with and without the vehicle's mass.

## Architecture

Six layers, each using only the ones below it, with one verification layer that checks all of them.

![Architecture: six layers plus verification](images/architecture.png)

**The one interface that matters:** every dynamics model provides a numeric right-hand side, its Jacobian and a symbolic right-hand side. The propagator, every solver and the Pontryagin checker share one set of equations, and adjoints come from the Jacobian rather than by hand.

**Stack:** Python 3.12+, NumPy and SciPy for models and propagation; CasADi with IPOPT for optimization from Phase 2; JAX for automatic differentiation and neural features later; spiceypy for real ephemerides in Phase 5; heyoka for high-order Taylor integration if DOP853 is not enough.

**Package layout** (grows phase by phase):

```
src/orbitect/
  core/        systems, units, frames, time scales
  models/      cr3bp, two_body, j2, bcr4bp, ephemeris, thrust
  propagate/   integrators, events, stm
  orbits/      catalog, correct, continuation, manifolds, poincare
  optimize/    problem, transcriptions, nlp, global, learn
  verify/      propagation, feasibility, pontryagin, benchmarks
  apps/        trade, two_mode, disposal, coverage, discover; apps/web, documents and missions are the front end track's
tests/  docs/  examples/  benchmarks/
```

## Phase specs

Each phase lists what it builds and the gates that close it. Hours are estimates for focused work; roughly 695 in total. Viewer work is not in these phases; it is the [front end track](#front-end-track).

### Phase 0 · Foundations (~6 h, done)

Set the conventions everything else inherits.

- Repo, Apache-2.0 license, pyproject.toml, pytest, GitHub Actions CI, ruff and mypy.

- Docs site (Sphinx with MyST Markdown and Furo) with an API reference and worked examples.

- Conventions: nondimensional units inside, km, s and kg at the API edge; every state names its frame (rotating or inertial).

- [x] CI runs the test suite on every push

- [ ] Docs site builds and publishes

### Phase 1 · Core dynamics and validation (~25 h, done)

A trustworthy propagator and orbit library, validated against JPL's catalog.

- Models: CR3BP with analytic Jacobian; two-body; two-body plus J2.

- Propagation: DOP853 with tuned defaults, events, state transition matrix.

- Orbits: JPL catalog loader, symmetric differential corrector, Lagrange points, Jacobi constant, zero-velocity curves.

- Verification: reversibility, Jacobi drift, periodicity, monodromy stability index.

- Traditional orbits: Kepler propagation, element conversions, Lambert solver.

- [x] All 7 validation orbits reproduce JPL's Jacobi constant and stability index

- [x] Corrector recovers each symmetric orbit from 7-digit seeds in 2 to 3 iterations

- [x] Two-body and J2 models pass energy and angular-momentum checks

- [x] Lambert solver matches a published test case

### Phase 2 · Optimal control engine and its reference problem (~40 h, done)

One way to pose a problem, several ways to solve it, and a report that says whether to trust the answer.

- Problem spec: dynamics, controls bounded per axis or in magnitude, path constraints such as keepout spheres, boundary conditions, free final time and a free point of departure. One phase for now. Every choice is a named setting with a default.

- Costs, chosen by the user: Δv, per-axis L1, thrust energy, minimum time; mass-agnostic acceleration control.

- Solvers: burn-then-coast shooting and a burn scan to find starting guesses and cheap trajectories; Hermite–Simpson direct collocation on CasADi and IPOPT, with nodes packed into the burn arcs.

- Feasibility report: re-propagate the control, state errors, constraint margins.

- [x] Reference escape solved within 5% of 264.7 m/s with every constraint met

- [x] Re-propagated position error at or below 51 km on average

- [x] Corridor-closing case solved (reference: 283.7 m/s)

### Phase 3 · Pontryagin checks, pseudospectral methods and mass (~60 h, done)

Pseudospectral optimal control with costates, open and checkable, plus real propulsion.

- Costate estimates from solver multipliers (covector mapping); adjoint equations from the model's own Jacobian.

- Automatic Pontryagin report: Hamiltonian value and evolution, minimization condition, switching functions, complementarity, transversality, and the price of every limit in the problem.

- Transcriptions: Hermite–Simpson and Radau collocation, then Birkhoff on Lobatto points.

- Scaling to many nodes: Birkhoff for well-conditioned solves with thousands of points; multi-segment (hp) meshes with error-driven refinement that adds points where the solution needs them and places segment breaks at detected thrust switches.

- Indirect shooting with smoothing and homotopy (energy-optimal to fuel-optimal).

- Thrust and mass: impulsive, finite burn, bang-bang, throttled; thrust, Isp and mass flow; power-limited electric propulsion.

- [x] Three transcriptions agree on the reference escape to within 1%

- [x] Every Pontryagin check passes on the reference escape

- [x] Mass-changing escape solved

### Phase 4 · Orbit families and dynamical structures (~60 h, done)

The geometry of three-body space that cheap trajectories ride.

- Continuation: natural-parameter and pseudo-arclength; multiple shooting; a family atlas (halo to NRHO, DRO, Lyapunov, butterfly, resonant).

- Stability along families: Floquet multipliers and bifurcation points.

- Invariant manifolds of periodic orbits, Poincaré sections, heteroclinic connections.

- Zero-velocity surfaces and Hill regions in 3D.

- Offline samples of every Earth-Moon family in JPL's catalog, and a build job that checks them against the live catalog.

- [x] Southern L2 halo family continued into the NRHOs, matching JPL members along the way

- [x] The point where the butterfly family branches off the halo family located

- [x] A zero-Δv L1-to-L2 Lyapunov connection found on a Poincaré section

### Phase 5 · Higher-fidelity models (~75 h)

Carry designs from the CR3BP into the real Sun–Earth–Moon system.

- Bicircular restricted four-body problem (adds the Sun); full ephemeris n-body from JPL's DE440 via SPICE.

- Lunar gravity harmonics, solar radiation pressure, regularized integration for close approaches.

- Smooth building blocks for models: interpolation tables in one and two dimensions, and smooth versions of steps, signs and absolute values, each evaluated on numbers and on symbols alike. They carry the Earth's and the Moon's shadow for radiation pressure and solar-electric power here, and engine performance tables in Phase 6.

- Time scales: UTC, TT, TDB (done), and lunar time once NASA's Coordinated Lunar Time strategy (due by Dec 31, 2026) is public. It was not yet when the time scales were built.

- Model continuation from CR3BP to four-body to ephemeris by multiple shooting.

- Cross-validation against NASA's GMAT.

- [x] A 9:2 NRHO converged in the ephemeris model over a multi-year span: 759 days (118 revolutions, 2.08 years) on DE440, continuous to 4.3 mm, every perilune at least 1,090 km above the surface

- [x] Reference escape re-checked with the Sun: does the closed L2 corridor stay closed? No. The Sun changes the Jacobi constant by far more than the seal's margin; the CR3BP's sealed escape returns within three months for 4 of 24 Sun angles, and a sealed escape solved with the Sun returns after 56 days. See [higher-fidelity models](fidelity.md)

- [x] One propagation matches GMAT to within 1 km after 30 days: 2.1 m against GMAT R2026a as packaged by the third-party gmatpy, from the 9:2 NRHO's apolune through four lunar passes, with the ephemeris, constants and forces matched

### Phase 6 · Mission design applications (~105 h)

The tools people actually use, built on Phases 1 to 5.

- Trade calculator: departure, transfer options, insertion, station-keeping and disposal, in Δv and kg.

- Two-mode trajectory optimizer: chemical and electric thrust sharing one propellant and one power budget.

- Several phases in one problem. Each phase has its own model, vehicle, controls, cost and limits, and phases are joined by linkage conditions on state, mass and time. A coast between burns, a change of engine, a dropped stage, a flyby and a change of dynamics model are all phases. The transfer designer and the two-mode optimizer stand on this.

- Constants the solver chooses once for the whole flight: thrust level, engine power, exhaust velocity, propellant load or departure date, as real numbers or as whole ones (how many engines, how many revolutions). A trajectory solve becomes a vehicle sizing trade.

- Limits on a whole flight and at a point inside it: a propellant or energy budget, total time with the engine on, time spent inside a region, and conditions at an interior time such as passing a point or meeting another vehicle.

- Engines that only switch: on-or-off thrust, fixed throttle steps and the choice of which engine fires. The choice is relaxed to a smooth problem and rounded back (outer convexification with sum-up rounding), then flown and checked like any other answer.

- Automatic scaling of variables, constraints and cost, from their bounds and from derivatives at the starting guess, so a problem far from unit size, such as a low Earth orbit in Earth-Moon units, needs no hand tuning. Every scale factor stays a named setting.

- Departure and disposal planner: leaving the Earth-Moon system from any starting orbit at any thrust level. A disposal is judged by a long coast in the best model available and by the Sun-Earth Jacobi constant of the orbit it is left on: above the Sun-Earth gateway value the way back to the Earth is closed, as the Earth-Moon seal was meant to do and, with the Sun, does not. The Earth-Moon seal remains a check and an optional constraint.

- Station-keeping Monte Carlo using x-axis crossing control.

- End of life for Earth orbits, from low Earth and sun-synchronous orbits to geostationary: a controlled deorbit to a low perigee, a lowered perigee left to the atmosphere for a chosen lifetime, a graveyard orbit, and escape from the Earth-Moon system (direct, by a lunar flyby, or through a Sun-Earth gateway), side by side in delta-v, kg and years for a chemical and an electric engine. It needs a drag model: an exponential atmosphere first, a standard model behind the same interface later. Two analytic checks: a direct escape costs less than a deorbit to a 50 km perigee only above about 24,700 km altitude, and about 19,500 km when a lunar flyby supplies the escape; from a sun-synchronous orbit at 550 to 1,500 km escape costs about 2.9 to 3.1 km/s against 140 to 370 m/s for a deorbit. An escape is reported with its return: a minimum-energy escape stays near the Earth's orbit around the Sun and comes back to the Earth's neighbourhood within decades.

- Orbit-to-orbit transfer designer: from any orbit to any other, as a trade of delta-v and propellant against flight time and kind of engine. Low Earth orbit to geostationary; a transfer orbit to a lunar orbit; one libration-point orbit to another; a lunar orbit out of the Earth-Moon system. Each with a direct route and, where the dynamics offer one, a low-energy route.

- Transfers between cislunar orbit families: from any member of one family in the atlas to any member of another, such as a near-rectilinear halo orbit to a low lunar orbit, a halo to a butterfly, a distant retrograde orbit to a halo, or a cycler to a butterfly once Phase 8 finds cyclers. The search is over where to leave the first orbit, where to arrive on the second, and, where the mission allows, which members of the two families to use. It is seeded by the invariant manifolds of both orbits and their crossings on Poincaré sections, and by direct burns. It is refined by multiple shooting and collocation into local optima that pass both reports. It reports the most efficient path found for each flight time and each kind of engine, with the free or nearly free connections the dynamics offer beside the direct ones. Phase 7's global search widens it beyond local optima.

- Traditional: porkchop plots, Hohmann and bi-elliptic transfers, low-thrust spirals (Edelbaum, Q-law).

- Many-revolution low-thrust transfers: modified equinoctial elements with an angle as the independent variable, seeded by Edelbaum or Q-law guesses, so months-long continuous burns stay tractable.

- [x] Each app has a README, a worked example and a published notebook (six apps: transfers between circular orbits, transfers between orbits, sizing an engine, departures and disposals, flights in the real solar system, station-keeping and mission budgets; each has its README section, a worked example on its docs page and a notebook that the docs build publishes under notebooks/)

- [ ] End of life for a satellite in a dawn-dusk sun-synchronous orbit at 550 to 1,500 km: deorbit, drag-assisted decay and escape set side by side for a chemical and an electric engine, with the escape crossover altitude reproduced

- [ ] Trade calculator reproduces a published NRHO transfer and maintenance cost

- [x] Low Earth orbit to geostationary: the designer reproduces the Hohmann and bi-elliptic delta-v with instant burns and Edelbaum's delta-v with low thrust, and shows the three as one trade against time (from 200 km: Hohmann 3,932 m/s in 5.3 hours, bi-elliptic by way of 84,328 km 4,242 m/s in 35.4 hours, Edelbaum 4,710 m/s; the bi-elliptic transfer is flown through the propagator, not solved as an optimum, because for these two orbits it is not one)

- [x] One transfer between two libration-point orbits found both ways, direct and low-energy, with propellant and flight time for each (L1 to L2 Lyapunov at a Jacobi constant of 3.15: direct 300.0, 144.4 and 78.3 m/s in 4, 6 and 9 days, each a local optimum of the scan it starts from; free along the manifolds in about 28.2 days)

- [ ] A near-rectilinear halo orbit to a low lunar orbit, and a halo to a butterfly, each optimized over the departure and arrival points, both direct and low-energy, with and without the vehicle's mass, and set as one trade of propellant against flight time

- [x] One transfer solved as several phases, with a coast, two kinds of engine and a propellant budget shared between them, agreeing with the one-phase answer where the two overlap (the reference escape with the vehicle's mass and the keep-out sphere: one phase 102.89 kg; a burn, a coast and a burn on one engine 102.90 kg; a chemical burn, a coast and an electric engine on one 150 kg tank 99.48 kg, 96.14 chemical and 3.34 electric, both reports passing in every phase and the roomy tank priced at zero)

- [x] One sizing trade: the thrust level chosen by the solver for the least propellant within a flight-time limit, confirmed by solving at fixed thrust levels on either side (the reference escape with a constant-power engine, where the exhaust velocity sets the thrust: fixed levels of 2,700, 3,300 and 4,000 m/s give 105.65, 102.55 and 106.16 kg; the solver chooses 3,193 m/s for 102.35 kg, both reports passing; fixed solves 3% either side give 102.48 and 102.51 kg. Started cold, the free solve can climb to a dearer optimum, so the sizing app starts it warm from the best fixed answer)

### Phase 7 · Global search, robustness and learning (~105 h)

Find better answers than local solvers do, and test new ideas fairly.

- Benchmark suite with published scores: halo escape variants, classic transfers, low-thrust spirals, and textbook optimal control problems with published answers (Bryson-Denham, the Goddard rocket, the hypersensitive problem, Betts's low-thrust orbit transfer), so the engine is scored on the same problems as other packages.

- PSOPT as an optional outside cross-check on the benchmark problems, as GMAT is for propagation. Its Python interface takes the same symbolic dynamics the engine uses, so a difference between the two is a difference between solvers, never between models. It is never required. Left out for now: its Python interface is built from source with a C++ toolchain, and it is on no public package registry, so it is not in CI (see the [benchmarks page](benchmarks.md)).

- Global search: multi-start, monotonic basin hopping, evolutionary hybrids.

- More local methods: differential dynamic programming, sequential convex programming.

- Integrated residuals as a further transcription, sharing the problem, the costates and both reports with the others. It bounds the error in the dynamics over each interval instead of only at mesh points, and its interval boundaries can be unknowns, so a boundary lands on each thrust switch. That is a second try at free switch times, which collocation with movable mesh points did not deliver.

- A second nonlinear programming engine behind the same interface, one that limits the size of each step, so a solve that fails in IPOPT can be tried another way.

- An accuracy report beside the feasibility and Pontryagin reports: where on the trajectory the discretization error is largest, whether that stretch is smooth and needs a higher order or holds a switch and needs a split, and the mesh, the error and the time taken at every refinement pass.

- Robust design: uncertainty, missed-thrust events, high-order state transition tensors.

- Robust optimal control by scenarios: one thrust plan that has to work across a set of cases (thrust level, burn errors, a late start), with the worst case found and added until none breaks the plan. The user chooses what to minimize (the nominal cost, the average, the average with its spread, or the bad tail), and the answer comes with a certificate from flying every case through the propagator.

- Learning: neural-network warm starts, surrogate models for fast trades, reinforcement-learning guidance experiments.

- Learned trajectory finder: a model trained on the solver's own verified solutions that proposes candidate trajectories for a new start, destination and thrust level. Every candidate is then refined and checked by the optimizer, so learning speeds up the search without replacing verification.

- A custom solver: a research track, judged only by the benchmark board.

- [ ] A global search on the reference escape finds a lower Δv than the local answer, or shows there is none nearby

- [ ] Neural warm starts cut solve time across a family of problems, measured on the benchmark

- [ ] Every textbook benchmark problem solved to its published answer, with both reports passed

- [ ] One robust transfer that still arrives across a stated spread of thrust and burn errors, set beside the nominal answer so the price of robustness is visible

### Phase 8 · Mission-driven orbit discovery (~80 h)

Describe what a mission needs and get orbits and trajectories that fit it, including ones no catalog lists. It stands on Phases 4 to 7 and is not started before them.

- Mission spec: a mission stated as needs, not as a start and a destination. Which bodies, regions or orbits to pass, how close and how slowly, how often the pattern repeats, what each visiting vehicle can spend, the limits to respect and what to minimize. Every entry is a named setting with a default.

- Plain-language front door: a language model may draft the spec from a description. The draft is shown back for approval before any search runs. The model is optional and swappable, and it only writes the spec; the dynamics, the search and every check belong to the engine.

- A searchable index over the Phase 4 family atlas and JPL's catalog: each member's period, energy, stability and closest passes of the Earth and the Moon, computed here from the orbits those phases already provide, so the search can ask for orbits by what they do.

- Candidates, cheapest source first. Members of the family atlas and JPL's catalog that already meet the need. Periodic orbits found fresh by grid search and correction, including resonant, asymmetric and many-revolution ones, and the families that branch from them. Chains built from pieces (arcs of periodic orbits, manifold arcs, lunar flybys) joined by graph search and then smoothed by the optimizer.

- Wider search: global and quality-diversity search, which returns a spread of different good answers instead of one, and a generative model trained on verified solutions that proposes seeds where the grids did not reach.

- One pipeline for every candidate, whatever proposed it: corrected until it closes, optimized, carried into the four-body and ephemeris models, priced for upkeep, and put through the feasibility and Pontryagin reports. A candidate that fails a step is dropped and the reason is kept.

- A trade for the whole mission, not for one transfer. For a repeating transport orbit that means the delta-v each visiting vehicle spends to join and to leave, the timing and relative speed of each meeting, the cycle time and the yearly upkeep, set beside direct transfers of the same cargo over the same number of trips.

- Worked case beside the cycler, an orbital data center: a mission that asks for steady sunlight, a cold sky for its radiators (the Earth's heat in view), little time in the radiation belts, a stated light time and link margin to the ground, low upkeep and a cheap disposal. The candidates span low Earth, geostationary and cislunar orbits (dawn-dusk sun-synchronous, geostationary, distant retrograde, Earth-Moon L4 and L5, near-rectilinear halo, Sun-Earth L1 and L2), each with its delivery, upkeep and disposal cost. The spec gains those needs as named settings: fraction of time in sunlight, the Earth's share of the radiators' view, time inside the belts, light time and link loss.

- Novelty check: each candidate is compared with the atlas and the catalog by energy, period, stability and shape. The report names the known family it belongs to, or says that none of the sources checked lists it. It never claims more than that.

- [ ] With the catalog hidden, the search recovers known orbits from a description alone: a near-rectilinear halo orbit from a lunar-station description and a published Earth-Moon cycler from a transport description

- [ ] Earth-Moon cycler: a repeating orbit that passes low over the Earth and close to the Moon or a lunar orbit family, held in the ephemeris model for at least ten cycles, with joining and leaving delta-v, meeting windows and yearly upkeep reported

- [ ] The cycler set beside direct transfers as propellant over ten trips, counting the mass that stays on the cycler, with a plain statement of whether it wins and for what payload

- [ ] One candidate that neither the catalog nor the atlas lists, periodic to the corrector's tolerance, with its stability reported

- [ ] One mission answered both ways, with a fast, high-energy orbit and a slow, low-energy one, each with and without the vehicles' mass

- [ ] The orbital data center answered: ranked candidates from low Earth orbit to the Sun-Earth libration points, each with sunlight fraction, radiator view, belt time, light time, delivery, upkeep and disposal cost, with a plain statement of which wins for a latency-bound workload and which for a bulk one

- [ ] One Python call takes a mission spec and returns ranked, verified candidates with the trade table, ready for the front end

### Phase 9 · Navigation and space domain awareness (~75 h)

Know where things are, and how well.

- Orbit determination: batch least squares, extended and unscented Kalman filters, covariance propagation.

- Parameter estimation with the optimizer's own transcriptions: fit a model's constants (thrust level, radiation-pressure coefficient, the size of a maneuver) to sampled measurements, with covariance, standard errors and confidence bounds on each estimate.

- Tracking coverage and custody tool: sensors, visibility, uncertainty growth between sightings.

- Access and choke-point maps: for a given energy, the regions of cislunar space that can be reached without adding any, the gateways at the libration points that connect them, the orbits that sit at or watch each gateway, and the cost and time to move between regions. Built on the zero-velocity surfaces, the family atlas and the manifolds; the basis for studies of which places in cislunar space matter most.

- Lunar navigation coverage and DOP; horizon-based optical navigation.


- [ ] Reproduces the published Artemis I ground-network coverage gap

- [ ] A filter converges on a simulated NRHO tracking pass

### Phase 10 · Product and v1.0 (~65 h)

Make it usable by people who will never read the code.

- A stable Python API, versioned docs.

- A method chooser: the tool picks the transcription, the mesh and the solver from the problem's features and says why, so nobody has to know the methods to get a good answer. Every choice stays a named setting.

- Export of any result table to CSV and LaTeX, for reports and papers.

- Papers and talks drawn from Phases 3, 4, 7 and 8.

- [ ] v1.0 published on PyPI

- [ ] Paper draft: the reference escape solved and verified with open tools

- [ ] At least one peer-reviewed paper submitted

## Front end track

The viewer is built in its own sessions, in parallel with the engine phases. It
owns `src/orbitect/apps/web`, the JSON documents in `src/orbitect/apps/documents.py`,
the browser tests and `src/orbitect/apps/missions.py`, the adapter that turns a
person's choices into engine calls. Engine sessions do not edit those. The
mission design apps of Phase 6 are the engine's. The split works because the
engine keeps a contract.

**What the engine provides, in every phase:**

- Every capability is a plain Python call that returns a result object. Nothing
  is reachable only from a script, a test or a plot.
- Result objects hold arrays in nondimensional units with the frame named, and
  give the same data in km, m/s, days and kg through named properties and a
  `rows()` or `summary()` method whose keys end in their unit.
- Every check comes with a plain pass or fail and a one-line label.
- Every choice is a named setting with a default, listed in the docs.
- Long computations can be time-limited and report progress.
- Each engine phase's docs page ends with a "For the front end" section: the
  calls to make, what they return and how long they take.
- Each call in those sections gets a row in the viewer's coverage table when it
  is added, marked with the stage that will show it.

**Everything the engine can do, the viewer can show.** The [viewer page](viewer.md)
keeps a coverage table: one row for each call in the engine's "For the front end"
sections, with the view that shows it, the stage that will, or the reason it
stays out. A test compares the table with those sections and fails when a call
has no row, so an engine feature cannot land without a place in the viewer. The
table is the one file both tracks edit: the engine adds the row, the front end
fills in the view.

**Stages.** Each needs only the engine phase named, and can start as soon as that
phase's objects exist.

| Stage | Needs | What it builds |
| --- | --- | --- |
| F1 (done) | Phases 2, 3 | A 3D Earth-Moon view: pick a start orbit and a destination, watch the trajectory appear, and read delta-v in m/s, propellant in kg, time in days and a pass or fail badge, with the feasibility and Pontryagin reports and the price of each limit. Live solves locally, and a static demo with precomputed answers |
| F2 | Phases 2, 3 | The trade view: delta-v and propellant against flight time for every kind of answer (direct, instant burns, low-energy), with and without each constraint, side by side. More destinations, single-engine and mass-carrying vehicles, an electric engine at constant power, instant burns, and a choice of what to minimize. The burn scan and the aimed departures with their trade curves. Under advanced settings, the transcription used and an indirect cross-check |
| F3 | Phase 4 | An orbit browser: every family as a ribbon of orbits to slide along, colored by stability, with the keepout sphere shown and branch points marked. Manifold tubes, Poincaré sections with their intersections, free transfers between orbits, zero-velocity surfaces in 3D that open and close with the Jacobi constant, with the libration points and gateways named. For each orbit, its stability in plain words, where a push works best, and its own checks. Any family from JPL's catalog, and families computed from the model |
| F4 | Phase 5 | A model switch (CR3BP, with the Sun, full ephemeris) and dates on the time axis |
| F5 | Phase 6 | The mission design apps as pages: trade calculator, transfer designer (pick any two orbits from the atlas and see the cheapest path for each flight time), disposal planner, station-keeping budgets. An Earth-centered view for low Earth and geostationary orbits, with the two-body tools the engine has had since Phase 1: orbital elements, Kepler propagation and Lambert transfers |
| F6 | Phase 8 | Orbit discovery: describe a mission in plain words, review the spec the tool drew from it, and browse a ranked gallery of candidate orbits in the rotating and inertial frames, with every meeting marked, the whole-mission trade table and a pass or fail on each check |
| F7 | Phase 9 | Tracking coverage and navigation uncertainty drawn on the trajectory. Access maps: reachable regions, gateways and the orbits that hold them, in 3D |
| F8 | Phase 10 | A hosted solver, so the public viewer runs live solves with any settings instead of showing precomputed answers; the polished web app for v1.0 |

- [x] F1: the reference escape solved and checked in the browser
- [x] F2: the escape from the reference halo as one chart of delta-v and propellant against flight time, with the direct, instant-burn and low-energy answers side by side, each with and without the keepout sphere and each with a pass or fail
- [x] F3: slide along the halo family into the NRHOs and see the butterfly branch leave it
- [ ] Coverage: every call in the engine's "For the front end" sections has a row in the viewer's coverage table, checked by a test, and no row for a finished stage says "planned"
- [ ] F6: a mission typed into the viewer returns ranked, verified candidates

## The low-energy thread

Finding the least-thrust trajectories the dynamics allow runs through every phase. What each one adds:

| Phase | What it adds |
| --- | --- |
| 2 (done) | The burn scan: flies small burns through the propagator and finds routes of a different kind, such as a 0.5 m/s disposal that takes 94 days. It gives the baseline every optimized answer is compared with. |
| 3 (done) | The price of every constraint, which says what a keepout zone or a time limit costs; instant burns, the floor for a direct exit; and the vehicle's mass, so a low-energy route can be stated in kilograms: 0.5 m/s is 0.17 kg of a 1,000 kg vehicle. The scan's burns can also be shrunk one at a time through the propagator, which turns its single number into a curve of delta-v against flight time. Optimizing the long, sensitive flights it finds is not solved here; see the open problem below. |
| 4 (done) | Invariant manifolds of the departure orbit: the directions along which a small push grows, computed instead of scanned and searched (done: the best burn on the reference halo is at perilune along the velocity, and aimed burns are four to seven times smaller than scanned ones). Which starting orbits a keepout sphere allows (done: small L2 Lyapunov orbits can be left for millimetres per second with the sphere in force). Multiple shooting with nodes placed by how much each arc grows a change (done: both long seeds refined to local optima with instant burns, 5 m/s to 3.23 and 50 m/s to 13.3). Heteroclinic connections: transfers that cost nothing (done). Zero-velocity surfaces: which ways out are open at a given energy (done). |
| 5 | The Sun. Low-energy routes of the weak-stability kind exist only with a fourth body, and a low-energy answer found in the CR3BP has to survive in the real system. So far: it does not survive as aimed. The Sun moves a vehicle on the halo thousands of times farther than a millimetre-per-second burn does, and the Sun's angle at departure decides whether an unpowered vehicle leaves in 58 days or not in 400. The route has to be designed from the halo's counterpart with the Sun. |
| 6 | The trade tools: delta-v against flight time and kind of engine, for any start and destination. |
| 7 | Global search for the best of all local optima; methods with step limits (sequential convex programming, differential dynamic programming) for very sensitive flights; and robustness, because a trajectory that relies on sensitivity needs navigation to match. |
| 8 | The orbit itself becomes an unknown. Instead of the cheapest route between two given orbits, the search looks for a repeating or connecting orbit that carries the mission on the dynamics alone, so propellant goes only to the small visiting vehicles and the orbit's upkeep. |

## Open problems

Known gaps that are parked, each with the phases that may close it. They are revisited as those phases land, not scheduled on their own.

### Refining long, low-energy seeds

The burn scan finds disposals from the L2 halo for as little as 0.5 m/s by flying months of unpowered three-body motion. Handed one of these as a starting guess, the collocation solver runs out of iterations without settling. The scanned trajectory stays valid and flyable; what was missing is its locally optimal version.

**Closed in Phase 4 for burns that act in an instant.** The test was that one of two seeds be refined to a local optimum that passes the feasibility report. Multiple shooting does it for both:

| Seed | Refined | Check |
| --- | --- | --- |
| 5 m/s, 56 days | One burn of 3.23 m/s at perilune, 55.8 days | Local optimum; flown in one piece it ends 0.4 m from the solver's end point |
| 50 m/s, 42 days, one close lunar pass | One burn of 13.3 m/s at perilune, 42.5 days | Local optimum; passes the feasibility report |

What it took, each part added because the simpler version failed:

- Arcs flown by the propagator, with nodes placed so that no arc multiplies a change more than a set factor. The whole 56-day flight multiplies one by 200,000; its arcs by a few thousand at most.
- A step limit. This confirms the leading explanation: the cost is lowered inside a box around the current trajectory, and the box moves. Without it the optimizer follows the seed for some seventy iterations, takes one long step and never returns.
- A first solve that makes the seed's arcs join, since a scan's hour-long burn and an instant one do not land in the same place.
- The primer vector's test at every idle node. A burn carried as a size and a direction keeps the direction it was given while its size is zero, and a wrong one hides a cheaper answer.
- A look between the points where path constraints are imposed, with points added where the path had cut in.

What is still open:

- **An engine of limited thrust on these flights.** With a thrust held over each arc, with or without the vehicle's mass, the solver joins the seed and lowers its cost, and every answer flies: 5 m/s becomes 3.90 m/s, and the same with the mass (1.3 kg of 1,000 kg). It had not reached a local optimum in ten minutes. A burn at perilune is a few arcs of minutes at full thrust beside arcs of weeks, and the optimizer makes slow work of the mix.
- **From the instant-burn optimum to the engine.** Turning each instant burn into a short arc of thrust and solving from there fails on the 56-day flight: the arcs of that guess could not be made to join, in a box of any size.
- **The better flights of a different shape.** Refinement is local. It turns the 56-day seed into the best 56-day flight, not into the 0.014 m/s flight that leaves revolutions later; the scan's trade and the departure map find those. Choosing among them is the global search of Phase 7.
- **Costates (closed in Phase 7).** A shooting solution now carries costates and prices, read from the multipliers of the conditions that make its arcs join, and the Pontryagin report runs on it. They are as accurate as the answer's own first-order measure, a part in a thousand, so the report's costate tolerances are loosened to match on long flights.

Earlier findings, kept for the record:

- The seed is not at fault. The 5 m/s seed satisfies collocation's discretized equations to 1e-10 before the first iteration, and the solver walks away from it.
- Sensitivity alone does not explain collocation's failure. The 50 m/s seed has a growth factor near 800 and also fails, from a warm and a cold start.
- Radau and Birkhoff transcriptions fail on the 5 m/s seed as Hermite-Simpson does, and so does collocation with instant burns.
- Shrinking one burn through the propagator works (a scan's `refine` and `trade`), and aiming by the unstable manifold works better: 0.014 m/s within 120 days and 0.0007 m/s within 150, each confirmed by flight.
- SciPy's general optimizers do not do in IPOPT's place: one lets the gaps between arcs grow, the other diverges.

Candidates for what is still open:

| Candidate | Phase | Why it might help |
| --- | --- | --- |
| Free node times, so a burn's start and end can move apart from the rest of the flight | 5 | Model continuation needs multiple shooting again; the held-thrust burn is now pinned to fractions of the flight |
| Indirect shooting with homotopy, started from the instant-burn optimum | any | It carries the costates the shooting solution lacks |
| Sequential convex programming, differential dynamic programming | 7 | Built around the step limit that made the difference here |

### Taking the keep-out zone away from an instant-burn escape

The direct escape from the 9:2 NRHO with one engine whose burns act in an instant solves in about 20 s with the 62,112 km keep-out zone: 163.6 m/s, started from the thrusting answer. Posed again without the zone and started from that optimum, `solve` does not settle. It runs to its time limit, and the cost it holds when stopped is far above where it started.

What was tried, each from the answer with the zone, with 150 to 200 s allowed:

| Attempt | Where it stood when stopped |
| --- | --- |
| No zone, 30 Radau intervals (the viewer's settings) | 2,573 m/s, still moving |
| No zone, the default mesh and method | 308 m/s in four or more burns, still moving |
| Zone shrunk to 30,000 km | 675 m/s, still moving |
| Zone shrunk to 100 km above the lunar surface | 4,517 m/s, still moving |
| No zone, stopped after 150 iterations | Burns of 0.03 m/s at every node and a path that does not yet obey the dynamics |

The last row shows what happens: with the zone gone, the optimizer shrinks every burn first and then has to find a flight that leaves on almost nothing, through close lunar passes where a small change moves the end point a long way. That is the problem of the section above, met from the other side. A burn scan of the same problem (1 to 50 m/s, eight points around the orbit) found no escape inside 120 days to start from instead.

What stands in today: the viewer shrinks the zone in one step and, if the solve without it does not settle, shows a stepped answer that stays clear of its smaller zone, and says so. `solve` keeps to `max_seconds` throughout, so nothing hangs.

Candidates: multiple shooting with its step limit (`solve_shooting`), which is what settled the long seeds above; a start from the departure map's aimed burns where the flight time allows one; and a warm start from the answer with the zone. That last one has been measured on 44 Radau intervals: IPOPT, started warm from the zone's answer, settles at 149.2 m/s in 10 s. The second nonlinear programming engine of Phase 7, a trust-region method, was tried from the same start and was at 152.4 m/s and still moving after two minutes, so it is not a candidate.

### The slow-test watchdog on Python 3.12

The test suite prints where a test is once it has run five minutes. On CPython 3.12 printing that report crashes the interpreter: a second thread reads the running thread's frames while they change. Twice a slow docs test on a busy Linux runner ended a whole test job with a segmentation fault (exit code 139) after every other test had passed. It is not CasADi or any compiled extension of ours: a script that only propagates an orbit crashes the same way, 20 times in 30 single reports on 3.12.3 and never in 30 on 3.13, and the failed jobs ran 3.12.16.

The watchdog is therefore off on 3.12 and on from 3.13 (`tests/conftest.py`). What remains: on 3.12 a test that hangs shows only as the job's 90-minute limit, without the name of the test, and the docs examples for the guide take three minutes on a fast machine, close enough to the watchdog's five that a slow runner passes it.

### Sizing an engine on the reference escape

Resolved, with a pitfall kept on record. For the reference vehicle with an engine of fixed power (1 mm/s^2 at 3,000 m/s, so thrust falls as exhaust velocity rises) and 45 days allowed, solving at fixed exhaust velocities gives 105.7 kg at 2,700 m/s, 102.6 at 3,300 and 106.2 at 4,000. A free solve started cold from the 3,300 m/s answer climbed out of that valley: on the same mesh, from a point that passes the free problem's feasibility report, the interior-point solver started with zero multipliers and a large barrier left it and converged at 107.6 kg on the top of its bracket (a cold run of the same kind, at 107.35 kg on its bracket's top, passes both reports). Started warm, with the fixed solve's multipliers, it descends to 3,193 m/s and 102.35 kg in three seconds. The sizing app (`size_constant`, on the bigger problems page) therefore starts every solve after the first levels warm on the earlier answer's mesh, brackets the free solve between the best level's neighbors, narrows the bracket if the free answer spends more than the best level, and confirms the choice with fixed solves 3% either side: 102.48 and 102.51 kg. The pitfall stands for any free solve: a converged answer that passes both reports can still be a worse valley than its own starting point, so compare it with where it started.

## Advanced topics map

Each topic lands in the first phase that has the tools it depends on. Manifolds, for example, wait for Phase 4 because they need the corrector, the STM and continuation.

| Topic                                       | What it is                                                                                      | Phase | Why it matters here                                                             |
|---------------------------------------------|-------------------------------------------------------------------------------------------------|-------|---------------------------------------------------------------------------------|
| Zero-velocity surfaces and Hill regions     | Energy boundaries a coasting spacecraft cannot cross                                            | 1, 4  | The physics behind closing the L2 corridor behind a departing spacecraft                             |
| Lambert's problem and porkchop plots        | Two-point transfers in two-body dynamics                                                        | 1, 6  | The baseline tool for traditional orbits                                        |
| Direct collocation                          | Turning a trajectory into one large nonlinear program                                           | 2     | The engine inside most modern trajectory optimizers                             |
| Pseudospectral and Birkhoff methods         | Polynomial transcriptions with built-in costate estimates                                       | 3     | An open pseudospectral optimal control solver                                                   |
| Pontryagin's principle and covector mapping | Optimality conditions, and how solver multipliers become costates                               | 3     | Automatic evidence that an answer is extremal                                   |
| Primer vector theory                        | Lawden's conditions for when and where impulsive burns are optimal                              | 3     | Says when to add, move or drop a burn                                           |
| Indirect methods with homotopy              | Solving the Pontryagin boundary-value problem, easing from smooth to bang-bang                  | 3     | Exact burn-coast structure; a cross-check on direct answers                     |
| Multi-phase problems and linkages           | A flight split into legs with their own models and engines, joined by continuity conditions     | 6     | Coasts, engine changes, dropped stages and flybys in one solve                  |
| Outer convexification and sum-up rounding   | Relaxing an on-or-off or either-or choice to a smooth problem, then rounding it back            | 6     | Engines that cannot throttle, and which of two engines fires                    |
| Integrated residual methods                 | Bounding the error in the dynamics over each interval instead of at points                      | 7     | Feasibility between mesh points, and switch times as unknowns                   |
| Floquet theory and bifurcations             | Stability of periodic orbits and where families branch                                          | 4     | NRHOs and butterflies branch off the halo family                                |
| Continuation methods                        | Marching a solution along a parameter such as energy or thrust                                  | 4     | Builds orbit families and rescues hard solves                                   |
| Invariant manifolds                         | Tubes of trajectories flowing toward or away from an unstable orbit                             | 4     | Near-free transfers; transit through the L2 corridor happens inside these tubes |
| Poincaré maps and heteroclinic connections  | Sections that turn flows into points; where manifolds intersect                                 | 4     | Finds zero-Δv transfers between orbits                                          |
| Resonant orbits and lunar flybys            | Orbits commensurate with the Moon; gravity assists                                              | 4, 6  | Cheap energy changes and orbit tours                                            |
| Quasi-periodic orbits and invariant tori    | Lissajous and quasi-halo motion on tori                                                         | 4, 5  | What periodic orbits become in real dynamics                                    |
| Ballistic lunar transfers                   | Months-long transfers looping through Sun–Earth space                                           | 5, 6  | CAPSTONE-style arrivals for tens of m/s                                         |
| Model continuation to ephemeris             | Carrying CR3BP solutions into real dynamics                                                     | 5     | Turns CR3BP results into flight-grade ones                               |
| Regularization                              | Coordinate changes (Levi-Civita, Kustaanheimo–Stiefel) that remove close-approach singularities | 5     | Accurate low perilune passes and flybys                                         |
| Station-keeping control                     | x-axis crossing control and Floquet-mode targeting                                              | 6     | Real yearly costs of staying in an orbit                                        |
| Low-thrust guidance laws                    | Edelbaum, Q-law and Lyapunov control                                                            | 6     | Fast guesses for spirals and the two-mode optimizer                             |
| Differential dynamic programming            | Second-order sweeps along the trajectory                                                        | 7     | Long, many-revolution low-thrust problems                                       |
| Sequential convex programming               | Repeated convex subproblems inside trust regions                                                | 7     | Fast and reliable; a path to onboard guidance                                   |
| Robust and stochastic optimization          | Designing for navigation errors and missed thrust                                               | 7     | Electric-propulsion missions lose thrust in flight                              |
| High-order state transition tensors         | Taylor expansions of the flow beyond the STM                                                    | 7, 9  | Nonlinear uncertainty propagation                                               |
| Lagrangian coherent structures              | Ridges of maximum stretching (FTLE fields)                                                      | 7     | Transport barriers where manifolds blur in full ephemeris                       |
| Scientific machine learning                 | Neural warm starts, surrogates, RL guidance, neural ODEs                                        | 7     | Speed, plus a research angle                                                    |
| Koopman operator methods                    | Linear representations of nonlinear flows                                                       | 7+    | A research frontier for prediction and control                                  |
| Cycler orbits                               | Repeating orbits that pass two bodies again and again                                           | 4, 8  | A standing transport between Earth and Moon that small vehicles join and leave  |
| Periodic orbit search                       | Grids of starting states, each corrected until it closes, without assuming symmetry             | 8     | How orbits are found fresh instead of looked up                                 |
| Motion primitives and graph search          | Short reusable arcs of orbits and manifolds, chained into a route                               | 8     | Builds a trajectory from pieces no single family contains                       |
| Quality-diversity search                    | Search that keeps the best answer of each kind, not one overall winner                          | 8     | A gallery of different options to trade, instead of one optimum                 |
| Generative trajectory models                | Diffusion and similar models trained on solved trajectories                                     | 7, 8  | Seeds in places grids and catalogs do not reach, always re-verified             |
