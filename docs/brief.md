# Project brief

The source of truth for what this project is, the decisions behind it and where it stands. Architecture and phase details are in the [roadmap](roadmap.md). As of Dec 1, 2026.

## Mission

An open-source, user-friendly toolkit for designing, optimizing and verifying spacecraft trajectories and missions anywhere inside the Moon's orbit: LEO, GEO and cislunar space, with three-body dynamics at the core. It covers every kind of propulsion and spacecraft, with delta-v-only and full mass budgets, and adds mission analysis and design tools on top.

## Who it's for

- **Mission designers at small companies** who can't afford STK or FreeFlyer and need fast, trustworthy trades in kg and days.
- **People who aren't astrodynamicists:** program managers, students and engineers from other fields who need an answer they can trust without learning the theory first.
- **Students and researchers** who want an open, checkable three-body tool.

## Guiding principles

- **Usable by non-specialists.** Pick where you start and where you want to go; get delta-v in m/s, propellant in kg and time in days. Sensible defaults everywhere, plain-language labels, advanced settings hidden until wanted.
- **Clean, visual interface.** An uncluttered interactive 3D Earth-Moon view with a simple results panel. The front end grows alongside the engine from Phase 2, not left to the end.
- **A general tool.** No one mission defines it. It designs and compares trajectories from any orbit to any orbit or region: low Earth orbit to geostationary, one lunar or libration-point orbit to another, or out of the Earth-Moon system altogether. Reference problems with published answers are there to check the engine. They are starting points, not the product.
- **The answer is a trade.** A mission may want the least propellant and accept months of flight, or need to arrive fast, or have to respect a limit such as a keepout zone that changes the route or raises the cost. The tool lays those choices side by side: delta-v and propellant against flight time, kind of engine and each constraint, with the pros and cons of each.
- **Use the dynamics before the engine.** Three-body motion is unstable and sensitive: near a libration-point orbit a small push at the right moment grows on its own. The cheapest trajectories ride that and pay in flight time and navigation precision instead of propellant. So every design question is asked for the least thrust the dynamics allow, and answered as a trade between delta-v, flight time and kind of engine. A direct, high-thrust answer is never presented as the minimum without the low-energy baseline beside it.
- **Show what each rule costs.** A constraint such as a keepout zone can shut the cheap routes entirely. Results are run and shown with and without it, so its price is visible.
- **Answers you can trust.** Every result says whether it passed its checks (feasibility, propagation, optimality) in plain words, with the details one click away.
- **Own engine, GMAT as a cross-check.** Propagation and models are built here; NASA's GMAT is an optional flight-proven engine and side-by-side comparison, so differences point to bugs.
- **The gap to fill.** STK/Astrogator is powerful but expensive; GMAT is free and flight-proven but hard to use and has no optimality checks.

## Reference problem: leaving a lunar halo orbit

The optimal control engine is proven when open solvers reproduce the reference answer to one problem: a minimum-propellant departure from a southern L2 halo orbit (Gateway-like) out through the L2 corridor.

- **Start:** southern L2 halo, JPL catalog state x0 = 1.0175, z0 = -0.1788, vy0 = -0.0932 (nondimensional), period 6.4328 days, Jacobi constant 3.0512. This state is the orbit's apolune, and the trajectory starts there. It may coast before burning, but only for 1.3 days: after that the halo itself enters the keepout sphere.
- **Vehicle:** 1 N on 1,000 kg (a_max = 0.001 m/s^2), mass-agnostic acceleration control, bounded on each rotating-frame axis.
- **Cost:** per-axis control effort, the integral of |ux| + |uy| + |uz|. This is what was minimized. The delta-v quoted below is the Euclidean one, the integral of the acceleration's magnitude, evaluated on that solution afterward.
- **Constraints:** 62,112 km lunar keepout sphere for the whole flight; final distance from the barycenter at least 1.5e6 km; free final time.
- **Reference values, the escape:** minimized cost 0.3317 nondimensional (337.5 m/s); delta-v 264.7 m/s (one burn at the start, about 44 days out).
- **Reference values, the sealed escape:** closing the corridor with a final Jacobi constraint: minimized cost 0.3509; delta-v 283.7 m/s. The closing burn is cheaper the later it happens, so this case needs a flight-time window; 45 to 51 days selects the solution that burns near day 47.
- **Other cases:** a two-body escape-velocity endpoint, about 780 m/s. Not re-solved yet.
- **Known issues:** the published hand-derived adjoint equations contain errors. Never copy them; adjoints come from the model's Jacobian in code.

## Stages (about 695 hours)

0. **Foundations (~6 h, done):** repo, CI, docs site, unit and frame conventions.
1. **Core dynamics and validation (~25 h, done):** CR3BP, two-body, J2, propagator with STM, JPL catalog, differential corrector, Lambert.
2. **Optimal control engine (~40 h, done):** problem spec, shooting, burn scan, direct collocation on CasADi/IPOPT, feasibility reports, reference escape re-solved within 5 percent; first visual front end.
3. **Pontryagin checks and pseudospectral (~60 h, done):** costates from multipliers, automatic Pontryagin report, Radau and Birkhoff transcriptions, indirect shooting with homotopy, thrust and mass.
4. **Orbit families and structures (~60 h):** continuation, bifurcations, invariant manifolds, Poincaré maps, heteroclinic connections, Hill regions.
5. **Higher fidelity (~75 h):** bicircular four-body, SPICE ephemeris n-body, lunar gravity, SRP with eclipses, smooth tables and switches for models, time scales including lunar time, GMAT cross-check.
6. **Mission design apps (~105 h):** trade calculator, two-mode optimizer, disposal planner, station-keeping Monte Carlo, porkchops and low-thrust spirals; problems in several phases, constants the solver chooses, budgets and interior conditions, engines that only switch, automatic scaling.
7. **Global search, robustness, learning (~105 h):** benchmark suite with textbook problems, basin hopping, DDP, SCP, integrated residuals, a second nonlinear programming engine, an accuracy report, robust design by scenarios, neural warm starts, a custom solver.
8. **Mission-driven orbit discovery (~80 h):** a mission described by what it needs, a search for orbits and trajectories that fit it (catalog and atlas, fresh periodic orbits, chains of pieces, global and learned search), every candidate verified, a whole-mission trade; an Earth-Moon cycler as the worked case.
9. **Navigation and awareness (~75 h):** orbit determination, parameter estimation, filters, tracking coverage, lunar DOP, optical navigation.
10. **Product and v1.0 (~65 h):** polished web app, a method chooser, stable API, PyPI release, papers.

## Features

- Starting orbits: named presets with plain-language descriptions (Gateway's NRHO, a distant retrograde orbit, halos and more), plus any orbit from JPL's Three-Body Periodic Orbits catalog.
- Dynamics: CR3BP, two-body, J2, bicircular four-body, full ephemeris n-body, lunar harmonics, SRP.
- Verification on everything: reversibility, Jacobi drift, periodicity, feasibility re-propagation, automatic Pontryagin checks, mesh convergence, benchmarks.
- Thrust: impulsive, finite burn, bang-bang, throttled, electric with power limits; delta-v mass-agnostic and mass-changing.
- Transfers from any orbit to any orbit, each as a trade of delta-v and propellant against time and engine: low Earth orbit to geostationary, transfer orbits to lunar orbit, between libration-point orbits, and departures from the Earth-Moon system. Direct and low-energy routes for each.
- Problems: one phase or several joined by linkage conditions, constants the solver chooses (thrust level, power, departure date), budgets over a whole flight, conditions at an interior time, and engines that only switch on and off.
- Solvers: burn scan, shooting, collocation, pseudospectral, Birkhoff, integrated residuals, indirect, global search, DDP, SCP, robust design by scenarios, neural warm starts, a learned trajectory finder, a custom solver.
- Orbit discovery: describe what a mission needs (what to pass, how close, how often, what each vehicle can spend) and get ranked, verified orbits and trajectories that fit, including ones no catalog lists, such as an Earth-Moon cycler that vehicles join near the Earth and leave near the Moon.
- Advanced n-body: manifolds, Poincaré maps, resonant orbits and flybys, quasi-periodic tori, ballistic lunar transfers, regularization, Lagrangian coherent structures.

## Decisions

- Solve the reference problem with open-source solvers so everything is public and independently checkable.
- Solver approach: pseudospectral and Birkhoff transcriptions, covector mapping and the Pontryagin report are built in-house on the open IPOPT engine through CasADi. A custom engine is a later research track.
- Stack: Python 3.12+ (NumPy 2.5 requires it), NumPy and SciPy core, CasADi and IPOPT for optimization, JAX later, spiceypy for ephemerides.
- One dynamics model shared by propagator, solvers and checks; Jacobians and adjoints from code, tested against finite differences.
- Costate convention: the costate is the gradient of the remaining optimal cost with respect to the state; the Hamiltonian is the cost rate plus the costate times the state rate, and the optimal control minimizes it. Under it a per-axis thruster fires while its switching function is outside -1 to 1, and Lawden's primer vector is minus the velocity costate. Every transcription, the indirect solver and the front end use this one convention.
- Price convention: the price of a limit is what the minimized quantity would drop by per unit the limit is loosened. It is never negative, and it refers to what the solver minimized, which for the two fuel costs includes the small price on flight time (`time_tiebreak`).
- Transcriptions: Hermite-Simpson, Radau, then Birkhoff on Lobatto points as the third. A Lobatto transcription built on a differentiation matrix is skipped: that matrix is rank-deficient and its costates are noisy, and the Pontryagin report depends on costates.
- Nondimensional units inside (JPL's Earth-Moon values), km, s and kg at the API edge; every state names its frame. Plain floats with explicit conversions, no units library in the numerics.
- Mass-agnostic acceleration first, mass-changing thrust on demand. Cislunar first, but traditional orbits supported.
- License: Apache-2.0, for its patent grant.
- Public repo; docs (Sphinx with MyST Markdown and Furo) publish to GitHub Pages from main.
- GMAT is called through its Python interface as an optional engine and cross-check, never forked.
- PSOPT is an optional cross-check for the optimizer on benchmark problems, called through its Python interface with the engine's own symbolic dynamics. It is never required and never forked.
- What general optimal control packages offer and the engine lacks is built in-house, in the phase that first needs it; the roadmap lists each item.
- Front end: a three.js viewer with a small Python backend that runs solves, built on its own track of the roadmap, in sessions separate from the engine's. Engine phases expose plain result objects and do not edit the viewer.
- Viewer hosting: a static demo with precomputed answers on GitHub Pages for now; a hosted solver that runs live solves comes in a later phase.
- Language models in orbit discovery: a model may draft a mission spec from a plain-language description, and the draft is shown for approval before any search. The model is optional and swappable, and the tool works fully without one. It never replaces the engine: the dynamics, the search and every check are the engine's, and every candidate is verified whatever proposed it.
- `orbitect` is a placeholder name until the final one is chosen.

## Open decisions

- Final name.

## Status

As of Dec 1, 2026. Phases 0, 1, 2, 3 and 4 are done: the Phase 2 engine with all
three of its gates closed, the first visual front end, and Phase 3 with all three
of its gates closed. Phase 4 is complete: all three of its gates are closed and every item of its roadmap entry is built. Phase 5 is under way: the Sun is in the model and its second gate is settled.

Phase 5:

- The bicircular four-body model: the CR3BP with the Sun on a circle, on the one interface every model has, with the Sun's angle at departure as a named setting. Its Jacobian matches complex-step and finite differences, it matches an independent integration in a frame that does not turn to 1e-9, and it is the CR3BP when the Sun's mass is zero. The propagator and its state transition matrix, collocation, multiple shooting, the burn scan and both reports take it unchanged. Details are on the [higher-fidelity models page](fidelity.md).
- The escape solved again with the Sun, for eight Sun angles, with and without the keepout sphere. With the sphere the direct escape costs 253.5 to 266.7 m/s, against 264.6 without the Sun, and every answer passes both reports.
- The second gate's answer is no: the closed L2 corridor does not stay closed. The Sun changes the Jacobi constant by far more than the seal's margin. The CR3BP's sealed escape, flown on with the Sun, is back inside within three months for 4 of 24 Sun angles, and the unsealed one for 5 of 24. A sealed escape solved with the Sun (135 or 315 degrees, no keepout sphere, 391 m/s) meets the seal and is back after 56 days. With the sphere the seal costs anything from nothing to 171 m/s by Sun angle, and all sixteen escapes, sealed and unsealed, stay away for ten years. A final Jacobi constant is not a disposal criterion once the Sun is in the model; the date of departure matters more.
- A check for what happens after the engine is off: any solution coasted on for years in any model, with a plain answer to whether the vehicle comes back.
- Smooth building blocks for models: steps, signs and absolute values with a width the caller chooses, and interpolation tables in one and two variables. Each evaluates on numbers and on the optimizer's symbols alike, with derivatives tested against complex-step, finite differences and CasADi's own.
- Time scales and epochs: UTC, TAI, TT and TDB with leap seconds, agreeing with SPICE to the last digit a float holds. The rotating frame of the real Earth and Moon at a date, in fixed or pulsating units. Lunar time is not implemented: NASA's Coordinated Lunar Time strategy had not been published when this was built, and nothing was invented in its place.
- The ephemeris n-body model on JPL's DE440 through SPICE, as an optional extra that the rest of the package never needs. The bodies' positions are fitted once with Chebyshev polynomials, so the model evaluates on symbols too; the fit holds the Moon to 0.1 mm, and a ten-day flight matches an independent integration on SPICE itself to under a metre.
- Solar radiation pressure with the Earth's and the Moon's shadow as smooth functions, gravity harmonics of any degree and order, and propagation in a stretched time for close approaches. Only the Moon's J2 ships as data; a full lunar field and a lunar orientation model need a data source.
- Model continuation by multiple shooting: an orbit laid down as a chain of nodes and made continuous in the next model, held as near the original as continuity allows.
- The third gate is closed: a 30-day flight from the 9:2 NRHO's apolune, through four close lunar passes, matches GMAT, as packaged by the third-party gmatpy, to 2.1 m, with the same ephemeris, constants and forces on both sides. The gate asked for 1 km.
- The low-energy route with the Sun. A departure aimed along the manifold in the CR3BP does not survive: the Sun moves a vehicle on the halo 1,600 km and 7 m/s in one revolution, thousands of times the aimed burn. With no burn at all and no keepout sphere, the halo's starting state leaves within 58 days at the best Sun angle and not within 400 at the worst, so the date is the burn that matters. The keepout sphere still shuts the route. These are departures from a state, not from an orbit: the halo's periodic counterpart with the Sun comes with model continuation.

Phase 4:

- Stability of any periodic orbit: signed stability indices from traces of the monodromy matrix, a plain verdict on each pair of multipliers, and the directions along which a deviation grows and decays. The reference halo's multiplier is -1.834: a deviation grows 1.834 times a revolution and switches sides of the orbit each time.
- Periodic orbits as roots of shooting equations, with one or several arcs, for orbits with a mirror symmetry and for any orbit of an autonomous model. Continuation by pseudo-arclength or natural-parameter steps, and families that can be searched by period, Jacobi constant or position.
- Southern L2 halo family continued from one orbit at its planar end, through the fold in its Jacobi constant, into the near-rectilinear halo orbits and down to the lunar surface: 54 members in 16 seconds. All 34 members of JPL's sample above the surface lie on it, to 7e-12 in state and period. That closes the first gate.
- Bifurcations located along any family: folds, branch points and period doublings. The butterfly family leaves the halo family at its second period doubling, at a period of 6.0919 days and a Jacobi constant of 3.058022, 120 km above the lunar surface. JPL's shortest-period butterfly has twice that period to 2.5e-8, and the family continued from the branch point passes through JPL's butterflies. That closes the second gate.
- A family atlas computed from the model alone, for any mass ratio: Lyapunov orbits from the linearization at a libration point, halos from the Lyapunov family's branch point, butterflies from the halos' period doubling, distant retrograde and resonant orbits from two-body seeds. Each matches JPL's catalog.
- Which starting orbits a keepout sphere allows. For the 62,112 km sphere: no southern L2 halo or butterfly stays outside it. Wide distant retrograde orbits do, and are stable. So do L2 Lyapunov orbits reaching less than 3,010 km beyond L2, which are far more unstable than the halos: a deviation grows tenfold every 4.7 days.
- Invariant manifolds of any orbit with a growing mode, and at every point of the orbit the burn that grows fastest. On the reference halo that is at perilune, along or against the velocity, where a burn starts 2.86 times the growth of the best burn at apolune. Checked by flight at every phase.
- Low-energy departures aimed by the manifold instead of scanned. A map of where the trajectories that leave an orbit go gives the smallest burn for each flight time, and each is flown with the problem's own vehicle. From the halo with no keepout sphere: 0.095 m/s within 100 days, 0.014 m/s within 120 and 0.0007 m/s within 150, four to seven times below the scanned and shrunk burns, with 4.5 g of propellant at 120 days for 1,000 kg at 3,000 m/s. The theory covers burns below about 0.4 m/s; larger ones remain the scan's and the optimizer's.
- With the keepout sphere, every trajectory that leaves the halo enters the sphere within a day and a half, so the route from the halo is shut, as the scan found. A small L2 Lyapunov orbit is different: half of its manifold leaves the system without entering the sphere, and a burn of 1.4 mm/s is away within 60 days with the sphere in force. What the move from the halo to such an orbit costs is not yet known.
- Poincaré sections and connections between orbits. At a Jacobi constant of 3.15 the unstable manifold of the L1 Lyapunov orbit and the stable manifold of the L2 Lyapunov orbit meet on the plane through the Moon: two transfers of 28.2 days that need no burn. The two legs meet at the section to a tenth of a millimetre and under 10 nm/s, and the path flown in one piece from its start, 20 km off the L1 orbit, ends within 70 m of where the arrival leg says. That closes the third gate. With the keepout sphere there is no such transfer.
- A few members of every Earth-Moon family in JPL's catalog ship with the package (42 families and branches), and a build job checks them against the live catalog.
- Found on the way: JPL's halo family continues to 29 km from the Moon's center, far underground, where a half orbit multiplies a rounding error by ten million and the corrector needs a looser tolerance. Splitting the orbit into equal-time arcs does not help there, because one close pass holds all the sensitivity.

- Hill regions and zero-velocity surfaces, in any plane and as a mesh in space: where a coast can and cannot be at a given Jacobi constant, and which of the five gateways are open. Every southern L2 halo has the way out past L2 open before any burn; a low prograde orbit must first lower its Jacobi constant by 0.0105. Below L4's value nothing in the orbital plane is forbidden, but in space the forbidden region never goes away: for the reference halo it starts 254,000 km up the axis the system turns about.
- Multiple shooting, for flights too sensitive for collocation: arcs flown by the propagator and made to join, nodes placed so that no arc grows a change more than a set factor, a burn at every node or a thrust held over each arc, with or without the vehicle's mass. Both long seeds that collocation could not refine now reach local optima that pass the feasibility report: the 5 m/s, 56-day departure becomes one 3.23 m/s burn at perilune, and the 50 m/s, 42-day one becomes 13.3 m/s. On direct exits it matches collocation: 163.6 m/s with the keepout sphere and 149.2 without for instant burns, and within 0.15% of it for a 1.41 N engine, at 229.3 m/s, and 218.0 m/s with that engine's mass. That closes the open problem for burns that act in an instant.
- Still open, and recorded in the roadmap: with an engine of limited thrust the long flights are improved and stay flyable (5 m/s to 3.90, and to 3.29 with the mass) but had not reached a local optimum in ten minutes; an instant-burn optimum does not yet start an engine's solve; and refinement stays local, so the far cheaper flights that leave revolutions later are still found by the scan and the departure map.

Phase 3:

- Costates from IPOPT's multipliers. The costate at a mesh node is the gradient of the solved program's Lagrangian beyond that node with respect to the node's state, computed by CasADi from the program itself. It matches closed-form costates, and matches the change in the optimal cost when a problem is solved again from a nudged start.
- Automatic Pontryagin report for any problem: the costate equation flown through the propagator with the model's own Jacobian, the Hamiltonian's constancy and value, the thrust law against the best allowed control, transversality and complementarity, each with a pass or fail. It covers every cost, per-axis and magnitude thrust limits, path and terminal constraints, a free flight time, a free point of departure and models that depend on time.
- The price of every limit, in engineering units: what loosening it by one unit would save.
- The reference escape passes every check, and so do the sealed escape and the one-engine and free-start variants. The keepout sphere costs 0.0070 m/s per km of radius, confirmed by solving again with the sphere 100 km smaller and larger. One percent more thrust would save 3.1 m/s. The switching functions cross their thresholds exactly where the thrust switches.

- Radau collocation as a second transcription, sharing the problem, the control representations, the costate mapping and both reports with Hermite-Simpson. Its accuracy is order 2K - 1 for K points per interval, confirmed on the CR3BP. The thrust polynomial is held within its limits between nodes through its Bernstein coefficients, so the feasibility report's thrust-limit row holds by construction, and intervals that hold a thrust switch are narrowed as for Hermite-Simpson. On the reference escape it agrees with Hermite-Simpson to a few parts in a hundred thousand in cost and 0.1 percent in delta-v, on about a quarter of the mesh intervals.
- Birkhoff collocation on Lobatto points as the third transcription. The state's rates of change are unknowns of their own, tied to the dynamics node by node and to the states through an integration matrix, so nothing is differentiated. Its accuracy is order 2K for degree K, confirmed on the CR3BP; at degree 2 it reproduces Hermite-Simpson; and a single interval of degree 100 solves to rounding level. Thrust limits are held between nodes as for Radau, up to degree 10.
- The three transcriptions agree on the reference escape to a few parts in a hundred thousand in cost and 0.1 percent in delta-v, and price the keepout sphere within half a percent of each other. That closes the Phase 3 agreement gate.
- Thrust with mass. `ThrustWithMass` carries the mass as a state on any ballistic model, for one engine or a thruster per axis; the fuel costs then measure propellant. All three transcriptions solve it, the feasibility report checks the final mass, and the Pontryagin report covers it, with the mass costate's pull on the thrust law and the price of the starting mass. It reproduces the rocket equation to the solver's tolerance.
- Mass-changing escape solved: 102.9 kg of propellant for 1,000 kg at 3,000 m/s, against 106.2 kg from the rocket equation applied to the mass-agnostic solution's per-axis effort. All three transcriptions agree and pass both reports. That closes the last Phase 3 gate.
- Indirect shooting with smoothing and homotopy. It integrates state and costate under the thrust law and solves for the starting costate, seeded by a direct solution's multipliers. From a thrust-energy seed it tightens a smoothed thrust law to the exact on-or-off one. It returns an ordinary solution with a mesh point at every switch, so both reports apply. On the minimum-fuel test problem it gives the switch times and the cost to rounding level; on CR3BP transfers it agrees with direct collocation to a part in a hundred thousand and is slightly cheaper, since nothing is ramped; with a mass it matches the rocket equation to twelve digits. It does not cover minimum time, a free start or active path constraints, and it suits short flights, so it does not apply to the reference escape itself.
- An electric engine at constant power. `PowerLimitedThrust` carries the mass with a propellant flow of thrust squared over twice the jet power, so its propellant is thrust energy. It reproduces the closed-form answer to eight digits, and the classic result that the best trajectory does not depend on the mass: in the CR3BP its acceleration matches the mass-agnostic thrust-energy optimum. Only the thrust-energy cost is supported for it. A fixed exhaust velocity at a given power is `ThrustWithMass` with the thrust limit from `thrust_at_power`.
- Burns that act in an instant. `ImpulsiveControl` makes the control a velocity change that the solver may place at any mesh point; it decides how many burns there are, and refinement closes in on each to time it. It reproduces the Hohmann transfer from a coasting guess, finding both burns and how long to take, when aimed at a point of the outer orbit. Aimed at the orbit as a whole, a coast before the first burn costs nothing, the burn's timing is nearly undetermined and the solve can wander; that is listed as a limit. The Pontryagin report's thrust law becomes the primer vector test, checked between nodes as well, and it fails a burn held at the wrong time. No mass is carried, since the rocket equation is exact for instant burns.
- Instant-burn solves are made steadier in two ways. `solve` runs them from three starts (the guess as given, the per-axis answer, a finer mesh) and keeps the cheapest that can be flown, because these problems often have several local optima and a single solve's choice among them varied with the mesh and the machine. And refinement around a burn stops once two passes in a row lower the cost by less than a ten-thousandth, with no cold restarts, so a solve cannot chase a burn whose timing hardly matters. Two heavier designs were tried and left out: burn times as unknowns, and a per-axis solve followed by an exact polish at only the burns it found; each returned wrong answers too often.
- The escape with instant burns, the least any engine could spend from apolune with the keepout sphere: one kick at departure of 163.6 m/s for one engine, or 178.9 m/s along +x for a thruster per axis. The low-thrust answers spend 40 to 90 percent more, which is gravity loss.
- The escape with one engine and its mass, at 3,000 m/s and 1,000 kg: 72.6 kg at 1.41 N from apolune and 44.1 kg at 1 N from a free start, each a little under the rocket-equation figure. Reading the per-axis limits as components of one thruster gives 243.9 m/s and 77.2 kg.
- The escape with and without the keepout sphere, every kind of answer from apolune. Direct exits: 264.6 against 227.8 m/s for the reference vehicle, and 163.6 against 149.2 m/s for one engine with instant burns. The low-energy kind: nothing arrives with the sphere, and 0.5 m/s in 94 days without it. The sphere's real cost is that it shuts the low-energy route, because the halo passes inside it on every revolution. The optimizer still cannot refine that route; Radau, Birkhoff and instant burns fail on its seeds as Hermite-Simpson did. A scan's `refine` and `trade` shrink one burn at a time through the propagator instead, and give the route as a curve: 4.1 m/s if it must leave within 60 days, 0.39 m/s within 100 and 0.003 m/s within 150. There is no smallest burn, because the halo multiplies a deviation by 1.834 per revolution, switching sides each revolution, tenfold every 24 days; the price of this route is time and navigation, not propellant. In propellant, for 1,000 kg at 3,000 m/s, the low-energy route is 0.17 kg (flown with the mass in the model), against 53.1 kg with the sphere and 48.5 kg without for a direct exit with instant burns. The no-sphere direct exit with the mass in the model has not converged, and the no-sphere solves in general are the least steady across machines.
- Tried and left out: mesh points free to move onto thrust switches. When the solve converges it gives switch times to six digits, but it often settles on a wrong local optimum even from a near-perfect starting estimate. It needs a structural constraint or a seed from the switching functions before it can be relied on.

Known limits of the report: the conditions are necessary, not sufficient; the Hamiltonian steps slightly at each thrust switch because thrust is linear between mesh nodes; and it needs dynamics that are linear in the thrust and in the thrust paid for. With a mass it covers a thruster per axis with per-axis limits and one engine with a magnitude limit, not mixtures of the two. Thrust energy is not offered as a cost with a mass.

Phase 2:

- One dynamics model shared by the propagator and the optimizer: each model's equations are written once and evaluated on numbers and on CasADi symbols, with automatic Jacobians tested against the analytic ones.
- Problem spec with every choice a named setting: thrust limits per axis or in magnitude, path and terminal constraints, flight-time limits, a free point of departure, and a choice of cost (delta-v, per-axis effort, thrust energy, flight time). The surfaces of the Earth and the Moon are off limits by default.
- Hermite-Simpson direct collocation on CasADi and IPOPT, with mesh refinement driven by the propagator.
- Starting points from burn-then-coast shooting and from a burn scan, which flies one short burn at many places to find cheap trajectories, trade delta-v against flight time and seed the optimizer.
- Feasibility report: the control is re-flown through the propagator and every constraint gets a pass or fail.
- Reference escape solved: 264.6 m/s against a reference value of 264.7 m/s, minimized cost 0.3311 against 0.3317 (0.2 percent), every constraint met, flown position error 0.02 km on average. Details are on the [halo escape example](escape.md).
- Sealed escape solved: 282.7 m/s against a reference value of 283.7 m/s (0.4 percent), with the final Jacobi constant met on the flown trajectory. The cost depends on the allowed flight time, because the corridor-closing burn gets cheaper the later it happens; the benchmark uses a 45 to 51 day window, which selects the reference solution.
- Variants, with flights capped at 50 days: freeing the start cuts the reference case from 264.6 to 156.9 m/s; one engine at the per-axis solution's peak thrust needs 229.0 m/s from apolune; a single 1 N engine finds no trajectory from apolune but needs 135.9 m/s from a free start.
- Without the keepout sphere and with months allowed, the burn scan finds disposals for 0.5 m/s. The published no-keepout answer of 229.2 m/s is a local optimum.
- First visual front end: a 3D Earth-Moon viewer in the browser (three.js) over a small web API (FastAPI) that runs the solves. Pick a start orbit and a destination and get delta-v in m/s, propellant in kg, flight time in days and a pass or fail badge. Two destinations so far, both from the escape reference problem and posed from any shipped orbit: leave the Earth-Moon system, and leave with the L2 corridor sealed. Seven of the nine shipped orbits solve. Live solves run locally; a static demo with precomputed answers is published with the docs. Each result shows two reports, the feasibility report and the Pontryagin report, and what each limit costs. Details are on the [viewer page](viewer.md).

Known limits: every solve is local; seeds for long, low-energy flights do not yet converge in the optimizer (parked as an open problem in the roadmap, to revisit as later phases add methods); single-engine solves are the slowest and least robust, so the viewer does not offer them yet; the model has no Sun.

Phase 1:

- CR3BP model with an analytic Jacobian checked against complex-step and finite differences.
- Propagator for any model, with the state transition matrix and events.
- Nine named Earth-Moon orbits from JPL's catalog, and a downloader for any catalog family.
- All seven validation orbits reproduce JPL's Jacobi constant to 1e-14 and stability index to 1e-7.
- The differential corrector recovers every symmetric orbit from 7-digit seeds in one or two iterations.
- Two-body and J2 models conserve energy and angular momentum to 1e-12, and J2 nodal drift matches first-order theory.
- Orbital elements, Kepler propagation and the Lambert solver match published textbook cases.

Phase 3 is complete: all three of its gates are closed and every item of its roadmap entry is built. One limit found on the way: with a mass in the model, a minimum-time solve that reverses its thrust gives multipliers the Pontryagin report cannot rely on at the reversal, though the trajectory is sound. Phase 4, orbit families and dynamical structures, is complete; see the top of this section.
