# CLAUDE.md

## Project

Open-source Python toolkit for designing, optimizing and verifying spacecraft trajectories and missions anywhere inside the Moon's orbit: LEO, GEO and cislunar space, with three-body dynamics at the core. The name is undecided; `orbitect` is the placeholder package name until it's chosen.

- Plan and decisions: `docs/brief.md` is the source of truth. `docs/roadmap.md` has the architecture, phases, gates and topic map. Both are public.
- Reference problem: leaving a lunar halo orbit, in `docs/brief.md`. The optimal control engine is proven when open solvers reproduce its reference values. Those values come from my earlier research, whose source document is private and not in the repo. It has known errata, so check its equations and numbers before relying on them, and never copy its hand-derived adjoint equations. Keep its name, its tables and comparisons against it out of the repo: files, commits, issues and pull requests. This is a general tool, and the repo should read as one.

## Owner

James Pala (GitHub: ajamespala). MS Astronautical Engineering, CS undergrad, thesis on optimal control in the CR3BP. Technically fluent but rusty in places, so refresh the fundamentals before building on them.

- The repo is public. Keep personal background, career plans and anything about my day job out of it: files, commits, issues and pull requests. That material lives in my private Claude Docs brief, not here.

## How we work

- Learn, then build. Before a new concept, write a short, rigorous explainer (equations, intuition, pitfalls, one key reference). Do not pause for a go-ahead: build straight through, and end with a summary that lists the concepts explained and every decision I need to make.
- Build from scratch, in small steps. Every change ships with tests. Run them and show the results before saying anything works.
- Explain the design before writing code. When I ask to write a piece myself, give me the interface and the tests, not the implementation.
- Flag errors in my reasoning or my thesis plainly. When there's a choice, give a recommendation.
- First principles: break design choices down to physics, cost and the real requirement before copying what others do. Question each requirement, delete what isn't needed, simplify, and only then optimize or automate.
- End each session with what changed, what's next and any decision I need to make. When a decision is made, propose the edit to `docs/brief.md` and ask before committing it.
- Keep personal study out of the repo: no quiz questions, answers or study notes in files, commits or pull requests.

## Engineering rules

- One dynamics model, shared by the propagator, every solver and every check.
- Jacobians and adjoints come from code (analytic or autodiff) and are tested against finite differences. Never hand-derive and paste them.
- Nondimensional units internally, using JPL's Earth-Moon values so catalog orbits load directly: mu = 1.215058560962404e-2, LU = 389703.264829278 km, TU = 382981.289129055 s. Use km, s and kg at the API edge. Every state names its frame (rotating or inertial).
- Validate against known answers: JPL's Three-Body Periodic Orbits catalog, analytic limits, reference values.
- Use the dynamics before the engine. Three-body motion is unstable and sensitive, and the cheapest trajectories ride that. Look for the least thrust the dynamics allow, report the trade between delta-v, flight time and kind of engine, and never present a direct answer as the minimum without the low-energy baseline beside it.
- Run and show results with and without constraints such as the keepout sphere, so the price of the rule is visible.
- General before specific. The reference problem is a starting point and a check, not the product. Build each capability for any start, destination, vehicle and constraint: orbit to orbit (LEO to GEO, between lunar and libration-point orbits) as well as departures. The answer to a design question is a trade: delta-v and propellant against flight time, kind of engine and each constraint.
- Test both ends. Every engine and feature is tested on a direct, high-thrust case and on a long, very-low-delta-v case that rides the dynamics, each with and without the vehicle's mass.
- Stack: Python 3.12+ (NumPy 2.5 requires it), NumPy and SciPy; CasADi with IPOPT from Phase 2; JAX later. No proprietary dependencies. GMAT is allowed only as an optional engine and cross-check, and PSOPT only as an optional cross-check for the optimizer.
- Code style: ruff for format and lint, type hints on public functions, docstrings that state units.
- User-facing design: easy on top, serious underneath. Design the interface for someone who is not an astrodynamicist: sensible defaults, plain-language labels, results in delta-v (m/s), days and kg, a plain pass or fail on every check, and a clean, uncluttered visual front end that grows from Phase 2 on.

## Commands

- Install: `pip install -e ".[dev,docs]"`
- Test: `pytest`
- Lint and types: `ruff check . && ruff format --check . && mypy`
- Docs: `sphinx-build -W -b html docs docs/_build/html` (Sphinx, MyST Markdown, Furo)

## Writing

Public text (README, docs, posts): concise, natural prose with no em dashes.
