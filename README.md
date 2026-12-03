# Orbitect

An open-source Python toolkit for designing, optimizing and verifying spacecraft
trajectories anywhere inside the Moon's orbit: LEO, GEO and cislunar space, with
three-body dynamics at the core. The name is a placeholder.

**Status:** The Phase 2 optimal control engine is complete, and a first 3D viewer
sits on top of it. Direct collocation on CasADi and IPOPT reproduces its reference escape from a lunar halo orbit
(264.6 m/s against a reference value of 264.7 m/s) and the corridor-closing variant
to 0.4 percent, and both pass an independent
re-propagation check. Phase 3 is complete: every solve returns its costates, an
automatic Pontryagin report checks the answer against the conditions for a local
optimum and prices each limit in the problem (in the halo escape example the keepout sphere costs
0.7 m/s per 100 km of radius), three transcriptions agree on the benchmark to
0.1 percent, the vehicle's mass can be carried in the model, indirect shooting
gives exact switch times where it applies, and the engine can be a thruster of
fixed exhaust velocity, an electric engine at constant power or burns that act in
an instant. Beyond the published cases, the engine solves for a
single steerable engine, a free point of departure and a choice of costs, and a
burn scan finds disposals from the same orbit for under 1 m/s when given time,
and trades the size of the burn against the time allowed.
Phase 1, core dynamics, is complete and validated against JPL. Nothing here is
ready for use yet.

![The viewer after solving the reference escape](docs/images/viewer.png)

## Try the viewer

The [demo](https://ajamespala.github.io/orbitect/app/) runs in a browser with
answers computed ahead of time. For live solves and your own settings:

```sh
pip install -e ".[web]"
orbitect-web
```

Open <http://127.0.0.1:8000>, choose a start orbit and a destination, and press
Find trajectory. You get delta-v in m/s, propellant in kg, flight time in days and
a pass or fail badge backed by an independent re-propagation and by Pontryagin's
conditions for a local optimum, with the price of every limit. Details are in
[docs/viewer.md](docs/viewer.md).

## Mission design apps

Tools that answer a design question as a trade: delta-v and propellant against
flight time and kind of engine.

**Transfers between circular orbits.** Low Earth orbit to geostationary, or any
two circular orbits about any body: Hohmann, bi-elliptic and a low-thrust
spiral side by side.

```python
from orbitect.apps.circular import circular_transfer_trade

trade = circular_transfer_trade(6578.137, 42164.0, mass_kg=1000.0, solve_options=False)
for row in trade.rows():
    print(
        row["name"],
        round(row["delta_v_ms"]),
        "m/s,",
        round(row["flight_days"], 2),
        "days,",
        round(row["propellant_kg"]),
        "kg",
    )
```

Hohmann spends 3,932 m/s in 5.3 hours and 714 kg of a 1,000 kg vehicle; a
spiral at 1 mm/s^2 spends 4,710 m/s over 55 days and 234 kg. Left at its
default, `solve_options=True`, each row is also solved or flown with the
shared dynamics and checked. The worked example is the
[circular transfers page](https://ajamespala.github.io/orbitect/earth.html), and
the same example is a
[notebook](docs/notebooks/circular_transfers.ipynb).

**Transfers between orbits.** From one periodic orbit of the Earth-Moon system
to another, with where to leave and where to arrive part of the search, direct
and along the manifolds.

```python
from orbitect.apps.orbit_transfers import CircularOrbit, design_transfer
from orbitect.orbits.catalog import load_orbit

gateway = load_orbit("nrho_9_2_l2_southern")
low_lunar = CircularOrbit(1737.4 + 100.0, "Low lunar orbit")
trade = design_transfer(gateway, low_lunar, points=4, mass_kg=1000.0, refine=False)
for row in trade.rows():
    print(row["name"], round(row["delta_v_ms"]), "m/s,", round(row["propellant_kg"]), "kg")
```

From the Gateway's orbit to a 100 km lunar orbit it finds 681 m/s in 3.2 days.
Between the L1 and L2 Lyapunov orbits at one energy it finds 300 m/s in 4 days,
64 m/s in 9, and nothing at all in 28 along the manifolds. The worked example
is the [transfers page](https://ajamespala.github.io/orbitect/transfers.html),
and the same example is a [notebook](docs/notebooks/orbit_transfers.ipynb).

**Sizing an engine.** The exhaust velocity, thrust level or power that spends
the least propellant on a flight, chosen by the solver and confirmed by solving
at fixed values on either side. This one takes about a minute.

```py
from orbitect.apps.sizing import escape_sizing_problem, escape_sizing_seed, size_constant
from orbitect.core import units

TO_ND = float(units.velocity_to_nd(1e-3))  # m/s to Earth-Moon units
problem = escape_sizing_problem()  # leaving a lunar halo orbit, engine at fixed power
trade = size_constant(
    problem,
    "Exhaust velocity",
    [v * TO_ND for v in (2700.0, 3300.0, 4000.0)],
    escape_sizing_seed(problem),
    unit="m/s",
    factor=1.0 / TO_ND,
    initial_mass_kg=1000.0,
)
print(trade.summary())
```

Leaving the L2 halo for good on an engine of fixed jet power, 3,193 m/s spends
102.35 kg of a 1,000 kg vehicle, against 102.48 and 102.51 kg at 3% either
side and 102.55 kg at the best of the fixed levels tried. The worked example
is on the [bigger problems page](https://ajamespala.github.io/orbitect/problems.html),
and the same example is in a [notebook](docs/notebooks/bigger_problems.ipynb).



**Departures and disposals.** Leaving the Earth-Moon system from any orbit,
direct and low-energy, each ending judged by ten-year coasts with the Sun at
eight angles and by the Sun-Earth gateway. This one takes about two minutes.

```py
from orbitect.apps.disposal import plan_departure

trade = plan_departure(orbit="halo_l2_southern", keepout_km=62112.0)
for row in trade.rows():
    print(row["name"], row["delta_v_ms"], row["propellant_kg"], row["check"])
```

From the L2 halo with the keepout sphere, instant burns leave for 163.6 m/s
(53 kg of 1,000) and a 2 mm/s^2 engine for 192.8 m/s (64 kg); both stay away
at every Sun angle. Without the sphere a 0.5 m/s burn leaves for 0.17 kg but
comes back at two Sun angles in eight. The worked example is the
[disposal page](https://ajamespala.github.io/orbitect/disposal.html), and the
same example is a [notebook](docs/notebooks/disposal.ipynb).

**Flights in the real solar system.** A flight designed in the three-body
model, carried to a date in JPL's DE440 ephemeris (the real Earth, Moon and
Sun) and solved again from the design, with its keepout sphere and end
condition moving with the bodies. It needs the optional ephemeris extra,
`pip install "orbitect[ephemeris]"`, and takes minutes.

```py
from orbitect.core.time import Epoch
from orbitect.models.ephemeris import EphemerisModel
from orbitect.optimize import solve
from orbitect.optimize.dated import beyond_barycenter, carry_problem, outside_body

model = EphemerisModel.from_spice(Epoch.from_utc("2027-01-15"), days=70.0)
keep_clear = (outside_body(model, "MOON", 62112.0), outside_body(model, "EARTH", 6478.0))
gone = (beyond_barycenter(model, 1.5e6),)
# `problem` and `answer`: a three-body problem and its solution, such as the escape.
dated, start = carry_problem(problem, model, answer, path=keep_clear, terminal=gone)
print(solve(dated, start).delta_v_ms)
```

The one-engine escape that costs 229.0 m/s in the three-body model costs
252.2 m/s departing 15 January 2027 and 253.5 m/s departing 1 December 2026,
both checks passing. The worked example is on the
[higher-fidelity page](https://ajamespala.github.io/orbitect/fidelity.html),
and the same examples are a [notebook](docs/notebooks/higher_fidelity.ipynb).


**Station-keeping and mission budgets.** What it costs to stay on an unstable
orbit, as a Monte Carlo of x-axis crossing control with navigation and
execution errors, and every leg of a mission in delta-v and kilograms.

```python
from orbitect.apps.budget import Leg, mission_budget

budget = mission_budget([Leg("Transfer", 400.0), Leg("Disposal", 163.6)], mass_kg=1000.0)
print(round(budget.summary()["propellant_kg"], 1), "kg")
```

On the Gateway's 9:2 orbit, with 1 km and 1 cm/s navigation errors, holding
station costs about 1 m/s a year (17 mm/s a revolution on average, 25 at the 95th
percentile); without control the orbit is lost in about ten revolutions. The worked example is the
[station-keeping page](https://ajamespala.github.io/orbitect/stationkeeping.html),
and the same example is a [notebook](docs/notebooks/station_keeping.ipynb).

## What's here

- `orbitect.core.systems`: the CR3BP mass ratio and characteristic units, with
  Earth-Moon values from JPL's Three-Body Periodic Orbits catalog.
- `orbitect.core.units`: conversions between km, s and nondimensional units.
- `orbitect.core.progress`: the progress report and time limit shared by every call that can run long.
- `orbitect.core.frames`: frame-tagged states and rotating-inertial transforms.
- `orbitect.core.time`: epochs and the time scales UTC, TAI, TT and TDB, with leap seconds.
- `orbitect.core.synodic`: the rotating frame of two real bodies at a date, in fixed or pulsating units, and the way between it and an inertial frame.
- `orbitect.models.cr3bp`: CR3BP equations of motion, analytic Jacobian, Jacobi constant and Lagrange points.
- `orbitect.propagate`: propagation of any model, with the state transition matrix and events.
- `orbitect.orbits.catalog`: named starting orbits (Gateway's NRHO, a distant retrograde orbit, halos and more), each validated against JPL's Three-Body Periodic Orbits catalog.
- `orbitect.orbits.jpl`: download any orbit family from JPL's catalog and pick a member by period, Jacobi constant or stability. A few members of every Earth-Moon family ship with the package and need no connection.
- `orbitect.orbits.correct`: differential corrector that turns an approximate state into a periodic orbit.
- `orbitect.orbits.shooting`, `orbitect.orbits.continuation` and `orbitect.orbits.family`: periodic orbits as roots of shooting equations with one or several arcs, pseudo-arclength and natural-parameter continuation, and families that can be searched by period, Jacobi constant or position and measured against a keepout radius.
- `orbitect.orbits.poincare` and `orbitect.orbits.connections`: Poincaré sections, the cut of a manifold by a plane, and transfers from one periodic orbit to another along their manifolds, free where the manifolds meet.
- `orbitect.orbits.hill`: where a coasting spacecraft can and cannot go at a given Jacobi constant: which of the five gateways are open, zero-velocity curves in any plane and the zero-velocity surface as a mesh.
- `orbitect.orbits.manifolds`: the stable and unstable manifolds of a periodic orbit, and at every point of the orbit the direction of the small burn that grows fastest and how effective it is.
- `orbitect.optimize.departure`: low-energy departures aimed by the unstable manifold instead of scanned: a map of where the trajectories that leave an orbit go, the smallest burn for each flight time, and each aim flown and checked.
- `orbitect.orbits.atlas`: orbit families computed from the model alone for any three-body system: Lyapunov, halo, butterfly, distant retrograde and resonant orbits, each from a seed that simple physics supplies.
- `orbitect.orbits.bifurcation`: where a family folds, where another family crosses it and where one of twice the period branches off, located along any family, with the new family continued from that point.
- `orbitect.orbits.stability`: Floquet multipliers and signed stability indices of a periodic orbit, with the directions along which a small deviation grows and decays.
- `orbitect.models.two_body`: two-body and J2 models for Earth orbits, on the same model interface.
- `orbitect.models.bcr4bp`: the bicircular four-body model, the CR3BP with the Sun on a circle, on the same model interface, with the Sun's angle at departure as a setting.
- `orbitect.models.ephemeris`: point-mass n-body dynamics with the bodies where JPL's DE440 says they are, read through SPICE as an optional extra, on the same model interface.
- `orbitect.models.perturbations`: solar radiation pressure with the Earth's and the Moon's shadow as smooth functions, and gravity harmonics of any degree and order, added to any model.
- `orbitect.models.gravity_field` and `orbitect.models.lunar_orientation`: the Moon's gravity field as GRAIL measured it, shipped to degree 100 with its provenance, any other field read from its file, and the Moon's true orientation from JPL's kernel.
- `orbitect.propagate.regularized`: propagation in a stretched time, for accuracy through close approaches.
- `orbitect.orbits.transition`: an orbit carried from the CR3BP into the four-body model and the ephemeris by multiple shooting, held as near the original as continuity allows.
- `orbitect.verify.gmat`: the same flight propagated here and in NASA's GMAT, as an optional cross-check.
- `orbitect.orbits.maneuvers`: closed-form transfers between circular orbits: Hohmann, bi-elliptic and Edelbaum's low-thrust spiral, each with a plane change shared among its burns.
- `orbitect.orbits.porkchop`: porkchop plots, the delta-v of a two-burn transfer over a grid of departure and flight times.
- `orbitect.models.equinoctial`: two-body motion under thrust in modified equinoctial elements, clocked by time or by an angle, for transfers of many revolutions.
- `orbitect.optimize.qlaw`: the Q-law, a feedback law that flies a low-thrust transfer to a target size, shape and tilt of orbit, for starting guesses.
- `orbitect.models.extended`: constants the solver chooses, totals added up over a flight and a clock, carried as extra states of any model.
- `orbitect.optimize.phases` and `orbitect.verify.phased`: several phases solved as one problem, joined by linkage conditions, with both reports for the whole flight.
- `orbitect.optimize.whole`: constants that must be whole numbers, by branch and bound.
- `orbitect.apps.orbit_transfers`: transfers from one periodic orbit to another or to a circular orbit about the Moon: a scan of two-burn coasts, refinement over where to leave and where to arrive, and routes along the manifolds.
- `orbitect.apps.circular`: every way between two circular orbits as one trade against time, each solved or flown and checked.
- `orbitect.models.smooth` and `orbitect.models.tables`: smooth steps, signs and absolute values, and interpolation tables in one and two variables, each evaluated on numbers and on the optimizer's symbols alike.
- `orbitect.models.thrust`: thrust added to any model, as an acceleration, as a force on a vehicle that carries its mass, as an electric engine at constant power or as burns that act in an instant, and open-loop flight of a control history.
- `orbitect.optimize.symbolic`: the same model equations as CasADi functions, so the optimizer and the propagator share one set of dynamics.
- `orbitect.optimize.problem`: how a trajectory problem is posed: dynamics, controls bounded per axis or in magnitude, path and terminal constraints, cost, free final time and a free point of departure.
- `orbitect.optimize.collocation`: direct collocation solved with IPOPT through CasADi, with three transcriptions: Hermite-Simpson, Radau and Birkhoff.
- `orbitect.optimize.multishoot`: multiple shooting, for flights too sensitive for collocation: arcs flown by the propagator and made to join, nodes placed so that no arc grows a change too much, instant burns at the nodes or a thrust held over each arc, with or without the vehicle's mass.
- `orbitect.optimize.indirect`: indirect shooting on Pontryagin's conditions, seeded by a direct solution, with smoothing and homotopy from thrust energy to the fuel cost.
- `orbitect.optimize.refine`: mesh refinement that adds nodes until the solution matches the propagator, respects its constraints between nodes and resolves its thrust switches.
- `orbitect.verify.feasibility`: flies a solution's control through the propagator and gives a pass or fail on every constraint and on the state error.
- `orbitect.verify.pontryagin`: checks a solution against Pontryagin's conditions for a local optimum, from costates mapped out of the solver's multipliers, and gives the price of every limit: m/s per km of keepout, per day of flight time, per unit of thrust.
- `orbitect.verify.coast`: what happens after the engine is off: a coast of years in any model, and a plain answer to whether the vehicle comes back.
- `orbitect.optimize.scan`: a burn scan that flies one short burn at many places, to find cheap trajectories, trade delta-v against flight time and seed the optimizer.
- `orbitect.optimize.guess`: burn-then-coast shooting to find a starting guess.
- `orbitect.verify.benchmarks`: the escape reference problem and its reference values.
- `orbitect.orbits.elements` and `orbitect.orbits.kepler`: orbital elements, analytic Kepler propagation and a Lambert solver.
- `orbitect.verify.propagation`: reversibility, conserved-quantity drift, periodicity and stability checks.
- `orbitect.apps.missions`: a start orbit, a destination and a vehicle in plain terms, solved and checked in one call.
- `orbitect.apps.web`: the 3D viewer and the small web API behind it, started with `orbitect-web`, and an exporter that writes the viewer as a static demo with precomputed answers.

```python
from orbitect.core.frames import Frame, State

s = State.from_dimensional(
    r_km=[3.965212e5, 0.0, -6.967025e4],
    v_kms=[0.0, -9.481664e-2, 0.0],
    t_s=0.0,
    frame=Frame.ROTATING,
)
s.to_frame(Frame.INERTIAL)
```

## Development

Requires Python 3.12 or newer.

```sh
pip install -e ".[dev,docs,web]"
pytest
ruff check . && ruff format --check . && mypy
sphinx-build -W -b html docs docs/_build/html
npm test                    # the viewer's JavaScript, needs Node 20 or newer
node tests/web/e2e.mjs      # the viewer in a real browser, needs Playwright
node tests/web/e2e_demo.mjs # the static demo in a real browser
```

Documentation: <https://ajamespala.github.io/orbitect/>

The conventions every module follows (units, frames, numerics) are in
[docs/conventions.md](docs/conventions.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
