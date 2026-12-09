# Designing a trajectory

This page is the working guide to the optimizer: the steps, every setting you can
change, what each limit costs, and how far to trust the answer. The [halo escape example](escape.md) is the
worked example.

## The steps

1. **Pose the problem.** Where it starts, what the vehicle can do, what it must
   avoid, where it must end up, and what to minimize.
2. **Scan.** Fly a grid of single-burn trajectories through the propagator to see
   what arrives and how cheaply. This gives a baseline and a starting point.
3. **Solve.** Refine a starting point into a local optimum, on a mesh that is
   refined until it matches the propagator.
4. **Verify.** Fly the answer's thrust history through the propagator and check
   every constraint.
5. **Check optimality.** Test the answer against the conditions a best trajectory
   must meet, and read off what each limit costs.

```python
import numpy as np

from orbitect.core import units
from orbitect.optimize import scan_burns, solve
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

day = float(units.days_to_nd(1.0))  # one day, in the model's time unit
ms = float(units.velocity_to_nd(1e-3))  # one m/s, in the model's velocity unit

problem = escape_problem(max_days=60)
scan = scan_burns(
    problem,
    delta_vs=np.array([250, 275, 300]) * ms,
    waits=[0.0],
    directions=[[1, 0, -1], [1, 0, 0], [0, 0, -1]],
)
solution = solve(problem, scan.guess(scan.cheapest()))
report = feasibility_report(solution)
optimality = pontryagin_report(solution)

print(solution.measures())
print(report)
print(optimality)
```

## Settings

Everything that shapes an answer is a named setting with a default. Nothing that
matters to a design is fixed inside the code.

### The mission: `escape_problem`

The escape reference problem, with its choices exposed: leaving the Earth-Moon
system from a periodic orbit.

| Setting | Default | Meaning |
| --- | --- | --- |
| `a_max_ms2` | 0.001 | Largest thrust acceleration, m/s² |
| `single_thruster` | off | Off: a thruster per axis, each limited to `a_max_ms2`. On: one engine that can point anywhere, limited in magnitude |
| `cost` | per-axis effort, or delta-v with `single_thruster` | What to minimize; see below |
| `keepout_km` | 62,112 | Radius of the keepout sphere around the Moon. `None` leaves only the Moon's surface off limits |
| `final_radius_km` | 1,500,000 | Distance from the barycenter that counts as disposed |
| `min_days`, `max_days` | 1, 120 | Shortest and longest allowed flight |
| `free_departure` | off | Leave from anywhere on the orbit outside the keepout sphere, instead of from apolune |
| `close_corridor` | off | Also require a final Jacobi constant that seals the L2 corridor |
| `corridor_margin` | 0.001 | How far above L2's Jacobi constant the final value must be |
| `exhaust_velocity_ms` | none | Carry the vehicle's mass, with this exhaust velocity. `a_max_ms2` is then thrust per unit of initial mass; see below |
| `impulsive` | off | Treat every burn as an instant change of velocity; see below. `a_max_ms2` then plays no part |
| `max_burn_ms` | 1,000 | With `impulsive`: the largest velocity change of one burn on each axis, m/s |
| `power_w` | none | Fly an electric engine at constant power, with this much electrical power in W. The state gains the mass, `a_max_ms2` bounds the thrust per unit of initial mass in magnitude, and the cost is the thrust energy, which for this engine is the propellant; see below |
| `exhaust_velocity_range_ms` | none | With `power_w`: the lowest and highest exhaust velocity in m/s. The lowest caps the thrust; the highest is a smallest thrust while firing, pulsed below. The cost becomes the propellant itself (`Cost.END`) |
| `efficiency` | 1 | With `power_w`: the share of the electrical power that reaches the jet |
| `initial_mass_kg` | 1,000 | The vehicle's starting mass, for `power_w` and `propellant_kg` |
| `propellant_kg` | none | Propellant on board. The flight may not spend more: a lower limit on the final mass, named "Propellant on board" in both reports, with its price like any other limit. Needs `exhaust_velocity_ms` or `power_w`. `propellant_on_board(fraction)` builds the same limit for any problem that carries its mass |
| `model` | the CR3BP | The ballistic model the vehicle flies in. A `BCR4BP` adds the Sun, at the angle it is given; see [higher-fidelity models](fidelity.md) |

### Any problem: `Problem`

`escape_problem` returns a `Problem`, and you can build one directly for any
model. `problem.replace(...)` changes any setting on an existing problem.

| Setting | Meaning |
| --- | --- |
| `model` | The dynamics; any controlled model |
| `x0` | Starting state |
| `cost` | `Cost.DELTA_V`, `Cost.L1_CONTROL`, `Cost.CONTROL_ENERGY` or `Cost.TIME` |
| `control_lower`, `control_upper` | Limits on each thrust component. For instant burns, on each burn's velocity change |
| `control_norm_max` | Limit on the thrust magnitude, for one steerable engine |
| `tf_bounds` | Shortest and longest flight. Equal values fix the flight time |
| `path` | Constraints that hold all the way, such as keepout spheres and surface floors |
| `terminal` | Constraints on where it ends |
| `xf` | A fixed final state, if there is one |
| `departure_window` | Lets the start slide along the unpowered orbit through `x0` |
| `time_tiebreak` | A small price on flight time for the fuel costs (default 0.001); zero turns it off |

### What to minimize

| Cost | Measures | Right when |
| --- | --- | --- |
| `Cost.DELTA_V` | Integral of the thrust acceleration's magnitude | One engine that can point anywhere: this is its propellant |
| `Cost.L1_CONTROL` | Integral of the sum of the per-axis magnitudes | A separate thruster on each axis |
| `Cost.CONTROL_ENERGY` | Integral of half the acceleration squared | Gentle, smooth thrust; power-limited electric propulsion; a first solve of a hard problem |
| `Cost.TIME` | Flight time | Arriving as soon as possible |

`problem.with_cost(...)` re-poses a problem under another cost, and
`solution.measures()` reports all four measures for any answer.

### A vehicle that carries its mass

By default the control is an acceleration and the answer is a delta-v, which any
vehicle can turn into propellant with the rocket equation. That is exact when
the burn is short and approximate when it is not: as propellant is spent the
same thrust accelerates the vehicle harder.

`ThrustWithMass` puts the mass in the model. It wraps any ballistic model, as
`AccelerationControl` does, and takes an exhaust velocity.

| | `AccelerationControl` | `ThrustWithMass` |
| --- | --- | --- |
| State | Positions, velocities | Positions, velocities, mass as a fraction of the initial mass |
| Control | Thrust acceleration | Thrust per unit of initial mass: the acceleration it gives a full vehicle |
| A fuel cost measures | Delta-v, or per-axis effort | Propellant: the cost is the propellant fraction times the exhaust velocity |
| `thrusters` | | `"single"`: one engine, pays for the thrust's magnitude; use `Cost.DELTA_V`. `"per_axis"`: a thruster on each axis, pays for each component; use `Cost.L1_CONTROL` |

`solution.propellant_fraction` is the share of the initial mass spent, and the
Pontryagin report adds the price of the starting mass. `Cost.TIME` works as
before. Thrust energy is refused as a cost, because it charges for net thrust
only and a vehicle with opposing thrusters could shed mass for nothing.

With a mass the cost is exact propellant. For one engine,

$$
J = \int_{t_0}^{t_f} \lvert u \rvert \, dt = v_e \, \bigl(1 - m(t_f)\bigr),
\qquad \dot m = -\frac{\lvert u \rvert}{v_e},
$$

with $u$ the thrust per unit of initial mass, $m$ the mass as a fraction of its
start and $v_e$ the exhaust velocity. A thruster on each axis has
$\sum_i \lvert u_i \rvert$ in place of $\lvert u \rvert$.

### Other engines

Two more models cover engines that the two above do not.

| | `PowerLimitedThrust` | `ImpulsiveControl` |
| --- | --- | --- |
| Engine | Electric, running at constant power and free to trade thrust against exhaust velocity | Any engine whose burns are short next to the flight, so each counts as an instant |
| State | Positions, velocities, mass fraction | Positions, velocities |
| Control | Thrust per unit of initial mass | A velocity change at each instant the solver picks |
| Its propellant | `Cost.CONTROL_ENERGY`, divided by the specific power | The sum of the burns, through the rocket equation |
| Costs it takes | `Cost.CONTROL_ENERGY` | `Cost.DELTA_V` for one engine, `Cost.L1_CONTROL` for a thruster per axis |

**Constant power.** Thrust $T$ at exhaust velocity $v_e$ takes jet power
$T v_e / 2$. An engine held at power $P$ therefore spends propellant at
$T^2 / 2P$, so its propellant is thrust energy and not thrust. One consequence
is exact: with no thrust limit in the way, the best trajectory does not depend
on the mass at all. It is the one that minimizes thrust energy for a vehicle
with no mass in the model, and $1/m$ grows by that energy over the specific
power. `units.specific_power_to_nd` converts W/kg of jet power. An electric
engine with a fixed exhaust velocity is a `ThrustWithMass` whose thrust limit is
`thrust_at_power(power_w, ve_ms, efficiency)`.

**Instant burns.** The vehicle coasts, and at instants the solver picks its
velocity changes at once. The solver may put a burn at any mesh point and
decides how many there are; most mesh points get none. Mesh refinement then
closes in on each burn to time it, for as long as that lowers the cost by a
ten-thousandth. These problems often have several local optima, so `solve`
runs from three different starts and keeps the cheapest answer that can be
flown. `solution.burns()` lists the burns, and
`solution.x` holds the state on arrival at each node, before any burn there.
The delta-v gives the propellant through the rocket equation exactly, so no
mass is carried. This is the limit of an engine with thrust to spare, and no
finite thrust can do better.

For instant burns the Pontryagin report's thrust law is the primer vector test:
the primer vector (minus the velocity costate) must never be longer than one,
and each burn must be along it at a moment when its length is one. A burn at
the wrong time shows up as a primer vector longer than one somewhere else.

### The scan: `scan_burns`

| Setting | Default | Meaning |
| --- | --- | --- |
| `delta_vs` | required | Burn sizes to try |
| `waits` | required | When to burn, as time after the start. Spread over one period to try every point on an orbit |
| `directions` | `"velocity"` | Along and against the velocity, or a list of fixed directions |
| `max_flight_time` | the problem's limit | Longest flight to allow. Cheap trajectories are often slow |
| `rtol`, `atol` | 1e-10, 1e-12 | Integrator tolerances for the search |
| `max_seconds` | none | Wall-clock limit; the scan returns what it has flown, with `complete` False |
| `progress` | none | Called with a `ProgressUpdate` after each candidate |

A scan's `refine(candidate)` shrinks a burn that arrives, and `trade(flight_times)`
does so for several limits on flight time.

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_flight_time` | the scan's limit | Longest flight to allow. The smallest burn depends on it |
| `shrink` | 0.7 | Factor each step tries to shrink the burn by |
| `min_gain` | 0.02 | Stop when the burn can no longer shrink by this fraction |
| `time_step` | 1/200 of the limit | First step in the time of the burn; halved twice when nothing nearby arrives |
| `angle_step` | 0.1 rad | First step in the direction of the burn; halved likewise |
| `max_trials` | 300 | Most trajectories to fly |
| `rtol`, `atol` | the propagator's tightest | Integrator tolerances, so the result is a trajectory `guess` reproduces |

### The solve: `solve`

| Setting | Default | Meaning |
| --- | --- | --- |
| `mesh` | 60 even intervals | Starting mesh; `guess.mesh` reuses a guess's own grid |
| `method` | `"hermite_simpson"` | How the trajectory is turned into a finite problem: also `"radau"` or `"birkhoff"`, which put a higher-order polynomial on each interval; see below |
| `degree` | 4 | For Radau and Birkhoff: the degree of each interval's polynomial |
| `mesh_tol` | 1e-9 | Every interval must match the propagator this closely |
| `switch_resolution` | 0.001 | Thrust switches are narrowed to this fraction of the flight |
| `max_refinements` | 10 | Refinement passes allowed |
| `max_intervals` | 5,000 | Largest mesh to solve on |
| `stop_early` | on | Stop refining once the error falls too slowly to reach `mesh_tol` within `max_intervals`, or stops falling; the answer's `refinement` says why |
| `tol`, `max_iter` | 1e-8, 3000 | The engine's convergence tolerance and iteration limit |
| `max_seconds` | none | Wall-clock limit on the whole solve. If it runs out, the result is marked as failed with the status `Maximum_WallTime_Exceeded`, and holds the last answer that converged, on its mesh |
| `warm_start` | off | For a guess that already solves a nearby problem, such as the same trajectory for another vehicle. The first solve then stays close to it. Pass the guess's own mesh too: `solve(problem, other.as_guess(), mesh=other.mesh, warm_start=True)` |
| `starts` | 3 for instant burns, 1 otherwise | How many different starts to solve from, keeping the cheapest answer that can be flown. Worth raising for any hard problem. It takes that many times as long |
| `engine` | `"ipopt"` | The nonlinear programming engine: `"ipopt"`, `"sleqp"` or `"scp"`, or several to try in order, such as `("ipopt", "sleqp")`; see below |

### Two engines

A transcription turns the trajectory into a nonlinear program: minimize
$f(w)$ subject to $c(w) = 0$ and bounds. What solves that program is a
separate choice. Two engines that take the program as it is sit behind the
same call, and a third that works by convex steps has its own section below.

**IPOPT** is an interior-point method. It replaces the bounds with a barrier,
$f(w) - \mu \sum_i \ln(w_i - l_i)$, takes Newton steps on the conditions
for a minimum of that, and decides how far to go along each step by a line
search. It is fast on large sparse programs and it is the default.

**SLEQP** is a trust-region method. At each iterate $w_k$ it builds a local
model of the program and minimizes the model only inside a region where the
model is trusted,

$$
\min_d\ \nabla f_k^{\mathsf T} d + \tfrac12 d^{\mathsf T} H_k d
\quad \text{subject to the linearized constraints and} \quad
\lVert d \rVert \le \Delta_k ,
$$

first with a linear program that says which limits are active, then with a
quadratic one on those. The step is taken if the real program improved about
as much as the model said; the radius $\Delta_k$ grows after a good step and
shrinks after a bad one. No step is ever longer than the radius.

**Why have both.** They fail differently. A line search trusts the direction
and only shortens the step, so one long step in a bad direction on a
sensitive problem can throw the iterates somewhere they do not come back
from. A trust region bounds the step before it is taken. An interior-point
method also pushes every unknown off its bounds to begin with, which is what
makes a start from a good answer delicate (`warm_start`); a trust-region
method starts from the guess as it stands. So a solve that IPOPT does not
finish is worth trying the other way:

```python
from orbitect.optimize import burn_coast_guess

reference = escape_problem(max_days=60)
answer = solve(reference, burn_coast_guess(reference), engine=("ipopt", "sleqp"))
print(answer.status)
```

Each engine is tried in turn from the same start, on every mesh pass, until
one converges; the status names the engine that did when it is not the first.
Both return multipliers in the same convention, so the costates, both reports
and the price table do not care which engine ran.

**Pitfalls.**

- *For small and medium programs only.* SLEQP solves a linear program at
  every iterate and factorizes with a solver whose workspace is fixed. On the
  reference escape at 60 Hermite-Simpson intervals, about 700 unknowns, it
  takes 7.7 s and 246 iterations where IPOPT takes 0.6 s and 51, and the two
  stop within a part in a thousand of each other in cost. At 120 intervals
  its factorization runs out of room and it stops with an error. Used as one
  engine of several, that counts as not having converged and the next engine
  is tried; used alone, it raises `SolverError`. Mesh refinement grows a
  program, so `engine="sleqp"` suits `solve_on_mesh` on a fixed mesh, and
  `("ipopt", "sleqp")` suits `solve`.
- *It did not rescue the hard cases tried.* On the instant-burn escape with
  the keep-out zone taken away, started from the answer with the zone on 44
  Radau intervals, IPOPT converged from a warm start in 10 s (149.2 m/s) and
  SLEQP was at 152.4 m/s and still moving when its time limit stopped it after two minutes. No
  problem in this package's tests is yet one that IPOPT fails and SLEQP
  finishes. The second engine is there for the day one turns up, and as a
  second opinion on small programs: an answer two different methods agree on.
- *Not a cure.* A second engine helps with failures of the method: a step too
  long, a barrier too strong. It does not help a problem that is badly posed
  or a guess that is nowhere near.
- *Its own success flag is not to be trusted.* The engine reports success at
  an iteration limit; the solve reads its status word instead.
- *It comes with CasADi, where CasADi was built with it.* The wheels on PyPI
  for Linux include it. Where a build does not, asking for it alone raises
  `SolverError`, and in a list of engines it is passed over.
- *It is talkative.* When its inner solver gives up on a step it prints a
  warning and carries on with a shorter one. The warnings are not errors.

Reference: R. H. Byrd, N. I. M. Gould, J. Nocedal and R. A. Waltz, "An
algorithm for nonlinear optimization using linear programming and equality
constrained subproblems", *Mathematical Programming* 100 (2004), 27-48, for
the method; SLEQP is an open implementation of it, called here through
CasADi, which ships it. The citation was checked against the journal's
record; the paper itself was not read here.

### Sequential convex programming

A convex program is one a solver can finish every time: one valley, no
others, and a certificate when it is done. A trajectory problem is not
convex, because the dynamics are nonlinear. Sequential convex programming
(SCP) gets to an answer through convex programs only. At the iterate $w_k$
it keeps what is already convex and replaces the rest by its linearization:

$$
\min_{d,\,s^\pm \ge 0}\ \nabla f_k^{\mathsf T} d + \tfrac12 d^{\mathsf T} H^f_k d
 + \mu \sum_i (s_i^+ + s_i^-)
\quad \text{subject to} \quad
l \le c_k + J_k d + s^+ - s^- \le u, \qquad
\lVert d \rVert_\infty \le \Delta_k ,
$$

with the bounds on $w_k + d$ kept as they are. Three things make it work.

- **Only the cost's own curvature.** $H^f$ is the second derivative of the
  cost alone, and it is used only when it is convex (thrust energy with a
  fixed flight time is; thruster effort is linear and has none). The
  curvature of the dynamics is left out. That is the difference from the
  other two engines, which use the curvature of the whole problem: here
  every subproblem is a linear or a convex quadratic program.
- **Rows that may be missed, at a price.** A linearized row and a small box
  can contradict each other. The slacks $s^\pm$ let any row be missed at the
  price $\mu$ per unit, so every subproblem has an answer. The price is
  raised when a step leaves more missed than the box made necessary. In the
  literature the slack on the dynamics is called virtual control.
- **A box that is earned.** The model is only good near $w_k$. The step is
  kept when the true cost plus priced misses fell by a fair share of what
  the model promised; the box doubles after a step that delivered three
  quarters of its promise and halves after one that delivered less than a
  quarter.

It stops when the rows hold, the step has settled, and nothing is left on
the sides of the box: the multipliers of the box's own sides are what
remains of the gradient, so at zero the multipliers of the last subproblem
are the multipliers of the program. Costates and prices come out in the same
convention as the other engines', and both reports run on the answer.

Ask for it with `engine="scp"`, alone or after another engine, as in
`engine=("ipopt", "scp")`.

**What it is good at, and what it is not.** Measured here, on one machine:

| problem | IPOPT | SCP |
|---|---|---|
| Thrust energy, linear dynamics, 40 intervals | 6 iterations | 4 steps, the same cost to 1e-8 |
| The same with the thrust on its limit at both ends | 11 iterations | 7 steps, the same cost to 1e-8 |
| A push and a coast, with and without mass, refined | 16 and 17 iterations | 4 steps each, the same costs to 1e-6 |
| A long cheap flight off an unstable ridge, refined | 15 iterations | 3 steps on the last mesh, the same cost to 1e-4 |
| Reference escape, 60 intervals, cold start | 0.5 s, 51 iterations | 11 s, 448 steps, 0.3% dearer |
| Reference escape, 60 intervals, from IPOPT's answer | | 1 step: it agrees, costates to 6e-6 |
| Reference escape, 120 intervals, cold start | 0.8 s, 61 iterations | 3,000 steps in 200 s without settling, 0.9% dearer |
| Reference escape, 120 intervals, from IPOPT's answer | | 1 step: it agrees, costates to 1e-5 |

Where the problem is convex but for mild dynamics, a handful of steps do it,
about as many as IPOPT takes iterations, and each one is a program with a
guaranteed answer. On three-body dynamics
from a cold start it creeps. The linear model of an unstable flow is good
only very near the iterate, the box settles at the size where the model
delivers about half of what it promises, and the iterates walk along the
curved valley a box-width at a time. The interior-point engine, which
carries the curvature of the dynamics, crosses the same ground in tens of
iterations.

**Pitfalls.**

- *A stop is a stationary point, not the best one.* The cold start above
  stops 0.3% above IPOPT's answer, at a point where no first-order step
  helps. As with every local method, compare against another start or
  another engine.
- *Slow where the dynamics bend.* The iteration count grows with how
  sensitive the flow is and how far the start is. Give it `max_seconds`.
- *A free flight time removes the curvature.* With the flight time an
  unknown, thrust energy is the product of two unknowns and is not convex;
  the cost's curvature is then dropped and every subproblem is a linear
  program, which is slower near an answer that is not at a corner.
- *The inner solvers have tolerances.* Linear subproblems go to HiGHS and
  quadratic ones to an interior-point method. The promise of a step is
  measured from the step itself, not from the inner solver's report, so an
  inexact inner answer costs a shorter step, not a wrong one.

Differential dynamic programming, the other local method planned for this
phase, is not built yet.

Reference: Y. Mao, M. Szmuk and B. Açıkmeşe, "Successive convexification of
non-convex optimal control problems and its convergence properties", *55th
IEEE Conference on Decision and Control* (2016), 3636-3641. The citation was
checked against the proceedings' record and the authors' preprint
(arXiv:1608.05133); the method here follows its outline (linearize, virtual
control, trust region, ratio test) with a box for the region and an adaptive
price.

### Three transcriptions

A transcription turns the continuous problem into a finite one the solver can
handle. There are three, and every check on this page works with all of them.

| | Hermite-Simpson | Radau | Birkhoff |
| --- | --- | --- | --- |
| On each mesh interval | A cubic, checked against the dynamics at three points | A polynomial, checked at `degree` Radau points | A polynomial, checked at `degree` + 1 Lobatto points, with the state's rates of change as unknowns of their own |
| Error as intervals shrink | Fourth order | Order 2 × degree − 1: seventh by default | Order 2 × degree: eighth by default |
| Thrust between nodes | A straight line | A polynomial held within the thrust limits; it may jump at mesh points | A polynomial held within the thrust limits; continuous across the mesh |
| Suits | Anything; the default | Long smooth stretches, and thrust that switches | Long smooth stretches, and very high degree: one interval of degree 100 stays well behaved |

Above degree 10 the thrust polynomial is held within its limits at its nodes
only, so keep to lower degrees where thrust reaches its limits.

```python
radau = solve(problem, scan.guess(scan.cheapest()), mesh=30, method="radau")
print(feasibility_report(radau).passed, pontryagin_report(radau).passed)
```

Solving a problem more than one way is a check in its own right. The
transcriptions share the dynamics model and nothing else about how the
trajectory is represented, so an answer they agree on does not depend on that
choice.

### Indirect shooting: `solve_indirect`

The three transcriptions are direct methods: they optimize a discretized
trajectory. `solve_indirect` solves Pontryagin's conditions themselves. It
integrates the state and its costate from the start, with the thrust chosen at
every instant by the thrust law, and adjusts the starting costate until the end
conditions are met. Thrust switches fall at their exact times, because they are
computed from the costate and not resolved on a mesh.

It needs a starting costate, and takes it from a direct solution:

```python
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Cost, Guess, Problem, solve_indirect
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate

# A short transfer off the halo to a nearby state, with a thruster on each axis.
model = CR3BP(EARTH_MOON.mu)
halo = load_orbit("halo_l2_southern")
times = np.linspace(0.0, 0.4, 25)
coast = propagate(model, halo.x0, (0.0, 0.4), t_eval=times)
transfer = Problem(
    model=AccelerationControl(model),
    x0=halo.x0,
    xf=coast.x[-1] + [0.02, -0.01, 0.015, 0.03, 0.02, -0.01],
    cost=Cost.L1_CONTROL,
    control_lower=-0.6 * np.ones(3),
    control_upper=0.6 * np.ones(3),
    tf_bounds=(0.4, 0.4),
)
drift = Guess(times, coast.x, np.zeros((25, 3)))

easy = solve(transfer.with_cost(Cost.CONTROL_ENERGY), drift)  # smooth, quick
exact = solve_indirect(transfer, easy)

print(exact.status, f"{exact.control_l1_ms:.2f} m/s")
print(feasibility_report(exact).passed, pontryagin_report(exact).passed)
```

The seed here solves the same problem under thrust energy, which is smooth and
easy. From it the solver tightens a smoothed thrust law step by step until it is
the exact on-or-off law of the fuel cost. A seed that already solves the problem
itself is polished directly, in a few iterations. The result is an ordinary
solution with a mesh point at every switch, and both reports apply to it.

| Setting | Default | Meaning |
| --- | --- | --- |
| `seed` | required | A direct solution of the problem, or of the problem under `Cost.CONTROL_ENERGY` |
| `smoothing` | 1 down to 0 in ten steps from a thrust-energy seed; 0 otherwise | Smoothing levels to solve at, from 1 (thrust energy) to 0 (the exact cost) |
| `tol` | 1e-9 | Largest acceptable miss in the end conditions |
| `intervals` | 40 | About how many mesh intervals the returned solution has |

It covers the per-axis fuel cost with per-axis limits, the delta-v cost with a
magnitude limit, both with or without a mass, and thrust energy without one. It
does not cover minimum time, a free point of departure, or a trajectory that
reaches a path constraint, and because it integrates from one end it suits
flights short enough that the end still responds smoothly to the start. The
halo escape fails both tests: it grazes the keepout sphere and runs for
forty days through sensitive dynamics. Use it where it applies as an independent
check on a direct answer and to get exact switch times.

### The same transfer with other engines

The transfer above, with burns that act in an instant and then with an electric
engine at constant power:

```python
from orbitect.core import units
from orbitect.models.thrust import ImpulsiveControl, PowerLimitedThrust

# Instant burns of up to 1 km/s on each axis, one engine.
instant = transfer.replace(
    model=ImpulsiveControl(model),
    cost=Cost.DELTA_V,
    control_lower=-np.ones(3),
    control_upper=np.ones(3),
)
kicks = solve(instant, easy.as_guess(), method="radau", mesh=10)
for when, change in kicks.burns():
    size = 1e3 * units.velocity_to_kms(np.linalg.norm(change))
    print(f"day {units.time_to_days(when):.2f}: {size:.1f} m/s")
print(feasibility_report(kicks).passed, pontryagin_report(kicks).passed)

# 5 W of jet power per kg of vehicle. The state gains the mass.
electric = transfer.replace(
    model=PowerLimitedThrust(model, units.specific_power_to_nd(5.0)),
    cost=Cost.CONTROL_ENERGY,
    x0=[*halo.x0, 1.0],
    xf=[*transfer.xf, np.nan],
)
start = Guess(easy.t, np.column_stack([easy.x, np.ones(easy.t.size)]), easy.u)
gentle = solve(electric, start)
print(f"{100 * gentle.propellant_fraction:.1f} percent of the mass is propellant")
print(feasibility_report(gentle).passed, pontryagin_report(gentle).passed)
```

The instant version is two burns, one at each end, and costs less delta-v than
the thrusters did.

### A ceiling on exhaust velocity

**The idea.** An engine at constant power $P$ trades thrust $F$ against
exhaust velocity $c$: $F = 2P/c$. A real engine cannot run at any exhaust
velocity. A ceiling $c_{max}$ is a smallest thrust while firing,
$F_{min} = 2P / c_{max}$: the engine is off or at $F_{min}$ or above. That is a
choice between two disjoint sets, which a smooth solver cannot make. Over a
stretch of time it does not have to: pulsing at $F_{min}$ for a share $\sigma$
of the time gives an average thrust $a = \sigma F_{min}$ for a flow of
$\sigma F_{min}^2 / (2P) = a F_{min} / (2P)$. So the least flow for an average
thrust $a$ is

$$
\dot m = \frac{a \max(a, F_{min})}{2P},
$$

a fixed exhaust velocity $c_{max}$ below $F_{min}$ and the usual energy law
above. It is convex in $a$, and exact on average.

The solver carries the throttle in two parts, $a = p + r$ with
$0 \le p \le F_{min}$ and $r \ge 0$, and pays

$$
E = \tfrac12 F_{min}\, p + F_{min}\, r + \tfrac12 r^2 .
$$

A unit of $p$ costs $F_{min}/2$ and a unit of $r$ at least $F_{min}$, so the
first part fills before the second starts, and $E$ is then the law exactly:
$\tfrac12 F_{min} a$ below the floor and $\tfrac12 a^2$ above. It is smooth,
and its only limits are bounds on separate unknowns. The Pontryagin report
minimizes the Hamiltonian over the same piecewise law: zero, $F_{min}$, the
largest thrust, or where the parabola is flat.

Why two parts and not the obvious form. The law is the upper envelope of its
two pieces, so it can also be carried as an unknown $E$ with two rows,
$E \ge a^2/2$ and $E \ge F_{min} a / 2$. That is correct, and it was the
first form used here. But wherever the engine is off, both rows and the
bound $a \ge 0$ are active at once on the two unknowns $(a, E)$. Three active
limits on two unknowns cannot have independent gradients, the multipliers are
not unique, and an interior-point method converges through that only from
close by. An optimal flight coasts most of the time, so most nodes were
degenerate. The two-part form has the same answers and none of that.

**Pitfalls.** The flow is no longer the thrust energy, so the cost must be the
propellant itself: `Cost.END` with minus the final mass (or the time). Where
the answer pulses, the flight is an average: a real engine pulses on a
timescale short next to the dynamics. The kink at $F_{min}$ is real; expect
the thrust to sit on it.

Reference: Kechichian, "Optimal low-thrust transfer using variable
exhaust-velocity", *Journal of Guidance, Control, and Dynamics* (1997), for
engines at constant power with a bounded exhaust velocity.

`PowerLimitedThrust(model, specific_power, min_thrust)` takes the floor in
nondimensional thrust per unit of initial mass, and
`escape_problem(power_w=..., exhaust_velocity_range_ms=(lowest, highest))`
poses it from the two exhaust velocities in m/s.

**On the escape.** The constant-power escape (1.41 N on 1,000 kg, 1.8 W/kg of
jet power, keepout sphere, 60 days), solved without a ceiling, spends 70.00 kg
but runs at exhaust velocities up to 3.3 million m/s where it barely thrusts.
With a ceiling:

| Exhaust velocity allowed | Propellant | Checks | Started from | Time |
| --- | --- | --- | --- | --- |
| 2,546 m/s and up (no ceiling) | 70.00 kg | both pass | the thrust-energy answer | 20 s |
| up to 8,000 m/s | 70.67 kg | both pass | the answer without a ceiling | 8 minutes |
| up to 12,000 m/s | 70.24 kg | both pass | the answer without a ceiling | 8 minutes |
| up to 20,000 m/s | 70.08 kg | both pass | the answer without a ceiling | 6 minutes |
| up to 29,420 m/s | 70.06 kg | both pass | the answer without a ceiling | 2 minutes |
| up to 5,000 m/s | not converged in 15 minutes | | the answer without a ceiling | |
| up to 7,000 m/s | 70.97 kg | both pass | the 8,000 m/s answer, warm on its mesh | 100 s |
| up to 6,000 m/s | 71.47 kg | | the 8,000 m/s answer, warm | 13 minutes |
| up to 11,000 m/s | 70.29 kg | both pass | the 8,000 m/s answer, warm | 150 s |
| up to 15,000 m/s | 70.14 kg | | the 8,000 m/s answer, warm | 135 s |
| up to 20,000 m/s | 70.08 kg | | the 8,000 m/s answer, warm | 103 s |
| up to 4,000 m/s | not converged in 15 minutes | | the 8,000 m/s answer, warm | |

The ceiling costs 0.05 to 1.5 kg here. Times are on a machine sharing its
processors with other solves. With the law carried as an unknown above two
rows, 11,000 m/s did not converge from 8,000, 12,000 and 20,000 m/s diverged
from the answer without a ceiling, and the band's top was reached only by a
ladder of five solves. A ceiling close to the engine's lowest exhaust velocity
(4,000 or 5,000 m/s against 2,546) is still hard from far away: step down to
it through converged ceilings, and check the answer.

An electric engine at constant power with no ceiling is not a real engine. Its
optimum always wants an endless exhaust velocity where it thrusts little, as
here, millions of m/s, and no thruster does that. Give it the band its
thrusters work in. A specific impulse of 1,500 to 3,000 s (the front end's
default) is 14,700 to 29,400 m/s. On the escape the top of that band is
solved directly from the answer without a ceiling.

### The check: `feasibility_report`

| Setting | Default | Meaning |
| --- | --- | --- |
| `position_tol`, `velocity_tol` | 1e-4 (39 km, 0.1 m/s for Earth-Moon) | Largest acceptable gap between the solver's trajectory and the flown one |
| `mass_tol` | 1e-6 | With a mass: largest gap in the final mass, as a fraction of the initial mass |
| `samples` | 4 | Points checked inside each mesh interval |
| Each constraint's `tolerance` | 1e-6 (0.39 km for Earth-Moon) | Violation still counted as met on the flown path |

### The accuracy check: `accuracy_report`

| Setting | Default | Meaning |
| --- | --- | --- |
| `log` | none | A `RefinementLog` passed to `solve` as `callback`, for the history of the refinement |
| `tolerance` | 1e-9 | Largest interval error counted as fine, nondimensional; `solve`'s own `mesh_tol` |
| `switch_resolution` | 0.001 | Widest an interval that holds a switch may be, as a fraction of the flight time; `solve`'s own |
| `method` | none | The transcription's name, for the record |
| `rtol`, `atol` | the propagator's | Integrator tolerances |

### The optimality check: `pontryagin_report`

Each row of the report is measured as a fraction of the size of the quantities
involved, and passes below its limit.

| Setting | Default | Meaning |
| --- | --- | --- |
| `costate_tol` | 1e-6 | Largest mismatch between the solver's costates and the costate equation flown across one mesh interval |
| `hamiltonian_tol` | 0.01 | Largest drift of the Hamiltonian over the flight, and largest distance from its expected value |
| `control_tol` | 0.01 | Largest gap between the Hamiltonian at the solver's thrust and at the best allowed thrust |
| `transversality_tol` | 1e-6 | Largest mismatch in the conditions on the costate at the end and at a free start |
| `complementarity_tol` | 1e-6 | Largest product of a price and the distance from its limit |
| `rtol`, `atol` | 1e-11, 1e-13 | Integrator tolerances for the costate equation |

## Scanning for cheap trajectories

A solver refines the kind of trajectory it is given. It does not discover a
different kind. The scan is how different kinds get found: it flies a single burn
of each size, at each time, through the propagator and reports what arrives. It
optimizes nothing, so it is fast and cannot get stuck.

Take the same halo with the keepout sphere removed and a longer flight allowed:

```python
from orbitect.orbits.catalog import load_orbit

open_problem = escape_problem(keepout_km=None, max_days=100)
period = load_orbit("halo_l2_southern").period
nudges = scan_burns(
    open_problem,
    delta_vs=np.array([1, 5]) * ms,
    waits=np.linspace(0, period, 8, endpoint=False),
)
print(nudges)
```

Burns of a few m/s arrive, where the direct exit costs hundreds. The halo is
slightly unstable, so a nudge grows over several revolutions until the spacecraft
drifts out. The scan gives three things:

- **A baseline.** Any arrival is a flyable trajectory, so its cost is an upper
  bound on the best possible. An optimized answer far above it is a local optimum
  of the wrong kind.
- **A trade.** `nudges.frontier()` lists the arrivals where a shorter flight
  always costs more delta-v.
- **A seed.** `nudges.guess(candidate)` is a starting point for `solve`.

The scan tries burns on a grid, so its cheapest arrival is only as good as the
grid. Two more calls take it further:

```python
quick = nudges.cheapest(max_flight_time=60 * day)  # 5 m/s, out in 56 days
# A short search. Left alone, each flies up to 300 trajectories.
patient = nudges.refine(quick, shrink=1 / 1.834, max_trials=12)
curve = nudges.trade(np.array([60, 100]) * day, shrink=1 / 1.834, max_trials=12)
for row in nudges.rows([quick, patient, *curve]):
    print(f"{row['delta_v_ms']:5.2f} m/s, arriving on day {row['flight_days']:.0f}")
```

`refine` starts from a burn that arrives and looks for a smaller one that still
does within the time allowed, here the scan's 100 days. It moves the burn a
little earlier or later and turns it a little as needed. Every trial is flown
through the propagator, so it works on flights too sensitive for the optimizer
to follow. `trade` does this for several limits on flight time and returns the
smallest burn found for each: what waiting longer saves.

Where the motion is unstable there is no smallest burn. A push grows on its own,
so the longer the flight may take, the less it takes to start it. This halo
multiplies a small deviation by 1.834 on each revolution of 6.4 days, so the
burn falls about tenfold for every 24 days allowed. `floquet` computes that
factor for any orbit; see [orbit families and stability](families.md). The answer to "how little
can it cost?" is that curve, not a number.

`shrink` is the step down in size the search tries. Leaving a periodic orbit,
one over the orbit's multiplier is a good choice, as above: a burn that much
smaller grows to the same size one revolution later. This halo's multiplier is
negative, so the deviation is then on the opposite side of the orbit, and it is
two revolutions before it is back on the same one. The default of 0.7 suits
problems with no such rhythm.

The search is local, and the set of burns that arrive is ragged where the
motion is this sensitive. It finds a small burn near the one it starts from,
not the smallest there is, it can do better with more trials or another start,
and it does not check Pontryagin's conditions.

Scans apply to any problem with a goal region: escapes, arrivals at a target zone,
or changes of energy. They are not limited to disposal.

### Aimed instead of scanned

When the start is an unstable periodic orbit, the small burns worth trying can
be computed. `map_departures` flies the orbit's unstable manifold once against
the problem's own constraints and goal, works out which burn leads to each of
its trajectories, and returns the smallest burn for each flight time, flown and
checked like any scan candidate:

```python
from orbitect.optimize import map_departures

departures = map_departures(open_problem.replace(tf_bounds=(day, 150 * day)), period)
aimed = departures.trade([120 * day, 150 * day])
for row in aimed.rows(aimed.candidates):
    print(f"{row['delta_v_ms']:.4f} m/s, arriving on day {row['flight_days']:.0f}")
```

It finds 0.014 m/s for 120 days and 0.0007 m/s for 150, several times below
what shrinking a scanned burn reaches, and it says where to burn and which way:
at perilune, along or against the velocity.

| Setting | Default | Meaning |
| --- | --- | --- |
| `offset` | 0.01 | Largest deviation the map starts from, nondimensional. Smaller is safer and reaches only longer flights |
| `samples` | 30 | Trajectories flown on each side of the orbit |
| `max_coast` | the problem's longest flight | Longest unpowered flight of a mapped trajectory |
| `settle` | 10 | How many times a burn's deviation must grow before the map is trusted with it. It sets the largest burn the theory will aim |
| `frame_samples` | 200 | Points round the orbit at which a burn's effect is computed |
| `max_seconds`, `progress` | none | A time limit and a progress callback, as for `scan_burns` |

The theory covers small burns and long flights only. For this halo that is
below about 0.4 m/s and beyond about 100 days; a scan covers the rest. The
[families page](families.md) has the theory
and its limits.

### Refined by multiple shooting

A scan candidate is one burn. Its local optimum needs every burn's size, time
and direction adjusted together, and collocation cannot do that for these
flights. The reason is in the numbers: the 56-day flight above multiplies a
change at its burn about 200,000 times by its end, so the straight-line picture
of the dynamics that any solver steps along is only right for changes too small
to be useful.

*Multiple shooting* cuts the flight into arcs. The state at the start of each
arc becomes an unknown, each arc is flown separately through the propagator, and
the arcs are required to join:

$$
\varphi\bigl(x_i^+, u_i;\ t_i, t_{i+1}\bigr) - x_{i+1} = 0,
\qquad i = 0, \dots, N - 1 .
$$

Here $\varphi$ is the propagator's flight from node $i$ to the next, $x_i^+$ is
the state at node $i$ after any burn there, and $u_i$ is the thrust on the arc.
The solver needs how each arc's end depends on its start and its thrust, and
those come from integrating the model's own Jacobians along the arc:

$$
\dot\Phi = A\,\Phi, \qquad \dot\Psi = A\,\Psi + B, \qquad
\Phi = \frac{\partial x(t)}{\partial x_i^+}, \quad
\Psi = \frac{\partial x(t)}{\partial u_i} .
$$

No arc is long enough to grow a change by more than a chosen factor, so the
straight-line picture holds over steps of useful size. `shooting_mesh` places
the nodes by that rule: wherever the state transition matrix since the last
node reaches the factor. On a slow coast that is a node every week or more;
through a low pass of the Moon they come much closer together.

The control is the simplest one that covers both kinds of engine. With burns
that act in an instant there is a burn at every node. Otherwise a thrust is held
constant over each arc, and a vehicle that carries its mass is flown like any
other.

```python
from orbitect.optimize.multishoot import solve_shooting

instant = escape_problem(keepout_km=None, max_days=60, impulsive=True, single_thruster=True)
refined = solve_shooting(instant.replace(time_tiebreak=0.0), nudges.guess(quick))
print(refined.status)
print(f"{refined.delta_v_ms:.2f} m/s, arriving on day {refined.tf / day:.0f}")
print(feasibility_report(refined, samples=200))
```

The scan's 5 m/s becomes 3.23 m/s for the same 56 days: one burn at perilune,
where the [manifold](families.md) says a burn is worth most. The answer is a
local optimum of the shooting problem and passes the feasibility report, which
flies it in one piece from its start and ends 0.4 m from where the solver said.
The second hard seed, a 50 m/s burn with a close lunar pass on day 42, comes
down to 13.3 m/s the same way.

A solve has three parts, and each is there because the simpler version failed
on these flights:

1. **Join.** A scan's burn takes an hour and a half; as an instant burn it
   lands somewhere else, so the arcs of the guess do not meet. The first solve
   finds the nearest trajectory whose arcs do.
2. **Lower the cost inside a box.** The flight time and every node's state may
   move only by `step` in one solve. The box then moves to the answer, twice the
   size if the answer reached its edge, a quarter the size if the solve ended
   worse than it began. Without the box the optimizer takes one step on trust
   and never comes back.
3. **Look between the points.** Path constraints are imposed at a few points of
   each arc. After each solve every arc is flown again and looked at closely,
   and wherever a constraint is broken between the points, the worst place
   joins them. Without this the direct exit cuts 10,000 km into the keepout
   sphere between two points that both satisfy it.

The fuel costs have a corner where a burn is zero, which is where most burns
end up. Each burn is carried as a size times a direction of unit length, which
makes the cost exactly linear. An idle burn then keeps whatever direction it
was given, and a wrong one can hide a cheaper answer. So at every idle node the
solver asks the primer vector's question, whether a burn in any direction would
pay, and turns the burn that way if so. `optimality` reports both parts of the
first-order conditions: zero at a local optimum.

| Setting | Default | Meaning |
| --- | --- | --- |
| `mesh` | from `shooting_mesh` | Node times as fractions of the flight |
| `growth` | 1000 | Most an arc may multiply a change at its start. Smaller means more, shorter arcs |
| `samples` | 4 | Points of each arc where path constraints are imposed to begin with |
| `step` | 0.02 | Size of the first box, nondimensional: about 7,800 km and 20 m/s |
| `passes` | 80 | Most solves inside a box. Used up, the answer still joins and flies, and its status says it was still moving |
| `tol` | 1e-9 | Largest constraint violation, gaps between arcs included |
| `max_iterations` | 150 | Most iterations of the optimizer in each of its runs |
| `max_seconds`, `progress` | none | A time limit and a progress callback, as for `scan_burns` |

On direct transfers it gives the answers collocation does:

| Direct exit from the halo | Shooting | Collocation |
| --- | --- | --- |
| Instant burns, keepout sphere | 163.6 m/s | 163.6 m/s |
| Instant burns, no keepout sphere | 149.2 m/s | |
| One 1.41 N engine, 7 arcs | 229.3 m/s | 229.0 m/s |
| The same engine with its mass, 7 arcs | 218.0 m/s, 7.3% of the mass | 217.6 m/s |

The sphere costs the instant-burn exit 14 m/s. Held thrust is a coarser control
than collocation's, so its answers sit a little above: 0.15% here, with four
arcs for a two-day burn. And at the low-energy end, from
the two seeds collocation cannot refine:

| Long flight, no keepout sphere | Seed | Shooting | |
| --- | --- | --- | --- |
| Instant burns, 56 days | 5 m/s | 3.23 m/s | Local optimum |
| Instant burns, 42 days past the Moon | 50 m/s | 13.3 m/s | Local optimum |
| One 1 N engine, 56 days | 5 m/s | 3.90 m/s | Flies; three passes, not finished |
| The same engine with its mass, 56 days | 5 m/s | 3.90 m/s, 1.3 kg of 1,000 kg | Flies; three passes, not finished |

The last two rows are the honest state of an engine of limited thrust on these
flights. The solver joins the seed's arcs and lowers its cost, and every answer
it returns flies. Left to run it had not reached a local optimum in ten
minutes: a burn at perilune is a few short arcs at full thrust beside arcs that
are weeks long, and the optimizer makes slow work of the mix. `passes` bounds
the work, and the status says whether the solve finished.

**Pitfalls.**

- **A local optimum of this problem.** Burns can happen only at nodes, or a
  thrust only change at them. More nodes can find a cheaper answer.
- **Local, like any refinement.** The 3.23 m/s is the best flight of this
  shape. The 0.014 m/s flights of the previous section leave revolutions later
  and are a different shape; shooting refines whichever it is given.
- **Held thrust is coarse.** A long burn whose direction turns needs several
  arcs: `shooting_mesh(..., burn_arcs=8)`.
- **Costates as good as the answer.** The result carries costates and prices
  (`duals`), read from the multipliers of the conditions that make the arcs
  join, so the Pontryagin report applies. The multipliers are fitted to the
  answer, and the solve stops when its first-order conditions hold to a part
  in a thousand, so on a long flight the costate equation closes to about
  that and not to the report's default of a millionth: pass
  `costate_tol=5e-3, transversality_tol=5e-4`. With a thrust held over each
  arc the report's thrust law compares a staircase with the continuous
  optimum, and fails unless the arcs are short.
- **Slower per iteration than collocation.** Every evaluation flies every arc
  with its sensitivities: a minute or two for a two-month flight.
- **An instant-burn answer does not yet start an engine.** A solution can be
  the guess for another problem, and the solver turns each instant burn into a
  short arc of thrust. On the 56-day flight the arcs of that guess could not be
  made to join. Start an engine from a scan's guess, which that engine flew.

#### Costates of a shooting answer

**The idea.** At a local optimum of the shooting problem the cost's gradient
is a combination of the gradients of the constraints that hold with equality,

$$
\nabla J = \sum_i a_i^{\mathsf T}\, \nabla d_i + \sum_k b_k \nabla c_k ,
\qquad d_i = \varphi\bigl(x_i^+, u_i;\ t_i, t_{i+1}\bigr) - x_{i+1},
$$

with $d_i$ the gap between arc $i$ and the node after it and $c_k$ the active
limits. The coefficient $a_i$ says what the cost would change by if the next
arc started that much short of where arc $i$ ends, with everything before
left alone. Starting short by $\varepsilon$ is moving the state at node
$i + 1$ by $-\varepsilon$, so

$$
\lambda(t_{i+1}^+) = -a_i ,
$$

the gradient of the remaining cost with respect to the state just after the
node: the costate, in this package's convention. Nothing is derived by hand:
the $a_i$ are fitted to the gradients the solver already has, which come from
the propagator's state transition matrices. A path constraint active at a
point of an arc kicks the costate there by its coefficient times its
gradient, and the first arc's sensitivities carry the costate from node 1
back to the start. The result is the same `duals` a collocation answer
carries, so `pontryagin_report` reads either.

```python
from orbitect.verify.pontryagin import pontryagin_report

print(pontryagin_report(refined, costate_tol=5e-3, transversality_tol=5e-4))
```

**What it checks.** Between two nodes the report flies the costate equation
with the model's own Jacobian and compares the result with the next node's
multipliers, which is an independent check of the fit. For instant burns it
also follows the primer vector between the nodes, where no burn holds it
down: a burn held at the wrong node shows as a primer vector longer than one
somewhere along a coast.

**Pitfalls.**

- *As good as the answer.* The fit's leftover is the solve's own `optimality`
  measure, a part in a thousand when the solve stops, and a long flight grows
  it. The report's default of a millionth on the costate equation is for
  collocation; loosen it as above.
- *A thrust held over an arc is a staircase.* The costates are those of the
  staircase problem. They approach the continuous ones as the arcs shorten
  (40 arcs give a double integrator's to a few parts in a thousand), and the thrust law
  fails on long arcs because the staircase is not the continuous optimum.
- *No costates without a trajectory.* An answer whose arcs do not join has
  no `duals`.

Reference: W. Grimm and A. Markl, "Adjoint estimation from a direct multiple
shooting method", *Journal of Optimization Theory and Applications* 92 (1997),
263-283: the multipliers of the matching conditions converge to the costates
as the arcs are refined. The citation was checked against the journal's
record; the paper itself was not read here.

Reference: Bock and Plitt, "A multiple shooting algorithm for direct solution
of optimal control problems", IFAC Proceedings 17 (1984).

## Checking optimality

A solver stops when it can no longer improve its own discretized problem. Whether
that answer is a best trajectory of the real problem is a separate question, and
Pontryagin's principle answers it. Along a best trajectory there is a costate: a
price on each component of the state, saying how much the remaining cost would
change if that component were nudged. The solver's multipliers supply the
costate, and the report checks that it behaves as the theory requires.

| Row | What it asks |
| --- | --- |
| Costate equation | Do the prices evolve as the dynamics say they must? Each mesh interval is flown by the propagator with the model's own Jacobian |
| Hamiltonian: drift | Is the Hamiltonian, the running cost plus the priced rate of change of the state, constant over the flight? A model that depends on time changes it at a known rate, which is taken out first |
| Hamiltonian: distance from the price of flight time | Does it have the value the flight-time limits imply? Zero for a free flight time with no price on it |
| Thrust law | At every node, is the thrust the best allowed choice given the prices? |
| Transversality | Do the prices at the end line up with the end conditions? With a free start, also at the start |
| Complementarity | Does a limit carry a price only where the trajectory reaches it? |

The report also returns the switching functions, `optimality.switching`. With a
per-axis fuel cost an axis burns only while its switching function is outside
-1 to 1. With a delta-v cost the engine burns only while their combined length
exceeds 1, pointing against them. The [halo escape example](escape.md) plots them.

Two limits to keep in mind. The thrust is linear between nodes and cannot switch
instantly, so the Hamiltonian steps a little at each thrust switch; a smaller
`switch_resolution` in `solve` shrinks the step. And the conditions are necessary,
not sufficient: passing means no small change improves the trajectory.

## What each limit costs

Every limit in a problem has a price: how much the minimized quantity would drop
if the limit were loosened by one unit. The second table of the report lists them
in engineering units.

```python
print(optimality.price("Lunar keepout"))
print(optimality.price("Thrust limit, x axis"))
```

| Limit | Price is per |
| --- | --- |
| Each path and terminal constraint | Unit of its margin, such as km |
| Thrust limit on each axis, and on the magnitude | mm/s² |
| Shortest and longest flight, earliest and latest departure | Day |
| A fixed start or end | km of position and m/s of velocity, in the worst direction |

A limit the trajectory does not reach has a price of zero: loosening it changes
nothing. A large price marks the limit that shapes the answer, and the one worth
questioning first. Prices are slopes, good for small changes; for a large change,
solve again. They refer to what the solver minimized, which for the fuel costs
includes the small price on flight time (`time_tiebreak`).

## How accurate the answer is

A transcription replaces the dynamics with a polynomial on each mesh interval,
so the answer meets the equations of motion exactly only at its nodes. The
accuracy report, beside the feasibility and Pontryagin reports, says where the
error that leaves is largest and what would remove it.

For each interval it flies the solver's control through the shared propagator,
from the solver's state at the interval's start, and compares the end:

$$
e_k = \max_i \left| \phi_{t_k \to t_{k+1}}(x_k, u)_i - x_{k+1, i} \right|,
$$

nondimensional, and as a distance in km and a speed in m/s. This is the same
measure the mesh refinement in `solve` uses, so the two cannot disagree.

**Raise the order or split.** On a smooth stretch a polynomial's error on an
interval of length $h$ falls like $h^{p+1}$, so the cheap fix is more points
in the same interval. Across a thrust switch the control jumps and no
polynomial converges fast, so the fix is a split that puts the switch in a short
interval. The report marks each interval `"fine"`, `"raise the order"` or
`"split at the switch"`, finding switches with the same test the refinement
uses.

**A switch can hide from the state error.** The solver's control ramps across
the interval that holds a switch and its state follows that ramp exactly, so
$e_k$ can be at rounding level there while the answer is wrong: on a double
integrator nine intervals give a least time of 2.004 against the exact 2, with
every $e_k$ below 1e-9. So an interval that holds a switch and is wider than
`switch_resolution` of the flight is marked for a split whatever its $e_k$.

**The history.** Pass a `RefinementLog` to `solve` as its `callback`, and the
report lists every refinement pass: its mesh, its largest error, its cost, the
time taken so far and the order the error fell with since the last pass,
$\log(e_{j-1}/e_j) / \log(h_{j-1}/h_j)$ with $h$ the widest interval. On a
smooth problem at degree 3 that is 5 for Hermite-Simpson, 6 for Radau and 7
for Birkhoff. An order well below the method's says a switch or a corner, not
the degree, is what limits the accuracy.

**When refinement stops early.** Each pass cuts the intervals that are over
`mesh_tol` in proportion to the method's order. Where the answer has a corner
the mesh treats as smooth, the error falls far more slowly than that, and the
next mesh can be thousands of intervals that gain little. So from the second
refinement on, `solve` measures the order the largest error actually falls
with, $p = \log(e_{j-1}/e_j) / \log(N_j / N_{j-1})$ for $N$ intervals, and
stops when reaching `mesh_tol` at that rate would need more than
`max_intervals`, or when the error does not fall at all.

It judges only when the measurement means something: both passes match the
propagator to 1e-5 on every interval, both are more than 100 times over
`mesh_tol`, and their costs agree to 1e-5. Otherwise the two errors belong to
different trajectories, or to a mesh that is nearly there and only narrowing a
thrust switch. The electric escape at 120 days with its exhaust velocity held
below 29,420 m/s shows why the last condition matters: from 60 to 225
intervals its error looks to fall at an order of 1.1, yet each trajectory on
its own errs at the method's fifth order. The answer moved between the passes,
to one that runs near the keepout sphere, where the dynamics are fast.

A pass that does not converge keeps the answer before it, and a time limit
reached inside a pass returns the last answer that converged, still marked as
not finished. Either way the answer's `refinement` says why refinement
stopped, and the accuracy report prints it. It is not a promise that the
answer is accurate: the reports are what say what an answer is worth.

**Why each pass is quick.** Every pass after the first starts from the answer
before it, interpolated onto the finer mesh, as a warm start. The answer
carries its values but not the solver's multipliers, and IPOPT's own warm
start takes those as zero, which is far from where an interior-point method
wants to start. On the electric escape above, re-solving the 240-interval
answer on its own mesh took 531 iterations that way, and each pass cost as
much as a cold start that grew with the mesh: the pass to 733 intervals ran
past half an hour. So a warm start lets IPOPT estimate the multipliers itself,
from the barrier parameter for the bounds and by least squares for the
constraints, starting the barrier at 1e-6 with the guess kept on its bounds.
The same re-solve takes 60 iterations, and that escape refines to 909
intervals within `mesh_tol` in about three minutes, accurate and clear of the
keepout sphere.

**An answer that is not a trajectory.** A limit such as the Earth's surface
is held at the mesh points, so on a coarse mesh the solver can route a flight
through a body between two of them: a swing-by of the Earth that one interval
of half a day carries from the surface to millions of km. The propagator then
misses that interval by tens of units, nondimensional, and refining from such
an answer only chases it. So an answer that misses an interval by more than
1e-2 is neither refined nor returned. The first one is solved again once, cold,
from the guess, on its mesh with points added where its flight was fast: along
each missed interval the local time scale $|\dot x| / |\ddot x|$ (an orbit's
period over $2\pi$, a swing-by's time to pass its closest point) is integrated
into revolutions, and the interval is cut at every eighth. If that answer is a
trajectory, refinement goes on from it; if not, the solve fails with the status
`Not_Flown` and says why. A later pass that gives such an answer ends
refinement on the pass before it. Leaving a low lunar orbit with a 1,800 km
zone, the first answer, 209.6 m/s on 60 intervals, passes inside the Earth;
solved again on 93 intervals it is a trajectory, and it refines to 483.7 m/s on
394, which passes its checks. Answers that already fly are not touched.

**An answer that misses only its end.** Collocation holds the dynamics to its
mesh tolerance, and over a long, unstable flight that small gap can grow into a
miss at the end: a 40-day departure accurate on every interval to 1e-9 misses
its final distance by 0.8 km when flown. The mission front end then solves it
again by multiple shooting on about 30 arcs (`polish_by_shooting`), which flies
every arc by construction, and keeps that answer if it passes: there, 304.9 m/s
against 302.9, the price of holding the thrust on each arc.

**Pitfall.** The error is local. Small errors on every interval do not bound
how far a whole flight drifts in an unstable model; the feasibility report
checks that, by flying the whole control from the start. And the report is for
collocation: multiple shooting's arcs are flown by the propagator itself, so
their only discretization error is the integrator's.

Reference: M. A. Patterson, W. W. Hager and A. V. Rao, "A ph mesh refinement
method for optimal control", *Optimal Control Applications and Methods* 36
(2015), on choosing between a higher order and a split.

```python
import numpy as np

from orbitect.optimize import Cost, Guess, Problem, solve
from orbitect.verify.accuracy import RefinementLog, accuracy_report


class Hilltop:
    """A mass balanced on a hilltop with a force on it: x'' = x + u."""

    state_dim, control_dim = 2, 1

    def equations(self, t, x, u):
        return x[1], x[0] + u[0]

    def rhs(self, t, x, u):
        return np.array(self.equations(t, x, u))

    def jacobians(self, t, x, u):
        return np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0], [1.0]])


# Least time across it with |u| <= 2: full thrust one way, then the other.
hilltop = Problem(
    model=Hilltop(),
    x0=np.zeros(2),
    cost=Cost.TIME,
    control_lower=np.array([-2.0]),
    control_upper=np.array([2.0]),
    tf_bounds=(0.2, 10.0),
    xf=np.array([0.5, 0.0]),
)
t = np.linspace(0.0, 1.5, 20)
start = Guess(t, np.c_[t / 3.0, np.zeros(20)], np.zeros((20, 1)))

log = RefinementLog()
answer = solve(hilltop, start, 9, callback=log)
accuracy = accuracy_report(answer, log, method="hermite_simpson")
print(accuracy)
```

## How far to trust an answer

- **The feasibility report says whether it can be flown.** It does not say whether
  it is the best.
- **The Pontryagin report says whether it is a local optimum.** It cannot rule out
  a better trajectory of a different kind.
- **Every solve is local.** It returns the best trajectory near its starting
  point. Compare it with the scan's baseline, and try more than one start.

## For the front end

Everything on this page is a plain call that returns plain data. Each result
has a `summary()` or `rows()` whose keys end in their unit and whose values go
straight into JSON.

| Call | Returns | Time |
| --- | --- | --- |
| `scan_burns(problem, delta_vs, waits)` | A `BurnScan`: `candidates`, `arrivals()`, `cheapest()`, `frontier()`, `rows()` and `complete` | About 0.25 s for each candidate that coasts 100 days, and a hundredth of that for one that ends at once: 32 small burns from the halo in 8 s, 9 direct ones in 0.1 s |
| `scan.refine(candidate)` | A `BurnCandidate` with a smaller burn | About 0.4 s a trial: 5 s at 12 trials, up to 2 minutes at the default 300 |
| `scan.trade(flight_times)` | One `BurnCandidate` per flight-time limit | One `refine` per limit: 15 s for two limits at 12 trials |
| `scan.rows(candidates)` | One dictionary per candidate: `delta_v_ms`, `burn_start_days`, `burn_hours`, `direction`, `flight_days`, `outcome` | Instant |
| `map_departures(problem, period)` | A `DepartureMap`: `rows()`, `aims(...)`, `trade(...)` (a `BurnScan`) and `complete` | About 10 s, then 1 s an aim |
| `solve(problem, guess)` | A `Solution`: `summary()`, `rows()`, `measures()`, `success` | 9 s for the reference escape with Hermite-Simpson (306 nodes), 6 s with Radau; 0.3 s for the short transfer above. Single-engine and no-keepout solves can take minutes |
| `solve_indirect(problem, seed)` | A `Solution`, with a mesh point at every switch | 10 s for the short transfer above |
| `solve_shooting(problem, guess)` | A `ShootingSolution`: a `Solution` with `defect`, `infeasibility`, `optimality` and `growth`, and the same `summary()` and `rows()` | 1 to 3 s for a transfer with a closed form, 30 s for a direct exit, 1 to 3 minutes for a two-month low-energy flight. Takes `max_seconds` and `progress`; cut short it has status `TIMED_OUT` and holds where it was |
| `shooting_mesh(problem, guess)` | Node times as fractions of the flight, from 0 to 1 | About 1 s |
| `feasibility_report(solution)` | A `FeasibilityReport`: `passed`, `rows()`, `summary()`, and the flown `t` and `x` | 0.3 s |
| `pontryagin_report(solution)` | A `PontryaginReport`: `passed`, `rows()`, `price_rows()`, `summary()`, and `switching` | 0.5 s |
| `accuracy_report(solution, log)` | An `AccuracyReport`: `passed`, `verdict`, `worst`, `to_split`, `to_raise`, `rows()` (one per interval: `interval`, `start_days`, `end_days`, `error`, `position_km`, `velocity_ms`, `switch`, `width_fraction`, `advice`), `pass_rows()` (one per refinement pass: `pass`, `intervals`, `widest_fraction`, `error`, `cost`, `elapsed_s`, `observed_order`), `stopped` (why refinement stopped early, or empty) and `summary()` | As long as the feasibility report: one flight per interval, 0.3 s for the escape |
| `RefinementLog()` | A recorder to pass to `solve` as `callback`; its `passes` hold the history | Instant |

Times are for one core of a current laptop-class machine.

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `solution.summary()` | `converged`, `status`, `refinement` (why mesh refinement stopped early, or empty), `iterations`, `nodes`, `mesh_intervals`, `cost`, `minimized`, `delta_v_ms`, `per_axis_effort_ms`, `thrust_energy_m2s3`, `flight_days`, `departure_days`; with a mass `propellant_fraction`; for instant burns `burns`, each with `t_days`, `delta_v_ms` and `size_ms` |
| `shooting.summary()` | Everything in `solution.summary()`, and `arcs`, `defect_km`, `defect_ms`, `optimality`, `largest_arc_growth` |
| `solution.rows()` | One per node: `t_days`, `state`, `control`, `acceleration_ms2`, `position_km`, `velocity_kms`; with a mass `mass_fraction`. These are the solver's nodes. Draw the flown trajectory from the feasibility report's `t` and `x` |
| `report.rows()` | One per check: `name` (with its unit in square brackets), `desired`, `value`, `passed` |
| `feasibility.summary()` | `passed`, `verdict`, `checks`, `average_position_error_km`, `largest_position_error_km`, `endpoint_position_error_km`, `average_velocity_error_ms`, `endpoint_velocity_error_ms` |
| `optimality.summary()` | `passed`, `verdict`, `checks`, `prices`, `hamiltonian_expected` |
| `optimality.price_rows()` | One per limit: `name`, `active`, `value`, `unit`. Prices come in different units, so each row names its own |

`converged` says the solver finished. Whether the answer can be flown and
whether it is a local optimum are the two reports' `passed`.

**Time limits and progress.** The calls that can run long take the same two
optional settings:

| Setting | Meaning |
| --- | --- |
| `max_seconds` | Wall-clock limit. The work is done in units (one candidate flown, one family member found) and the clock is checked between them. A family's walk also carries the limit into each unit: into every correction and every trial orbit it flies, so a walk stops within a fraction of a second of its limit even when one orbit alone would take minutes. A call returns what it has, with `complete` False |
| `progress` | A callable handed a `ProgressUpdate` after each unit: `done`, `total` (None where it is not known in advance), `message`, `elapsed_s` and `fraction` |

They are on `scan_burns`, `map_departures`, `continue_family`, `compute_family`
and `manifold`. A scan cut short holds the candidates it flew; a family holds
the members it reached, each with its stability, and gives the reason in
`reason`; a departure map marks what it did not reach as `"not flown"`.
`compute_family` raises `TimeLimitReachedError` only if the limit runs out while a
parent family is still being walked, when there is nothing of the family asked
for to return.

A limit can be set around any block of code that flies trajectories:

```python
from orbitect.propagate import PropagationError, time_limit

with time_limit(5.0):
    ...  # a propagation still running after five seconds raises PropagationError
```

`time_limit(None)` does nothing, and a block inside another cannot extend the
outer limit. Correctors treat the error as a trial orbit that could not be
flown, which is how a family's walk uses it.

`solve` predates this and keeps its own names: `max_seconds`, after which the
result has `success` False and the status `Maximum_WallTime_Exceeded`, and
`callback(solution, error)`, called after each mesh refinement. `refine` and
`trade` are bounded by `max_trials`.

## Known limits

- A ceiling on exhaust velocity close to the engine's lowest is hard to reach
  from far away. On the escape, 5,000 m/s (against a lowest of 2,546) did not
  converge in fifteen minutes from the answer without a ceiling, and 6,000 m/s
  took thirteen from the 8,000 m/s answer. Higher ceilings solve in minutes
  from the answer without one. The test suite checks a step down and a step
  up from a stored 8,000 m/s answer; the cold 8,000 m/s solve is an opt-in
  benchmark (`ORBITECT_BENCHMARKS=1`, and `ORBITECT_STORE=1` to rewrite the
  stored answer), because it takes minutes.
- A failed integration while the mesh is checked between refinements stops
  `solve` with a `PropagationError` instead of returning an unconverged
  answer.
- Collocation does not converge from seeds for long, low-energy flights. Use
  `solve_shooting` for those. It refines the flight it is given and does not
  jump to a longer, cheaper one; the scan's `trade` and `map_departures` are
  how those are found.
- Solves for a single steerable engine are the slowest and least robust.
- Minimum time with a mass in the model and a thrust reversal: the trajectory is
  sound and passes the feasibility report, but the solver's multipliers at the
  reversal are not reliable, so the Pontryagin report can fail it. For the
  constant-power engine minimum time is refused for that reason.
- A limit on the size of an instant burn is a bound for the solver, not a
  modeled engine limit: the Pontryagin report assumes no burn reaches it.
- Where a coast before the first burn costs nothing, as when leaving a circular
  orbit for another with the flight time free, only the small price on flight
  time says when to start. The delta-v comes out right, but such solves are
  slow and the flight may begin with a coast it does not need. Aim at a point
  of the target orbit instead of the orbit as a whole, or fix the flight time.
- Instant-burn solves need a starting guess of roughly the right duration. In
  the Hohmann test the solver finds the transfer from a guess 20 percent too
  long, and can fail or return a dearer answer from one 60 percent too long.
  The Pontryagin report flags the dearer ones.
- Several starts make a poor local optimum less likely, not impossible. Finding
  the best of all optima is the job of the global search planned for a later
  phase.
- Without a keepout sphere, direct-exit solves can fail near the Moon, where the
  dynamics are stiff.
- The default model is the Earth-Moon CR3BP, which has no Sun. The Sun matters
  beyond about a million km from Earth, and for every low-energy route; pass
  `model=BCR4BP.from_system(...)` to add it. See
  [higher-fidelity models](fidelity.md) for what changes.
