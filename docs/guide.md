# Designing a trajectory

This page is the working guide to the optimizer: the steps, every setting you can
change, and how far to trust the answer. The [MOONSET page](moonset.md) is the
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

```python
import numpy as np

from orbitect.core import units
from orbitect.optimize import scan_burns, solve
from orbitect.verify.benchmarks import moonset_problem
from orbitect.verify.feasibility import feasibility_report

day = float(units.days_to_nd(1.0))  # one day, in the model's time unit
ms = float(units.velocity_to_nd(1e-3))  # one m/s, in the model's velocity unit

problem = moonset_problem(max_days=60)
scan = scan_burns(
    problem,
    delta_vs=np.array([250, 275, 300]) * ms,
    waits=[0.0],
    directions=[[1, 0, -1], [1, 0, 0], [0, 0, -1]],
)
solution = solve(problem, scan.guess(scan.cheapest()))
report = feasibility_report(solution)

print(solution.measures())
print(report)
```

## Settings

Everything that shapes an answer is a named setting with a default. Nothing that
matters to a design is fixed inside the code.

### The mission: `moonset_problem`

The disposal problem from the MOONSET benchmark, with its choices exposed.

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

### Any problem: `Problem`

`moonset_problem` returns a `Problem`, and you can build one directly for any
model. `problem.replace(...)` changes any setting on an existing problem.

| Setting | Meaning |
| --- | --- |
| `model` | The dynamics; any controlled model |
| `x0` | Starting state |
| `cost` | `Cost.DELTA_V`, `Cost.L1_CONTROL`, `Cost.CONTROL_ENERGY` or `Cost.TIME` |
| `control_lower`, `control_upper` | Limits on each thrust component |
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

### The scan: `scan_burns`

| Setting | Default | Meaning |
| --- | --- | --- |
| `delta_vs` | required | Burn sizes to try |
| `waits` | required | When to burn, as time after the start. Spread over one period to try every point on an orbit |
| `directions` | `"velocity"` | Along and against the velocity, or a list of fixed directions |
| `max_flight_time` | the problem's limit | Longest flight to allow. Cheap trajectories are often slow |
| `rtol`, `atol` | 1e-10, 1e-12 | Integrator tolerances for the search |

### The solve: `solve`

| Setting | Default | Meaning |
| --- | --- | --- |
| `mesh` | 60 even intervals | Starting mesh; `guess.mesh` reuses a guess's own grid |
| `mesh_tol` | 1e-9 | Every interval must match the propagator this closely |
| `switch_resolution` | 0.001 | Thrust switches are narrowed to this fraction of the flight |
| `max_refinements` | 10 | Refinement passes allowed |
| `tol`, `max_iter` | 1e-8, 3000 | IPOPT's convergence tolerance and iteration limit |
| `max_seconds` | none | Wall-clock limit on the whole solve. If it runs out, the result is marked as failed with the status `Maximum_WallTime_Exceeded` |

### The check: `feasibility_report`

| Setting | Default | Meaning |
| --- | --- | --- |
| `position_tol`, `velocity_tol` | 1e-4 (39 km, 0.1 m/s for Earth-Moon) | Largest acceptable gap between the solver's trajectory and the flown one |
| `samples` | 4 | Points checked inside each mesh interval |
| Each constraint's `tolerance` | 1e-6 (0.39 km for Earth-Moon) | Violation still counted as met on the flown path |

## Scanning for cheap trajectories

A solver refines the kind of trajectory it is given. It does not discover a
different kind. The scan is how different kinds get found: it flies a single burn
of each size, at each time, through the propagator and reports what arrives. It
optimizes nothing, so it is fast and cannot get stuck.

Take the same halo with the keepout sphere removed and a longer flight allowed:

```python
from orbitect.orbits.catalog import load_orbit

open_problem = moonset_problem(keepout_km=None, max_days=100)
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

Scans apply to any problem with a goal region: escapes, arrivals at a target zone,
or changes of energy. They are not limited to disposal.

## How far to trust an answer

- **The feasibility report says whether it can be flown.** It does not say whether
  it is the best.
- **Every solve is local.** It returns the best trajectory near its starting
  point. Compare it with the scan's baseline, and try more than one start.
- **Optimality checks** (costates and Pontryagin's conditions) come with Phase 3.
  They confirm a local optimum; they cannot rule out a better one elsewhere.

## Known limits

- Seeds for long, low-energy flights do not yet converge in the optimizer. The
  scan finds and verifies them; refining them is parked as an
  [open problem](https://github.com/ajamespala/orbitect/blob/main/docs/roadmap.md#open-problems) for the methods of later phases.
- Solves for a single steerable engine are the slowest and least robust.
- Without a keepout sphere, direct-exit solves can fail near the Moon, where the
  dynamics are stiff.
- The model is the Earth-Moon CR3BP. It has no Sun, which matters beyond about a
  million km from Earth.
