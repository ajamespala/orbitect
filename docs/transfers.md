# Transfers between orbits

From one periodic orbit of the Earth-Moon system to another: what does it cost
and how long does it take? `design_transfer` searches for ways across, with
where to leave the first orbit and where to arrive on the second as part of
the search, and lays them out by flight time. This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/orbit_transfers.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/orbit_transfers.ipynb)).

Three results first. All are in the circular restricted three-body problem,
with burns that act in an instant; propellant is for a 1,000 kg vehicle at
320 s, by the rocket equation, which is exact for such burns.

**Between two libration-point orbits.** From the L1 Lyapunov orbit to the L2
Lyapunov orbit at a Jacobi constant of 3.15:

| Route | Delta-v | Flight time | Propellant | Checks |
| --- | --- | --- | --- | --- |
| Direct | 300.0 m/s | 4 days | 91.2 kg | Both reports pass |
| Direct | 144.4 m/s | 6 days | 45.0 kg | Both reports pass |
| Direct | 64.1 m/s | 9 days | 20.2 kg | Both reports pass |
| Along the manifolds | 0 m/s | 28.2 days | 0 kg | The two legs meet at the section |

Time buys delta-v all the way down to nothing: the slow route rides the first
orbit's unstable manifold onto the second's stable one.

**From an L2 halo to a butterfly orbit.**

| Route | Delta-v | Flight time | Propellant | Checks |
| --- | --- | --- | --- | --- |
| Direct, two burns | 476.0 m/s | 2 days | 140.7 kg | Both reports pass |
| Direct, two burns | 411.6 m/s | 3 days | 122.9 kg | Both reports pass |
| Direct, three burns | 376.1 m/s | 5 days | 112.9 kg | Both reports pass |
| Along the halo's manifold, one burn on arrival | about 700 m/s | 44 days | | A seed only; see below |

Here the slow route is no bargain. This butterfly is stable, so nothing
arrives at it for free, and the halo's manifold passes it at high relative
speed. The two orbits' Jacobi constants differ by 0.04, which a burn where the
vehicle is fast could supply for tens of metres per second, so cheaper
transfers than those found very likely exist; finding them is listed under
[known limits](#known-limits).

**From the Gateway's orbit to a low lunar orbit.** From the 9:2
near-rectilinear halo orbit to a circular orbit 100 km above the Moon, in any
plane:

| Leave the orbit | First burn | Second burn | Total | Flight time | Propellant |
| --- | --- | --- | --- | --- | --- |
| A day before its close pass | 75 m/s | 644 m/s | 719 m/s | 0.9 days | 204.7 kg |
| At its far point | 27 m/s | 654 m/s | 681 m/s | 3.2 days | 195.0 kg |
| Optimized by shooting | | | 668 m/s | 4.4 days | 191.7 kg |
| Two days after the far point | 32 m/s | 649 m/s | 681 m/s | 4.8 days | 195.1 kg |

The second burn, which turns a fast pass into a circular orbit, is nearly the
same whenever the vehicle leaves: it is set by the difference in energy
between the two orbits, and no route with instant burns avoids it. Riding the
orbit's own fall toward the Moon saves the first burn, tens of metres per
second, and that is all the dynamics offer here. The published range for this
transfer is 650 to 750 m/s.

## Direct routes: a coast with a burn at each end

**The idea.** Leave the first orbit at a point $x_a(\tau_a)$ with one burn,
coast for a time $T$, and match the second orbit's velocity at $x_b(\tau_b)$
with another. The coast solves a two-point boundary value problem: find the
velocity $v_0$ after the first burn such that

$$
r(T;\, r_a, v_0) = r_b .
$$

It is Lambert's problem with three-body dynamics. Newton's method solves it
with the state transition matrix $\Phi$ of the coast, $\delta v_0 =
-\Phi_{rv}^{-1}\,(r(T) - r_b)$, started from the two-body Lambert solution
about the Moon. The cost is $|v_0 - v_a| + |v_b - v(T)|$. A scan over
$(\tau_a, \tau_b, T)$ maps it: a porkchop plot with three-body dynamics.

**Pitfalls.** Newton's method converges only near an answer. A cell whose
two-body guess is too far off is missing from the map, not ruled out, and long
flights lose the most cells. The grid decides which valleys are seen.

```python
import numpy as np

from orbitect.apps.orbit_transfers import scan_two_burn, two_burn_arc
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate

model = CR3BP(EARTH_MOON.mu)
day = float(units.days_to_nd(1.0))
halo, butterfly = load_orbit("halo_l2_southern"), load_orbit("butterfly_northern")

# One coast: from the halo's stored state to where the halo itself is two
# days later. The answer is the halo's own velocity, found from a wrong guess.
later = propagate(model, halo.x0, (0.0, 2.0 * day)).x[-1]
found = two_burn_arc(model, halo.x0, later[:3], 2.0 * day, 1.02 * halo.x0[3:])
print(np.abs(found - halo.x0[3:]).max())

# A small map: three points on each orbit, one flight time.
scan = scan_two_burn(model, halo, butterfly, [3.0 * day], points=3)
for row in scan.rows():
    print({key: round(value, 1) for key, value in row.items()})
```

## Refinement: free ends, checked like any other answer

Each flight time's best coast becomes an optimal control problem with burns
that act in an instant: least delta-v for that flight time. Two things are
freed that the scan held to its grid.

- **Where to leave.** The start may slide along the first orbit, half a period
  either way. This is the problem's departure window, from the
  [guide](guide.md).
- **Where to arrive.** The arrival point is a constant the solver chooses,
  carried as an extra state (see [bigger problems](problems.md)), and the end
  state is held on the second orbit at that point. The orbit is given to the
  solver as a table of its state against time along it, dense where the orbit
  is fast.

The solver may also add a burn in between where that is cheaper, as it did for
the five-day flight to the butterfly. The answer is flown by the feasibility
report, which also measures how far the end state is from the second orbit,
and checked against Pontryagin's conditions: the primer vector's test for each
burn, and the two conditions that say sliding either end would not pay.

For the L1 to L2 Lyapunov transfer in six days, refinement moves the departure
by 3.5% of a revolution and the arrival by 5%, and lowers the scan's 163.2 m/s
(on a grid of six points an orbit) to 144.4 m/s.

## Low-energy routes: riding the manifolds

**The idea.** An unstable orbit has trajectories that leave it for nothing
(its unstable manifold), and another has trajectories that arrive for nothing
(its stable manifold). Cut both by a plane, a Poincaré section: each is a
curve on it, and where the curves cross the transfer is free. The
[families page](families.md) has the theory; `design_transfer(section=...)`
runs that search and lists each crossing beside the direct routes.

When the second orbit is stable, as this butterfly is, it has no manifold to
arrive along. `manifold_seeds` then looks for the next best thing: the first
orbit's manifold is a surface, the second orbit a closed curve, and a surface
and a curve in space meet at isolated points. Each is a transfer with one real
burn, on arrival. `design_transfer` with a section does not search a stable
orbit's manifolds: it adds a row of kind `low-energy: not searched` that names
the stable orbit, and the same sentence in the trade's `notes`.

**Pitfalls.** A manifold route takes weeks to months, and its flight is
sensitive: an error grows as the manifold itself does. A route found in this
model has to survive the Sun, which the [fidelity page](fidelity.md) shows it
often does not as aimed. A nearly stable orbit, such as a near-rectilinear
halo, has no manifold worth riding.

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body
Problem and Space Mission Design* (2011), chapters 4 and 5.

## Arriving on a circular orbit about the Moon

A low lunar orbit is not a periodic orbit of the three-body problem, and a
mission rarely cares which point of it, or even which plane, it arrives in. So
it is a set of three end conditions, `CircularOrbit(radius_km)`: at the
radius, with no speed along the radius, at circular speed in a frame that does
not turn (the rotating frame's velocity plus the frame's own turning).

`descent_seeds` finds, from each of several places on the first orbit, the
burn along or against the velocity whose next closest pass of the Moon is at
that radius; a second burn there makes the orbit circular. `optimize_descent`
then frees the place and the direction of the first burn and minimizes the
total, by shooting: the coast is flown by the propagator every time.

```python
from orbitect.apps.orbit_transfers import CircularOrbit, descent_seeds

nrho = load_orbit("nrho_9_2_l2_southern")
low_lunar = CircularOrbit(1737.4 + 100.0, "Low lunar orbit")
to_ms = 1e3 * float(units.velocity_to_kms(1.0))
for seed in descent_seeds(model, nrho, low_lunar, points=4):
    first, second = (np.linalg.norm(burn) * to_ms for burn in seed.burns)
    print(f"{seed.flight_time / day:4.1f} days: {first:5.1f} + {second:5.1f} m/s")
```

Why shooting and not collocation here: a coast that ends in a fast pass a
hundred kilometres above the surface is what collocation with instant burns
handles worst. Refined that way, the burns scattered into many small ones and
the solve did not settle in three minutes. Shooting with a fixed pair of burns
is quick and always flyable, but it carries no costates, so these rows have no
Pontryagin report.

## Settings

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `design_transfer` | `flight_days` | 3, 6, 10 | Flight time of each direct route |
| | `points` | 12 | Points tried on each orbit by the scan |
| | `refine` | `True` | Refine each flight time's best coast and check it |
| | `section` | none | Look for manifold routes on this Poincaré section |
| | `manifold_days` | 30 | Longest flight of either manifold leg |
| | `mass_kg`, `isp_s` | none, 320 | The vehicle, for propellant |
| | `floor_km` | none | Closest allowed approach to the Moon's center |
| | `max_seconds`, `progress` | none | Time limit and progress reports |
| `scan_two_burn` | `points`, `floor_km` | 12, none | As above |
| `two_burn_arc` | `tol` | 1e-9 (0.4 m) | Allowed miss at the end |
| | `max_iterations` | 12 | Newton steps |
| `refine_two_burn` | `mesh`, `method` | 30, Radau | The transcription |
| | `max_burn` | 2 (2 km/s) | Largest single burn |
| `manifold_seeds` | `duration` | required | Longest flight along the manifold |
| | `starts` | 24 | Points round the orbit to leave from |
| | `offset_km` | 200 | Step off the orbit; larger leaves sooner |
| | `near_km` | 5,000 | How close a pass must come to count |
| | `keep` | 4 | Most seeds returned |
| `descent_seeds` | `points` | 12 | Places on the orbit to leave from |
| | `max_burn_ms` | 300 | Largest first burn considered |
| `optimize_descent` | `max_iterations` | 60 | Iterations of the optimizer |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `design_transfer(departure, arrival)` | An `OrbitTransferTrade`: `options`, `rows()`, `summary()`, `cheapest()`, `of_kind()`, `scan`, `complete` | Minutes: the scan is 0.7 s a cell (150 s at 8 points and 3 flight times), each refinement 10 to 60 s, the manifold search 10 s. Takes `max_seconds` and `progress` |
| `scan_two_burn(model, departure, arrival, flight_times)` | A `TwoBurnScan`: `delta_v`, `best()`, `rows()`, `complete` | 0.7 s a cell. Takes `max_seconds` and `progress` |
| `two_burn_arc(model, start, end_position, flight_time, velocity)` | The velocity that starts the coast, or `None` | 0.1 s |
| `refine_two_burn(model, departure, arrival, seed)` | A `Solution`; the arrival point is its constant `"Arrival point"` | 10 to 60 s |
| `manifold_seeds(model, departure, arrival)` | A list of `TwoBurn` coasts, cheapest first | 10 s. Takes `max_seconds` and `progress` |
| `descent_seeds(model, departure, target)` | A list of `TwoBurn` descents | 0.5 s a place |
| `optimize_descent(model, departure, target, seed)` | A `TwoBurn`, the seed or a cheaper one | 40 s |
| `orbit_tables(model, orbit)` | Six tables of the orbit's state against time along it | 0.2 s |
| `CircularOrbit(radius_km)` | A target: `conditions(model, system)` gives its three end conditions | Instant |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `orbit_trade.rows()` | One per option: `kind` (`direct` or `low-energy`), `name`, `delta_v_ms`, `flight_days`, `burns`, `propellant_kg`, `flyable`, `optimal`, `seed_delta_v_ms`, `note` |
| `orbit_trade.summary()` | `complete`, `options`, and for each kind found `direct_delta_v_ms`, `direct_flight_days`, `direct_propellant_kg`, `low_energy_delta_v_ms`, `low_energy_flight_days`, `low_energy_propellant_kg`; then `all_checks_passed` and `notes`, what the search left out and why |
| `two_burn_scan.rows()` | One per coast: `flight_days`, `departure_days`, `arrival_days`, `delta_v_ms`, `first_burn_ms`, `second_burn_ms`, `closest_km` |

Draw a direct route from its option's `solution` (through the feasibility
report's flown `t` and `x`), and a manifold route from its `connection`, as
the free transfers of the families page are drawn.

## Known limits

- **Low-energy routes into a stable orbit are not found.** The manifold search
  needs both orbits unstable, at one Jacobi constant for a free transfer.
  `manifold_seeds` finds one-burn passes into any orbit, but those found for
  the halo and butterfly cost about 700 m/s after 44 days, dearer than the
  direct routes, and collocation cannot refine a coast that long and that
  sensitive (the roadmap's open problem). Multiple shooting can, but does not
  yet take a free arrival point.
- **Cheaper halo to butterfly transfers very likely exist.** The orbits'
  Jacobi constants differ by 0.04, which a burn at high speed supplies for tens
  of metres per second; the best found here is 376 m/s. The scan's two-body
  guesses reach few long flights.
- **Arrivals on a circular orbit are shot, not collocated**, with two burns
  and no Pontryagin report. Five of seven descents tried were not improved by
  the optimizer, which uses finite differences of a flown coast.
- **Instant burns only.** A low-thrust version of each route, and so "with
  the vehicle's mass" in the sense of a mass carried through the dynamics, is
  not here: an instant-burn optimum does not yet start an engine's solve. For
  instant burns the rocket equation gives the propellant exactly.
- Every answer is local to its seed, and the model is the CR3BP: no Sun, no
  eccentricity of the Moon's orbit.
- The scan is slow, 0.7 s a cell, because every Newton step flies the coast
  with its transition matrix.
