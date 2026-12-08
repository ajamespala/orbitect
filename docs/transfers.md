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
| Direct, three burns, by shooting | 363.7 m/s | 6 days | 109.4 kg | Flown |
| Direct, three burns, by shooting | 289.4 m/s | 10 days | 88.1 kg | Flown |
| Direct, three burns, by shooting | 504.6 m/s | 14 days | 148.6 kg | Flown |
| Direct, three burns, by shooting | 505.6 m/s | 20 days | 148.9 kg | Flown |
| Along the halo's manifold, one burn on arrival | 700 to 940 m/s | 42 to 45 days | | Seeds only; see below |

The rows from 6 days on are refined by multiple shooting from a scan of six
points an orbit; each is a local optimum from its own seed, which is why 14
days is dearer than 10. With the flight time left free, the 10-day route
settles at 10.4 days and 288.9 m/s: longer is not cheaper along that route.

Here the slow route is no bargain. This butterfly is stable, so nothing
arrives at it for free, and the halo's manifold passes it at high relative
speed. The two orbits' Jacobi constants differ by 0.04, which a burn where the
vehicle is fast could supply for tens of metres per second, so cheaper
transfers than those found very likely exist; what was tried is listed under
[known limits](#known-limits).

The six-day route with an engine in place of instant burns, on 1,000 kg at a
specific impulse of 2,000 s, with the mass carried through the dynamics:

| Engine | Propellant | Against instant burns | Checks |
| --- | --- | --- | --- |
| Instant burns, rocket equation | 18.37 kg | | Flown |
| 10 N | 18.45 kg | 0.4% more | Flown |
| 2 N | 18.85 kg | 2.6% more | Flown |

Without the mass in the model the same engines need 365.2 and 373.3 m/s
against 363.7. A weaker engine spreads each burn over hours, away from the
place where it does most, and pays for it.

**From the Gateway's orbit to a low lunar orbit.** From the 9:2
near-rectilinear halo orbit to a circular orbit 100 km above the Moon, in any
plane:

| Leave the orbit | First burn | Second burn | Total | Flight time | Propellant |
| --- | --- | --- | --- | --- | --- |
| A day before its close pass | 75 m/s | 644 m/s | 719 m/s | 0.9 days | 204.7 kg |
| At its far point | 27 m/s | 654 m/s | 681 m/s | 3.2 days | 195.0 kg |
| At its far point, by multiple shooting | 15 m/s | 654 m/s | 668.5 m/s | 3.2 days | 191.9 kg |
| Optimized by shooting | | | 668 m/s | 4.4 days | 191.7 kg |
| Two days after the far point | 32 m/s | 649 m/s | 681 m/s | 4.8 days | 195.1 kg |

The second burn, which turns a fast pass into a circular orbit, is nearly the
same whenever the vehicle leaves: it is set by the difference in energy
between the two orbits, and no route with instant burns avoids it. Riding the
orbit's own fall toward the Moon saves the first burn, tens of metres per
second, and that is all the dynamics offer here. The published range for this
transfer is 650 to 750 m/s. There is no low-energy row for this pair: the
insertion is the difference in energy between a fast pass and a circular
orbit, and waiting does not shrink it.

The 3.2-day descent with an engine at 320 s and its mass in the dynamics: a
2 kN engine spends 192.1 kg and a 500 N one 195.8 kg, against 191.9 kg for
instant burns. The insertion takes five minutes at 2 kN and twenty at 500 N,
and the longer burn is the less efficient.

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

## Multiple shooting with both ends free, and engines

**The idea.** Collocation with instant burns is quick for a flight of a few
days. For a week and more, for a pass close to the Moon and for an engine, the
refinement is done by multiple shooting (the [escape page](escape.md) has the
method): the flight is cut into arcs, each flown by the propagator, with the
states at the nodes as unknowns and the arcs required to join. Two things were
added so that it can pose a transfer.

- *A start the solver chooses.* The arrival point is a constant carried in the
  state. Its starting value $c$ joins the unknowns, between its bounds. The
  first arc starts from $x_0(\varphi, c)$, the point at phase $\varphi$ of
  the departure window with the chosen components put in, so its end moves
  with $c$ by the columns of the arc's state transition matrix that belong to
  those components:

  $$
  \frac{\partial x(t_1)}{\partial c} = \Phi(t_1, t_0)\,[\,:, \text{chosen}\,] .
  $$

  Every other arc is unchanged, and the end conditions read the constant from
  the last node like any other state.
- *A cost at the end.* $J = \phi(x(t_f))$, with its gradient through the last
  node.

**Engines.** An instant-burn answer starts the same transfer with an engine:
each burn is spread over the stretch the engine needs for it at four fifths of
full thrust, cut into `burn_arcs` arcs of held thrust so that the direction
can turn, and the solve goes on from there. With a specific impulse the mass
is a state, and the delta-v cost is the thrust paid for, which is the exhaust
velocity times the propellant: least delta-v is least propellant.

**Pitfalls.** A shooting answer is a local optimum of its own discrete
problem, from its seed. It is flown and checked by the feasibility report, but
it has no costates, so there is no Pontryagin report. A burn at the very end
of a flight needs its whole length before the end. A cost at the end is found
through every arc and settles more slowly than the delta-v cost, which is
exactly linear in the unknowns; for propellant, use the delta-v cost with the
mass in the model.

Reference: Bock and Plitt, "A multiple shooting algorithm for direct solution
of optimal control problems", IFAC Proceedings 17 (1984).

```python
from orbitect.apps.orbit_transfers import refine_two_burn

seed = scan.best(0)
instant = refine_two_burn(model, halo, butterfly, seed, method="shooting")
print(f"{instant.delta_v_ms:.0f} m/s in {instant.duration_days:.0f} days")
```

The engine's solve starts from that answer and takes a minute or more, so it
is shown here and not run with the page:

```{code-block} python
engine = refine_two_burn(
    model, halo, butterfly, seed, method="shooting",
    start=instant, thrust_n=10.0, mass_kg=1000.0, isp_s=2000.0,
)
print(f"{1000.0 * engine.propellant_fraction:.1f} kg")
```

`design_transfer(..., method="shooting", thrust_n=10.0, mass_kg=1000.0)` does
both for every direct route and sets the engine's row beside the instant
burns'. The engine row's delta-v is what the rocket equation makes of its
propellant, so the two compare directly.

Times, measured: the six-day route to the butterfly refines in 12 s and the
ten-day one in two and a half minutes, where collocation ran past fifteen
minutes without settling; each engine solve takes 20 to 50 s; the descent to
low lunar orbit takes 10 s with instant burns and four minutes with an engine.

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
is quick and always flyable. When these rows were made it carried no costates,
so they have no Pontryagin report; a shooting answer now carries them (see
the [guide](guide.md)).

`refine_two_burn(..., method="shooting")` takes a circular orbit too: the
three end conditions replace the arrival point, the departure still slides,
and a burn may fall at any node. From the far point it finds the same 668 m/s
as `optimize_descent`, in 10 s, and it is the way to an engine's descent.

## Settings

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `design_transfer` | `flight_days` | 3, 6, 10 | Flight time of each direct route |
| | `points` | 12 | Points tried on each orbit by the scan |
| | `refine` | `True` | Refine each flight time's best coast and check it |
| | `section` | none | Look for manifold routes on this Poincaré section |
| | `manifold_days` | 30 | Longest flight of either manifold leg |
| | `mass_kg`, `isp_s` | none, 320 | The vehicle, for propellant |
| | `method` | Radau | How direct routes are refined; `"shooting"` for multiple shooting |
| | `thrust_n` | none | An engine to solve each refined route again with, by shooting |
| | `floor_km` | none | Closest allowed approach to the Moon's center |
| | `max_seconds`, `progress` | none | Time limit and progress reports |
| `scan_two_burn` | `points`, `floor_km` | 12, none | As above |
| `two_burn_arc` | `tol` | 1e-9 (0.4 m) | Allowed miss at the end |
| | `max_iterations` | 12 | Newton steps |
| `refine_two_burn` | `mesh`, `method` | 30, Radau | The transcription, or `"shooting"` |
| | `max_burn` | 2 (2 km/s) | Largest single burn |
| | `start` | none | An earlier answer to start from, such as the instant-burn one |
| | `burn_arcs` | 4 | Arcs of held thrust for each burn, with an engine |
| `transfer_problem` | `thrust_n`, `mass_kg`, `isp_s` | none, 1,000, none | One engine; with `isp_s` the mass is carried |
| | `flight_slack` | 0 | How far the flight time may move from the seed's, as a fraction |
| | `flight_bounds` | none | Shortest and longest flight, in place of the slack |
| | `points` | 81 | Points of the starting guess |
| `solve_shooting` | free start values, `Cost.END` | | Taken from the problem, as collocation takes them |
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
| `refine_two_burn(model, departure, arrival, seed)` | A `Solution`; the arrival point is its constant `"Arrival point"`. With `method="shooting"` a `ShootingSolution`, for instant burns or an engine | 10 to 60 s; by shooting 10 s to 4 minutes. Takes `max_seconds`, and `progress` by shooting |
| `transfer_problem(model, departure, arrival, seed)` | The transfer as a `Problem` and a `Guess`, to solve another way | 0.2 s |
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
  Three things were tried for the halo and the butterfly. `manifold_seeds`
  finds one-burn passes that cost 700 to 940 m/s after 42 to 45 days; multiple
  shooting from them, with a burn allowed at every node, had not joined its
  arcs after twelve minutes, because a pass that misses the orbit by
  thousands of kilometres is far from any transfer. Scans at 14, 20 and 28
  days refine to 505, 506 and 762 m/s, dearer than 10 days. And the 10-day
  route with its flight time free stops at 10.4 days.
- **Cheaper halo to butterfly transfers very likely exist.** The orbits'
  Jacobi constants differ by 0.04, which a burn at high speed supplies for tens
  of metres per second; the best found here is 289 m/s. What is missing is a
  seed of another shape, such as several revolutions with a burn at each close
  pass of the Moon; the scan's two-body guesses do not produce one.
- **A shooting answer has no Pontryagin report.** It is a local optimum of
  its discrete problem and is flown by the feasibility report. Collocation
  rows have both reports.
- **Engines are one engine that can point anywhere**, at constant thrust and
  specific impulse, refined by shooting only. A sub-newton engine on a
  transfer that needs hundreds of metres per second in days cannot fly it:
  2 N on 1,000 kg is the weakest tried on the six-day route.
- **`optimize_descent` remains** beside multiple shooting for circular
  arrivals: it finds the same optimum from the far point, by finite
  differences of a flown coast, and five of seven descents tried were not
  improved by it.
- Every answer is local to its seed, and the model is the CR3BP: no Sun, no
  eccentricity of the Moon's orbit.
- The scan is slow, 0.7 s a cell, because every Newton step flies the coast
  with its transition matrix.
