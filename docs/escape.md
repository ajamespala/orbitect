# Worked example: leaving a lunar halo orbit

A spacecraft on a halo orbit near the Moon has to leave the Earth-Moon system:
to dispose of it at the end of its life, or as the first leg of a trip
elsewhere. How much propellant that takes depends on how long it may take, what
kind of engine it has and what it must stay clear of. This page works that
trade through with every tool in the engine, and it doubles as the engine's
acceptance test: the reference case below has a reference answer the solver
must reproduce.

## The reference case

| Piece | Value |
| --- | --- |
| Dynamics | Earth-Moon CR3BP, rotating frame |
| Start | apolune of the southern L2 halo from JPL's catalog (period 6.43 days) |
| Control | acceleration on each axis, at most 0.001 m/s² (1 N on 1,000 kg) |
| Keepout | stay at least 62,112 km from the Moon, and off the Earth's surface |
| End | at least 1.5 million km from the Earth-Moon barycenter, at any time |
| Cost | per-axis control effort, the integral of $\lvert u_x\rvert + \lvert u_y\rvert + \lvert u_z\rvert$ |

## Solving it

```python
from orbitect.optimize import burn_coast_guess, solve
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report

problem = escape_problem()
guess = burn_coast_guess(problem)  # a crude trajectory that gets there
solution = solve(problem, guess)  # collocation with mesh refinement
report = feasibility_report(solution)

print(f"{solution.delta_v_ms:.1f} m/s in {solution.duration_days:.0f} days")
print(report)
```

Three steps run under the hood. Burn-then-coast shooting tries simple thrust
patterns until one reaches the target. Hermite-Simpson collocation, solved by IPOPT
through CasADi, turns that into a local optimum. The mesh is then refined until the
solution matches the propagator, respects the keepout sphere between nodes and
resolves each thrust switch.

## Result

![Flown trajectory, thrust per axis and distance from the Moon](images/escape_trajectory.png)

The answer is a single burn at the start: full thrust along $+x$ for 2.5 days and
along $-z$ for the first 1.4, then a ballistic flight that hooks over the Moon,
grazes the keepout sphere and spirals out.

| | Result | Reference value |
| --- | --- | --- |
| Delta-v | 264.6 m/s | 264.7 m/s |
| Minimized cost (nondimensional) | 0.3311 | 0.3317 |
| Flight time | 42.5 days | |
| Flown position error, average | 0.02 km | |
| Flown position error, endpoint | 0.06 km | |

The delta-v is the Euclidean one, the integral of the thrust acceleration's
magnitude. The cost is what the solver minimizes. Coasting is free, so the
problem itself does not say when the flight ends; a small price on flight time
(`time_tiebreak`) makes the solver stop as soon as the goal is reached.

## Is it flyable?

The feasibility report keeps only the starting state and the thrust history, flies
them through the propagator with the same dynamics model and checks the result:

```text
Test                                                        Desired         Value  Status
-----------------------------------------------------------------------------------------
Initial state error                                        <= 1e-09             0  pass
Final distance from barycenter: margin at the end [km]     >= -0.39     0.0638644  pass
Control bounds: smallest margin [m/s^2]                 >= -2.7e-10  -4.52651e-12  pass
Lunar keepout: smallest margin [km]                        >= -0.39     -0.332012  pass
Earth surface: smallest margin [km]                        >= -0.39        400882  pass
Average position error [km]                                   <= 39     0.0183584  pass
Average velocity error [m/s]                               <= 0.102   5.28415e-05  pass
Endpoint position error [km]                                  <= 39     0.0621463  pass
Endpoint velocity error [m/s]                              <= 0.102   0.000158945  pass
-----------------------------------------------------------------------------------------
PASS: the trajectory can be flown
```

An optimal trajectory rides its active constraints, so the flown path touches the
keepout sphere with no margin to spare. The check allows 0.39 km (one millionth of
the Earth-Moon distance) for integration error; the flown path dips 0.33 km inside
a 62,112 km sphere between mesh nodes. The surfaces of the Earth and the Moon are
off limits in every problem; here the keepout sphere already covers the Moon.

## Is it optimal?

Flyable is not the same as best. The Pontryagin report takes the solver's
multipliers, turns them into costates (prices on the state), and checks them
against the conditions an optimal trajectory must meet. The costate equation is
flown through the propagator with the model's own Jacobian.

```python
from orbitect.verify.pontryagin import pontryagin_report

optimality = pontryagin_report(solution)
print(optimality)
```

```text
Test                                                           Desired     Value  Status
----------------------------------------------------------------------------------------
Costate equation: largest mismatch over an interval           <= 1e-06  1.47e-08  pass
Hamiltonian: drift over the flight                            <= 1e-02   0.00214  pass
Hamiltonian: distance from the price of flight time           <= 1e-02  7.33e-05  pass
Thrust law: largest gap to the best allowed control           <= 1e-02  4.04e-07  pass
Transversality: costate at the end                            <= 1e-06  2.06e-15  pass
Complementarity: largest price times distance from its limit  <= 1e-06  4.69e-08  pass
----------------------------------------------------------------------------------------
PASS: the trajectory meets Pontryagin's conditions for a local optimum

What each limit costs: the saving per unit it is loosened
Limit                           On the limit                      Price
-----------------------------------------------------------------------
Start position (fixed)          at the start         0.02128 m/s per km
Start velocity (fixed)          at the start           4.04 m/s per m/s
Lunar keepout                   day 4.30            0.006986 m/s per km
Earth surface                   no                         0 m/s per km
Final distance from barycenter  at the end         9.012e-06 m/s per km
Thrust limit, x axis            days 0.00 to 2.44  232.2 m/s per mm/s^2
Thrust limit, y axis            no                     0 m/s per mm/s^2
Thrust limit, z axis            days 0.00 to 1.42  77.87 m/s per mm/s^2
Shortest flight                 no                        0 m/s per day
Longest flight                  no                        0 m/s per day
```

Every row passes. The largest is the Hamiltonian's drift: thrust that is linear
between nodes cannot switch instantly, so the Hamiltonian steps slightly at each
of the two thrust switches and at the keepout graze.

![Switching function on each axis for the first eight days](images/escape_switching.png)

The switching functions show why the burn looks the way it does. With a per-axis
cost, an axis fires only while its switching function is outside -1 to 1. The
$x$ function starts at -3.2 and climbs through -1 on day 2.5, which is when the
$+x$ thrust stops. The $z$ function starts at 2.4 and falls through 1 on day 1.4,
which ends the $-z$ thrust. The $y$ function never leaves the band, so that
thruster never fires. Nothing told the solver about these functions; they are
computed afterward from its multipliers. The kink on day 4.3 is the keepout
graze, where the theory says the position costate jumps.

### Three transcriptions agree

Everything above used Hermite-Simpson collocation. Radau and Birkhoff collocation
represent the trajectory differently, with a seventh- or eighth-order polynomial
on each mesh interval, and solve the same problem from the same crude guess:

```python
radau = solve(problem, guess, mesh=30, method="radau")
birkhoff = solve(problem, guess, mesh=30, method="birkhoff")
for other in (radau, birkhoff):
    print(f"{other.delta_v_ms:.1f} m/s on {other.mesh.size - 1} mesh intervals")
    print(feasibility_report(other).passed, pontryagin_report(other).passed)
```

| | Hermite-Simpson | Radau | Birkhoff |
| --- | --- | --- | --- |
| Minimized cost (nondimensional) | 0.3311 | 0.3311 | 0.3311 |
| Delta-v | 264.6 m/s | 264.4 m/s | 264.4 m/s |
| Flight time | 42.5 days | 42.4 days | 42.4 days |
| Mesh intervals | 305 | 80 | 80 |
| Flown position error, average | 0.02 km | 0.0004 km | 0.00005 km |
| Price of the keepout sphere | 0.00699 m/s per km | 0.00698 m/s per km | 0.00696 m/s per km |
| Feasibility and Pontryagin reports | pass | pass | pass |

The minimized cost agrees to a few parts in a hundred thousand. The delta-v is not
what was minimized, and differs by 0.1 percent with the shape of the thrust at the
switches.

### What each limit costs

The second table prices every limit: how much the minimized quantity would drop
if that limit were loosened by one unit.

- **The keepout sphere costs 0.7 m/s per 100 km of radius.** Solving again with
  the sphere 100 km smaller and 100 km larger gives 0.00697 m/s per km, against
  the report's 0.00699.
- **Thrust is what the answer is short of.** One percent more thrust on every
  axis would save 3.1 m/s. Solving again with 1 percent less and 1 percent more
  gives 307 m/s per mm/s², against the 310 the table's three axes add up to.
- **Distance is nearly free.** A final distance 1,000 km greater costs 0.009 m/s.
  The spacecraft is leaving anyway.
- **A velocity error at the start costs four times its size.** Being 1 m/s off in
  the worst direction costs 4 m/s to make up.
- **Limits that are not reached cost nothing**: the Earth's surface and the
  flight-time limits.

Prices are slopes at the solution. They are good for small changes and for
ranking limits; for a large change, solve again.

## Closing the door behind it

The escape leaves through the L2 corridor, and nothing stops the spacecraft from
drifting back in the same way. The sealed escape adds one requirement: the final Jacobi
constant must exceed that of L2 by 0.001. Above that value the zero-velocity
surfaces seal the corridor, so in this model an unpowered spacecraft cannot return.

```python
from orbitect.core import units
from orbitect.optimize import coast_guess

closing = escape_problem(close_corridor=True, min_days=45, max_days=51)
start = coast_guess(solution, float(units.days_to_nd(48)))  # the escape, coasted on
closed = solve(closing, start)

print(f"{closed.delta_v_ms:.1f} m/s in {closed.duration_days:.0f} days")
print(feasibility_report(closed).passed)
```

The answer keeps the departure burn and adds a short burn along $+y$
around day 47, against the spacecraft's motion in the rotating frame.

| | Result | Reference value |
| --- | --- | --- |
| Delta-v | 282.7 m/s | 283.7 m/s |
| Minimized cost (nondimensional) | 0.3504 | 0.3509 |
| Closing burn | near day 47, on $+y$ | |
| Flown position error, average | 0.03 km | |
| Flown position error, endpoint | 0.08 km | |

Every row of the feasibility report passes, including the final Jacobi constant on
the flown trajectory. Every row of the Pontryagin report passes too, as it does
for each trajectory in the sections below.

### Why the flight-time window matters

Raising the Jacobi constant costs less the faster the spacecraft is moving in the
rotating frame, and that speed grows with distance. So the later the closing burn,
the cheaper it is, and without a limit on flight time the sealed escape has no minimum. With
a cost counted per axis, the burn is also cheapest when the motion lines up with an
axis, which happens about every seven days as the spacecraft circles in the
rotating frame. The result is a staircase of local optima (computed with no price
on flight time):

| Closing burn | Axis | Minimized cost | Delta-v |
| --- | --- | --- | --- |
| day 40 | $-x$ | 0.3528 | 284.8 m/s |
| day 47 | $+y$ | 0.3504 | 282.5 m/s |
| day 54 | $+x$ | 0.3489 | 281.2 m/s |
| day 62 | $-y$ | 0.3479 | 279.7 m/s |
| day 84 | $+x$ | 0.3470 | 277.5 m/s |

The reference value is for the day 47 step. The test selects it by asking for a
flight of 45 to 51 days. Which step a mission should fly is a trade between
propellant and how long the spacecraft stays under watch.

The steps come from the per-axis cost, not from the physics. With one engine and
the Euclidean delta-v (see the next section) they disappear: the closing burn goes
at the very end of whatever flight time is allowed, pointing straight against the
velocity, and its cost falls smoothly (again with no price on flight time).

| Flight ends by | Closing burn, one engine at 0.00141 m/s² |
| --- | --- |
| day 41 | 21.9 m/s |
| day 44 | 20.8 m/s |
| day 47 | 19.8 m/s |
| day 50 | 19.1 m/s |
| day 53 | 18.4 m/s |
| day 56 | 17.8 m/s |
| day 59 | 17.3 m/s |

## One engine and a free start

Two choices in the reference case shape its answer more than they seem to.

**How thrust is measured.** The reference case limits and charges thrust per axis. That
describes a vehicle with a separate thruster on each axis. Pushed along one axis
it gets 0.001 m/s², but with two axes firing it gets 1.41 times that, and the
per-axis cost charges a diagonal push at 1.41 times its size. A vehicle with one
engine that can point anywhere is different: its limit is on the magnitude of the
thrust, and its propellant follows the Euclidean delta-v, whichever way it points.
`single_thruster=True` poses that problem.

**Where it starts.** The reference case starts at apolune. `free_departure=True` lets the
trajectory leave from anywhere on the stretch of the halo that lies outside the
keepout sphere, 1.31 days either side of apolune.

```python
problem = escape_problem(single_thruster=True, free_departure=True, max_days=50)
one_engine = solve(problem, solution.as_guess())

early = -one_engine.departure_phase_days
print(f"{one_engine.delta_v_ms:.1f} m/s, leaving {early:.2f} days before apolune")
print(feasibility_report(one_engine).passed)
```

All flights below are limited to 50 days and pass the feasibility report.

| Vehicle | Thrust limit | Start | Delta-v |
| --- | --- | --- | --- |
| Thruster per axis (reference case) | 0.001 m/s² on each axis | apolune | 264.6 m/s |
| Thruster per axis | 0.001 m/s² on each axis | free | 156.9 m/s |
| One engine | 0.00141 m/s² | apolune | 229.0 m/s |
| One engine, 1 N on 1,000 kg | 0.001 m/s² | apolune | none found |
| One engine, 1 N on 1,000 kg | 0.001 m/s² | free | 135.9 m/s |

Three things stand out.

- **The starting point is worth 40 percent.** Freed, every solution leaves as early
  as the keepout sphere allows, 1.31 days before apolune. There the spacecraft is
  on the edge of the sphere and still climbing away from the Moon, so the burn
  adds to motion it already has. At apolune it has stopped climbing and is about
  to fall back.
- **The reference trajectory is not the cheapest in delta-v.** One engine allowed
  the same peak thrust the per-axis solution uses (1.41 times the per-axis limit),
  from the same start, needs 229.0 m/s. Minimizing the per-axis cost gives a
  trajectory whose delta-v is 264.6 m/s.
- **A single 1 N engine cannot do it from apolune.** The Moon's pull there is
  0.98 mm/s², about equal to the engine's 1.0 mm/s². The solver finds no
  trajectory that stays out of the keepout sphere, and neither does a search over
  2,250 constant-direction burns. Solutions exist down to about 1.1 mm/s² (301
  m/s). This is evidence, not proof. From a free start the same engine needs only
  135.9 m/s.

## With the vehicle's mass

Every number above treats thrust as an acceleration and leaves the vehicle's mass
out. Here the mass is one more state:

```python
heavy_problem = escape_problem(exhaust_velocity_ms=3000)
heavy = solve(heavy_problem, burn_coast_guess(heavy_problem), mesh=30, method="radau")

print(f"{1000 * heavy.propellant_fraction:.1f} kg of 1,000 kg is propellant")
print(feasibility_report(heavy).passed, pontryagin_report(heavy).passed)
```

The vehicle is the same: 1 N from a thruster on each axis, 1,000 kg at the start,
3,000 m/s exhaust velocity. The thrust limit is now a force, so the acceleration
it gives grows as propellant is spent.

| | Mass left out, then the rocket equation | Mass in the model |
| --- | --- | --- |
| Propellant | 106.2 kg | 102.9 kg |
| Thrust on $+x$ until | day 2.44 | day 2.29 |
| Thrust on $-z$ until | day 1.42 | day 1.26 |
| Flight time | 42.5 days | 42.6 days |
| Price of the keepout sphere | 0.0070 m/s per km | 0.0058 m/s per km |
| Feasibility and Pontryagin reports | pass | pass |

The first column applies the rocket equation to the per-axis effort of the
solution above, which is what a thruster on each axis spends propellant on. With
the mass in the model the burn is shorter and uses 3 percent less: the vehicle
is lighter by the end of the burn, so the same thrust does more. All three
transcriptions give 102.9 kg.

The report also prices the starting mass. Each extra kilogram carried at the
start costs 0.18 kg of propellant.

One detail of the bookkeeping. With a thruster on each axis the solver holds the
two directions of each axis as separate thrusters, and leaves the idle one a few
parts in a billion above off. It charges propellant for that, so the feasibility
check flies the thrust and the propellant flow exactly as the solver commanded
them. Over the forty-day coast it comes to less than a gram.

### One engine, with its mass

The same accounting for one engine that can point anywhere, which spends
propellant on the magnitude of its thrust. All at 3,000 m/s and 1,000 kg.

| Vehicle | Start | Mass left out, then the rocket equation | Mass in the model |
| --- | --- | --- | --- |
| Thruster per axis, 1 N each | apolune | 106.2 kg | 102.9 kg |
| One engine, up to 1 N along each axis | apolune | 78.1 kg | 77.2 kg |
| One engine, 1.41 N | apolune | 73.5 kg | 72.6 kg |
| One engine, 1 N | free | 44.3 kg | 44.1 kg |

The second row reads the per-axis limits as the components of a single
thruster: each component may reach 1 N, so the engine gives up to 1.73 N on a
diagonal, and the cost is the delta-v. That trajectory needs 243.9 m/s where the
per-axis answer has 264.6 m/s. In every row the mass in the model saves a little,
because the vehicle is lighter by the end of the burn.

## Instant burns: the least any engine could spend

Give the engine thrust to spare and each burn shrinks to an instant. That is the
limit of the finite-thrust problem, and nothing with less thrust can beat it.

```python
import numpy as np

instant_problem = escape_problem(impulsive=True, single_thruster=True)
instant = solve(instant_problem, solution.as_guess(), mesh=30, method="radau")

for when, change in instant.burns():
    size = 1e3 * units.velocity_to_kms(np.linalg.norm(change))
    print(f"day {units.time_to_days(when):.2f}: one burn of {size:.1f} m/s")
print(feasibility_report(instant).passed, pontryagin_report(instant).passed)
```

The solver may put a burn at any point of its mesh and chooses to use one: a
single kick at departure, after which the spacecraft coasts out past the keepout
sphere and away.

| Vehicle | Thrust | What it spends | Propellant at 3,000 m/s |
| --- | --- | --- | --- |
| Thruster per axis | 1 N each (reference case) | 336.9 m/s per-axis effort | 106.2 kg |
| Thruster per axis | instant | 178.9 m/s | 57.9 kg |
| One engine | 1.41 N | 229.0 m/s | 73.5 kg |
| One engine | instant | 163.6 m/s | 53.1 kg |

So from apolune, with the keepout sphere, no engine leaves for less than 163.6
m/s. The low-thrust answers spend 40 to 90 percent more than the floor. The
difference is gravity loss: a 1 N engine needs two and a half days to deliver
the same push, and the Moon pulls the spacecraft back the whole time.

For instant burns the Pontryagin report checks the primer vector: it must never
be longer than one, and a burn must be along it where its length is one. Both
hold here, and the report prices the keepout sphere as before.

This problem has more than one local optimum. Besides the 163.6 m/s kick there
is another single kick, of 398 m/s in a different direction, that also passes
both reports, and which of the two a single solve reaches can depend on the
mesh and even the machine. So for instant burns `solve` runs from several
starts and keeps the cheapest answer that can be flown: the guess as given, the
answer for a thruster on each axis, and a finer mesh. That gives 163.6 m/s on
every mesh and transcription tried here. It lowers the chance of a poor local
optimum without ruling one out; a search built to find the best of all is
planned for a later phase.

## Choosing what to minimize

What counts as the best trajectory depends on what is being minimized, and that is
the user's choice. Any problem can be solved under any of these costs:

| Cost | What it measures | When it is the right one |
| --- | --- | --- |
| `Cost.DELTA_V` | Delta-v, the integral of the thrust acceleration's magnitude | One engine that can point anywhere: this is its propellant |
| `Cost.L1_CONTROL` | Per-axis effort, the integral of $\lvert u_x\rvert + \lvert u_y\rvert + \lvert u_z\rvert$ | A separate thruster on each axis |
| `Cost.CONTROL_ENERGY` | Thrust energy, the integral of half the acceleration squared | Gentle, smooth thrust; power-limited electric propulsion; a first solve of a hard problem |
| `Cost.TIME` | Flight time | Getting there as fast as possible |

`with_cost` re-poses a problem under another cost, and `measures` reports every
measure of an answer whichever one was minimized:

```python
from orbitect.optimize import Cost

fuel = escape_problem(max_days=50)
gentle = solve(fuel.with_cost(Cost.CONTROL_ENERGY), solution.as_guess())
print(gentle.measures())
```

The single 1 N engine with a free start, flights limited to 50 days, under each
cost. Every answer passes the feasibility report, and each is best only on the
measure it minimized:

| Minimized | Delta-v | Per-axis effort | Thrust energy | Flight time |
| --- | --- | --- | --- | --- |
| Delta-v | **135.9 m/s** | 210.4 m/s | 0.068 m²/s³ | 38 days |
| Per-axis effort | 158.7 m/s | **158.9 m/s** | 0.079 m²/s³ | 39 days |
| Thrust energy | 181.7 m/s | 267.5 m/s | **0.046 m²/s³** | 50 days |
| Flight time | 1,460 m/s | 2,195 m/s | 0.730 m²/s³ | **16.9 days** |

Minimizing energy throttles the engine instead of running it flat out: it never
exceeds 89 percent of full thrust, burns for longer, and spends a third more
delta-v than the delta-v optimum. Minimizing time runs the engine at full thrust
all the way.

## A far cheaper way out

Every answer above leaves at once, fighting the Moon's pull, because the keepout
sphere leaves no alternative: the halo itself passes inside the sphere on every
revolution, so the spacecraft cannot stay on it.

Without the sphere there is a different kind of answer. The halo is slightly
unstable, and its Jacobi constant (3.051) is already below L2's (3.172), so the L2
corridor is open before any burn. A small push grows over several revolutions
until the spacecraft drifts out on its own. A [burn scan](guide.md) finds these:
one burn along or against the velocity at 16 points around the orbit, then a coast
of up to 150 days, staying off the Moon and the Earth.

| Burn | Arrives at 1.5 million km |
| --- | --- |
| 0.5 m/s | day 94 |
| 1 m/s | day 93 |
| 2 m/s | day 79 |
| 5 m/s | day 56 |
| 10 m/s | day 55 |
| 20 m/s | day 53 |
| 50 m/s | day 42 |

Of 224 candidates, 52 arrive, 39 hit the Moon and the rest are still inside after
150 days. The 0.5 m/s burn lasts 8 minutes at the reference vehicle's thrust and has
been flown at the propagator's tightest tolerance.

That trajectory obeys every rule of the no-keepout case, whose direct-exit
answer is 227.8 m/s (cost 0.2415). Its cost is 0.0005, and it never comes within
460 km of the Moon's surface. A flyable trajectory is an upper bound on the
optimum, so the direct exit is a local optimum of a different kind,
nearly 500 times above what the problem allows.

### The burn against the time allowed

The scan's sizes are a grid, so 0.5 m/s is only the smallest size that was
tried. A scan's `trade` shrinks the cheapest arrival for each limit on flight
time, moving the burn a little in time and direction and flying every trial
through the propagator. Two vehicles, each searched on its own:

| Flight allowed | Reference vehicle, no mass | One 1 N engine on 1,000 kg at 3,000 m/s |
| --- | --- | --- |
| 60 days | 4.1 m/s, arriving on day 56 | 23 m/s and 7.8 kg, day 51 |
| 80 days | 1.1 m/s, day 71 | 1.4 m/s and 0.46 kg, day 78 |
| 100 days | 0.39 m/s, day 85 | 0.18 m/s and 0.059 kg, day 96 |
| 120 days | 0.10 m/s, day 118 | 0.053 m/s and 0.018 kg, day 107 |
| 150 days | 0.003 m/s, day 147 | 0.004 m/s and 0.001 kg, day 150 |

There is no smallest burn. The halo multiplies a small deviation by 1.834 on
each revolution of 6.4 days, which is tenfold every 24 days, so a burn ten times
smaller reaches the same size 24 days later. The deviation also switches sides
of the orbit on every revolution, because the halo's multiplier is negative
(see [orbit families and stability](families.md)).
The table falls about tenfold every 29 days in its first column. The question
"how little can leaving cost?" has a curve for an answer, and the designer
chooses a point on it.

The search steps the burn down by 1 / 1.834 at a time, one revolution's growth,
and flies up to 120 trajectories for each entry. It is local, and the set of
burns that arrive is ragged, so every entry is a burn that works, not the least
that could. The columns differ most at 60 days, where the second vehicle's scan
had no small burn arriving in time to start from. The last row is below anything a spacecraft can
measure or deliver. Left entirely alone, the catalog orbit drifts off on its
own rounding error in about 270 days. What the bottom of the table says is that
on this route the price of leaving is time and navigation, not propellant.

### Aimed by the manifold

The search above knows nothing about why the burns work. The halo's unstable
manifold does: a small burn starts a deviation along the orbit's growing
direction, and once that deviation is large enough the spacecraft follows one of
the manifold's trajectories. `map_departures` flies those trajectories once,
works out the burn that leads to each, and flies the result
(see [orbit families and stability](families.md), under leaving an orbit).

| Flight allowed | Scanned and shrunk, above | Aimed by the manifold | Propellant, 1,000 kg at 3,000 m/s |
| --- | --- | --- | --- |
| 100 days | 0.39 m/s | 0.095 m/s | 32 g |
| 120 days | 0.10 m/s | 0.014 m/s | 4.5 g |
| 150 days | 0.003 m/s | 0.0007 m/s | 0.2 g |

Each aimed burn is made at perilune, along or against the velocity. That is
where a burn starts the most growth: 2.86 times what the best burn at apolune
does, and at apolune the best direction is mostly along $x$, so a burn along the
velocity there gets a third of what is on offer. Theory and flight agree on the
day of arrival to within a day and a half. Below 100 days the burns are too
large for this theory, and the scan's 4.1 m/s for 60 days stands.

Three cautions. These burns are searched or aimed one at a time, not optimized,
and the optimizer does not yet converge when started from them (an [open problem](https://github.com/ajamespala/orbitect/blob/main/docs/roadmap.md#open-problems)
left for later phases). They rely on weeks of instability, so they
need navigation to match: at each burn size only about a quarter of the points
tried escape outward. And they reach 1.5 million km once; whether they stay away
is a separate question.

## With and without the keepout sphere

The keepout sphere decides what kind of answer is possible, so every kind is
shown both ways. All start at apolune.

| Kind of answer | With the sphere | Without it |
| --- | --- | --- |
| A small burn, then months of coasting (scan, up to 150 days) | none of 224 candidates arrives | 0.5 m/s on day 94 from the scan's grid; shrunk, 0.39 m/s within 100 days and 0.003 m/s within 150 |
| The same, aimed by the halo's unstable manifold | every trajectory that leaves the halo enters the sphere within a day and a half | 0.095 m/s within 100 days, 0.0007 m/s within 150 |
| Direct exit, 1 N on each axis, optimized | 264.6 m/s in 42.5 days | 227.8 m/s in 57.6 days |
| Direct exit, instant burn, one engine, optimized | 163.6 m/s in 37.4 days | 149.2 m/s in 49.0 days |

Among direct exits the sphere costs 14 to 37 m/s. Its real cost is the first
row. The halo dips inside the sphere on every revolution, so a spacecraft that
must respect it cannot stay on the halo and let the instability work: it has to
be clear of the sphere within about a day of apolune, and that takes thrust.
Without the sphere a way out within 100 days is nearly four hundred times
cheaper than the best direct exit, and it pays in time: 85 days instead of 49.

The no-sphere direct exit for the reference vehicle is 227.8 m/s, with a minimized
per-axis effort of 245.7 m/s. All the optimized entries pass the feasibility and
Pontryagin reports. The no-sphere direct exits are the least steady solves on
this page: close to the Moon the dynamics are stiff, and the same solve that
converges on one machine has run out of iterations on another. With the
vehicle's mass in the model they have not converged yet.

The sphere shuts the cheap road from this halo, not from everywhere. A small
Lyapunov orbit around L2, reaching less than 3,010 km beyond the point, stays
outside the sphere, and half of its unstable manifold leaves the Earth-Moon
system without ever entering it. From one of those a burn of 1.4 mm/s is away
within 60 days, with the sphere in force and flown to confirm it. Whether that
helps a spacecraft on the halo depends on what the move from the halo to that
orbit costs, which is not yet worked out.

In propellant, for 1,000 kg at 3,000 m/s: the low-energy route is 0.17 kg at
the scan's 0.5 m/s (one engine, flown with the mass in the model, arriving on
day 101) and 0.06 kg once shrunk for a 100-day limit. The direct exits are
53.1 kg with the sphere and 48.5 kg without, for one engine with instant burns.
The low-energy entries are flown through the propagator and shrunk one burn at
a time, but not optimized: started from them, the optimizer still wanders off,
with every transcription and with instant burns. That is the
[open problem](https://github.com/ajamespala/orbitect/blob/main/docs/roadmap.md#open-problems)
the next phases take up.

## Notes

- 264.6 m/s is the Euclidean delta-v of the reference case, not the minimized
  quantity. The minimized per-axis effort is 0.3311 nondimensional, or 336.9 m/s.
- With a bound on each axis, two axes firing together give 1.41 times the
  single-axis acceleration. The per-axis solution does this for its first 1.4
  days.
- Every optimized result here is a local optimum. The burn scan shows that far
  cheaper departures exist once the keepout sphere is removed and more time is
  allowed.
