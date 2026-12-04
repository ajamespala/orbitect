# Transfers between circular orbits

How do you get from a low Earth orbit to geostationary, and what does each kind
of engine spend on the way? This page answers it as one table: three families
of transfer, each with its delta-v, its flight time and, for a given vehicle,
its propellant. The tools behind it work about any body and between any two
circular orbits.

This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/circular_transfers.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/circular_transfers.ipynb)).

```python
from orbitect.apps.circular import circular_transfer_trade
from orbitect.core.bodies import EARTH

LEO_KM, GEO_KM = EARTH.radius_km + 200.0, 42164.0
trade = circular_transfer_trade(LEO_KM, GEO_KM, mass_kg=1000.0, solve_options=False)
for row in trade.rows():
    print(
        f"{row['name']:32s} {row['delta_v_ms']:7.0f} m/s "
        f"{row['flight_days']:8.2f} days {row['propellant_kg']:6.0f} kg"
    )
```

| Option | Delta-v | Flight time | Propellant of 1,000 kg |
| --- | --- | --- | --- |
| Hohmann, two instant burns | 3,932 m/s | 5.3 hours | 714 kg at 320 s |
| Bi-elliptic by way of 84,328 km | 4,242 m/s | 35.4 hours | 741 kg at 320 s |
| Spiral at 10 mm/s^2 | 4,710 m/s | 5.5 days | 234 kg at 1,800 s |
| Spiral at 1 mm/s^2 | 4,710 m/s | 55 days | 234 kg at 1,800 s |
| Spiral at 0.1 mm/s^2 | 4,710 m/s | 545 days | 234 kg at 1,800 s |

That is the trade. Hohmann spends the least delta-v and is the fastest. The
spiral spends 20% more delta-v and takes days to years, yet needs a third of
the propellant, because the engine that can only push gently has six times the
exhaust velocity. The bi-elliptic transfer loses on both counts for orbits
this close. Time buys propellant, not delta-v.

With `solve_options=True`, the default, each row is also solved or flown with
the shared two-body dynamics and checked, so the formulas are not taken on
trust; see [Solving instead of trusting](#solving-instead-of-trusting).

## The three transfers

Circular speed at radius $r$ is $v_c = \sqrt{\mu / r}$, and on an ellipse of
semi-major axis $a$ the speed at radius $r$ is $v = \sqrt{\mu (2/r - 1/a)}$.

**Hohmann.** Two burns that act in an instant, joined by half an ellipse that
touches both orbits, with $a = (r_1 + r_2)/2$:

$$
\Delta v_1 = \sqrt{\mu \Big(\frac{2}{r_1} - \frac{1}{a}\Big)} - \sqrt{\frac{\mu}{r_1}},
\qquad
\Delta v_2 = \sqrt{\frac{\mu}{r_2}} - \sqrt{\mu \Big(\frac{2}{r_2} - \frac{1}{a}\Big)},
\qquad
T = \pi \sqrt{a^3 / \mu} .
$$

Each burn is made where it pays most: along the velocity, at the point of the
ellipse where the vehicle is fastest or where the orbit must be closed.

**Bi-elliptic.** Three burns and two half ellipses, by way of a far point at
radius $r_b$ beyond both orbits. It beats Hohmann only when the orbits are far
apart: for any $r_b$ when $r_2 / r_1 > 15.58$, and for a distant enough $r_b$
when $r_2 / r_1 > 11.94$. Low Earth orbit to geostationary is a ratio of 6.4.
Its real use is a change of orbital plane, which is cheap at the far point
because the vehicle is slow there.

**Edelbaum.** A thrust so small that the orbit stays nearly circular while it
widens over many revolutions. With a constant acceleration $f$ along the
velocity, and the plane turned by yawing the thrust out of plane with a sign
that follows the orbit,

$$
\Delta v = \sqrt{v_1^2 - 2 v_1 v_2 \cos\!\Big(\frac{\pi}{2} \Delta i\Big) + v_2^2},
\qquad T = \Delta v / f .
$$

With no plane change it is $|v_1 - v_2|$: the spiral spends the whole
difference in circular speed. Hohmann spends less because it thrusts only
where thrust pays most; the difference, 778 m/s here, is gravity loss.

A plane change $\Delta i$ made at a burn where the speeds before and after are
$v_a$ and $v_b$ costs $\sqrt{v_a^2 + v_b^2 - 2 v_a v_b \cos \Delta i}$. The
functions share the turn among the burns so that the total is least:

```python
import math

from orbitect.orbits.maneuvers import bi_elliptic, edelbaum, hohmann

MU = EARTH.mu_km3s2
turn = math.radians(28.5)  # from a launch site's latitude to the equator
for transfer in (
    hohmann(LEO_KM, GEO_KM, MU, turn),
    bi_elliptic(LEO_KM, GEO_KM, 5.0 * GEO_KM, MU, turn),
    edelbaum(LEO_KM, GEO_KM, MU, 1e-6, turn),
):
    shares = [round(math.degrees(share), 1) for share in transfer.plane_changes]
    print(f"{transfer.kind:12s} {transfer.delta_v:.3f} km/s, plane change by burn: {shares}")
```

Hohmann with the plane change is 4.27 km/s, with 2.2 degrees taken out at the
first burn and 26.3 at the second, where the vehicle is slow. The spiral is
6.0 km/s.

**Pitfalls.** These are two-body answers for circular orbits: no oblateness,
no drag, no finite burn time. Edelbaum's formula describes the averaged motion
and holds when the thrust is small beside gravity at both orbits.

References: Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.
(2013), sections 6.3 and 6.6; Edelbaum, "Propulsion requirements for
controllable satellites", *ARS Journal* 31 (1961).

## Solving instead of trusting

Each row of the trade can be solved with the same two-body model the
propagator flies, and checked by the same two reports as any other answer.

| Row | How it is checked | Result for low Earth orbit to geostationary |
| --- | --- | --- |
| Hohmann | Least delta-v with instant burns, flight time free | 3,933 m/s against 3,932: 0.03% apart. Both reports pass |
| Bi-elliptic | Its three burns flown through the propagator | Ends on the second orbit to under a metre. Not an optimum here, so no optimality report: left free, the solver finds Hohmann |
| Spiral, 28 mm/s^2 | Least time over 13 revolutions | 5.5% above Edelbaum. Both reports pass, with the costate equation held to a thousandth on a mesh of 60 intervals a revolution |
| Spiral, 9 mm/s^2 | Least time over 39 revolutions | 1.2% above Edelbaum. Flies; the optimality report was not run |
| Spiral, 0.1 mm/s^2 | Not solved: 3,600 revolutions | Edelbaum's formula |

The solved spiral ends on an exactly circular orbit, and that last correction
is what the formula's averaging leaves out. The gap shrinks in proportion to
the thrust, 12% at 55 mm/s^2, 7.7% at 37, 5.5% at 28 and 1.2% at 9, which is the
evidence for using the formula at the far weaker thrust of a real electric
engine.

```python
from orbitect.apps.circular import CanonicalUnits, solve_hohmann, solve_spiral
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

units = CanonicalUnits(EARTH, LEO_KM)  # the first orbit's radius and time unit
ratio = GEO_KM / LEO_KM

two_burns = solve_hohmann(ratio, units)
print(f"Hohmann, solved: {two_burns.delta_v_ms:.0f} m/s in {two_burns.duration_days * 24:.2f} h")
print(feasibility_report(two_burns).passed, pontryagin_report(two_burns).passed)

# A strong "low" thrust, 6 thousandths of gravity at the first orbit: 7 revolutions.
spiral = solve_spiral(ratio, 6e-3, units)
summary = spiral.summary()
print(
    f"Spiral, solved: {summary['delta_v_ms']:.0f} m/s in {summary['flight_days']:.2f} days, "
    f"{summary['revolutions']:.1f} revolutions"
)
print(feasibility_report(spiral).passed)
```

## Many revolutions: equinoctial elements and an angle for a clock

**The idea.** In positions and velocities a spiral of a hundred revolutions is
a hundred full swings of six numbers. In orbital elements it is five numbers
that drift slowly and one angle that runs. The *modified equinoctial* set has
no singularity for a circular or an equatorial orbit, where the classical
elements lose track of their angles:

$$
p = a(1 - e^2), \quad f = e \cos(\omega + \Omega), \quad g = e \sin(\omega + \Omega),
\quad h = \tan\tfrac{i}{2} \cos\Omega, \quad k = \tan\tfrac{i}{2} \sin\Omega,
\quad L = \Omega + \omega + \nu .
$$

Their rates under a thrust acceleration (radial, transverse, normal) are
Gauss's equations in this set, written out in
`orbitect.models.equinoctial`.

Time is a poor clock for such a flight: a mesh even in time crowds its points
where the orbit is slow. So the flight is clocked by an angle $\sigma$ that
advances as the true longitude would without thrust,
$d\sigma / dt = \sqrt{\mu p}\,(w / p)^2$ with $w = 1 + f \cos L + g \sin L$,
and every rate is divided by that. Time becomes a state. A mesh even in
$\sigma$ has the same number of points on every revolution, and the number of
revolutions is the length of the flight over $2\pi$. Dividing by this rate,
and not by $\dot L$ itself, keeps the dynamics linear in the thrust, which the
thrust law of Pontryagin's principle needs.

Delta-v and mass are carried as states, because a cost integrated over an
angle is not an integral over time. Least time, least delta-v and least
propellant are then all costs on the final state (`Cost.END`, on the
[bigger problems page](problems.md)).

**Pitfalls.** The elements are osculating: under thrust they wobble once a
revolution around their slow drift, so "circular at the end" is a real
condition that costs a little. The mesh must resolve each revolution: 30
intervals a revolution for the trajectory to fly within tolerance, about 60
for the costates the Pontryagin report checks. The set is singular for an
orbit turned half a circle from the reference plane.

Reference: Walker, Ireland and Owens, "A set of modified equinoctial orbit
elements", *Celestial Mechanics* 36 (1985); Betts, *Practical Methods for
Optimal Control* (2010), section 6.3.

## A guess without a solve: the Q-law

**The idea.** A many-revolution solve needs a starting guess that already gets
there. For circle to circle in one plane Edelbaum's spiral is that guess. For
anything else the Q-law makes one: at every instant it points the thrust where
a single number falls fastest,

$$
Q = \sum_{j \in \{a, e, i\}} W_j
\left(\frac{\alpha_j - \alpha_j^T}{\dot\alpha_j^{\max}}\right)^2 ,
$$

the squared errors in semi-major axis, eccentricity and inclination, each
measured by the best rate at which thrust could change that element, so that
$\sqrt{Q}$ is roughly the time still to go. The elements' rates are linear in
the thrust, $\dot\alpha = B u$, so $\dot Q = \nabla Q^T B\, u$ and the best
thrust is at full size along $-B^T \nabla Q$.

**Pitfalls.** It is a feedback law, not an optimum: it thrusts nearly all the
way, so it spends about what the fastest transfer does. Near the target a
full-size thrust would flip ever faster, so the thrust fades over the last
half revolution and the flight stops at a tolerance. The weights change the
answer.

Reference: Petropoulos, "Low-thrust orbit transfers using candidate Lyapunov
functions with a mechanism for coasting", AIAA 2004-5089 (2004).

```python
from orbitect.models.equinoctial import EquinoctialThrust
from orbitect.optimize.qlaw import qlaw

model = EquinoctialThrust(1.0, "time")  # canonical units of the first orbit
lean = math.tan(0.5 * turn)  # start 28.5 degrees from the target plane
_, start = model.start([1.0, 0.0, 0.0, lean, 0.0, 0.0])
flight = qlaw(model, start, thrust=3e-3, semi_major_axis=ratio, eccentricity=0.0, inclination=0.0)
to_ms, to_days = 1e3 * units.VU_kms, units.TU_s / 86400.0
print(flight.summary(velocity_ms=to_ms, time_days=to_days))
guess = flight.guess()  # for a problem clocked by the angle
```

It reaches geostationary radius, a circle and the equator in 18 revolutions
for 6.55 km/s, 9% more than Edelbaum's 6.0 km/s for the same plane change.

## Porkchop plots

**The idea.** Two vehicles are on known orbits about the same body. Leave the
first at time $t_d$ and arrive at the second at $t_a$: the two positions and
the time between them fix the connecting orbit (Lambert's problem) and with it
the two burns, $\Delta v_1 = |v_L(t_d) - v_1(t_d)|$ and $\Delta v_2 = |v_2(t_a)
- v_L(t_a)|$. Over a grid of departure and flight times that is a map whose
contours give the plot its name. Its valleys are the launch windows.

**Pitfalls.** The valley floor is flat one way and steep the other, so a
coarse grid can miss the minimum widely; refine around the best cell.
Transfers of more than one revolution are not searched. It is two-body motion
with instant burns.

Reference: Vallado (2013), section 7.6.

```python
import numpy as np

from orbitect.orbits.maneuvers import hohmann
from orbitect.orbits.porkchop import porkchop

# A servicer in low Earth orbit and a target in geostationary orbit, 60 degrees ahead.
lead = math.radians(60.0)
servicer = ([LEO_KM, 0.0, 0.0], [0.0, math.sqrt(MU / LEO_KM), 0.0])
v_geo = math.sqrt(MU / GEO_KM)
target = (
    [GEO_KM * math.cos(lead), GEO_KM * math.sin(lead), 0.0],
    [-v_geo * math.sin(lead), v_geo * math.cos(lead), 0.0],
)
best = hohmann(LEO_KM, GEO_KM, MU)
chart = porkchop(
    servicer,
    target,
    MU,
    departures=np.linspace(0.0, 5400.0, 91),  # one revolution of the servicer, s
    flight_times=np.linspace(0.7 * best.duration, 1.3 * best.duration, 31),
)
print(chart.summary(velocity_ms=1e3, time_days=1.0 / 86400.0))
```

The cheapest cell is within a percent of Hohmann's 3,932 m/s, at the moment
the target leads by the angle it will cover during the transfer.

## Settings

| Where | Setting | Default | Meaning |
| --- | --- | --- | --- |
| `circular_transfer_trade` | `body` | Earth | The central body |
| | `far_radius_km` | twice the second orbit | Far point of the bi-elliptic transfer |
| | `accelerations_ms2` | 0.1, 1 and 10 mm/s^2 | Thrust acceleration of each spiral at the start |
| | `mass_kg` | none | Vehicle mass; with it every row has propellant |
| | `chemical_isp_s`, `electric_isp_s` | 320, 1,800 | Specific impulse for instant burns and for spirals |
| | `solve_options` | `True` | Also solve or fly each row and check it |
| | `check_optimality` | `True` | Run the Pontryagin report on what is solved |
| | `max_revolutions` | 45 | Spirals longer than this are the formula alone |
| | `spiral_costate_tol` | 0.001 | How closely a spiral's costates must obey their equation; the report's own default supposes a mesh refined to rounding |
| | `max_seconds`, `progress` | none | Time limit and progress reports |
| `hohmann`, `bi_elliptic`, `edelbaum` | `plane_change` | 0 | Angle between the orbits' planes, rad |
| `solve_hohmann` | `mesh` | 20 | Starting mesh intervals |
| `solve_spiral` | `exhaust_velocity` | none | Carry the vehicle's mass |
| | `intervals_per_revolution` | 30 | Mesh density; 60 for the Pontryagin report |
| `fly_burns` | `radius_tol_km`, `velocity_tol_ms` | 1 km, 0.01 m/s | Allowed miss at the second orbit |
| `EquinoctialThrust` | `independent` | `"angle"` | `"angle"` or `"time"` |
| | `exhaust_velocity` | none | Carry the mass as a state |
| `qlaw` | `weights` | 1, 1, 1 | Weight of the errors in size, shape and tilt |
| | `tolerance` | 0.001 | Miss at which the flight ends |
| | `fade` | 0.5 | Revolutions over which the thrust fades at the end |
| | `max_time` | three spirals' worth | Longest flight |
| | `max_seconds`, `progress` | none | Time limit and progress reports |
| `porkchop` | `directions` | `"both"` | `"prograde"`, `"retrograde"` or the cheaper of the two |
| | `max_seconds`, `progress` | none | Time limit and progress reports |

## For the front end

| Call | Returns | Time |
| --- | --- | --- |
| `circular_transfer_trade(r1_km, r2_km)` | A `CircularTrade`: `options`, `rows()`, `summary()`, `cheapest()`, `fastest()`, `complete` | Instant with `solve_options=False`. Solved: 5 s for Hohmann, then 30 s a spiral of a dozen revolutions, or 3 minutes with the optimality report. Takes `max_seconds` and `progress` |
| `hohmann(r1, r2, mu)` | A `CircularTransfer`: `delta_v`, `duration`, `burns`, `plane_changes`, `summary()` | Instant |
| `bi_elliptic(r1, r2, rb, mu)` | A `CircularTransfer` | Instant |
| `edelbaum(r1, r2, mu, acceleration)` | A `CircularTransfer` | Instant |
| `edelbaum_profile(r1, r2, mu, acceleration)` | Arrays `t`, `radius`, `plane_change`, `yaw` along the spiral | Instant |
| `solve_hohmann(ratio, units)` | A `Solution`, with its burns in `summary()["burns"]` | 5 s |
| `solve_spiral(ratio, thrust, units)` | A `Solution` in equinoctial elements; `rows()` gives `position_km` | 10 s for 7 revolutions, 40 s for 13 |
| `fly_burns(transfer, units)` | A `FlownBurns`: `t`, `x`, `radius_error_km`, `velocity_error_ms`, `passed` | Instant |
| `qlaw(model, x0, thrust)` | A `QLawFlight`: `t`, `x`, `u`, `converged`, `summary()`, `guess()` | 0.5 s |
| `porkchop(start, target, mu, departures, flight_times)` | A `Porkchop`: `delta_v`, `best()`, `rows()`, `summary()`, `complete` | 0.1 ms a cell. Takes `max_seconds` and `progress` |

**What the dictionaries hold.**

| Call | Keys |
| --- | --- |
| `trade.rows()` | One per option: `name`, `engine`, `delta_v_ms`, `flight_days`, `propellant_kg`, `solved_delta_v_ms`, `solved_flight_days`, `solved_propellant_kg`, `agreement`, `flyable`, `optimal`, `note` |
| `trade.summary()` | `body`, `r1_km`, `r2_km`, `complete`, `options`, `least_delta_v`, `least_delta_v_ms`, `fastest`, `fastest_days`, `least_propellant`, `least_propellant_kg`, `solved`, `all_checks_passed` |
| `transfer.summary()` | `kind`, `delta_v_ms`, `flight_days`, `burns_ms`, `plane_changes_deg` |
| `flight.summary()` | `converged`, `miss`, `delta_v_ms`, `flight_days`, `revolutions`, `semi_major_axis`, `eccentricity`, `inclination_deg`, and with a mass `propellant_fraction` |
| `chart.rows()` | One per cell: `departure_days`, `flight_days`, `arrival_days`, `departure_delta_v_ms`, `arrival_delta_v_ms`, `delta_v_ms`, `prograde` |
| `chart.summary()` | `complete`, `cells`, `transfers`, `best_delta_v_ms`, `best_departure_days`, `best_flight_days`, `best_departure_delta_v_ms`, `best_arrival_delta_v_ms` |

A solution clocked by an angle reports `flight_days` and `delta_v_ms` from the
states that carry them, and `revolutions` in place of the two thrust integrals.
Draw it from `rows()`, whose `position_km` is converted from the elements.

## Known limits

- The bi-elliptic transfer is flown, not solved. Posed as several phases with
  instant burns and a waypoint at the far point, the solver did not settle in
  five minutes: instant burns in more than one phase scatter into many small
  burns. Hohmann, a single phase, solves in seconds.
- The spiral is solved outward, in one plane, with Hermite-Simpson. The Radau
  transcription did not converge on it from Edelbaum's guess.
- A spiral's optimality is checked on a fixed mesh, where its costates obey
  their equation to about four digits, not the six the Pontryagin report asks
  of a refined mesh. Refining a spiral to that level took over fifteen minutes.
- A spiral of more than a few dozen revolutions is not solved node by node.
  Averaging the dynamics over a revolution would reach real electric thrust
  levels; it is not built.
- The Q-law steers size, shape and tilt only, and has no coasting.
- Porkchop plots search transfers of less than one revolution.
- No oblateness, drag or eclipses in any of these.
