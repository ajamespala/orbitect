# Higher-fidelity models

The CR3BP has two bodies on circles and nothing else. This page is about what
is added to it on the way to the real Sun, Earth and Moon, one model at a time,
and what each addition does to a design made without it. Every model here has
the same interface as the CR3BP, so the propagator, every solver and every
check take it unchanged.

This page is also a
[notebook](https://github.com/ajamespala/orbitect/blob/main/docs/notebooks/higher_fidelity.ipynb) (or [download it](https://ajamespala.github.io/orbitect/notebooks/higher_fidelity.ipynb)).

## The Sun: the bicircular four-body problem

### The model

Keep the Earth and the Moon on their circles and keep the CR3BP's rotating
frame. Put the Sun on a circle of radius $a_s$ about the Earth-Moon barycenter,
in the Moon's orbital plane. From the rotating frame the Sun is seen to go
around clockwise once a synodic month, at the rate $\omega_s = n_s - 1$, with
$n_s$ its mean motion in the frame that does not turn:

$$
r_s(t) = a_s\,(\cos\theta, \sin\theta, 0), \qquad \theta = \theta_0 + \omega_s t .
$$

The spacecraft feels the Sun's pull. So does the frame's origin, which falls
toward the Sun with the Earth and the Moon, and that has to be subtracted:

$$
\ddot x - 2\dot y = \Omega_x + s_x, \qquad
\ddot y + 2\dot x = \Omega_y + s_y, \qquad
\ddot z = \Omega_z + s_z,
$$

$$
s = -m_s \left( \frac{r - r_s}{|r - r_s|^3} + \frac{r_s}{a_s^3} \right) .
$$

$\Omega$ is the CR3BP's pseudo-potential and $m_s$ the Sun's mass in units of
the Earth's and the Moon's together. This is the bicircular restricted
four-body problem, BCR4BP for short.

| Quantity | Value | From |
| --- | --- | --- |
| $m_s$ | 328,900.56 | The Sun's gravitational parameter (DE440) over the Earth-Moon one, $LU^3/TU^2$ |
| $a_s$ | 383.876 LU | One astronomical unit |
| $\omega_s$ | -0.923749 rad/TU | Kepler's third law for the Sun's circle, minus the frame's rate |
| Sun's period in the frame | 30.150 days | $2\pi / \lvert\omega_s\rvert$ |

### What the Sun does

The two terms of $s$ are each about 5.9 mm/s² and nearly cancel. What is left
is the tide: a stretch along the line to the Sun and a squeeze across it,

$$
s \approx \frac{m_s}{a_s^3}\,\bigl(3\,(r\cdot\hat s)\,\hat s - r\bigr),
$$

which grows with distance from the barycenter. At the Moon's distance it is
0.03 mm/s² along the Sun's line and half that across it. That is a hundredth of
the Earth's pull there and a thirtieth of the reference vehicle's thrust. It
sounds like nothing, and it acts all the time: a vehicle on the reference halo
is 1,600 km and 7 m/s away from its CR3BP path after one revolution. Low-energy
trajectories are steered by burns a thousand times smaller than that.

Three consequences shape everything below.

- **Nothing is conserved.** The equations depend on time, so there is no Jacobi
  constant. The same quantity $C = 2\Omega - v^2$ can still be evaluated, and
  the Sun changes it at the rate $dC/dt = -2\,v\cdot s$. Far from the Earth,
  where the tide is large, it moves by whole units.
- **The date matters.** The Sun's angle at departure, $\theta_0$, is a setting
  of the model, and answers depend on it. The tide is the same with the Sun on
  either side, so results nearly repeat every 180 degrees.
- **The CR3BP's periodic orbits are not orbits of this model.** A vehicle
  started on one drifts off. Only an orbit whose period fits a whole number of
  times into a whole number of synodic months has a periodic counterpart with
  the Sun, which is why the 9:2 near-rectilinear halo orbit is the one that
  flies. Finding those counterparts is a later section of this page.

### Pitfalls

- **The model is not self-consistent.** The Earth and the Moon do not feel the
  Sun, so their circle is not a solution of the three-body problem they form
  with it. The Moon's orbit is not tilted or eccentric either. The model is the
  simplest one in which the Sun acts at all, and a step toward the ephemeris,
  not a stand-in for it.
- **The month is the catalog's month.** The length and time units are JPL's, so
  that catalog orbits load directly, and in them the Moon goes around in 27.85
  days where the real sidereal month is 27.32. The model's synodic month is
  therefore 30.15 days, not 29.53. `sun_rate` is a setting for anyone who
  needs the real one.
- **The subtraction.** Evaluated as written, $s$ loses three digits to the
  cancellation. The code uses Battin's form, which has no subtraction:
  $s = -m_s\,(r + f(q)\,r_s)/|r - r_s|^3$ with
  $q = r\cdot(r - 2r_s)/a_s^2$ and $f(q) = q\,(3 + 3q + q^2)/(1 + (1+q)^{3/2})$.
- **Time zero.** `sun_phase` is the Sun's angle at $t = 0$, measured from the
  line from the Earth to the Moon toward +y. Zero is a new moon and 180 degrees
  a full moon. A problem's starting state is at $t = 0$, so the setting is the
  Sun's angle at departure.

Reference: Simó, Gómez, Jorba and Masdemont, "The bicircular model near the
triangular libration points of the RTBP", in *From Newton to Chaos* (1995).

### Using it

```python
import numpy as np

from orbitect.core import units
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate.propagator import propagate

day = float(units.days_to_nd(1.0))
halo = load_orbit("halo_l2_southern")

sun = BCR4BP.from_system(sun_phase_deg=150.0)  # the Earth and the Moon by default
flown = propagate(sun, halo.x0, (0.0, halo.period), stm=True)
plain = propagate(CR3BP(sun.mu), halo.x0, (0.0, halo.period))

gap_km = units.length_to_km(np.linalg.norm(flown.x[-1, :3] - plain.x[-1, :3]))
print(f"after one revolution the Sun has moved the vehicle {gap_km:,.0f} km")
print(
    f"Jacobi constant: {sun.jacobi_constant(flown.x[0]):.4f} at the start, "
    f"{sun.jacobi_constant(flown.x[-1]):.4f} after one revolution"
)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `system` | Earth-Moon | The two primaries and their units |
| `sun_phase_deg` | 0 | The Sun's angle at $t = 0$, degrees from the Earth-Moon line toward +y. 0 is a new moon |
| `sun` | the Sun | The fourth body; its gravitational parameter sets $m_s$ |
| `sun_distance_km` | 149,597,870.7 | Radius of the Sun's circle |
| `sun_scale` | 1 | Multiplies the Sun's mass while its circle and rate stay put. 0 is the CR3BP; values between carry a design from one model to the other in steps |

Those are the settings of `BCR4BP.from_system`. The class itself takes the
nondimensional values `mu`, `sun_mass`, `sun_distance`, `sun_phase` (radians)
and `sun_rate`, for any system and any fourth body. `with_sun_phase` returns
the same model at another angle.

The model provides the one interface every model here provides: `rhs`, the
analytic `jacobian`, and `equations`, the same expressions written once for
numbers and for the optimizer's symbols. The Jacobian is checked against
complex-step and finite differences, and the whole model against an
independent integration in a frame that does not turn. Besides those it has
`sun_position`, `sun_angle`, `sun_period`, `pseudo_potential`,
`jacobi_constant`, `jacobi_rate` and `time_derivative`.

### Every solver takes it

Nothing in the engine was written for the CR3BP alone, and the tests now hold
it to that with a model that depends on time.

| Part | Check with the Sun |
| --- | --- |
| Propagator and state transition matrix | Matches finite differences over half a halo period; the model matches an inertial-frame integration to 1e-9 |
| Collocation | With thrust locked off it converges on the propagator's answer at fourth order |
| Multiple shooting | Direct exits from the halo with instant burns, an engine of limited thrust, and that engine's mass |
| Burn scan | Flies its coasts and burns at the right times, with and without mass |
| Feasibility and Pontryagin reports | Pass on the escapes below |

`escape_problem(model=...)` takes the ballistic model as a setting. With a
`BCR4BP` the start, the limits and the vehicle are the same as before, and the
Sun's angle at departure comes from the model.

## The escape with the Sun

The [halo escape](escape.md) was solved in the CR3BP. Here it is solved again
with the Sun, for eight angles of the Sun at departure, each solve started
from the CR3BP's answer. Same start, same vehicle, same limits.

```python
from orbitect.optimize import burn_coast_guess, solve
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.coast import coast_on

plain = escape_problem()
without_sun = solve(plain, burn_coast_guess(plain))

with_sun = solve(
    escape_problem(model=BCR4BP.from_system(sun_phase_deg=45.0)), without_sun.as_guess()
)
print(f"{without_sun.delta_v_ms:.1f} m/s without the Sun, {with_sun.delta_v_ms:.1f} with it")
print(coast_on(with_sun))  # ten years on: does it come back?
```

<!-- results -->
With the 62,112 km keepout sphere:

| Sun's angle at departure | Escape | Its final Jacobi constant | Sealed escape | Seal's price |
| --- | --- | --- | --- | --- |
| No Sun (the CR3BP) | 264.6 m/s in 42.5 days; back after 491 days | 3.03 | 282.7 m/s in 47.2 days; stays away | 19.7 m/s |
| 0 degrees | 253.5 m/s in 36.3 days; stays away | 2.74 | 387.3 m/s in 51.0 days; stays away | 122.6 m/s |
| 45 degrees | 257.9 m/s in 40.5 days; stays away | 3.52 | 258.8 m/s in 45.0 days; stays away | 0.0 m/s |
| 90 degrees | 266.7 m/s in 53.3 days; stays away | 3.65 | 266.0 m/s in 51.0 days; stays away | 0.7 m/s |
| 135 degrees | 265.8 m/s in 39.4 days; stays away | 2.30 | 437.0 m/s in 45.0 days; stays away | 170.7 m/s |
| 180 degrees | 253.7 m/s in 36.3 days; stays away | 2.74 | 388.1 m/s in 51.0 days; stays away | 122.9 m/s |
| 225 degrees | 258.0 m/s in 40.5 days; stays away | 3.53 | 258.8 m/s in 45.0 days; stays away | 0.0 m/s |
| 270 degrees | 266.5 m/s in 53.6 days; stays away | 3.65 | 265.7 m/s in 51.0 days; stays away | 0.8 m/s |
| 315 degrees | 266.0 m/s in 39.4 days; stays away | 2.31 | 435.2 m/s in 45.0 days; stays away | 168.9 m/s |

Without it, where the solve converged:

| Sun's angle at departure | Escape | Its final Jacobi constant | Sealed escape | Seal's price |
| --- | --- | --- | --- | --- |
| No Sun (the CR3BP) | 227.8 m/s in 57.6 days; back after 59 days | 3.02 | 250.9 m/s in 51.0 days; stays away | 26.2 m/s |
| 0 degrees | 212.0 m/s in 54.4 days; back after 84 days | 2.02 | 126.5 m/s in 51.0 days; stays away | see below |
| 45 degrees | 210.2 m/s in 63.6 days; stays away | 2.60 | 215.4 m/s in 51.0 days; stays away | 7.1 m/s |
| 90 degrees | 218.7 m/s in 94.1 days; stays away | 2.99 | 242.0 m/s in 51.0 days; stays away | 52.2 m/s |
| 135 degrees | not converged |  | 391.2 m/s in 45.0 days; back after 56 days |  |
| 225 degrees | 209.7 m/s in 63.6 days; stays away | 2.57 | not converged |  |
| 270 degrees | not converged |  | 242.6 m/s in 51.0 days; stays away |  |
| 315 degrees | not converged |  | 390.8 m/s in 45.0 days; back after 57 days |  |

Each entry is the delta-v, the flight time, and what a ten-year coast from the
end of the flight does. Every entry passes the feasibility and Pontryagin
reports. The seal's price is in the quantity that was minimized, the per-axis
effort; the sealed escapes fly in a window of 45 to 51 days, as in the CR3BP.
Without the sphere the solves are local and unsteady, as they are in the
CR3BP: at 0 degrees the sealed escape found, 126.5 m/s, is cheaper than the
unsealed one, which can only mean the unsealed solve stopped at a poorer local
optimum.

With the sphere, the Sun changes the direct escape by no more than 11 m/s
either way: between 253.5 and 266.7 m/s, against 264.6 without it. A direct
exit is over in six weeks with the engine doing the work, and the Sun has
little time to matter. What it changes is everything after the engine stops.
<!-- end results -->

### Does the sealed corridor stay closed?

No. Sealing the corridor means ending with a Jacobi constant above L2's, so
that the zero-velocity surface closes the gap behind the vehicle. That is a
theorem in the CR3BP, where the Jacobi constant never changes, and the check
below confirms it: ten years on, the sealed escape has not come nearer than
520,000 km. With the Sun the Jacobi constant is not kept, and three results
say what that does.

**The CR3BP's sealed escape, flown on with the Sun, comes back for some Sun
angles.** `coast_on` flies the last state of a solution on for ten years in
any model. For the sealed escape and 24 Sun angles at departure, the vehicle
is back inside the distance of L2 within two to three months for 4 of them
(120, 135, 300 and 315 degrees) and gone for good for the other 20. The
unsealed escape, 18 m/s cheaper, returns for 5 of the 24: the same four and
one more. In the CR3BP the unsealed escape does come back, after 491 days.
So the seal changes the outcome at one Sun angle in 24, and where the Sun is
at departure changes it at five.

**The Sun moves the Jacobi constant by far more than the seal's margin.** The
seal is built with a margin of 0.001. Out where the escape ends, the Sun
changes the Jacobi constant by that much in hours. The escapes solved with
the Sun end with values anywhere from 2.30 to 3.65 without being asked, on
either side of L2's 3.172.

**Solved with the Sun, a sealed escape can still come back.** With the Sun
at 135 degrees and no keepout sphere, the sealed escape costs 391 m/s and ends
with its Jacobi constant on the seal, as required. Fifty-six days later it is
back inside the distance of L2. The same happens at 315 degrees. The seal was
met and did not hold.

**And where it is not needed it is paid for anyway.** With the keepout sphere,
requiring the seal is free at the Sun angles where the Sun raises the Jacobi
constant by itself, and costs up to 171 m/s where the Sun lowers it. Every one
of those sealed escapes stays away for ten years. So does every unsealed one.

What this means for a design: a final Jacobi constant is not a disposal
criterion once the Sun is in the model. It stays in the package as what it
is, a three-body result: `close_corridor` remains an optional constraint, a
check and a reference value, and the Sun can undo it. The date of departure matters more
than the seal, and the check that settles it is a long coast in the best
model at hand. These coasts are chaotic, so one coast is one sample: the
verdict wants several Sun angles and nearby states before it is relied on. A
constraint that could take the seal's place is one on the energy of the orbit
about the Sun that the vehicle is left in, which the Sun does not change; it
is not built yet.

### The low-energy route with the Sun

In the CR3BP the cheapest ways off the halo are burns of millimetres per
second aimed along its unstable manifold. With the Sun the picture changes in
kind.

**The halo's starting state leaves on its own.** With no burn at all and no
keepout sphere, the vehicle is outside the system after a time set by the
Sun's angle at departure:

| Sun's angle at departure, degrees | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 210 | 240 | 270 | 300 | 330 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Days to leave with no burn | 173 | over 400 | 298 | over 400 | 112 | 58 | 168 | 265 | 183 | 271 | 115 | 58 |

**A departure aimed in the CR3BP does not survive.** The manifold's smallest
burn for a 120-day flight is 0.014 m/s, and in the CR3BP it arrives. Flown
with the Sun, the same burn at the same time ends wherever the Sun sends it:
at most Sun angles the vehicle is still inside when time runs out. The Sun's
push over one revolution is thousands of times the burn.

**The burn that matters is the choice of date.** A scan with the Sun at 150
degrees finds that 1 cm/s anywhere on the first revolution is away within 58
days, as no burn is. With the Sun at 0 degrees it takes 5 m/s to be out within
150 days. Between a good date and a bad one lies more than any of the small
burns the CR3BP analysis trades in.

**The keepout sphere still shuts all of it.** The halo's own path enters the
62,112 km sphere 1.3 days after apolune, with the Sun as without it, and
every scanned burn ends there.

One caution on reading these. They are departures from a state, not from an
orbit, because the halo is not an orbit of this model. A real vehicle on the
halo is held there against the Sun by station-keeping, and "no burn" means
letting go at a chosen date. The proper low-energy analysis starts from the
halo's periodic counterpart with the Sun, and comes with model continuation
later on this page. Routes of the weak-stability kind, which use the Sun to
change the energy about the Earth, are what the Jacobi constant's drift above
looks like when it is used on purpose; inbound transfers of that kind belong
to the mission design tools.

## After the engine is off: `coast_on`

`coast_on(solution)` flies the last state of any solve on without thrust and
says whether the vehicle comes back. It works in any model, and passing
`model=` asks how the same ending fares in another one.

| Setting | Default | Meaning |
| --- | --- | --- |
| `days` | 3,652.5 | Length of the coast: ten years |
| `model` | the solution's own | The unpowered model to coast in |
| `return_radius_km` | the distance of L2 from the barycenter, 450,373 km | Coming back within this distance of the origin counts as a return, and ends the coast |
| `legs` | 20 | Pieces the coast is flown in; progress and the time limit are checked between them |
| `rtol`, `atol` | 1e-10, 1e-12 | Integrator tolerances |
| `max_seconds`, `progress` | none | A time limit and a progress callback, as in the [guide](guide.md) |

`coast_from(model, t0, x0, duration)` is the same check from any state, in
nondimensional units. The report's `passed` is true when the whole coast was
flown and the vehicle stayed away.

## Smooth building blocks

The models that come next have parts that are not smooth by nature: a shadow
that turns sunlight off, engine data that exists only as a table. An optimizer
that follows gradients needs every part of a model to have one. These blocks
give each such part a form that evaluates on numbers and on the optimizer's
symbols alike, like every model's equations, with derivatives that are tested.

### Steps, signs and absolute values

A corner or a jump is replaced by a curve over a width the caller chooses:

$$
\operatorname{step}_w(x) = \tfrac12\bigl(1 + \tanh(x/w)\bigr), \qquad
\operatorname{sign}_w(x) = \tanh(x/w), \qquad
|x|_w = \sqrt{x^2 + w^2} - w .
$$

Each is exact in the limit of zero width. The step also comes in a compact
form, a quintic that is exactly 0 below $-w$ and exactly 1 above $w$ with two
continuous derivatives, for where an exact zero matters: the tanh form leaves
a little sunlight in the deepest shadow.

The width is a modeling choice with a price on each side. Too wide and the
model is wrong: the smooth absolute value is off by up to $w$. Too narrow and
the corner is back as far as a solver can tell, because the curvature is about
$1/w$ and a solver stepping farther than $w$ never sees the curve. A few times
the solver's step in that variable is the usual choice, tightened in stages
when the answer needs it.

```python
from orbitect.models.smooth import smooth_abs, smooth_step

# Sunlight on a panel as it crosses a shadow edge 50 km wide, x in km.
print(smooth_step(-200.0, 50.0), smooth_step(0.0, 50.0), smooth_step(200.0, 50.0))
print(smooth_step(-200.0, 50.0, compact=True))  # exactly zero
print(smooth_abs(3.0, 0.1))  # 2.9017: within the width of 3
```

| Function | Limit as the width goes to zero | Off by at most |
| --- | --- | --- |
| `smooth_step(x, width)` | 0 below zero, 1 above | 1 percent beyond 2.3 widths |
| `smooth_step(x, width, compact=True)` | the same | nothing beyond one width |
| `smooth_sign(x, width)` | -1 below zero, 1 above | 2 percent beyond 2.3 widths |
| `smooth_abs(x, width)` | the absolute value | `width`, and never above it |
| `smooth_max(a, b, width)`, `smooth_min(a, b, width)` | the larger, the smaller | `width / 2` |
| `clip(x, lower, upper)` | not smooth: holds `x` between two limits | |

### Tables

`Table1D` and `Table2D` turn a table into a function a model can use inside
its equations. Between grid points the table is a polynomial in the distance
from the grid point to the left, with coefficients fixed when the table is
built. On a number the interval is looked up and its polynomial evaluated. A
symbol has no value to look up, so every interval's polynomial is evaluated
and multiplied by a flag that is 1 inside the interval and 0 outside. Both are
the same polynomial with the same coefficients, so the optimizer
differentiates exactly the function the propagator integrates.

```python
import numpy as np

from orbitect.models.tables import Table1D, Table2D

# Thrust in mN against input power in kW, as an engine's data sheet gives it.
thrust = Table1D([0.5, 1.0, 2.0, 3.0, 4.5], [18.0, 40.0, 85.0, 127.0, 185.0])
print(thrust(2.6), thrust.derivative(2.6))

# The same engine at several throttle settings: a table in two variables.
power = np.array([0.5, 1.0, 2.0, 3.0, 4.5])
throttle = np.array([0.4, 0.7, 1.0])
surface = Table2D(power, throttle, np.outer(thrust.values, throttle**1.2))
print(surface(2.6, 0.85), surface.gradient(2.6, 0.85))
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `kind` | `"cubic"` | `"cubic"`: a spline through every point with two continuous derivatives, the one to use inside an optimizer; it can overshoot where the data turn sharply. `"pchip"` (one variable only): a cubic that never overshoots, with one continuous derivative. `"linear"`: straight lines, with a corner at every grid point |
| `outside` | `"hold"` | Outside the grid, `"hold"` returns the edge value, which is safe and has a corner at the edge; `"extend"` continues the edge polynomial, which is smooth and can run away |

Pitfalls: a symbolic evaluation costs every interval, 16 terms a cell in two
variables, so keep tables to tens of points an axis and resample anything much
larger. The flags make the function piecewise, so its derivative at a grid
point is one-sided. And make the grid cover the range the model will visit:
what a table returns outside it is a choice, not data.

Reference: de Boor, *A Practical Guide to Splines* (2001).

## Dates: time scales and epochs

A CR3BP trajectory has no date. One in the real system does, and "when" has
more than one answer, because several clocks are in use.

| Scale | What it is | Relation |
| --- | --- | --- |
| TAI | Atomic time: SI seconds on the Earth's surface, never interrupted | The base of the others |
| UTC | Civil time. Ticks with TAI, and is kept within 0.9 s of the Earth's rotation by leap seconds | TAI minus a whole number of seconds: 10 in 1972, 37 since 2017 |
| TT | The uniform scale of geocentric ephemerides | TAI + 32.184 s, exactly |
| TDB | The time argument of JPL's ephemerides and of SPICE, which calls it ET | TT plus a yearly term of at most 1.7 ms |

The last relation is relativity at work: a clock on the Earth runs fast and
slow over the year as the Earth's speed and its depth in the Sun's potential
change. To the accuracy needed here,

$$
\mathrm{TDB} - \mathrm{TT} = K \sin E, \qquad E = M + e_b \sin M, \qquad M = M_0 + M_1\,t,
$$

with $K$ = 1.657 ms, $e_b$ = 0.01671, $M_0$ = 6.239996 rad and $M_1$ =
1.99096871e-7 rad/s, $t$ in seconds past J2000. These are the constants SPICE
uses, so an `Epoch` and SPICE agree to the last digit a float holds.

An `Epoch` is a moment, stored as TDB seconds past J2000 and read in or out
in any scale:

```python
from orbitect.core.time import Epoch

departure = Epoch.from_utc("2027-03-01T06:30:00")
print(departure.tdb)  # TDB seconds past J2000: what an ephemeris is asked for
print(departure.iso("tt"), departure.jd("tdb"))
arrival = departure + 42.5 * 86400.0
print(arrival.utc(), arrival - departure)
```

Pitfalls, each of which has cost a mission analyst a day:

- **Leap seconds are announced, not computed.** The table ends with the one at
  the start of 2017, the latest there is. If another is announced, a later
  date is off by a second until `LEAP_SECONDS` is extended.
- **A UTC day is not always 86,400 s.** Differences between epochs are in
  seconds; never subtract calendar fields. `2016-12-31T23:59:60` is a real
  moment, and reads and prints as one.
- **UTC before 1972** was defined differently and is refused.
- **Seconds of what?** A day of TT is 29 microseconds longer or shorter in TDB
  at some times of year. `epoch - epoch` is in TDB; `seconds("tai")`
  differences are SI seconds on the Earth.
- **A float holds 0.1 microseconds** at dates near now. That is a tenth of a
  millimetre at 1 km/s.

Lunar time is not implemented. The IAU defined a Lunar Coordinate Time in
2024. NASA's Coordinated Lunar Time strategy, due by the end of 2026, had not
been published when this was written, and nothing here anticipates it.

Reference: Kaplan, *The IAU Resolutions on Astronomical Reference Systems,
Time Scales, and Earth Rotation Models*, USNO Circular 179 (2005).

## The rotating frame at a date

The CR3BP's frame turns steadily about a fixed axis with the two bodies a
fixed distance apart. The real Moon's distance varies by 12 percent over a
month, its angular rate with it, and its orbital plane slowly turns. The frame
that takes the CR3BP's place is built from where the two bodies are at one
instant. With $r$ and $v$ the Moon's position and velocity relative to the
Earth in an inertial frame, and $h = r \times v$,

$$
\hat x = \frac{r}{|r|}, \qquad \hat z = \frac{h}{|h|}, \qquad \hat y = \hat z \times \hat x,
$$

with the origin at the barycenter. A rotating-frame position $\rho$ and
velocity $\dot\rho$ then correspond to the inertial

$$
r_I = r_b + R\,\rho, \qquad v_I = v_b + R\,\dot\rho + \dot R\,\rho ,
$$

where $R$ has the three axes as columns. Its rate $\dot R$ follows from the
same vectors, and from the Moon's acceleration where the turning of the
orbital plane matters.

Two conventions turn km into the CR3BP's units, and the choice is a setting:

| `units` | Length and time units | Use |
| --- | --- | --- |
| `"pulsating"` | The bodies' distance at that instant, $d(t)$, and $\sqrt{d^3/GM}$ | Carrying a CR3BP orbit into the ephemeris: the bodies stay exactly at $-\mu$ and $1-\mu$, so a halo keeps its place relative to the Moon as the Moon moves in and out |
| `"fixed"` | The system's own, the same at every date | A model integrated in fixed units. The Moon then wanders 6 percent either side of $1-\mu$ |

```python
import numpy as np

from orbitect.core.synodic import mean_sun_phase_deg, synodic_frame

# The Earth and the Moon at some instant, in any inertial frame, km and km/s.
earth_r, earth_v = np.array([-4.5e3, 1.2e3, 0.0]), np.array([-3.1e-3, -1.2e-2, 0.0])
moon_r, moon_v = np.array([3.6e5, -9.8e4, 2.1e4]), np.array([0.25, 0.98, 0.05])
frame = synodic_frame(earth_r, earth_v, moon_r, moon_v)

halo_state = np.array([1.0175, 0.0, -0.1788, 0.0, -0.0932, 0.0])
inertial = frame.to_inertial(halo_state)  # km and km/s
print(np.allclose(frame.to_rotating(inertial), halo_state))

# The Sun's angle for the four-body model at a date, from the Moon's mean motion.
sun = BCR4BP.from_system(sun_phase_deg=mean_sun_phase_deg(departure))
```

`mean_sun_phase_deg` gives the four-body model's `sun_phase_deg` for a
departure date from the Moon's mean elongation. It is within about 6 degrees
of the true angle, which is all that model's fidelity warrants; an ephemeris
gives the true one.

Pitfalls: the two conventions agree only for bodies on a circle, and a state
written with one and read with the other is wrong by the Moon's eccentricity.
And a rotating-frame velocity is not the inertial velocity turned: the
$\dot R\,\rho$ term is 1 km/s at the Moon's distance.

Reference: Dei Tos and Topputo, "Trajectory refinement of three-body orbits in
the real solar system model", *Advances in Space Research* 59 (2017).

## The real system: an ephemeris n-body model

The last step puts the bodies where they are. JPL's DE440 ephemeris gives the
positions of the Sun, the Earth, the Moon and the planets at any date, and
SPICE reads it.

### The model

The state is the spacecraft's position and velocity relative to a central
body, along axes that do not turn (ICRF, which SPICE calls J2000). Every body
is a point mass. The origin falls with the central body, so that acceleration
is subtracted from every pull:

$$
\ddot r = -\frac{\mu_c\,r}{|r|^3}
  + \sum_j \mu_j \left( \frac{r_j - r}{|r_j - r|^3} - \frac{r_j}{|r_j|^3} \right),
$$

with $r_j(t)$ the position of body $j$ relative to the center. Compared with
the four-body model, the Moon is now on its real orbit: eccentric (its
distance varies by 12 percent), tilted 5 degrees to the Sun's path, and pulled
about by the Sun.

**Tracks.** A model's equations have to evaluate on the optimizer's symbols as
well as on numbers, and SPICE does neither symbols nor derivatives. So when a
model is built, each body's position over the span of the flight is sampled
from the ephemeris once and fitted with Chebyshev polynomials on four-day
segments, which is how the ephemeris stores it too. From then on the model
evaluates those polynomials, on numbers and symbols alike, and the fit's
error against SPICE is measured and kept: 0.1 mm for the Moon and 2 mm for
the Sun at the defaults.

```python
from orbitect.models.ephemeris import CircularTrack, EphemerisModel, PointMass

# With SPICE (the optional extra): the Earth, the Moon and the Sun from DE440.
#   model = EphemerisModel.from_spice(Epoch.from_utc("2026-12-01"), days=60)
# Without it, any tracks will do. Two bodies on circles are the CR3BP again:
mu = 1.215058560962404e-2
model = EphemerisModel(
    center=PointMass("EARTH", 1 - mu),
    others=(PointMass("MOON", mu, CircularTrack(radius=1.0, rate=1.0)),),
)
start = model.from_rotating(halo.x0, t=0.0)  # CR3BP coordinates in
flown = propagate(model, start, (0.0, halo.period))
print(model.to_rotating(flown.x[-1], halo.period))  # and out: back at the start
```

| Setting of `from_spice` | Default | Meaning |
| --- | --- | --- |
| `epoch` | required | The date of $t = 0$, an `Epoch` |
| `days` | required | Span the model must cover after the epoch |
| `center` | `"EARTH"` | The body states are measured from |
| `bodies` | Earth, Moon, Sun | Every body that pulls on the spacecraft, by SPICE name |
| `gm_km3s2` | DE440's values | Gravitational parameter of each body |
| `segment_days`, `degree` | 4, 16 | Length of each fitted segment and the degree of its polynomials |
| `margin_days` | 1 | Extra coverage before the epoch and after the span |
| `kernels` | DE440 and leap seconds, from the `naif-de440` and `naif-leapseconds` packages | SPICE kernel files to load |

SPICE and the kernels are an optional extra, never needed by the rest of the
package: `pip install "orbitect[ephemeris]"`.

`from_rotating` and `to_rotating` take a state between CR3BP coordinates and
the model's own, through the [rotating frame at that date](#the-rotating-frame-at-a-date),
in pulsating units by default. `model.date(t)` is the calendar date of a model
time.

### Checks

- Two bodies on circles reproduce the CR3BP over a halo period to 2e-10, with
  analytic tracks and with fitted ones.
- With a Sun on a circle it agrees with the four-body model to within a
  twentieth of what the Sun does, the rest being a term that model leaves out.
- The Jacobian matches complex-step and finite differences, and the symbolic
  equations match the numeric ones.
- With DE440: the tracks match SPICE to a centimetre, and a ten-day flight
  matches an independent integration that asks SPICE for the bodies at every
  step, written the plain way in km and s, to under a metre.
- Collocation with thrust locked off converges on the propagator's answer at
  fourth order, with DE440's tracks.

### Pitfalls

- **A model covers a span.** Outside it the tracks are not valid and the
  model refuses. Build it for the whole flight.
- **Which GM.** The gravitational parameters must be the ones the ephemeris
  was built with, or the Moon's orbit and the pull that holds it there
  disagree. A comparison with another tool is only as good as the agreement of
  these constants.
- **The center is a small modeling choice.** The origin is taken to fall as
  the modeled point masses pull it. The real Moon is also pulled by the
  Earth's oblateness and the planets, about 1e-9 m/s² in all, and the
  ephemeris has it moving accordingly. So the same flight computed about the
  Earth and about the Moon differs by some 30 m after three days, growing with
  the square of the time. The Earth is the better center and the default.
- **No light time.** Positions are geometric, which is right for dynamics and
  wrong for pointing an antenna.

Reference: Park, Folkner, Williams and Boggs, "The JPL Planetary and Lunar
Ephemerides DE440 and DE441", *The Astronomical Journal* 161 (2021).

## Sunlight, shadows and uneven gravity

`Perturbed(model, terms)` adds accelerations to any ballistic model. Each term
writes its acceleration once, on scalar components, so the result is still one
model for the propagator and the optimizer; the terms' Jacobian comes from
CasADi's automatic differentiation of those expressions and is tested against
finite differences.

### Solar radiation pressure

Sunlight carries momentum. At one astronomical unit it presses on a surface
with $P_\odot = S/c$ = 4.54e-6 N/m², where $S$ = 1361 W/m² is the solar
constant. For a spacecraft treated as a sphere (the cannonball model),

$$
a = \nu\,P_\odot \left(\frac{1\ \mathrm{AU}}{d}\right)^2 C_R\,\frac{A}{m}\,\hat d ,
$$

with $d$ the vector from the Sun to the spacecraft, $A/m$ its area-to-mass
ratio, $C_R$ between 1 (absorbs everything) and 2 (a perfect mirror), and
$\nu$ the fraction of the Sun's disk in view. For 0.01 m²/kg and $C_R$ = 1.3
that is 6e-8 m/s². It is five hundred times smaller than the Sun's tide near
the Moon, and unlike the tide it does not depend on where the vehicle is, so
it never averages out.

### Shadow

A body's shadow is a cone. At a distance $\ell$ behind the body along the
Sun's line, the umbra has radius $r_u = R_b - \ell\,(R_s - R_b)/D$ and the
penumbra $r_p = R_b + \ell\,(R_s + R_b)/D$. A spacecraft is in full shadow
inside $r_u$, in full sunlight outside $r_p$, and between them the Sun's disk
is partly covered. `shadow_factor` joins the two with the compact smooth step
across the penumbra's true width, so $\nu$ is exactly 0 and exactly 1 where
it should be and has two continuous derivatives between. An optimizer can
then move an eclipse in time instead of tripping over its edge.

Checked against the standard model, the area two overlapping disks share: the
smooth edge is within an eighth of full sunlight of it at any point and
within a fiftieth on average across the edge, which is what a trajectory
feels. A geostationary satellite at an equinox comes out dark for 69.4
minutes and partly shadowed for 71 to 72, as it should.

```python
from orbitect.core.bodies import EARTH, MOON
from orbitect.models.perturbations import (
    GravityHarmonics,
    Perturbed,
    Shadow,
    SolarRadiationPressure,
)

lu = 389703.264829278  # the Earth-Moon length unit, km
moon_at = lambda t: (1.0 - sun.mu, 0.0, 0.0)  # the Moon in the rotating frame
sunlight = SolarRadiationPressure(
    sun.sun_components,
    area_to_mass_m2kg=0.01,
    reflectivity=1.3,
    shadows=[
        Shadow(MOON.radius_km / lu, moon_at),
        Shadow(EARTH.radius_km / lu, lambda t: (-sun.mu, 0.0, 0.0)),
    ],
)
oblate_moon = GravityHarmonics.oblate(sun.mu, MOON.radius_km / lu, MOON.j2, position=moon_at)
real = Perturbed(sun, [sunlight, oblate_moon])
print(propagate(real, halo.x0, (0.0, halo.period)).x[-1])
```

| Setting of `SolarRadiationPressure` | Default | Meaning |
| --- | --- | --- |
| `sun` | required | The Sun's position at a time: a model's `sun_components` or a track's `position` |
| `area_to_mass_m2kg` | required | Area facing the Sun over the vehicle's mass, m²/kg |
| `reflectivity` | 1.3 | $C_R$: 1 absorbs, 2 is a mirror |
| `shadows` | none | Bodies that can block the Sun, each a `Shadow(radius, position, min_width)` |
| `pressure_1au_nm2` | 4.54e-6 | Radiation pressure at 1 AU, N/m² |

`Shadow.min_width`, 10 km by default, is the least half-width the shadow's
edge may have. Close behind a body the true penumbra is thinner than that, and
an edge that thin is a wall to a gradient-based solver.

### Gravity harmonics

A body that is not a sphere pulls unevenly. Outside it the potential is

$$
U = \frac{GM}{r} \sum_{n=0}^{N} \sum_{m=0}^{n} \left(\frac{R}{r}\right)^n
    P_{nm}(\sin\phi)\,\bigl(C_{nm}\cos m\lambda + S_{nm}\sin m\lambda\bigr)
$$

in the body's own rotating axes. $C_{00}$ = 1 is the point mass, which the
base model already has. $C_{20} = -J_2$ is the oblateness. The terms fall off
as $(R/r)^n$, so they matter close in: for the Moon, at a near-rectilinear
halo orbit's perilune. `GravityHarmonics` evaluates the acceleration to any
degree and order by Cunningham's recursion, which uses no angles, has no
trouble at the poles and runs on symbols. It is checked against the package's
own J2 model and, for random fields to degree 8, against the gradient of the
potential written the textbook way with Legendre functions.

Pitfalls:

- **Normalization.** Published coefficient sets are almost always fully
  normalized; the recursion takes unnormalized ones, and `unnormalized`
  converts. Mixing them up is wrong by factors of 2 to 10 in the low degrees,
  and nothing fails loudly.
- **The body's axes.** Terms with $m > 0$ turn with the body. The orientation
  is an input (`axes`), and an error in it is an error in the force. `GravityHarmonics.oblate`
  with the Moon's $J_2$ needs only the direction of the pole and takes the
  model's z-axis for it, which is off by the 6.7 degrees between the Moon's
  pole and its orbit's. The measured field on the Moon's true axes is in the
  next section.
- **A cannonball is not a spacecraft.** Real vehicles have panels that turn.
  The model is right to tens of percent, and the error is systematic.

Reference: Montenbruck and Gill, *Satellite Orbits* (2000), sections 3.2 and
3.4.

## The Moon's real gravity field

`lunar_field()` returns the Moon's gravity as the GRAIL mission measured it:
Goddard's GRGM1200A, cut to degree and order 100 and shipped inside the
package (80 kB), with where it came from. It plugs into `Perturbed` like any
other term.

```python
from orbitect.models.gravity_field import lunar_field

field = lunar_field(degree=20)  # up to 100
print(field.summary()["j2"], field.summary()["c22"])
lumpy_moon = Perturbed(sun, [field.term(position=moon_at)], compiled=True)
```

| | |
| --- | --- |
| Product | GRGM1200A (`gggrx_1200a_sha.tab`), GRAIL, Goddard Space Flight Center, from NASA's Planetary Data System |
| Shipped | Degree and order 100 of its 1200, fully normalized, exactly as printed in the product |
| Reference radius | 1738.0 km. Not the Moon's mean radius of 1737.4 |
| GM | 4902.8001224453 km³/s² from the file's header line, which is what is used. The product's label quotes 4902.80011526323; both are kept in the provenance |
| Frame | The Moon's principal axes, as defined by DE430 |
| $J_2$, $C_{22}$ (unnormalized) | 2.0322e-4 and 2.2381e-5 |

**How far each degree reaches.** Terms of degree $n$ fall off as $(R/r)^n$,
and the Moon's field is rough, ten times the Earth's in proportion. At an
altitude $h$ an orbit feels features about $h$ across, which is degree
$n \approx \pi R/h$.

| Altitude | Degree needed | |
| --- | --- | --- |
| 1,000 km and up (a near-rectilinear halo orbit's perilune) | 6 | $J_2$ and $C_{22}$ do most of it |
| 300 km | 18 | |
| 100 km | 55 | |
| 55 km | 100 | The limit of the shipped field |
| 30 km | 180 | Read the full file |

For a higher degree or another field, `fetch_field("GRGM1200A")` downloads
the full 88 MB product to a cache and checks it against its SHA-256, and
`read_shadr(path, degree=...)` reads any file in the Planetary Data System's
spherical-harmonics table format.

**High degree needs normalized arithmetic.** The plain recursion multiplies
numbers that grow like factorials and overflows near degree 85. `lunar_field`
uses the same recursion on normalized quantities, with every factor a ratio
of normalization constants. The two agree to 1e-9 where both work.

**Speed.** `Perturbed(..., compiled=True)` evaluates the terms on numbers
through the same compiled expression the optimizer uses. With it the field
costs 0.04 ms an evaluation at degree 20, 0.2 ms at 50 and 0.6 ms at 100,
against 30 ms at degree 100 without. The cost grows with the square of the
degree, so use the lowest degree the altitude allows.

### The Moon's orientation

The field is given in the Moon's own axes, so the model needs those axes at
every instant. The Moon keeps one face to the Earth only on average: the
Earth as seen from the Moon swings about 8 degrees east and west and 7 north
and south each month, the librations.

- `lunar_axes(model, days)` fits the true orientation over a model's span,
  from the binary kernel that goes with DE440, read through SPICE.
  `fetch_lunar_kernels()` downloads that kernel (12 MB, too large to ship)
  and its frame kernel to a cache, with checksums. The nine entries of the
  rotation are fitted with Chebyshev polynomials as body positions are, to a
  millionth of an arcsecond, so the model evaluates them on symbols too.
- `IauLunarAxes(epoch)` is the offline fallback, with no kernel and no
  download: the IAU's rotation model for the Moon, a closed formula for the
  pole and the prime meridian with thirteen periodic terms that carry the
  larger librations, then the fixed rotation to the principal axes. It
  reproduces SPICE's own evaluation of that model to 0.004 arcseconds.
  Measured against the DE440 kernel on every day of the year from 1 December
  2026 it is off by at most 11.8 arcseconds, 100 m at the surface. That is
  0.2 percent of the finest feature of a degree-100 field and 1 percent at
  degree 550, so it is offered up to degree 500 and refused above.
- `lunar_gravity(model, days, degree=...)` puts the field on the best
  orientation available: the kernel if SPICE and the download can be had, and
  otherwise the IAU model, with a warning that says so and why.
  `orientation="kernel"` or `"iau"` chooses one outright.
- `locked_axes` is a cruder picture kept for illustration: first axis toward
  the Earth, third along the orbital angular momentum. It is off by up to 10
  degrees, which makes every longitude-dependent term of a field wrong. Do
  not fly with it.

Two frame differences, measured here:

- GRGM1200A was solved in DE430's principal axes and the kernel is DE440's.
  No DE430 orientation kernel is distributed. DE421's and DE440's, which are,
  differ by 0.2 arcseconds, 1.7 m at the surface, and DE430 lies between them
  in time: far below the 55 km the shipped field resolves.
- The principal-axes frame is not the mean-Earth frame that maps use. They
  differ by a fixed 104 arcseconds, 875 m at the surface.

```python
# With the ephemeris extra and a connection the first time:
#   model = EphemerisModel.from_spice(Epoch.from_utc("2026-12-01"), 14, center="MOON",
#                                     segment_days=1.0)
#   axes = lunar_axes(model, 14)
#   real_moon = Perturbed(model, [lunar_field(50).term(axes=axes)], compiled=True)
```

### What it does, and how it was checked

A circular polar orbit 100 km above the Moon, flown for fourteen days from 1
December 2026 in the DE440 model about the Moon, with the Earth and the Sun:

| Model | Lowest altitude in 14 days |
| --- | --- |
| Point masses only | 99.9 km |
| With the field to degree 50, on the Moon's true axes | 87.8 km |

Checks:

- $J_2$ and $C_{22}$ from the shipped file are the Moon's published values,
  and every shipped number is the product's own, to the last digit.
- The acceleration to degree 100, at 100 km and at 50 km altitude, is the
  gradient of the potential written the textbook way, with normalized
  Legendre functions and angles, to 2e-6 of its size.
- The normalized and the plain recursion agree to degree 60.
- The Jacobian, by automatic differentiation, matches finite differences.

**Not checked against GMAT.** The plan was to fly a low lunar orbit here and
in GMAT with the same coefficients. GMAT as packaged by `gmatpy` has no lunar
gravity configured and refuses the Moon as the body with harmonics, so that
comparison has not been run. It needs NASA's own GMAT build.

Pitfalls: the field's GM and radius belong to the field, and using the
Moon's mean radius with these coefficients is a quiet error; cutting a field
at a degree drops real signal above it, which is not small close to the
surface; and an orientation in the wrong lunar frame is off by hundreds of
metres without anything failing.

References: Lemoine et al., "GRGM900C: A degree 900 lunar gravity model from
GRAIL primary and extended mission data", *Geophysical Research Letters* 41
(2014), doi:10.1002/2014GL060027; Park et al. (2021), cited above, for the
orientation.

### In the rotating frame, for the solver

`rotating_lunar_gravity(degree)` puts the same field into the CR3BP's
rotating frame, where a tidally locked Moon does not turn: it sits at
$(1 - \mu, 0, 0)$ with its first principal axis toward the Earth ($-x$), its
third along the orbit's normal ($+z$) and its second completing them ($-y$).
The term is then a plain function of position, on numbers and on symbols,
and every solver takes it through `Perturbed`:

```python
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.lunar_orientation import rotating_lunar_gravity
from orbitect.models.perturbations import Perturbed

lumpy = Perturbed(CR3BP(EARTH_MOON.mu), [rotating_lunar_gravity(4)])
```

It leaves out the librations (about 8 degrees each way) and the tilt of the
Moon's equator, so it is for design, not precise work; `lunar_gravity` in a
dated model is for that. Checks: 100 km over the north pole it gives
7.92e-7 km/s^2, against 7.90e-7 from $J_2$ alone; its Jacobian matches
finite differences to 1e-9; a call costs 0.06 ms at degree 4.

| Degree | 100 km polar orbit, lowest altitude in 14 days | Reference escape: delta-v, solve time |
| --- | --- | --- |
| none (CR3BP) | 99.9 km | 264.573 m/s, 7 s |
| 4 | 87.6 km | 264.572 m/s, 33 s; both reports pass |
| 8 | 90.1 km | 264.572 m/s, 92 s; both reports pass |
| 16 | 83.6 km | |

Near the surface the degree matters, and a low degree is a shape, not the
Moon: the lowest altitude moves by kilometres between degrees. Far from the
Moon it hardly matters at all: the escape, which stays 62,000 km away, moves
by a tenth of a millimetre per second. Use it where a design passes close to
the Moon, and check the result at a higher degree.

## Close approaches: propagation in a stretched time

Near a body the motion is fast: the acceleration grows as $1/d^2$ and the
time scale shrinks as $d^{3/2}$. An integrator that controls its step in time
takes a great many small steps through a close pass and loses accuracy there
however small they are. Sundman's remedy is to integrate in another variable,
$s$, with

$$
\frac{dt}{ds} = g, \qquad g = \Bigl(\sum_i d_i^{-p}\Bigr)^{-1},
$$

so that equal steps in $s$ are short steps in time near a body and long ones
far away. Time becomes one more state, $dx/ds = g\,f$, and the state
transition matrix follows the same way. With $p = 3/2$ a step is a fixed
fraction of the local orbital period wherever it is taken.

```python
from orbitect.propagate.regularized import propagate_regularized

earth_at, moon_place = [-sun.mu, 0.0, 0.0], [1.0 - sun.mu, 0.0, 0.0]
flown = propagate_regularized(sun, halo.x0, (0.0, halo.period), centers=[earth_at, moon_place])
print(flown.t[-1] == halo.period, len(flown.t))
```

On an orbit of eccentricity 0.999 about a point mass, one period closes to
2e-9 with 1,650 evaluations in stretched time; ordinary time gets to 1e-5
with 1,800. The answer does not depend on the stretching: a lunar flyby 1,000
km over the surface comes out the same to 2e-9 for $p$ = 0, 1, 1.5 and 2.

| Setting | Default | Meaning |
| --- | --- | --- |
| `centers` | required | The bodies to slow down near: fixed positions or callables of time |
| `power` | 1.5 | The exponent $p$. 1 is the classical choice, 0 is ordinary time |
| `stm` | off | Also carry the state transition matrix, for a fixed final time |
| `rtol`, `atol`, `method` | as `propagate` | Integrator settings |

Pitfalls: this is not a regularization in the strict sense, because the
singularity at $d = 0$ is still there and only approached gracefully; passing
through a collision takes a change of coordinates too. The output is at the
integrator's own steps, even in $s$ and not in time, with the last one exactly
at the final time. And a body left out of `centers` gets no help.

Reference: Berry and Healy, "The generalized Sundman transformation for
propagation of high-eccentricity elliptical orbits", *Advances in the
Astronautical Sciences* 112 (2002).

## From one model to the next: carrying an orbit over

A periodic orbit of the CR3BP is not an orbit of a model with the Sun in it,
or of the ephemeris. What survives is a nearby trajectory that keeps the
orbit's shape for as long as it is asked to. Finding it is a correction
problem, the same at every step of fidelity.

### The method

Lay the orbit down revolution after revolution as a chain of nodes: states
$X_k$ at times $t_k$. In the new model the arc flown from one node no longer
arrives at the next, and the gaps are the defects

$$
F_k = \varphi(t_k \to t_{k+1};\,X_k) - X_{k+1} .
$$

Newton's method closes them. Each arc's state transition matrix gives the
defect's slope, $dF_k = \Phi_k\,dX_k - dX_{k+1}$. There are six more unknowns
than equations, so there is a choice of correction, and it matters:

- **The smallest correction**, $dX = -J^T (J J^T)^{-1} F$, closes the gaps
  with the least movement at each step. Over many steps the trajectory can
  wander: carried into the ephemeris this way, a near-rectilinear orbit's
  perilune sank 17 km below the lunar surface.
- **The correction that ends nearest the orbit** closes the gaps and leaves
  the nodes as close to the starting chain as continuity allows. This is the
  default (`stay_close`, or `reference` for a single solve), and it gives the
  continuous trajectory nearest the CR3BP's orbit.

The matrix $J J^T$ is banded, so years of nodes cost no more per node than a
week. A long chain corrected all at once starts with every arc wrong and the
corrections fight for many iterations; `refine_in_stages` grows it a stretch
at a time, so that all but the newest nodes are already continuous.

### Into a dated model

Three things change at once between the CR3BP and the ephemeris:

- **The frame.** States go through the rotating frame of the real Earth and
  Moon at each node's date, in pulsating units, so the orbit keeps its place
  relative to the Moon.
- **The clock.** The CR3BP's time is the Moon's angle about the Earth. The
  real Moon speeds up and slows down, so node dates follow from
  $d\tau = dt/\sqrt{d(t)^3/GM}$: `pulsating_times`. Skipping this leaves a
  timing error that grows by hours over a year, and at perilune an hour is
  thousands of km.
- **The nodes.** An arc through perilune multiplies an error many thousands of
  times, and a node at perilune starts from the least reliable state. Three
  nodes a revolution, starting at apolune, keeps them away.

```python
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.transition import continue_through, refine_trajectory, stack_revolutions

nrho = load_orbit("nrho_9_2_l2_southern")
times, chain = stack_revolutions(CR3BP(sun.mu), nrho.x0, nrho.period, revolutions=4)

# Into the four-body model, the Sun's mass raised in two steps.
steps = [BCR4BP.from_system(sun_phase_deg=30.0, sun_scale=s) for s in (0.5, 1.0)]
with_sun = continue_through(steps, times, chain)[-1]
print(with_sun)

# Into the ephemeris (with the optional extra):
#   model = EphemerisModel.from_spice(Epoch.from_utc("2026-12-01"), days=30)
#   dates, carried = carry_into(model, times, chain)
#   in_ephemeris = refine_in_stages(model, dates, carried)
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `nodes_per_revolution` (`stack_revolutions`) | 3 | Nodes laid down in each revolution |
| `units` (`carry_into`) | `"pulsating"` | The convention for the frame and the clock |
| `tol` | 1e-10 | Largest defect allowed: 4 cm and 1e-7 m/s for the Earth and the Moon |
| `step_limit` | 0.02 | Farthest any node may move in one correction, 7,800 km |
| `reference`, `stay_close` | none; on | The chain to stay close to |
| `nodes_per_stage` (`refine_in_stages`) | 30 | Nodes added at each stage |
| `max_iterations` | 100 | Most corrections in one solve |
| `max_seconds`, `progress` | none | A time limit and a progress callback |

### The 9:2 near-rectilinear halo orbit in the ephemeris

The CR3BP's 9:2 NRHO, 118 revolutions of it, laid into the DE440 model from 1
December 2026 and grown thirty nodes at a time, anchored to the CR3BP's orbit:

| | |
| --- | --- |
| Span | 759 days (2.08 years), 118 revolutions, 355 nodes |
| Largest gap between arcs | 4.3 mm and 6e-8 m/s |
| Farthest any node moved from the CR3BP's orbit | 10,000 km |
| Apolune distance from the Moon, over all revolutions | 67,800 to 75,600 km (71,000 in the CR3BP) |
| Closest pass of the Moon's center | 2,830 km: 1,090 km above the surface |
| Corrections, and time on one core | 276; 66 minutes |

It is the same orbit, breathing with the Moon's distance and the Sun's angle.
The first 193 days alone take under three minutes. The run is too long for
the test suite, which carries six revolutions the same way; to repeat it, call
`stack_revolutions` with 118 revolutions, `carry_into` a model built for 780
days, and `refine_in_stages`.

Pitfalls: convergence is not existence. The corrector returns a continuous
trajectory of the length asked for and says nothing about the next
revolution; an unstable orbit leaves soon after the last node, and a real
vehicle needs station-keeping, for which this is the reference. And the
result depends on the starting date, because the Sun and the Moon's
eccentricity enter with it.

Reference: Dei Tos and Topputo, "Trajectory refinement of three-body orbits in
the real solar system model", *Advances in Space Research* 59 (2017).

### Problems in a dated model

**The idea.** A problem posed in the CR3BP lives in the rotating frame, where
the Earth and the Moon stand still. In the ephemeris they move, so three
things carry over with care. *The vehicle* is the same, wrapped around the
dated model; its thrust is a vector along the model's inertial axes. *The
constraints* move: a keepout sphere around the Moon is a fixed point in the
rotating frame and a moving one here. A problem's constraints are functions of
the state, so the time is carried as one more state, a clock, and a
constraint reads it:

$$
g(x) = |r - r_{Moon}(x_{clock})|^2 - R^2 \ge 0,
$$

with the Moon's fitted track, which evaluates on the optimizer's symbols.
*The start and the guess* go node by node through `carry_into`, the same
frame and pulsating clock as the orbits above, and each node's thrust is
turned onto the inertial axes and scaled by the frame's units. The CR3BP
answer is the seed: as with the Sun, a cold start in the ephemeris is not
tried.

```python
import math

from orbitect.models.ephemeris import CircularTrack, EphemerisModel, PointMass
from orbitect.optimize.dated import beyond_barycenter, carry_problem, outside_body
from orbitect.verify.benchmarks import escape_problem

mu = 1.215058560962404e-2
circle = EphemerisModel(
    center=PointMass("EARTH", 1 - mu),
    others=(PointMass("MOON", mu, CircularTrack(radius=1.0, rate=1.0)),),
)
one_engine = escape_problem(single_thruster=True, a_max_ms2=math.sqrt(2) * 1e-3, max_days=50.0)
keep_clear = (outside_body(circle, "MOON", 62112.0), outside_body(circle, "EARTH", 6478.0))
gone = (beyond_barycenter(circle, 1.5e6),)
# With a CR3BP answer `answer` to one_engine:
#   dated, start = carry_problem(one_engine, circle, answer, path=keep_clear, terminal=gone)
#   in_the_ephemeris = solve(dated, start)
```

**Checks.** With the Moon on a circle the dated model is the CR3BP seen from
the Earth, so the carried problem must give the same flight: the one-engine
escape (1.41 mm/s^2, keepout sphere, 50 days) gives 228.94 m/s in 39.96 days
against the CR3BP's 228.95 m/s in 39.94, and both reports pass. The keepout
follows the Moon along its track, and the barycenter with it.

**In DE440.** The same problem carried to two dates in the real Earth, Moon
and Sun (pulsating units), each seeded from the CR3BP answer, with the
keepout around the Moon's real track and the end 1.5 million km from the
moving barycenter:

| Departure | Delta-v | Flight | Checks |
| --- | --- | --- | --- |
| CR3BP | 228.95 m/s | 39.9 days | both pass |
| 1 December 2026 | 253.51 m/s | 49.6 days | both pass |
| 15 January 2027 | 252.18 m/s | 40.2 days | both pass |

Each solve takes five to seven minutes. The real system asks about 24 m/s more
than the CR3BP on both dates. The flight-time window is the same 50 days, and
on the first date the answer uses nearly all of it.

**When to leave.** `departure_sweep` solves the same problem for a range of
departure dates: each date's model from `build(date)`, each solve seeded
from its neighbour's answer (brought back to rotating coordinates with
`to_rotating_guess` and carried to the new date), and from the CR3BP answer
if that fails. A date that neither start reaches is then tried from the other
side: from the next later date that converged, and if that step is too long,
through dates in between, the step halved wherever it fails, down to one day
(`fill`, the most further solves spent on each such date). The one-engine
escape across one synodic month, every four days, in DE440:

| Departure | Delta-v | Against the CR3BP | Flight | Checks | Started from |
| --- | --- | --- | --- | --- | --- |
| 1 January 2027 | 212.9 m/s | -16.1 m/s | 49.3 days | both pass | the CR3BP answer |
| 5 January | 203.8 m/s | -25.1 m/s | 37.9 days | both pass | 1 January |
| 9 January | 208.1 m/s | -20.8 m/s | 35.3 days | both pass | the CR3BP answer |
| 13 January | 229.4 m/s | +0.5 m/s | 38.4 days | both pass | 9 January |
| 17 January | 287.6 m/s | +58.7 m/s | 37.5 days | both pass | 13 January |
| 21 January | not found at this thrust; see below | | | | neither, nor the later side |
| 25 January | 257.8 m/s | +28.8 m/s | 41.4 days | both pass | 17 January |
| 29 January | 226.2 m/s | -2.8 m/s | 49.8 days | both pass | 25 January |

The date moves the cost by 84 m/s in a month, more than the change of model:
the cheapest date is 25 m/s below the CR3BP's 229.0 m/s and the dearest 59
above, so leaving on the right day saves more than a third of the dearest
day's cost. The pattern follows where the Sun is as the vehicle climbs out.
Each date takes six to twenty minutes; the sweep took 73.

**The date that does not converge.** On 21 January neither start converged,
and stepping back from 25 January shows why. The cost climbs steeply toward
that date from both sides, and the engine runs flat out for longer each day:

| Departure | Delta-v | Flat out for | Checks | Started from |
| --- | --- | --- | --- | --- |
| 17 January | 287.6 m/s | | both pass | the CR3BP answer |
| 19 January | 416.3 m/s | | flies; fails Pontryagin's conditions | 17 January |
| 20 and 21 January | not converged | | | 19 January |
| 21 January | not converged | | | 22, 23 and 25 January |
| 22 January | 394.6 m/s | 3.2 days | both pass | 23 January |
| 23 January | 311.3 m/s | 2.5 days | both pass | 25 January |
| 25 January | 257.8 m/s | 2.0 days | both pass | the CR3BP answer |

With more thrust the same date solves, started from 22 January's answer and
then from each stronger engine's:

| Thrust on 21 January | Delta-v | Flat out for | Checks |
| --- | --- | --- | --- |
| 2.00 mm/s^2 | 245.3 m/s | 1.4 days | both pass |
| 1.75 mm/s^2 | 264.5 m/s | 1.7 days | both pass |
| 1.60 mm/s^2 | 285.6 m/s | 2.0 days | both pass |
| 1.50 mm/s^2 | not settled in 15 minutes, at 323 m/s | | |
| 1.45 mm/s^2 | 384.8 m/s | 3.0 days | both pass |
| 1.41 mm/s^2, the engine of the sweep | not converged, from the 1.45 mm/s^2 answer | | |

The cost runs away as the thrust comes down: 245, 265, 286 and then 385 m/s
at 1.45 mm/s^2, two and a half percent above the engine of the sweep, where
it does not converge from any of five starts. So 21 January is at or just
past the edge of what this engine can do. The vehicle has to push clear of
the keepout sphere in its first days, as on the
[disposal page](disposal.md), and on this date that takes all the thrust it
has and a little more: with a seventh more thrust the date costs no more than
its neighbours. The gap in the sweep is a statement about the engine on that
day, not a solver that gave up early.

`departure_sweep` can make this argument itself. With `ease`, a date reached
from neither side is solved with a stronger engine first, from its nearest
converged neighbour, and then with each weaker one in turn and at last as
posed: `ease=(1.4, 1.25, 1.13, 1.03)` is the ladder above. A date inside the
edge is reached that way; one at the edge is left not converged, and the
last level that flew says how near it is. Each level is a solve of ten
minutes or so, which is why it is off by default.

**Pitfalls.** The rotating-frame constraints are not rewritten for you: build
the dated ones with `outside_body` and `beyond_barycenter`, or write your own
on the state and the clock (the last state). Thrust limits per axis apply
along the model's inertial axes, so a per-axis vehicle is a different vehicle
here; prefer one engine with a limit on its size. A free departure point and a
fixed final state are rotating-frame conditions and are refused.

Reference: Parker and Anderson, *Low-Energy Lunar Trajectory Design* (2014),
chapter 2.

## Checked against GMAT

NASA's GMAT is flight-proven and independent of this package, so a
propagation that agrees with it checks the equations, the frames, the time
scales and the ephemeris handling here at once. It is an optional cross-check
and never a dependency: `cross_check_gmat` runs where the `gmatpy` package is
installed (`pip install "orbitect[gmat,ephemeris]"`).

Two correct propagators disagree by kilometres in a month unless they are
given the same problem, so the comparison matches:

- **The ephemeris.** The GMAT build carries DE405, so the model on this side
  is built on the same DE405 file through SPICE.
- **The constants.** GMAT's default gravitational parameters, which differ
  from DE440's in the eighth digit.
- **The forces.** Point masses for the Earth, the Moon and the Sun on both
  sides.
- **The frame and the clock.** Earth-centered J2000 axes and a UTC epoch.

The test flight is thirty days from the apolune of the 9:2 near-rectilinear
halo orbit laid into the real Earth-Moon frame on 1 December 2026. It passes
the Moon closely four times, and each pass magnifies any difference between
the two propagators.

| Days | Position difference | Velocity difference |
| --- | --- | --- |
| 1 | 0.4 mm | 0.00002 mm/s |
| 5 | 0.25 m | 0.0007 mm/s |
| 10 | 0.53 m | 0.006 mm/s |
| 20 | 0.75 m | 0.003 mm/s |
| 30 | 2.1 m | 0.012 mm/s |

The gate asked for 1 km after 30 days. The same check with this package's
default model, on DE440 with DE440's constants, differs from GMAT by 0.8 km
after 30 days: both are right, and that is what a different ephemeris and
eighth-digit constants are worth.

One thing found on the way: SPICE keeps a single pool of kernels for the whole
process, and a later kernel overrides an earlier one. A DE440 model and a
DE405 model built in the same session were reading each other's ephemeris
until each model was made to load exactly its own kernels.

`gmatpy` is a third-party packaging of the GMAT engine, not a NASA release.
It is used as GMAT's own Python interface would be.

## For the front end

Everything on this page is a plain call that returns plain data.

| Call | Returns | Time |
| --- | --- | --- |
| `carry_problem(problem, model, seed)` | A dated `Problem` with a clock, and the seed carried as a `Guess` | Instant to build; the solve is the slow part, seconds to minutes |
| `outside_body(model, body, radius_km)` | A `Constraint` on the state and the clock | Instant |
| `beyond_barycenter(model, radius_km)` | A `Constraint` on the state and the clock | Instant |
| `departure_sweep(problem, seed, dates, build)` | A `DepartureSweep`: `points`, `summary()`, `rows()` | Six to twenty minutes a date in DE440, up to `fill` solves more for each date missed, and one for each level of `ease`. Takes `max_seconds`, `solve_seconds`, `fill`, `ease` and `progress` |
| `to_rotating_guess(solution, model)` | A dated answer back in rotating coordinates, as a `Guess` | Instant |
| `rotating_lunar_gravity(degree)` | A `FieldHarmonics` term for `Perturbed` around the CR3BP | Instant to build; 0.06 ms a call at degree 4 |
| `BCR4BP.from_system(sun_phase_deg=...)` | A model, accepted wherever the CR3BP is: `propagate`, `escape_problem(model=...)`, `scan_burns`, `solve`, `solve_shooting` and both reports | Instant |
| `model.sun_position(t)`, `model.sun_angle(t)` | The Sun's position (rotating frame, nondimensional) and angle (radians) at any time, for drawing its direction | Instant |
| `escape_problem(model=...)` | The same `Problem` as before, flown in that model | Instant |
| `solve(problem, guess)` with the Sun | A `Solution` as before | 15 to 70 s for the escape, started from the CR3BP's answer; without the keepout sphere several minutes, and it can fail |
| `coast_on(solution, days=...)`, `coast_from(model, t0, x0, duration)` | A `CoastReport`: `passed`, `verdict`, `returned`, `complete`, `summary()` and `rows()` | About 0.3 s for ten years |
| `DepartureMap.fly(aim, problem=...)` | A `BurnCandidate`: an aimed burn flown in another problem, such as the same one with the Sun | About 1 s |
| `Epoch.from_utc(text)`, `epoch.utc()`, `epoch.iso(scale)`, `epoch.jd(scale)`, `epoch.seconds(scale)`, `epoch + seconds` | An `Epoch`, or its date as text or a number in UTC, TAI, TT or TDB | Instant |
| `mean_sun_phase_deg(epoch)` | The four-body model's `sun_phase_deg` for a departure at that date, degrees | Instant |
| `synodic_frame(...)`, `frame.to_inertial(state, units)`, `frame.to_rotating(state, units)` | A `SynodicFrame`; states in km and km/s on the inertial side, nondimensional on the rotating side | Instant |
| `EphemerisModel.from_spice(epoch, days)` | A model, accepted wherever the CR3BP is; `body_state(name, t)`, `from_rotating(state, t)`, `to_rotating(state, t)`, `date(t)` | 0.15 s for 60 days; needs the optional extra |
| `Perturbed(model, [SolarRadiationPressure(...), GravityHarmonics(...)])` | A model, accepted wherever the CR3BP is | Instant to build |
| `sunlight.sunlight(t, state)` | The fraction of sunlight at a state, 0 to 1, for shading a trajectory where it is in shadow | Instant |
| `lunar_field(degree)`, `read_shadr(path)` | A `GravityField`: `summary()`, `truncated(degree)`, `resolved_altitude_km()`, and `term(...)` for `Perturbed` | Instant; a second to read a full file to degree 100 |
| `fetch_field(name)`, `fetch_lunar_kernels()` | Paths of the downloaded files in a cache. Take `max_seconds` and `progress` | 88 MB and 12 MB once; instant after |
| `lunar_gravity(model, days, degree=...)` | The Moon's field as a term for `Perturbed`, on the kernel's orientation or, with a warning, the IAU model's | Under a second, plus the 12 MB download the first time |
| `IauLunarAxes(epoch)` | The Moon's axes from the IAU rotation model, offline; `matrix(t)` for drawing | Instant |
| `lunar_axes(model, days)`, `locked_axes(model, start, end)` | An `AxesTrack`: the Moon's axes over time, for `term(axes=...)`; `matrix(t)` gives the rotation for drawing a turning Moon | Under a second |
| `propagate_regularized(model, x0, t_span, centers=...)` | A `Trajectory`, as from `propagate`, at the integrator's own steps | About as `propagate`; faster through close passes |
| `stack_revolutions(model, x0, period, revolutions)`, `carry_into(model, times, states)` | Node times and states, as arrays | Instant |
| `refine_trajectory(model, times, states)`, `refine_in_stages(...)`, `continue_through(models, times, states)` | A `RefinedTrajectory` (or a list of them): `passed`, `summary()`, `rows()` and `fly()` for the path to draw | 2 s for 6 revolutions with the Sun; 10 s for 6 in the ephemeris; minutes for years. Takes `max_seconds` and `progress` |
| `cross_check_gmat(state_km, epoch, days)` | A `GmatCheck`: `passed`, `summary()`, `rows()` | 3 s for 30 days; needs the optional extras |
| `smooth_step`, `smooth_sign`, `smooth_abs`, `smooth_max`, `smooth_min`, `clip` | The same kind of value they are given: a number, an array or a symbol | Instant |
| `Table1D(x, values)`, `Table2D(x, y, values)` | A function of one or two variables: call it, or ask for `derivative(x)` or `gradient(x, y)` | Instant to build; a microsecond or so a lookup |

| Call | Keys |
| --- | --- |
| `coast.summary()` | `passed`, `verdict`, `returned`, `complete`, `duration_days`, `return_radius_km`, `closest_km`, `closest_days`, `return_days` (None if it stays away), `farthest_km`; for a model with a Jacobi constant `jacobi_start`, `jacobi_min`, `jacobi_max` |
| `sweep.summary()` | `dates`, `converged`, `cheapest_date`, `cheapest_delta_v_ms`, `dearest_delta_v_ms`, `spread_ms`, `reference_delta_v_ms` (the CR3BP answer), `complete`, `check` ("pass" if every date converged and passed both reports) |
| `sweep.rows()` | One per date: `date`, `converged`, `delta_v_ms`, `flight_days`, `change_ms` (against the CR3BP), `flown`, `optimal`, `seeded_from` (`neighbour`, `CR3BP`, or `later neighbour` for a date filled in afterwards, with the dates stepped through if any, or a neighbour's date "with the thrust eased" and the levels) |
| `coast.rows()` | One per stored state: `t_days`, `position_km`, `distance_km`, `jacobi` |

For dates on the time axis, hold one `Epoch` for the start of a flight and
add the flight's elapsed seconds to it: `(epoch + t_seconds).utc(0)` is the
label. With the four-body model, `mean_sun_phase_deg(epoch)` turns a chosen
departure date into the Sun's angle.

For a model switch, build the problem with `model=None` (the CR3BP) or with a
`BCR4BP`, and offer the Sun's angle at departure as a dial from 0 to 360
degrees; the answers nearly repeat every 180. `coast_on` takes `max_seconds`
and `progress`; cut short, its report has `complete` False and a verdict that
says so. A coast far from the Earth has few stored states, so draw it from
`rows()` as it is and do not expect even spacing in time.

## Known limits

- The four-body model is not self-consistent and its month is 30.15 days long;
  see the pitfalls above. It shows what the Sun does, not where the Moon is on
  a date.
- Solves without the keepout sphere, the least steady in the CR3BP, are less
  steady with the Sun: several of the sixteen attempted here did not converge.
- `map_departures` needs a periodic orbit of the model, and refuses the
  CR3BP's halo with the Sun. Aims from the CR3BP can be flown with the Sun
  through `fly(aim, problem=...)`.
- A coast's verdict is one sample of a chaotic flight.
- `rotating_lunar_gravity` holds the Moon's axes fixed in the rotating frame:
  no librations, no tilt.
- The ephemeris model's bodies are points. A problem posed in rotating
  coordinates carries over with `carry_problem`, but its constraints are
  rebuilt by hand on the clock, and a free departure point, a fixed final
  state, constants and totals are not carried.
- A table costs every one of its intervals when it is evaluated on symbols, so
  tables inside an optimizer should stay at tens of points an axis.
- The sealed escape's flight-time window, 45 to 51 days, was chosen for the
  CR3BP. With the Sun the best time to seal depends on the Sun's angle, and
  the window pins several solves to one of its ends.
