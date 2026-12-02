# Higher-fidelity models

The CR3BP has two bodies on circles and nothing else. This page is about what
is added to it on the way to the real Sun, Earth and Moon, one model at a time,
and what each addition does to a design made without it. Every model here has
the same interface as the CR3BP, so the propagator, every solver and every
check take it unchanged.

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
