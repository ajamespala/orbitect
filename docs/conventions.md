# Conventions

These rules apply to every module. Code that breaks one is a bug.

## Units

Everything inside the package is nondimensional. The circular restricted three-body
problem (CR3BP) scales length so the primaries are one unit apart, mass so their
total is one, and time so the rotating frame turns at one radian per unit.

The Earth-Moon system uses the values from JPL's Three-Body Periodic Orbits catalog,
so catalog orbits load directly.

| Quantity | Symbol | Value |
| --- | --- | --- |
| Mass ratio | $\mu$ | 1.215058560962404e-2 |
| Length unit | LU | 389,703.264829278 km |
| Time unit | TU | 382,981.289129055 s (4.432654 days) |
| Velocity unit | LU/TU | 1.017552 km/s |
| Acceleration unit | LU/TU² | 2.656923e-6 km/s² |

One revolution of the rotating frame is $2\pi$ TU, about 27.85 days. That is not
the 27.32-day sidereal month, because JPL fits LU and $G(m_1 + m_2)$ rather than
using the real mean distance and period.

Conversion happens only at the API edge, in {mod}`orbitect.core.units`. The public
API takes and returns km, s and kg; results meant for people are reported in
delta-v (m/s), days and kg.

Variables that hold dimensional values carry a unit suffix: `r_km`, `v_kms`,
`a_kms2`, `t_s`, `t_days`, `dv_ms`, `m_kg`. A name without a suffix is
nondimensional.

## States and frames

A state is `[x, y, z, vx, vy, vz]`: position first, then velocity. Every state
names its frame. In code that means a {class}`orbitect.core.frames.State`, or a
raw array whose frame is stated in the function's name or docstring.

Both frames are centered on the barycenter of the primaries.

Rotating
: x points from the larger primary to the smaller, z along their orbital angular
  momentum, y completes the right-handed set. The larger primary sits at
  $x = -\mu$, the smaller at $x = 1 - \mu$.

Inertial
: Fixed axes that coincide with the rotating axes at $t = 0$.

$$
r_I = C(t)\, r_R, \qquad v_I = C(t)\, (v_R + \hat z \times r_R)
$$

where $C(t)$ is the rotation by angle $t$ about z.

Converting units never changes a frame. A rotating-frame velocity in km/s is still
a rotating-frame velocity.

## Numerics

- One dynamics model is shared by the propagator, every solver and every check.
- Jacobians and adjoints come from code (analytic or automatic differentiation)
  and are tested against finite differences. They are never derived by hand.
- Floats are never compared with `==` unless the operation is exact. Each test
  names its tolerance and says why it is that size.

## Code

- Python 3.12 or newer. NumPy and SciPy at the core.
- `ruff` formats and lints; `mypy --strict` checks types on the package.
- Public functions have type hints and NumPy-style docstrings that state units.
- Every change ships with tests.
