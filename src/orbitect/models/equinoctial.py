r"""Two-body motion under thrust in modified equinoctial elements.

A low-thrust transfer takes hundreds of revolutions, and in positions and
velocities every one of them is a full swing of all six numbers. In orbital
elements the same flight is five numbers that drift slowly and one angle that
runs. The *modified equinoctial* set has no singularity at zero eccentricity or
zero inclination, where the classical elements lose track of their angles:

.. math::

    p = a (1 - e^2), \quad f = e \cos(\omega + \Omega), \quad
    g = e \sin(\omega + \Omega), \quad h = \tan\tfrac{i}{2} \cos\Omega, \quad
    k = \tan\tfrac{i}{2} \sin\Omega, \quad L = \Omega + \omega + \nu .

With thrust acceleration :math:`(u_r, u_t, u_n)` along the radius, across it in
the orbit plane, and along the orbit normal, and with :math:`w = 1 + f \cos L +
g \sin L`, :math:`s^2 = 1 + h^2 + k^2`, :math:`q = \sqrt{p / \mu}`,

.. math::

    \dot p &= \frac{2 p}{w}\, q\, u_t \\
    \dot f &= q \Big[ u_r \sin L + \frac{(w + 1) \cos L + f}{w} u_t
              - \frac{g\,(h \sin L - k \cos L)}{w} u_n \Big] \\
    \dot g &= q \Big[ -u_r \cos L + \frac{(w + 1) \sin L + g}{w} u_t
              + \frac{f\,(h \sin L - k \cos L)}{w} u_n \Big] \\
    \dot h &= q\, \frac{s^2 \cos L}{2 w}\, u_n, \qquad
    \dot k = q\, \frac{s^2 \sin L}{2 w}\, u_n \\
    \dot L &= \sqrt{\mu p}\, \Big(\frac{w}{p}\Big)^2
              + q\, \frac{h \sin L - k \cos L}{w}\, u_n .

**An angle as the independent variable.** Time is a poor clock for this
flight: a mesh even in time puts most of its points where the orbit is slow.
So the flight is clocked by an angle :math:`\sigma` that advances as the true
longitude would without thrust,

.. math::

    \frac{d\sigma}{dt} = \sqrt{\mu p}\, \Big(\frac{w}{p}\Big)^2 ,

and every rate is divided by that. Time becomes one more state, :math:`dt /
d\sigma`, and the longitude stays a state too, with :math:`dL / d\sigma = 1`
plus a small term from thrust along the orbit normal. A mesh even in
:math:`\sigma` has the same number of points on every revolution, and the
number of revolutions is the length of the flight over :math:`2\pi`. Dividing
by :math:`d\sigma/dt` instead of by :math:`\dot L` itself keeps the dynamics
linear in the thrust, which the thrust law of Pontryagin's principle and its
report rely on.

Along with the elements the state carries the time, the delta-v spent so far
and, for a vehicle with mass, the mass as a fraction of the initial mass.
Delta-v and mass are states because in the angle domain a cost integrated over
the independent variable would be an integral over angle, not time. Minimum
propellant, minimum delta-v and minimum time are then all costs on the final
state (``Cost.END``).

Pitfalls. The set is singular for an orbit turned a half circle from the
reference plane (:math:`i = \pi`). The elements here are osculating: under
thrust they wobble once a revolution around their slow drift. An optimizer can
step to a negative :math:`p` on its way, where the square roots fail, so
bound it from below. No oblateness or drag is modelled.

Reference: Walker, Ireland and Owens, "A set of modified equinoctial orbit
elements", *Celestial Mechanics* 36 (1985), with the 1986 erratum; Betts,
*Practical Methods for Optimal Control* (2010), section 6.3.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.functions import cos, is_symbolic, sin, sqrt
from orbitect.orbits.elements import Elements

__all__ = ["EquinoctialThrust", "elements_to_equinoctial", "equinoctial_to_elements"]


def elements_to_equinoctial(elements: Elements) -> NDArray[np.float64]:
    """Convert classical elements to ``[p, f, g, h, k, L]``; angles in rad."""
    e, i = elements.e, elements.i
    if not i < math.pi:
        raise ValueError("equinoctial elements are singular at an inclination of 180 degrees")
    along = elements.argp + elements.raan
    lean = math.tan(0.5 * i)
    return np.array(
        [
            elements.a * (1.0 - e * e),
            e * math.cos(along),
            e * math.sin(along),
            lean * math.cos(elements.raan),
            lean * math.sin(elements.raan),
            along + elements.nu,
        ]
    )


def equinoctial_to_elements(x: ArrayLike) -> Elements:
    """Convert ``[p, f, g, h, k, L]`` to classical elements; angles in rad.

    For a circular orbit the argument of periapsis is returned as zero, and for
    an orbit in the reference plane so is the node.
    """
    p, f, g, h, k, longitude = (float(v) for v in np.asarray(x, dtype=np.float64)[:6])
    e = math.hypot(f, g)
    raan = math.atan2(k, h) % (2.0 * math.pi) if math.hypot(h, k) > 0.0 else 0.0
    along = math.atan2(g, f) if e > 0.0 else raan
    return Elements(
        a=p / (1.0 - e * e),
        e=e,
        i=2.0 * math.atan(math.hypot(h, k)),
        raan=raan,
        argp=(along - raan) % (2.0 * math.pi),
        nu=(longitude - along) % (2.0 * math.pi),
    )


@dataclass(frozen=True)
class EquinoctialThrust:
    """Two-body motion under thrust, in modified equinoctial elements.

    The state is ``[p, f, g, h, k, L, t, dv]`` and, with a mass, ``m`` after
    it: the elements with the true longitude, the time, the delta-v spent so
    far and the mass as a fraction of the initial mass. The control is the thrust
    acceleration (thrust per unit of initial mass, with a mass) along the
    radius, across it in the orbit plane and along the orbit normal.

    Parameters
    ----------
    mu : float
        Gravitational parameter, in the units of the state.
    independent : {"angle", "time"}
        The independent variable. With ``"angle"`` a problem's times, ``t0``
        and ``tf_bounds`` are angles in rad, which advance as the true
        longitude does without thrust: one revolution is two pi.
    exhaust_velocity : float, optional
        Carry the mass, with this exhaust velocity. Without it the vehicle is
        mass-agnostic and the control is an acceleration.
    """

    mu: float
    independent: str = "angle"
    exhaust_velocity: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu) and self.mu > 0.0):
            raise ValueError(f"mu must be finite and positive, got {self.mu!r}")
        if self.independent not in ("angle", "time"):
            raise ValueError(f"independent must be 'angle' or 'time', got {self.independent!r}")
        ve = self.exhaust_velocity
        if ve is not None and not is_symbolic(ve) and not (math.isfinite(ve) and ve > 0.0):
            raise ValueError(f"exhaust_velocity must be finite and positive, got {ve!r}")

    # --- Layout -------------------------------------------------------------------
    @property
    def state_dim(self) -> int:
        """Number of state components: six elements, time, delta-v and perhaps mass."""
        return 8 if self.exhaust_velocity is None else 9

    @property
    def control_dim(self) -> int:
        """Number of control components: radial, transverse and normal thrust."""
        return 3

    @property
    def position_dim(self) -> int:
        """Zero: the state holds elements, not positions; see :meth:`cartesian`."""
        return 0

    @property
    def time_index(self) -> int:
        """Index of the time in the state."""
        return 6

    @property
    def delta_v_index(self) -> int:
        """Index of the delta-v spent so far."""
        return 7

    @property
    def mass_index(self) -> int | None:
        """Index of the mass in the state, or None for a mass-agnostic vehicle."""
        return None if self.exhaust_velocity is None else 8

    @property
    def effort(self) -> str:
        """What delta-v and propellant are spent on: the thrust's magnitude."""
        return "magnitude"

    @property
    def independent_unit(self) -> tuple[str, float] | None:
        """Name and size of one unit of the independent variable, when it is not time."""
        return ("revolution", 2.0 * math.pi) if self.independent == "angle" else None

    def start(
        self, elements: Elements | ArrayLike, t0: float = 0.0
    ) -> tuple[float, NDArray[np.float64]]:
        """Build a problem's ``t0`` and ``x0`` from an orbit.

        Parameters
        ----------
        elements : Elements or array_like
            Classical elements, or ``[p, f, g, h, k, L]``.
        t0 : float
            Time at the start.

        Returns
        -------
        independent : float
            The starting value of the independent variable: ``t0``, or the true
            longitude.
        x0 : numpy.ndarray
            The starting state, with no delta-v spent and full mass.
        """
        if isinstance(elements, Elements):
            orbit = elements_to_equinoctial(elements)
        else:
            orbit = np.asarray(elements, dtype=np.float64)[:6]
        tail = [0.0] if self.exhaust_velocity is None else [0.0, 1.0]
        begin = float(orbit[5]) if self.independent == "angle" else float(t0)
        return begin, np.array([*orbit, t0, *tail])

    def spent(self, u: ArrayLike) -> float:
        """Thrust the vehicle pays for under control ``u``: its magnitude."""
        return float(np.linalg.norm(np.asarray(u, dtype=np.float64)))

    # --- Dynamics -----------------------------------------------------------------
    def equations(
        self, t: Any, x: Sequence[Any], u: Sequence[Any], effort: Any = None
    ) -> tuple[Any, ...]:
        """Right-hand side on scalar components.

        ``t`` is the independent variable, which the equations do not depend
        on. ``effort`` is the thrust's magnitude,
        which an optimizer passes as its own smooth expression; left out, it is
        computed from ``u``.
        """
        p, f, g, h, k, longitude = x[:6]
        if effort is None:
            effort = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
        mass = x[8] if self.exhaust_velocity is not None else 1.0
        ur, ut, un = (component / mass for component in u)
        sl, cl = sin(longitude), cos(longitude)
        w = 1.0 + f * cl + g * sl
        s2 = 1.0 + h * h + k * k
        q = sqrt(p / self.mu)
        lean = (h * sl - k * cl) / w
        # How fast the longitude turns without thrust.
        turn = sqrt(self.mu * p) * (w / p) ** 2
        rates = [
            2.0 * p / w * q * ut,
            q * (ur * sl + ((w + 1.0) * cl + f) / w * ut - g * lean * un),
            q * (-ur * cl + ((w + 1.0) * sl + g) / w * ut + f * lean * un),
            q * s2 * cl / (2.0 * w) * un,
            q * s2 * sl / (2.0 * w) * un,
            turn + q * lean * un,
            1.0 + 0.0 * p,
            effort / mass,
        ]
        if self.exhaust_velocity is not None:
            rates.append(-effort / self.exhaust_velocity)
        if self.independent == "angle":
            rates = [rate / turn for rate in rates]
        return tuple(rates)

    @cached_property
    def _function(self) -> ca.Function:
        t = ca.SX.sym("t")
        x = ca.SX.sym("x", self.state_dim)
        u = ca.SX.sym("u", 3)
        paid = ca.SX.sym("paid")
        rate = ca.vertcat(
            *self.equations(t, [x[i] for i in range(self.state_dim)], [u[0], u[1], u[2]], paid)
        )
        outputs = [rate, ca.jacobian(rate, x), ca.jacobian(rate, u), ca.jacobian(rate, paid)]
        return ca.Function("equinoctial", [t, x, u, paid], outputs)

    def _evaluate(
        self, t: float, x: ArrayLike, u: ArrayLike, paid: float | None
    ) -> tuple[NDArray[np.float64], ...]:
        u_arr = np.asarray(u, dtype=np.float64)
        effort = self.spent(u_arr) if paid is None else float(paid)
        rate, A, B, e = self._function(float(t), np.asarray(x, dtype=np.float64), u_arr, effort)
        return np.array(rate).ravel(), np.array(A), np.array(B), np.array(e).ravel()

    def rhs(
        self, t: float, x: ArrayLike, u: ArrayLike, paid: float | None = None
    ) -> NDArray[np.float64]:
        """Rate of change of the state with the independent variable, under thrust ``u``."""
        return self._evaluate(t, x, u, paid)[0]

    def jacobians(
        self, t: float, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx`` and ``B = df/du``, by automatic differentiation.

        ``B`` includes the slope of the thrust's magnitude, taken as zero where
        the thrust is zero.
        """
        _, A, B, e = self._evaluate(t, x, u, None)
        u_arr = np.asarray(u, dtype=np.float64)
        size = float(np.linalg.norm(u_arr))
        slope = u_arr / size if size > 0.0 else np.zeros(3)
        return A, B + np.outer(e, slope)

    def effort_jacobians(
        self, t: float, x: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """How the state rate depends on the thrust and on its magnitude.

        The dynamics are linear in both, with either independent variable:
        ``f = f0 + B u + e E(u)``.
        """
        _, _, B, e = self._evaluate(t, x, np.zeros(3), 0.0)
        return B, e

    # --- Geometry -----------------------------------------------------------------
    def cartesian(self, t: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
        """Convert states to inertial position and velocity.

        Parameters
        ----------
        t : array_like, shape (...)
            The independent variable at each state; unused, since the state
            holds its own longitude.
        x : array_like, shape (..., n)
            The states.

        Returns
        -------
        numpy.ndarray, shape (..., 6)
            Position then velocity, in the frame the elements refer to.
        """
        arr = np.asarray(x, dtype=np.float64)
        p, f, g, h, k = (arr[..., i] for i in range(5))
        angle = arr[..., 5]
        sl, cl = np.sin(angle), np.cos(angle)
        w = 1.0 + f * cl + g * sl
        r = p / w
        s2 = 1.0 + h * h + k * k
        a2 = h * h - k * k
        root = np.sqrt(self.mu / p)
        position = [
            r / s2 * (cl + a2 * cl + 2.0 * h * k * sl),
            r / s2 * (sl - a2 * sl + 2.0 * h * k * cl),
            2.0 * r / s2 * (h * sl - k * cl),
        ]
        velocity = [
            -root / s2 * (sl + a2 * sl - 2.0 * h * k * cl + g - 2.0 * f * h * k + a2 * g),
            -root / s2 * (-cl + a2 * cl + 2.0 * h * k * sl - f + 2.0 * g * h * k + a2 * f),
            2.0 * root / s2 * (h * cl + k * sl + f * h + g * k),
        ]
        return np.stack([*position, *velocity], axis=-1)

    def radius(self, x: ArrayLike) -> NDArray[np.float64]:
        """Distance from the central body at states of shape (..., n)."""
        arr = np.asarray(x, dtype=np.float64)
        angle = arr[..., 5]
        return np.asarray(
            arr[..., 0] / (1.0 + arr[..., 1] * np.cos(angle) + arr[..., 2] * np.sin(angle))
        )
