r"""Bicircular restricted four-body problem (BCR4BP) in the Earth-Moon rotating frame.

The CR3BP with the Sun added. The two primaries keep their circular orbits and
the rotating frame of :mod:`orbitect.models.cr3bp` is unchanged. The Sun moves
on a circle of radius :math:`a_s` about the primaries' barycenter, in their
orbital plane. Seen from the rotating frame it goes around clockwise at the rate
:math:`\omega_s = n_s - 1`, where :math:`n_s` is its inertial mean motion, so
its position is

.. math::

    r_s(t) = a_s\,(\cos\theta, \sin\theta, 0), \qquad \theta = \theta_0 + \omega_s t .

The spacecraft feels the Sun's pull, minus the pull the Sun exerts on the
barycenter, since the frame's origin falls toward the Sun too:

.. math::

    \ddot x - 2\dot y = \Omega_x + s_x, \qquad
    \ddot y + 2\dot x = \Omega_y + s_y, \qquad
    \ddot z = \Omega_z + s_z,

.. math::

    s = -m_s \left( \frac{r - r_s}{|r - r_s|^3} + \frac{r_s}{a_s^3} \right),

with :math:`m_s` the Sun's mass in units of the primaries' total mass. The two
terms in the bracket are each about :math:`1/a_s^2` and nearly cancel: what is
left is the Sun's tide, about :math:`m_s |r| / a_s^3`, some 400 times smaller
near the Moon. The code evaluates the difference in Battin's form, which does
not subtract:

.. math::

    s = -\frac{m_s}{|r - r_s|^3}\,\bigl(r + f(q)\, r_s\bigr), \qquad
    q = \frac{r \cdot (r - 2 r_s)}{a_s^2}, \qquad
    f(q) = \frac{q\,(3 + 3q + q^2)}{1 + (1 + q)^{3/2}} .

The equations depend on time through the Sun's angle, so there is no Jacobi
constant. The same quantity, :math:`C = 2\Omega - v^2`, is still defined at
every instant and is what the model's :meth:`BCR4BP.jacobi_constant` returns:
the energy-like measure of the Earth-Moon problem, which the Sun now changes
slowly. The quantity the equations do derive from is the time-dependent
pseudo-potential

.. math::

    \Omega_4(t, r) = \Omega(r) + \frac{m_s}{|r - r_s|}
        - \frac{m_s}{a_s^3}\, r \cdot r_s .

**What the model leaves out.** The primaries do not feel the Sun, so the model
is not a solution of the four-body problem (it is called incoherent for that).
The Moon's orbit is neither inclined to the Sun's nor eccentric. It is the
simplest model in which the Sun acts at all, and the first step from the CR3BP
to the ephemeris.

Reference: Simó, Gómez, Jorba and Masdemont, "The bicircular model near the
triangular libration points of the RTBP", in *From Newton to Chaos* (1995).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.bodies import AU_KM, SUN, Body
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models import cr3bp
from orbitect.models.functions import cos, sin

__all__ = ["BCR4BP"]


def _sun_position(t: Any, distance: float, rate: float, phase: float) -> tuple[Any, Any]:
    """Return the Sun's rotating-frame x and y at time ``t``; its z is zero."""
    angle = phase + rate * t
    return distance * cos(angle), distance * sin(angle)


def _sun_acceleration(
    px: Any, py: Any, pz: Any, sx: Any, sy: Any, mass: float, distance: float
) -> tuple[Any, Any, Any]:
    """Return the Sun's pull on the spacecraft minus its pull on the barycenter."""
    q = (px * (px - 2.0 * sx) + py * (py - 2.0 * sy) + pz * pz) / distance**2
    root = (1.0 + q) ** 1.5
    f = q * (3.0 + 3.0 * q + q * q) / (1.0 + root)
    k = -mass / (distance**3 * root)
    return k * (px + f * sx), k * (py + f * sy), k * pz


@dataclass(frozen=True, slots=True)
class BCR4BP:
    """The unpowered bicircular four-body problem, as a model for every solver.

    Nondimensional, in the rotating frame of the two primaries with the origin at
    their barycenter: the frame and units of :class:`~orbitect.models.cr3bp.CR3BP`.

    Parameters
    ----------
    mu : float
        Mass ratio of the two primaries, dimensionless, in ``(0, 0.5]``.
    sun_mass : float
        The Sun's mass in units of the primaries' total mass, dimensionless.
        Zero gives the CR3BP.
    sun_distance : float
        Radius of the Sun's circle about the barycenter, nondimensional (LU).
    sun_phase : float
        The Sun's angle at ``t = 0``, in radians, measured from the rotating
        +x axis (the line from the larger primary to the smaller) toward +y.
        For the Earth and the Moon, 0 is a new moon, with the Moon between the
        Earth and the Sun, and pi is a full moon.
    sun_rate : float, optional
        Rate of the Sun's angle in the rotating frame, in rad/TU. Negative: the
        Sun goes around clockwise. The default follows from Kepler's third law
        for the Sun's circle, ``sqrt((1 + sun_mass) / sun_distance**3) - 1``.
    """

    mu: float
    sun_mass: float
    sun_distance: float
    sun_phase: float = 0.0
    sun_rate: float = math.nan

    def __post_init__(self) -> None:
        if not 0.0 < self.mu <= 0.5:
            raise ValueError(f"mu must be in (0, 0.5], got {self.mu!r}")
        if not (math.isfinite(self.sun_mass) and self.sun_mass >= 0.0):
            raise ValueError(f"sun_mass must be finite and not negative, got {self.sun_mass!r}")
        if not (math.isfinite(self.sun_distance) and self.sun_distance > 0.0):
            raise ValueError(
                f"sun_distance must be finite and positive, got {self.sun_distance!r}"
            )
        if not math.isfinite(self.sun_phase):
            raise ValueError(f"sun_phase must be finite, got {self.sun_phase!r}")
        if math.isnan(self.sun_rate):
            mean_motion = math.sqrt((1.0 + self.sun_mass) / self.sun_distance**3)
            object.__setattr__(self, "sun_rate", mean_motion - 1.0)
        elif not math.isfinite(self.sun_rate):
            raise ValueError(f"sun_rate must be finite, got {self.sun_rate!r}")

    @classmethod
    def from_system(
        cls,
        system: System = EARTH_MOON,
        *,
        sun_phase_deg: float = 0.0,
        sun: Body = SUN,
        sun_distance_km: float = AU_KM,
        sun_scale: float = 1.0,
    ) -> BCR4BP:
        """Build the model for a three-body system from values in km and s.

        Parameters
        ----------
        system : System
            The two primaries and their units. Defaults to the Earth and the Moon.
        sun_phase_deg : float
            The Sun's angle at ``t = 0``, in degrees; see ``sun_phase``.
        sun : Body
            The fourth body. Its gravitational parameter is divided by the
            system's, ``LU^3 / TU^2``.
        sun_distance_km : float
            Radius of the Sun's circle, in km. Defaults to one astronomical unit.
        sun_scale : float
            Multiplies the Sun's mass while its circle and rate stay as they
            are, dimensionless. 1 is the real Sun and 0 the CR3BP; values
            between carry a design from one model to the other step by step.

        Returns
        -------
        BCR4BP
        """
        if not 0.0 <= sun_scale <= 1.0:
            raise ValueError(f"sun_scale must be between 0 and 1, got {sun_scale!r}")
        mass = sun.mu_km3s2 / (system.LU_km**3 / system.TU_s**2)
        distance = sun_distance_km / system.LU_km
        return cls(
            mu=system.mu,
            sun_mass=sun_scale * mass,
            sun_distance=distance,
            sun_phase=math.radians(sun_phase_deg),
            sun_rate=math.sqrt((1.0 + mass) / distance**3) - 1.0,
        )

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    @property
    def sun_period(self) -> float:
        """Time for the Sun to go once around the rotating frame, nondimensional (TU).

        For the Earth and the Moon this is the synodic month, new moon to new moon.
        """
        return 2.0 * math.pi / abs(self.sun_rate)

    def with_sun_phase(self, sun_phase: float) -> BCR4BP:
        """Return the same model with the Sun at another angle at ``t = 0``, in radians."""
        return BCR4BP(self.mu, self.sun_mass, self.sun_distance, sun_phase, self.sun_rate)

    def sun_angle(self, t: ArrayLike) -> NDArray[np.float64]:
        """Return the Sun's angle from the rotating +x axis at time ``t``, in radians.

        Not wrapped: it decreases steadily, by 2 pi every :attr:`sun_period`.
        """
        return np.asarray(self.sun_phase + self.sun_rate * np.asarray(t, dtype=np.float64))

    def sun_position(self, t: ArrayLike) -> NDArray[np.float64]:
        """Return the Sun's position at time ``t``.

        Parameters
        ----------
        t : array_like, shape (...)
            Nondimensional time.

        Returns
        -------
        numpy.ndarray, shape (..., 3)
            Rotating frame, nondimensional (LU).
        """
        t_arr = np.asarray(t, dtype=np.float64)
        sx, sy = _sun_position(t_arr, self.sun_distance, self.sun_rate, self.sun_phase)
        return np.stack([sx, sy, np.zeros_like(t_arr)], axis=-1)

    def sun_components(self, t: Any) -> tuple[Any, Any, Any]:
        """Return the Sun's position as three components, on numbers and symbols alike.

        The form other terms of a model take a body's position in, such as
        :class:`~orbitect.models.perturbations.SolarRadiationPressure`.
        """
        sx, sy = _sun_position(t, self.sun_distance, self.sun_rate, self.sun_phase)
        return sx, sy, 0.0 * t

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components; see :class:`~orbitect.models.base.SymbolicModel`.

        The CR3BP's expressions plus the Sun's term, on floats, complex numbers
        and CasADi symbols alike. :meth:`rhs` evaluates these same expressions.
        """
        px, py, pz, vx, vy, vz = x
        base = cr3bp._equations(px, py, pz, vx, vy, vz, self.mu)
        if self.sun_mass == 0.0:
            return base
        sx, sy = _sun_position(t, self.sun_distance, self.sun_rate, self.sun_phase)
        ax, ay, az = _sun_acceleration(px, py, pz, sx, sy, self.sun_mass, self.sun_distance)
        return base[0], base[1], base[2], base[3] + ax, base[4] + ay, base[5] + az

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of a rotating-frame state.

        Parameters
        ----------
        t : float
            Nondimensional time. It sets where the Sun is.
        x : array_like, shape (6,)
            Nondimensional rotating-frame state ``[x, y, z, vx, vy, vz]``.

        Returns
        -------
        numpy.ndarray, shape (6,)
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"x must have shape (6,), got {arr.shape}")
        return np.array(self.equations(t, list(arr)), dtype=np.float64)

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs` with respect to the state, shape (6, 6).

        The CR3BP's Jacobian plus the gradient of the Sun's pull,
        ``-m_s (I / d^3 - 3 d d^T / d^5)`` with ``d`` the vector from the Sun to
        the spacecraft. The pull on the barycenter does not depend on the state.
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"x must have shape (6,), got {arr.shape}")
        out = cr3bp.jacobian(arr, self.mu)
        if self.sun_mass == 0.0:
            return out
        d = arr[:3] - self.sun_position(t)
        dist = math.sqrt(float(d @ d))
        out[3:, :3] += -self.sun_mass * (np.eye(3) / dist**3 - 3.0 * np.outer(d, d) / dist**5)
        return out

    def time_derivative(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Partial derivative of :meth:`rhs` with respect to time, shape (6,).

        Nonzero only through the Sun's motion. With it, a solver can tell how a
        shift of the whole flight in time changes the answer.
        """
        arr = np.asarray(x, dtype=np.float64)
        out = np.zeros(6)
        if self.sun_mass == 0.0:
            return out
        s = self.sun_position(t)
        s_dot = self.sun_rate * np.array([-s[1], s[0], 0.0])
        d = arr[:3] - s
        dist = math.sqrt(float(d @ d))
        gradient = -self.sun_mass * (np.eye(3) / dist**3 - 3.0 * np.outer(d, d) / dist**5)
        out[3:] = -gradient @ s_dot - self.sun_mass * s_dot / self.sun_distance**3
        return out

    def pseudo_potential(self, t: float, r: ArrayLike) -> NDArray[np.float64]:
        """Return the time-dependent pseudo-potential whose gradient drives the motion.

        Parameters
        ----------
        t : float
            Nondimensional time.
        r : array_like, shape (..., 3)
            Nondimensional rotating-frame positions.

        Returns
        -------
        numpy.ndarray, shape (...)
            ``Omega_4``, nondimensional (LU^2/TU^2). The Sun's own term is given
            relative to its value at the barycenter, ``m_s / a_s``, which would
            otherwise swamp the rest.
        """
        arr = np.asarray(r, dtype=np.float64)
        base = cr3bp.pseudo_potential(arr, self.mu)
        if self.sun_mass == 0.0:
            return base
        s = self.sun_position(t)
        # 1/d - 1/a without subtracting two nearly equal numbers.
        q = (np.sum(arr * arr, axis=-1) - 2.0 * arr @ s) / self.sun_distance**2
        direct = -q / (np.sqrt(1.0 + q) * (1.0 + np.sqrt(1.0 + q))) / self.sun_distance
        return np.asarray(base + self.sun_mass * (direct - arr @ s / self.sun_distance**3))

    def jacobi_constant(self, x: ArrayLike) -> NDArray[np.float64]:
        """Return the CR3BP's Jacobi constant of rotating-frame states.

        With the Sun it is no longer constant along a coast. It remains the
        measure the Earth-Moon gateways are judged by; see
        :func:`orbitect.models.cr3bp.jacobi_constant`.
        """
        return cr3bp.jacobi_constant(x, self.mu)

    def jacobi_expression(self, x: Sequence[Any]) -> Any:
        """Return the CR3BP's Jacobi constant on scalar components, for constraints."""
        px, py, pz, vx, vy, vz = x
        return cr3bp._jacobi(px, py, pz, vx, vy, vz, self.mu)

    def jacobi_rate(self, t: float, x: ArrayLike) -> float:
        """Rate at which the Sun changes the Jacobi constant along a coast, in 1/TU.

        ``dC/dt = -2 v . s``, with ``s`` the Sun's term in the equations: the
        work the Sun's tide does on the spacecraft, with the sign of the Jacobi
        constant.
        """
        arr = np.asarray(x, dtype=np.float64)
        if self.sun_mass == 0.0:
            return 0.0
        s = self.sun_position(t)
        pull = _sun_acceleration(
            arr[0], arr[1], arr[2], s[0], s[1], self.sun_mass, self.sun_distance
        )
        return float(-2.0 * arr[3:] @ np.array(pull))

    def lagrange_points(self) -> NDArray[np.float64]:
        """Return the CR3BP's five Lagrange points; with the Sun they are not equilibria."""
        return cr3bp.lagrange_points(self.mu)
