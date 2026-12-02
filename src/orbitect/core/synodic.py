r"""The rotating frame of two real bodies at a date, and the way in and out of it.

The CR3BP's rotating frame turns at a steady rate about a fixed axis, with the
two bodies a fixed distance apart. The real Earth and Moon do none of that: the
Moon's distance varies by 12 percent over a month, its speed around the Earth
with it, and its orbital plane slowly turns. The frame that takes the CR3BP's
place is built from where the two bodies are at one instant.

**The frame.** Let :math:`r` and :math:`v` be the position and velocity of the
smaller body relative to the larger, in an inertial frame, and
:math:`h = r \times v`. Then

.. math::

    \hat x = \frac{r}{|r|}, \qquad \hat z = \frac{h}{|h|}, \qquad
    \hat y = \hat z \times \hat x ,

with the origin at the barycenter of the two. The matrix :math:`R` with these
columns turns rotating components into inertial ones. Its rate of change
follows from the same vectors,

.. math::

    \dot{\hat x} = \frac{v - (v\cdot\hat x)\,\hat x}{|r|}, \qquad
    \dot{\hat z} = \frac{\dot h - (\dot h\cdot\hat z)\,\hat z}{|h|}, \qquad
    \dot h = r \times a ,

where :math:`a` is the relative acceleration. For two bodies alone
:math:`\dot h = 0` and the axis is fixed. With the Sun it is not, and leaving
:math:`a` out is an error of about 1e-8 rad/s in the frame's rate.

**The states.** A position :math:`\rho` and velocity :math:`\dot\rho` in the
rotating frame, in km and km/s, correspond to the inertial

.. math::

    r_I = r_b + R\,\rho, \qquad v_I = v_b + R\,\dot\rho + \dot R\,\rho ,

with :math:`r_b, v_b` the barycenter's state.

**The units.** Two conventions turn km into the CR3BP's units, and the choice
is a setting:

``"fixed"``
    The system's own length and time units, the same at every date. Simple,
    and what a model integrated in fixed units needs. The Moon is then not at
    :math:`x = 1 - \mu` but wanders 6 percent either side of it.
``"pulsating"``
    The length unit is the bodies' distance at that instant, :math:`d(t)`,
    and the time unit is :math:`\sqrt{d^3 / GM}`, so the bodies stay exactly
    at :math:`-\mu` and :math:`1 - \mu` and the frame breathes with the
    Moon's orbit. With :math:`\xi` the scaled position and :math:`\xi'` its
    rate in scaled time,

    .. math::

        \rho = d\,\xi, \qquad \dot\rho = \dot d\,\xi + \frac{d}{T}\,\xi' ,
        \qquad T = \sqrt{d^3 / GM} .

    This is the convention to carry a CR3BP orbit near the Moon into the
    ephemeris: a halo keeps its place relative to the Moon as the Moon moves
    in and out.

**Pitfalls.** The two conventions agree only for bodies on a circle. A state
converted with one and read back with the other is wrong by the Moon's
eccentricity, about 5 percent. And a velocity in the rotating frame is not the
inertial velocity turned: the :math:`\dot R\,\rho` term is 1 km/s at the
Moon's distance.

Reference: Dei Tos and Topputo, "Trajectory refinement of three-body orbits in
the real solar system model", *Advances in Space Research* 59 (2017).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.systems import EARTH_MOON, System
from orbitect.core.time import Epoch

__all__ = ["SynodicFrame", "mean_sun_phase_deg", "synodic_frame"]

Units = Literal["fixed", "pulsating"]


def _vector(value: ArrayLike, label: str) -> NDArray[np.float64]:
    arr = np.array(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{label} must have shape (3,), got {arr.shape}")
    return arr


@dataclass(frozen=True)
class SynodicFrame:
    """The rotating frame of two bodies at one instant.

    Build one with :func:`synodic_frame`.

    Attributes
    ----------
    system : System
        The pair of bodies: its mass ratio, and its units for ``"fixed"``.
    origin_km, origin_kms : numpy.ndarray, shape (3,)
        Position and velocity of the bodies' barycenter in the inertial frame.
    rotation : numpy.ndarray, shape (3, 3)
        Columns are the rotating axes in inertial components: multiply a
        rotating-frame vector by it to get the inertial one.
    rotation_rate : numpy.ndarray, shape (3, 3)
        Time derivative of ``rotation``, in 1/s.
    distance_km : float
        Distance between the two bodies.
    distance_rate_kms : float
        Rate of change of that distance.
    gm_km3s2 : float
        Gravitational parameter of the two bodies together, which sets the
        pulsating time unit.
    """

    system: System
    origin_km: NDArray[np.float64]
    origin_kms: NDArray[np.float64]
    rotation: NDArray[np.float64]
    rotation_rate: NDArray[np.float64]
    distance_km: float
    distance_rate_kms: float
    gm_km3s2: float

    @property
    def angular_rate(self) -> float:
        """Rate at which the frame turns about its z-axis, in rad/s."""
        return float(self.rotation[:, 1] @ self.rotation_rate[:, 0])

    def _scales(self, units: Units) -> tuple[float, float, float]:
        """Length unit (km), its rate (km/s) and time unit (s)."""
        if units == "fixed":
            return self.system.LU_km, 0.0, self.system.TU_s
        if units == "pulsating":
            d = self.distance_km
            return d, self.distance_rate_kms, math.sqrt(d**3 / self.gm_km3s2)
        raise ValueError(f"units must be 'fixed' or 'pulsating', got {units!r}")

    def to_inertial(self, x_rot: ArrayLike, units: Units = "pulsating") -> NDArray[np.float64]:
        """Convert a rotating-frame state to the inertial frame.

        Parameters
        ----------
        x_rot : array_like, shape (6,)
            Nondimensional rotating-frame state, in the convention ``units``.
        units : {"pulsating", "fixed"}
            How the state is scaled; see the module's notes.

        Returns
        -------
        numpy.ndarray, shape (6,)
            Position in km and velocity in km/s, in the inertial frame the
            bodies' states were given in, measured from its origin.
        """
        x = np.asarray(x_rot, dtype=np.float64)
        if x.shape != (6,):
            raise ValueError(f"state must have shape (6,), got {x.shape}")
        length, length_rate, time = self._scales(units)
        rho = length * x[:3]
        rho_dot = length_rate * x[:3] + length / time * x[3:]
        r = self.origin_km + self.rotation @ rho
        v = self.origin_kms + self.rotation @ rho_dot + self.rotation_rate @ rho
        return np.concatenate([r, v])

    def to_rotating(
        self, x_inertial: ArrayLike, units: Units = "pulsating"
    ) -> NDArray[np.float64]:
        """Convert an inertial state to the rotating frame; the inverse of :meth:`to_inertial`.

        Parameters
        ----------
        x_inertial : array_like, shape (6,)
            Position in km and velocity in km/s, in the inertial frame the
            bodies' states were given in.
        units : {"pulsating", "fixed"}
            How to scale the result.

        Returns
        -------
        numpy.ndarray, shape (6,)
            Nondimensional rotating-frame state.
        """
        x = np.asarray(x_inertial, dtype=np.float64)
        if x.shape != (6,):
            raise ValueError(f"state must have shape (6,), got {x.shape}")
        length, length_rate, time = self._scales(units)
        offset = x[:3] - self.origin_km
        rho = self.rotation.T @ offset
        rho_dot = self.rotation.T @ (x[3:] - self.origin_kms) + self.rotation_rate.T @ offset
        xi = rho / length
        return np.concatenate([xi, (rho_dot - length_rate * xi) * time / length])


def synodic_frame(
    primary_km: ArrayLike,
    primary_kms: ArrayLike,
    secondary_km: ArrayLike,
    secondary_kms: ArrayLike,
    *,
    system: System = EARTH_MOON,
    acceleration_kms2: ArrayLike | None = None,
) -> SynodicFrame:
    """Build the rotating frame of two bodies from their states at one instant.

    Parameters
    ----------
    primary_km, primary_kms : array_like, shape (3,)
        Position and velocity of the larger body in any inertial frame.
    secondary_km, secondary_kms : array_like, shape (3,)
        The same for the smaller body, in the same frame.
    system : System
        The pair: its mass ratio places the barycenter, and its units are the
        ``"fixed"`` ones.
    acceleration_kms2 : array_like, shape (3,), optional
        Acceleration of the smaller body relative to the larger. It gives the
        rate at which the orbital plane turns. Left out, the plane is taken as
        fixed, which is exact for two bodies alone.

    Returns
    -------
    SynodicFrame

    Raises
    ------
    ValueError
        If the bodies coincide or move along the line joining them, so that no
        orbital plane is defined.
    """
    r1, v1 = _vector(primary_km, "primary_km"), _vector(primary_kms, "primary_kms")
    r2, v2 = _vector(secondary_km, "secondary_km"), _vector(secondary_kms, "secondary_kms")
    r, v = r2 - r1, v2 - v1
    d = float(np.linalg.norm(r))
    h = np.cross(r, v)
    h_size = float(np.linalg.norm(h))
    if d == 0.0 or h_size <= 1e-12 * d * float(np.linalg.norm(v)):
        raise ValueError("the bodies' states do not define an orbital plane")
    x_hat = r / d
    z_hat = h / h_size
    y_hat = np.cross(z_hat, x_hat)
    d_rate = float(v @ x_hat)
    x_rate = (v - d_rate * x_hat) / d
    z_rate = np.zeros(3)
    if acceleration_kms2 is not None:
        h_rate = np.cross(r, _vector(acceleration_kms2, "acceleration_kms2"))
        z_rate = (h_rate - (h_rate @ z_hat) * z_hat) / h_size
    y_rate = np.cross(z_rate, x_hat) + np.cross(z_hat, x_rate)
    mu = system.mu
    return SynodicFrame(
        system=system,
        origin_km=(1.0 - mu) * r1 + mu * r2,
        origin_kms=(1.0 - mu) * v1 + mu * v2,
        rotation=np.column_stack([x_hat, y_hat, z_hat]),
        rotation_rate=np.column_stack([x_rate, y_rate, z_rate]),
        distance_km=d,
        distance_rate_kms=d_rate,
        gm_km3s2=system.LU_km**3 / system.TU_s**2,
    )


def mean_sun_phase_deg(epoch: Epoch) -> float:
    r"""Return the Sun's mean angle from the Earth-Moon line at a date, in degrees.

    The setting ``sun_phase_deg`` of the four-body model for a departure at
    that date: 0 at a mean new moon, 180 at a mean full moon, decreasing with
    time. It is minus the Moon's mean elongation,

    .. math::

        D = 297.8501921 + 445267.1114034\,T - 0.0018819\,T^2
            + T^3 / 545868 - T^4 / 113065000 \quad \text{degrees},

    with :math:`T` in Julian centuries of TT from J2000 (Meeus, *Astronomical
    Algorithms*, chapter 47). The true angle differs from the mean by up to
    about 6 degrees, mostly from the Moon's eccentricity; an ephemeris gives
    the true one.

    Parameters
    ----------
    epoch : Epoch
        The date.

    Returns
    -------
    float
        In the range 0 to 360.
    """
    T = epoch.seconds("tt") / (36525.0 * 86400.0)
    elongation = (
        297.8501921 + 445267.1114034 * T - 0.0018819 * T**2 + T**3 / 545868.0 - T**4 / 113065000.0
    )
    return float((-elongation) % 360.0)
