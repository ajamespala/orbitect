r"""Two-body motion about a central body, with and without oblateness (J2).

States are ``[x, y, z, vx, vy, vz]`` in an inertial frame centered on the body,
with z along its spin axis. Any consistent units work: km and s with ``mu`` in
km^3/s^2, or canonical units with ``mu = 1`` (see :class:`orbitect.core.bodies.Body`).

The J2 potential is

.. math::

    U = -\frac{\mu}{r} + \frac{\mu J_2 R^2}{2} \left( \frac{3 z^2}{r^5} - \frac{1}{r^3} \right),

and the acceleration is :math:`-\nabla U`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.bodies import Body

__all__ = ["J2", "TwoBody", "angular_momentum", "specific_energy"]

_Z_HAT = np.array([0.0, 0.0, 1.0])


def _state(x: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1:] != (6,):
        raise ValueError(f"expected last dimension 6, got shape {arr.shape}")
    return arr


# The component helpers below use only arithmetic and powers, so they evaluate on
# floats, complex numbers (for complex-step derivative checks) and CasADi symbols
# (for the optimizer). They are the single source of each model's acceleration.


def _kepler_components(x: Any, y: Any, z: Any, mu: float) -> tuple[Any, Any, Any]:
    s = -mu * (x * x + y * y + z * z) ** -1.5
    return s * x, s * y, s * z


def _j2_components(x: Any, y: Any, z: Any, k: float) -> tuple[Any, Any, Any]:
    """Return the J2 acceleration components; ``k = mu * J2 * R^2 / 2``."""
    r2 = x * x + y * y + z * z
    c = 3.0 * r2**-2.5 - 15.0 * z * z * r2**-3.5
    return -k * x * c, -k * y * c, -k * (z * c + 6.0 * z * r2**-2.5)


def _kepler_acceleration(r: Any, mu: float) -> Any:
    return np.array(_kepler_components(r[0], r[1], r[2], mu))


def _kepler_gradient(r: Any, mu: float) -> Any:
    """Return the derivative of the Kepler acceleration with respect to position."""
    r2 = r @ r
    return mu * (3.0 * np.outer(r, r) * r2**-2.5 - np.eye(3) * r2**-1.5)


def _j2_acceleration(r: Any, k: float) -> Any:
    """Return the J2 acceleration; ``k = mu * J2 * R^2 / 2``."""
    return np.array(_j2_components(r[0], r[1], r[2], k))


def _j2_gradient(r: Any, k: float) -> Any:
    """Return the derivative of the J2 acceleration with respect to position."""
    r2 = r @ r
    z = r[2]
    rz = np.outer(r, _Z_HAT)
    hessian = k * (
        np.eye(3) * (3.0 * r2**-2.5 - 15.0 * z * z * r2**-3.5)
        + np.outer(r, r) * (-15.0 * r2**-3.5 + 105.0 * z * z * r2**-4.5)
        - 30.0 * z * r2**-3.5 * (rz + rz.T)
        + 6.0 * r2**-2.5 * np.outer(_Z_HAT, _Z_HAT)
    )
    return -hessian


def _assemble(gradient: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.zeros((6, 6))
    out[:3, 3:] = np.eye(3)
    out[3:, :3] = gradient
    return out


@dataclass(frozen=True, slots=True)
class TwoBody:
    """Keplerian two-body motion as a :class:`orbitect.models.base.Model`.

    Parameters
    ----------
    mu : float
        Gravitational parameter in the units of the states. Defaults to 1
        (canonical units).
    """

    mu: float = 1.0

    def __post_init__(self) -> None:
        if not self.mu > 0.0:
            raise ValueError(f"mu must be positive, got {self.mu!r}")

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of an inertial state."""
        s = _state(x)
        return np.concatenate([s[3:], _kepler_acceleration(s[:3], self.mu)])

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs`, shape (6, 6)."""
        return _assemble(_kepler_gradient(_state(x)[:3], self.mu))

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components; :meth:`rhs` evaluates the same expressions."""
        px, py, pz, vx, vy, vz = x
        return (vx, vy, vz, *_kepler_components(px, py, pz, self.mu))

    def energy(self, x: ArrayLike) -> NDArray[np.float64]:
        """Specific orbital energy ``v^2 / 2 - mu / r`` of states, shape (...)."""
        return specific_energy(x, self.mu)


@dataclass(frozen=True, slots=True)
class J2:
    """Two-body motion plus the J2 oblateness term, as a model.

    Parameters
    ----------
    mu : float
        Gravitational parameter in the units of the states.
    radius : float
        Equatorial radius of the body, in the same length unit.
    j2 : float
        Second zonal harmonic, dimensionless.
    """

    mu: float
    radius: float
    j2: float

    def __post_init__(self) -> None:
        if not (self.mu > 0.0 and self.radius > 0.0):
            raise ValueError("mu and radius must be positive")

    @classmethod
    def for_body(cls, body: Body, *, canonical: bool = True) -> J2:
        """Build the model for a body, in canonical units or in km and s."""
        if canonical:
            return cls(mu=1.0, radius=1.0, j2=body.j2)
        return cls(mu=body.mu_km3s2, radius=body.radius_km, j2=body.j2)

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    @property
    def _k(self) -> float:
        return 0.5 * self.mu * self.j2 * self.radius**2

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of an inertial state."""
        s = _state(x)
        r = s[:3]
        return np.concatenate(
            [s[3:], _kepler_acceleration(r, self.mu) + _j2_acceleration(r, self._k)]
        )

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs`, shape (6, 6)."""
        r = _state(x)[:3]
        return _assemble(_kepler_gradient(r, self.mu) + _j2_gradient(r, self._k))

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components; :meth:`rhs` evaluates the same expressions."""
        px, py, pz, vx, vy, vz = x
        ax, ay, az = _kepler_components(px, py, pz, self.mu)
        jx, jy, jz = _j2_components(px, py, pz, self._k)
        return vx, vy, vz, ax + jx, ay + jy, az + jz

    def energy(self, x: ArrayLike) -> NDArray[np.float64]:
        """Specific energy including the J2 potential, conserved along the motion."""
        s = _state(x)
        r2 = np.sum(s[..., :3] ** 2, axis=-1)
        z2 = s[..., 2] ** 2
        potential = self._k * (3.0 * z2 * r2**-2.5 - r2**-1.5)
        return np.asarray(specific_energy(s, self.mu) + potential)


def specific_energy(x: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Keplerian specific energy ``v^2 / 2 - mu / r`` of states, shape (...)."""
    s = _state(x)
    r = np.linalg.norm(s[..., :3], axis=-1)
    return np.asarray(0.5 * np.sum(s[..., 3:] ** 2, axis=-1) - mu / r)


def angular_momentum(x: ArrayLike) -> NDArray[np.float64]:
    """Specific angular momentum ``r x v`` of states, shape (..., 3)."""
    s = _state(x)
    return np.cross(s[..., :3], s[..., 3:])
