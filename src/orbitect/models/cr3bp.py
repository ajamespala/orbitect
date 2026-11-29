r"""Circular restricted three-body problem (CR3BP) in the rotating frame.

All quantities are nondimensional and expressed in the barycentric rotating frame
(see :mod:`orbitect.core.frames`). The larger primary sits at ``x = -mu`` and the
smaller at ``x = 1 - mu``. The equations of motion are

.. math::

    \ddot x - 2\dot y = \Omega_x, \qquad
    \ddot y + 2\dot x = \Omega_y, \qquad
    \ddot z = \Omega_z,

with the pseudo-potential

.. math::

    \Omega = \tfrac12 (x^2 + y^2) + \frac{1 - \mu}{r_1} + \frac{\mu}{r_2}.

The Jacobi constant :math:`C = 2\Omega - v^2` is conserved along unpowered motion.

The equations are singular at the two primaries; no regularization is applied.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

__all__ = [
    "CR3BP",
    "eom",
    "jacobi_constant",
    "jacobian",
    "lagrange_points",
    "pseudo_potential",
    "pseudo_potential_hessian",
]

# The private helpers below use only arithmetic and powers, so the same expressions
# evaluate on floats, NumPy arrays, complex numbers (for complex-step derivative
# checks) and CasADi symbols (for the optimizer). They are the single source of the
# model.


def _inverse_distances(x: Any, y: Any, z: Any, mu: float) -> tuple[Any, Any, Any, Any]:
    """Return ``dx1, dx2, 1/r1, 1/r2`` for the offsets and distances to the primaries."""
    dx1 = x + mu
    dx2 = x - 1.0 + mu
    yz2 = y * y + z * z
    return dx1, dx2, (dx1 * dx1 + yz2) ** -0.5, (dx2 * dx2 + yz2) ** -0.5


def _omega(x: Any, y: Any, z: Any, mu: float) -> Any:
    _, _, inv_r1, inv_r2 = _inverse_distances(x, y, z, mu)
    return 0.5 * (x * x + y * y) + (1.0 - mu) * inv_r1 + mu * inv_r2


def _omega_gradient(x: Any, y: Any, z: Any, mu: float) -> tuple[Any, Any, Any]:
    dx1, dx2, inv_r1, inv_r2 = _inverse_distances(x, y, z, mu)
    a1 = (1.0 - mu) * inv_r1**3
    a2 = mu * inv_r2**3
    return x - a1 * dx1 - a2 * dx2, y - (a1 + a2) * y, -(a1 + a2) * z


def _omega_hessian(x: Any, y: Any, z: Any, mu: float) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Return ``Oxx, Oyy, Ozz, Oxy, Oxz, Oyz``."""
    dx1, dx2, inv_r1, inv_r2 = _inverse_distances(x, y, z, mu)
    a = (1.0 - mu) * inv_r1**3 + mu * inv_r2**3
    b1 = 3.0 * (1.0 - mu) * inv_r1**5
    b2 = 3.0 * mu * inv_r2**5
    b = b1 + b2
    bx = b1 * dx1 + b2 * dx2
    return (
        1.0 - a + b1 * dx1 * dx1 + b2 * dx2 * dx2,
        1.0 - a + b * y * y,
        -a + b * z * z,
        bx * y,
        bx * z,
        b * y * z,
    )


def _equations(
    px: Any, py: Any, pz: Any, vx: Any, vy: Any, vz: Any, mu: float
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """First-order right-hand side, one expression per state component."""
    ox, oy, oz = _omega_gradient(px, py, pz, mu)
    return vx, vy, vz, ox + 2.0 * vy, oy - 2.0 * vx, oz


def _jacobi(px: Any, py: Any, pz: Any, vx: Any, vy: Any, vz: Any, mu: float) -> Any:
    """Jacobi constant, written on scalar components."""
    return 2.0 * _omega(px, py, pz, mu) - (vx * vx + vy * vy + vz * vz)


def _rhs(x: Any, mu: float) -> tuple[Any, Any, Any, Any, Any, Any]:
    """First-order right-hand side for a state with components ``x[..., i]``."""
    px, py, pz, vx, vy, vz = (x[..., i] for i in range(6))
    return _equations(px, py, pz, vx, vy, vz, mu)


def _as_array(x: ArrayLike, size: int) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1:] != (size,):
        raise ValueError(f"expected last dimension {size}, got shape {arr.shape}")
    return arr


def pseudo_potential(r: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Pseudo-potential ``Omega`` at rotating-frame positions.

    Parameters
    ----------
    r : array_like, shape (..., 3)
        Nondimensional rotating-frame positions.
    mu : float
        Mass ratio, dimensionless.

    Returns
    -------
    numpy.ndarray, shape (...)
        ``Omega``, nondimensional (LU^2/TU^2).
    """
    arr = _as_array(r, 3)
    return np.asarray(_omega(arr[..., 0], arr[..., 1], arr[..., 2], mu))


def pseudo_potential_hessian(r: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Symmetric matrix of second derivatives of ``Omega`` with respect to position.

    Parameters
    ----------
    r : array_like, shape (..., 3)
        Nondimensional rotating-frame positions.
    mu : float
        Mass ratio, dimensionless.

    Returns
    -------
    numpy.ndarray, shape (..., 3, 3)
        Hessian of ``Omega``, nondimensional (1/TU^2). Its trace is 2 everywhere.
    """
    arr = _as_array(r, 3)
    oxx, oyy, ozz, oxy, oxz, oyz = _omega_hessian(arr[..., 0], arr[..., 1], arr[..., 2], mu)
    out = np.empty((*arr.shape[:-1], 3, 3))
    out[..., 0, 0], out[..., 1, 1], out[..., 2, 2] = oxx, oyy, ozz
    out[..., 0, 1] = out[..., 1, 0] = oxy
    out[..., 0, 2] = out[..., 2, 0] = oxz
    out[..., 1, 2] = out[..., 2, 1] = oyz
    return out


def eom(t: float, x: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Unpowered CR3BP equations of motion, ``dx/dt = f(x)``.

    Parameters
    ----------
    t : float
        Nondimensional time. Unused (the system is autonomous); present so the
        signature matches ODE integrators.
    x : array_like, shape (..., 6)
        Nondimensional rotating-frame states ``[x, y, z, vx, vy, vz]``.
    mu : float
        Mass ratio, dimensionless.

    Returns
    -------
    numpy.ndarray, shape (..., 6)
        Time derivative of each state, nondimensional.
    """
    return np.stack(_rhs(_as_array(x, 6), mu), axis=-1)


def jacobian(x: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Jacobian ``A = df/dx`` of :func:`eom`.

    Parameters
    ----------
    x : array_like, shape (..., 6)
        Nondimensional rotating-frame states.
    mu : float
        Mass ratio, dimensionless.

    Returns
    -------
    numpy.ndarray, shape (..., 6, 6)
        ``[[0, I], [Omega_rr, 2J]]`` with ``J = [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]``.
    """
    arr = _as_array(x, 6)
    out = np.zeros((*arr.shape[:-1], 6, 6))
    out[..., 0, 3] = out[..., 1, 4] = out[..., 2, 5] = 1.0
    out[..., 3:, :3] = pseudo_potential_hessian(arr[..., :3], mu)
    out[..., 3, 4] = 2.0
    out[..., 4, 3] = -2.0
    return out


def jacobi_constant(x: ArrayLike, mu: float) -> NDArray[np.float64]:
    """Jacobi constant ``C = 2 Omega - v^2`` of rotating-frame states.

    Parameters
    ----------
    x : array_like, shape (..., 6)
        Nondimensional rotating-frame states.
    mu : float
        Mass ratio, dimensionless.

    Returns
    -------
    numpy.ndarray, shape (...)
        Jacobi constant, nondimensional (LU^2/TU^2).
    """
    arr = _as_array(x, 6)
    px, py, pz, vx, vy, vz = (arr[..., i] for i in range(6))
    return np.asarray(_jacobi(px, py, pz, vx, vy, vz, mu))


def lagrange_points(mu: float) -> NDArray[np.float64]:
    """Positions of the five Lagrange points.

    The collinear points are roots of ``dOmega/dx`` on the x-axis, which is
    monotonic on each of the three intervals cut by the primaries. L4 and L5 form
    equilateral triangles with the primaries.

    Parameters
    ----------
    mu : float
        Mass ratio, dimensionless, in ``(0, 0.5]``.

    Returns
    -------
    numpy.ndarray, shape (5, 3)
        Rows are L1 (between the primaries), L2 (beyond the smaller primary), L3
        (beyond the larger primary), L4 (leading, ``y > 0``) and L5 (trailing),
        nondimensional, rotating frame.
    """
    if not 0.0 < mu <= 0.5:
        raise ValueError(f"mu must be in (0, 0.5], got {mu!r}")

    def omega_x(x: float) -> float:
        return float(_omega_gradient(x, 0.0, 0.0, mu)[0])

    gap = 1e-9  # keep the brackets off the singularities at the primaries
    brackets = [(-mu + gap, 1.0 - mu - gap), (1.0 - mu + gap, 2.0), (-2.0, -mu - gap)]
    eps = float(np.finfo(np.float64).eps)
    points = np.zeros((5, 3))
    for i, (lo, hi) in enumerate(brackets):
        points[i, 0] = brentq(omega_x, lo, hi, xtol=4 * eps, rtol=4 * eps)
    points[3] = [0.5 - mu, math.sqrt(3.0) / 2.0, 0.0]
    points[4] = [0.5 - mu, -math.sqrt(3.0) / 2.0, 0.0]
    return points


@dataclass(frozen=True, slots=True)
class CR3BP:
    """The unpowered CR3BP as a :class:`orbitect.models.base.Model`.

    Parameters
    ----------
    mu : float
        Mass ratio, dimensionless, in ``(0, 0.5]``.
    """

    mu: float

    def __post_init__(self) -> None:
        if not 0.0 < self.mu <= 0.5:
            raise ValueError(f"mu must be in (0, 0.5], got {self.mu!r}")

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of a rotating-frame state; see :func:`eom`."""
        return eom(t, x, self.mu)

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs`; see :func:`jacobian`. Time is unused."""
        return jacobian(x, self.mu)

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components; see :class:`~orbitect.models.base.SymbolicModel`.

        :meth:`rhs` evaluates these same expressions on arrays. Time is unused.
        """
        px, py, pz, vx, vy, vz = x
        return _equations(px, py, pz, vx, vy, vz, self.mu)

    def jacobi_constant(self, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobi constant of rotating-frame states; see :func:`jacobi_constant`."""
        return jacobi_constant(x, self.mu)

    def jacobi_expression(self, x: Sequence[Any]) -> Any:
        """Jacobi constant on scalar components, for use in constraints.

        The same expression :meth:`jacobi_constant` evaluates on arrays; it also
        evaluates on CasADi symbols.
        """
        px, py, pz, vx, vy, vz = x
        return _jacobi(px, py, pz, vx, vy, vz, self.mu)

    def lagrange_points(self) -> NDArray[np.float64]:
        """Positions of the five Lagrange points; see :func:`lagrange_points`."""
        return lagrange_points(self.mu)
