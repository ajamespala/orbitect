r"""Thrust added to a ballistic model.

:class:`AccelerationControl` is the mass-agnostic form: the control is an
acceleration added to the velocity rates,

.. math::

    \dot x = f(t, x) + B u, \qquad B = \begin{bmatrix} 0 \\ I \end{bmatrix},

so a result is a delta-v that any vehicle can convert to propellant. The control
is expressed in the same frame and units as the wrapped model's state.

:class:`OpenLoop` flies a controlled model along a given control history, which
turns it back into a plain :class:`~orbitect.models.base.Model` for the propagator.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import ControlledModel, SymbolicModel

__all__ = ["AccelerationControl", "OpenLoop", "propellant_mass"]


@dataclass(frozen=True, slots=True)
class AccelerationControl:
    """A ballistic model plus a control acceleration, as a controlled model.

    Parameters
    ----------
    model : SymbolicModel
        Ballistic dynamics with state ``[x, y, z, vx, vy, vz]``.
    """

    model: SymbolicModel

    def __post_init__(self) -> None:
        if self.model.state_dim != 6:
            raise ValueError(
                f"model must have a position and velocity state of 6 components, "
                f"got {self.model.state_dim}"
            )

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    @property
    def control_dim(self) -> int:
        """Number of control components: one acceleration per axis."""
        return 3

    def rhs(self, t: float, x: ArrayLike, u: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of the state under control acceleration ``u``.

        Parameters
        ----------
        t : float
            Nondimensional time.
        x : array_like, shape (6,)
            Nondimensional state.
        u : array_like, shape (3,)
            Control acceleration, nondimensional, in the frame of the state.

        Returns
        -------
        numpy.ndarray, shape (6,)
        """
        x_arr = np.asarray(x, dtype=np.float64)
        out = np.array(self.model.rhs(t, x_arr), dtype=np.float64)
        out[3:] += np.asarray(u, dtype=np.float64)
        return out

    def jacobians(
        self, t: float, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx``, shape (6, 6), and ``B = df/du``, shape (6, 3).

        ``A`` is the ballistic model's Jacobian; ``B`` is zero over the identity.
        """
        B = np.zeros((6, 3))
        B[3:] = np.eye(3)
        return self.model.jacobian(t, np.asarray(x, dtype=np.float64)), B

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components: the model's equations plus ``u``."""
        f = self.model.equations(t, x)
        ux, uy, uz = u
        return f[0], f[1], f[2], f[3] + ux, f[4] + uy, f[5] + uz


@dataclass(frozen=True, slots=True)
class OpenLoop:
    """A controlled model flown along a given control history ``u(t)``.

    The result is a plain :class:`~orbitect.models.base.Model`, so the propagator
    integrates it like any other.

    Parameters
    ----------
    model : ControlledModel
        The controlled dynamics.
    control : callable
        Maps nondimensional time to the control vector, shape (m,).
    """

    model: ControlledModel
    control: Callable[[float], NDArray[np.float64]]

    @property
    def state_dim(self) -> int:
        """Number of state components."""
        return self.model.state_dim

    def rhs(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Time derivative of the state at time ``t`` under ``control(t)``."""
        return self.model.rhs(t, x, self.control(t))

    def jacobian(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Jacobian ``df/dx`` at time ``t`` under ``control(t)``."""
        return self.model.jacobians(t, x, self.control(t))[0]


def propellant_mass(dv_ms: float, m0_kg: float, ve_ms: float) -> float:
    r"""Propellant needed for a delta-v, from the rocket equation.

    .. math::

        m_p = m_0 \left( 1 - e^{-\Delta v / v_e} \right)

    Parameters
    ----------
    dv_ms : float
        Delta-v, in m/s.
    m0_kg : float
        Mass before the maneuver, in kg.
    ve_ms : float
        Exhaust velocity (specific impulse times standard gravity), in m/s.

    Returns
    -------
    float
        Propellant mass, in kg.
    """
    if dv_ms < 0.0 or m0_kg <= 0.0 or ve_ms <= 0.0:
        raise ValueError("dv_ms must not be negative; m0_kg and ve_ms must be positive")
    return m0_kg * -math.expm1(-dv_ms / ve_ms)
