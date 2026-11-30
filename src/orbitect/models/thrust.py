r"""Thrust added to a ballistic model.

:class:`AccelerationControl` is the mass-agnostic form: the control is an
acceleration added to the velocity rates,

.. math::

    \dot x = f(t, x) + B u, \qquad B = \begin{bmatrix} 0 \\ I \end{bmatrix},

so a result is a delta-v that any vehicle can convert to propellant. The control
is expressed in the same frame and units as the wrapped model's state.

:class:`ThrustWithMass` carries the vehicle's mass as a state. The control is
thrust, the acceleration it gives grows as propellant is spent, and the mass
falls at a rate set by the exhaust velocity:

.. math::

    \dot v = \dots + \frac{u}{m}, \qquad \dot m = -\frac{E(u)}{v_e} .

Here :math:`m` is the mass as a fraction of the initial mass, :math:`u` is thrust
per unit of initial mass (so it has the units of an acceleration, and a bound on
it is the acceleration the engine gives a full vehicle), and :math:`E(u)` is the
thrust the vehicle pays for: the magnitude :math:`|u|` for one engine that
points anywhere, or :math:`\sum_i |u_i|` for a thruster on each axis.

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

__all__ = ["AccelerationControl", "OpenLoop", "ThrustWithMass", "propellant_mass"]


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
class ThrustWithMass:
    """A ballistic model plus thrust on a vehicle whose mass falls as it burns.

    The state is the ballistic model's, positions then velocities, followed by the
    mass as a fraction of the initial mass. The control is thrust per unit of
    initial mass, one component per axis, in the frame and units of the state.

    Parameters
    ----------
    model : SymbolicModel
        Ballistic dynamics whose state is positions followed by as many velocities.
    exhaust_velocity : float
        Exhaust velocity (specific impulse times standard gravity), in the
        model's nondimensional velocity units.
    thrusters : {"single", "per_axis"}
        What the vehicle pays for. ``"single"``: one engine that can point
        anywhere, which spends propellant on the thrust's magnitude.
        ``"per_axis"``: a thruster on each axis, which spends it on the sum of
        the components' magnitudes.
    """

    model: SymbolicModel
    exhaust_velocity: float
    thrusters: str = "single"

    def __post_init__(self) -> None:
        if self.model.state_dim % 2:
            raise ValueError(
                f"model must have as many velocities as positions, "
                f"got {self.model.state_dim} state components"
            )
        if not (math.isfinite(self.exhaust_velocity) and self.exhaust_velocity > 0.0):
            raise ValueError(
                f"exhaust_velocity must be finite and positive, got {self.exhaust_velocity!r}"
            )
        if self.thrusters not in ("single", "per_axis"):
            raise ValueError(f"thrusters must be 'single' or 'per_axis', got {self.thrusters!r}")

    @property
    def state_dim(self) -> int:
        """Number of state components: positions, velocities and the mass."""
        return self.model.state_dim + 1

    @property
    def control_dim(self) -> int:
        """Number of control components: one thrust component per axis."""
        return self.model.state_dim // 2

    @property
    def mass_index(self) -> int:
        """Index of the mass in the state: the last component."""
        return self.model.state_dim

    @property
    def effort(self) -> str:
        """What the propellant flow is proportional to: ``"magnitude"`` or ``"per_axis"``."""
        return "magnitude" if self.thrusters == "single" else "per_axis"

    def spent(self, u: ArrayLike) -> float:
        """Thrust the vehicle pays for under control ``u``, per unit of initial mass."""
        thrust = np.asarray(u, dtype=np.float64)
        if self.thrusters == "single":
            return float(np.linalg.norm(thrust))
        return float(np.abs(thrust).sum())

    def rhs(
        self, t: float, x: ArrayLike, u: ArrayLike, paid: float | None = None
    ) -> NDArray[np.float64]:
        """Time derivative of the state under thrust ``u``.

        Parameters
        ----------
        t : float
            Nondimensional time.
        x : array_like, shape (n + 1,)
            Nondimensional state: positions, velocities, mass fraction.
        u : array_like, shape (n / 2,)
            Thrust per unit of initial mass, nondimensional acceleration.
        paid : float, optional
            Thrust the vehicle pays for, if it is commanded separately from the
            thrust it delivers; see :meth:`spent`, which is the default. Opposing
            thrusters that fire together, or an engine that slews while it burns,
            pay for more than they deliver.

        Returns
        -------
        numpy.ndarray, shape (n + 1,)
        """
        x_arr = np.asarray(x, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        effort = self.spent(u_arr) if paid is None else float(paid)
        return np.array(self.equations(t, list(x_arr), list(u_arr), effort), dtype=np.float64)

    def jacobians(
        self, t: float, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx`` and ``B = df/du``.

        ``A`` is the ballistic model's Jacobian with one more row and column for
        the mass: thrust acceleration falls with mass as ``-u / m^2``. ``B`` is
        ``1 / m`` on the velocity rates and, on the mass rate, minus the slope of
        the thrust paid for over the exhaust velocity. That slope is taken as zero
        where the thrust, or a component of it, is zero.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        n, d = self.model.state_dim, self.control_dim
        mass = x_arr[n]
        A = np.zeros((n + 1, n + 1))
        A[:n, :n] = self.model.jacobian(t, x_arr[:n])
        A[d:n, n] = -u_arr / mass**2
        B, rate = self.effort_jacobians(t, x_arr)
        if self.thrusters == "single":
            size = float(np.linalg.norm(u_arr))
            slope = u_arr / size if size > 0.0 else np.zeros(d)
        else:
            slope = np.sign(u_arr)
        return A, B + np.outer(rate, slope)

    def effort_jacobians(
        self, t: float, x: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """How the state rate depends on the thrust and on the thrust paid for.

        The dynamics are linear in both: ``f = f0 + B u + e E(u)``.

        Returns
        -------
        B : numpy.ndarray, shape (n + 1, n / 2)
            ``1 / m`` on the velocity rates.
        e : numpy.ndarray, shape (n + 1,)
            Minus one over the exhaust velocity on the mass rate.
        """
        x_arr = np.asarray(x, dtype=np.float64)
        n, d = self.model.state_dim, self.control_dim
        B = np.zeros((n + 1, d))
        B[d:n] = np.eye(d) / x_arr[n]
        rate = np.zeros(n + 1)
        rate[n] = -1.0 / self.exhaust_velocity
        return B, rate

    def equations(
        self, t: Any, x: Sequence[Any], u: Sequence[Any], effort: Any = None
    ) -> tuple[Any, ...]:
        """Right-hand side on scalar components.

        ``effort`` is the thrust paid for, :math:`E(u)`. An optimizer passes its
        own smooth expression for it; left out, it is computed from ``u``.
        """
        n, d = self.model.state_dim, self.control_dim
        if effort is None:
            if self.thrusters == "single":
                effort = sum(component * component for component in u) ** 0.5
            else:
                effort = sum(abs(component) for component in u)
        f = self.model.equations(t, x[:n])
        mass = x[n]
        rates = [f[i] if i < d else f[i] + u[i - d] / mass for i in range(n)]
        return (*rates, -effort / self.exhaust_velocity)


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
    paid : callable, optional
        For a model that carries mass: maps time to the thrust the vehicle pays
        for, when that is commanded separately from the thrust it delivers.
    """

    model: ControlledModel
    control: Callable[[float], NDArray[np.float64]]
    paid: Callable[[float], float] | None = None

    @property
    def state_dim(self) -> int:
        """Number of state components."""
        return self.model.state_dim

    def rhs(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Time derivative of the state at time ``t`` under ``control(t)``."""
        if self.paid is None:
            return self.model.rhs(t, x, self.control(t))
        return self.model.rhs(t, x, self.control(t), self.paid(t))  # type: ignore[call-arg]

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
