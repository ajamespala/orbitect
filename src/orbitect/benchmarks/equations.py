"""A controlled model written as equations, with its Jacobians from CasADi.

Textbook optimal control problems are not orbits: a cart on a line, a bead on a
wire, a rocket going straight up. :class:`EquationModel` lets any such system be
posed through the same :class:`orbitect.optimize.Problem` every orbit problem
uses, so it is solved by the same transcriptions and checked by the same reports.
The equations are written once, on scalar components; the Jacobians come from
CasADi differentiating them, never from hand.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray

__all__ = ["EquationModel", "exp"]

Equations = Callable[[Any, Sequence[Any], Sequence[Any]], tuple[Any, ...]]


def exp(z: Any) -> Any:
    """Exponential that works on numbers and on CasADi symbols alike."""
    if isinstance(z, ca.SX | ca.MX | ca.DM):
        return ca.exp(z)
    return math.exp(float(z))


class EquationModel:
    """Dynamics ``dx/dt = f(t, x, u)`` given as a function on scalar components.

    Parameters
    ----------
    state_dim, control_dim : int
        Sizes of the state and the control.
    equations : callable
        ``equations(t, x, u)`` returns the state's rates of change as a tuple,
        written with arithmetic and :func:`exp` only, so that it evaluates on
        numbers and on CasADi symbols alike.
    position_dim : int, optional
        How many leading state components are positions; the reports use it to
        split their tolerances. Without it, half the state.
    name : str
        Plain-language label.
    """

    def __init__(
        self,
        state_dim: int,
        control_dim: int,
        equations: Equations,
        *,
        position_dim: int | None = None,
        name: str = "",
    ) -> None:
        if state_dim < 1 or control_dim < 1:
            raise ValueError("state_dim and control_dim must be at least 1")
        self._n, self._m, self._equations = int(state_dim), int(control_dim), equations
        self.name = name
        if position_dim is not None:
            if not 0 < position_dim <= state_dim:
                raise ValueError(f"position_dim must be in 1..{state_dim}, got {position_dim}")
            self.position_dim = int(position_dim)
        t = ca.SX.sym("t")
        x = ca.SX.sym("x", self._n)
        u = ca.SX.sym("u", self._m)
        rate = ca.vertcat(
            *equations(t, [x[i] for i in range(self._n)], [u[i] for i in range(self._m)])
        )
        if rate.numel() != self._n:
            raise ValueError(f"equations returned {rate.numel()} components, expected {self._n}")
        self._f = ca.Function("f", [t, x, u], [rate, ca.jacobian(rate, x), ca.jacobian(rate, u)])

    @property
    def state_dim(self) -> int:
        """Number of state components."""
        return self._n

    @property
    def control_dim(self) -> int:
        """Number of control components."""
        return self._m

    def rhs(self, t: float, x: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Time derivative of the state, shape (n,)."""
        return np.asarray(self._f(t, x, u)[0], dtype=np.float64).reshape(self._n)

    def jacobians(
        self, t: float, x: NDArray[np.float64], u: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx``, shape (n, n), and ``B = df/du``, shape (n, m)."""
        _, a, b = self._f(t, x, u)
        return (
            np.asarray(a, dtype=np.float64).reshape(self._n, self._n),
            np.asarray(b, dtype=np.float64).reshape(self._n, self._m),
        )

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components, numbers or symbols."""
        return tuple(self._equations(t, x, u))
