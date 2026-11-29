r"""Propagate a dynamics model, optionally with its state transition matrix.

The state transition matrix (STM) :math:`\Phi(t, t_0) = \partial x(t) / \partial x(t_0)`
obeys the variational equations

.. math::

    \dot\Phi = A(t, x)\, \Phi, \qquad \Phi(t_0, t_0) = I,

where :math:`A` is the model's Jacobian. They are integrated together with the state
so both see the same steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from orbitect.models.base import Model

__all__ = ["DEFAULT_ATOL", "DEFAULT_RTOL", "Event", "PropagationError", "Trajectory", "propagate"]

# SciPy clamps rtol below 100 * machine epsilon (2.2e-14), so this is as tight as
# its integrators go.
DEFAULT_RTOL = 3e-14
DEFAULT_ATOL = 1e-14

Method = Literal["RK23", "RK45", "DOP853", "Radau", "BDF", "LSODA"]

Event = Callable[[float, NDArray[np.float64]], float]
"""An event function ``g(t, x)``; an event occurs where it crosses zero.

Set the attributes ``terminal`` (bool) and ``direction`` (-1, 0 or 1) on the
function to stop at the event or to count only one crossing direction.
"""


class PropagationError(RuntimeError):
    """The integrator failed to reach the requested final time."""


@dataclass(frozen=True)
class Trajectory:
    """Result of a propagation, in the model's nondimensional units.

    Attributes
    ----------
    t : numpy.ndarray
        Times of the ``n`` stored states, shape (n,).
    x : numpy.ndarray
        States at those times, shape (n, d) for a model with ``d`` state components.
    stm : numpy.ndarray or None
        State transition matrix from the first time to each stored time, shape
        (n, d, d).
    t_events : tuple of numpy.ndarray
        For each event function, the times at which it fired.
    x_events : tuple of numpy.ndarray
        For each event function, the states at which it fired, shape (k, d).
    terminated : bool
        True if a terminal event stopped the propagation early.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    stm: NDArray[np.float64] | None
    t_events: tuple[NDArray[np.float64], ...]
    x_events: tuple[NDArray[np.float64], ...]
    terminated: bool


def propagate(
    model: Model,
    x0: ArrayLike,
    t_span: tuple[float, float],
    *,
    t_eval: ArrayLike | None = None,
    stm: bool = False,
    events: Sequence[Event] = (),
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
    method: Method = "DOP853",
) -> Trajectory:
    """Integrate ``model`` from ``t_span[0]`` to ``t_span[1]``.

    Parameters
    ----------
    model : Model
        Dynamics to integrate.
    x0 : array_like
        Initial state, nondimensional, one value per state component.
    t_span : tuple of float
        Start and end times, nondimensional. The end may be earlier than the start
        to propagate backward.
    t_eval : array_like, optional
        Times at which to store the state. Defaults to the integrator's own steps.
    stm : bool
        Also integrate the state transition matrix.
    events : sequence of callables
        Event functions ``g(t, x)``; see :data:`Event`.
    rtol, atol : float
        Relative and absolute error tolerances per step.
    max_step : float
        Largest allowed step, nondimensional time. Capping it can improve accuracy
        on orbits with fast close approaches.
    method : {"DOP853", "RK45", "RK23", "Radau", "BDF", "LSODA"}
        Any ``scipy.integrate.solve_ivp`` method. DOP853 (explicit, order 8) suits
        smooth, non-stiff orbital motion at tight tolerances.

    Returns
    -------
    Trajectory

    Raises
    ------
    PropagationError
        If the integrator stops before the final time for any reason other than a
        terminal event.
    """
    n = model.state_dim
    x0_arr = np.array(x0, dtype=np.float64)
    if x0_arr.shape != (n,):
        raise ValueError(f"x0 must have shape ({n},), got {x0_arr.shape}")
    if not np.all(np.isfinite(x0_arr)):
        raise ValueError("x0 must be finite")
    t0, tf = float(t_span[0]), float(t_span[1])

    def augmented(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        x = y[:n]
        dphi = model.jacobian(t, x) @ y[n:].reshape(n, n)
        return np.concatenate([model.rhs(t, x), dphi.ravel()])

    fun: Callable[[float, NDArray[np.float64]], NDArray[np.float64]]
    fun, y0 = (
        (augmented, np.concatenate([x0_arr, np.eye(n).ravel()])) if stm else (model.rhs, x0_arr)
    )

    def wrap(event: Event) -> Callable[[float, NDArray[np.float64]], float]:
        def wrapped(t: float, y: NDArray[np.float64]) -> float:
            return event(t, y[:n])

        wrapped.terminal = getattr(event, "terminal", False)  # type: ignore[attr-defined]
        wrapped.direction = getattr(event, "direction", 0)  # type: ignore[attr-defined]
        return wrapped

    sol = solve_ivp(
        fun,
        (t0, tf),
        y0,
        method=method,
        t_eval=None if t_eval is None else np.asarray(t_eval, dtype=np.float64),
        events=[wrap(e) for e in events] or None,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
    )
    if sol.status < 0:
        raise PropagationError(f"integration failed at t = {sol.t[-1]!r}: {sol.message}")

    y = sol.y.T
    return Trajectory(
        t=sol.t,
        x=y[:, :n].copy(),
        stm=y[:, n:].reshape(-1, n, n).copy() if stm else None,
        t_events=tuple(sol.t_events) if events else (),
        # SciPy returns a flat empty array for an event that never fired.
        x_events=tuple(ye.reshape(-1, y0.size)[:, :n] for ye in sol.y_events) if events else (),
        terminated=sol.status == 1,
    )
