"""Propagation checks: reversibility, conserved quantities, periodicity, stability."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import Model
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, propagate

__all__ = [
    "invariant_drift",
    "monodromy",
    "periodicity_error",
    "reversibility_error",
    "stability_index",
]


def reversibility_error(
    model: Model,
    x0: ArrayLike,
    duration: float,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
) -> float:
    """Propagate forward for ``duration``, then back, and return the worst state error.

    Unpowered motion is reversible, so the exact answer is zero. The result is the
    largest absolute component of the difference from ``x0``, nondimensional.
    """
    start = np.asarray(x0, dtype=np.float64)
    fwd = propagate(model, start, (0.0, duration), rtol=rtol, atol=atol, max_step=max_step)
    back = propagate(model, fwd.x[-1], (duration, 0.0), rtol=rtol, atol=atol, max_step=max_step)
    return float(np.abs(back.x[-1] - start).max())


def invariant_drift(
    model: Model,
    invariant: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    x0: ArrayLike,
    duration: float,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
) -> float:
    """Largest change of a conserved quantity along a propagation.

    Parameters
    ----------
    model : Model
        Dynamics to integrate.
    invariant : callable
        Maps states of shape (n, d) to the conserved quantity, shape (n,). For the
        CR3BP pass ``model.jacobi_constant``.
    x0 : array_like
        Initial state, nondimensional.
    duration : float
        Time span, nondimensional.
    rtol, atol, max_step : float
        Integrator settings; see :func:`orbitect.propagate.propagator.propagate`.

    Returns
    -------
    float
        Largest absolute deviation from the initial value.
    """
    traj = propagate(model, x0, (0.0, duration), rtol=rtol, atol=atol, max_step=max_step)
    values = invariant(traj.x)
    return float(np.abs(values - values[0]).max())


def periodicity_error(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
) -> float:
    """Worst state error after one period; zero for an exactly periodic orbit."""
    start = np.asarray(x0, dtype=np.float64)
    traj = propagate(model, start, (0.0, period), rtol=rtol, atol=atol, max_step=max_step)
    return float(np.abs(traj.x[-1] - start).max())


def monodromy(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_step: float = math.inf,
) -> NDArray[np.float64]:
    """State transition matrix over one period of a periodic orbit."""
    traj = propagate(model, x0, (0.0, period), stm=True, rtol=rtol, atol=atol, max_step=max_step)
    assert traj.stm is not None
    final: NDArray[np.float64] = traj.stm[-1]
    return final


def stability_index(monodromy_matrix: ArrayLike) -> float:
    """Stability index ``(|l| + 1/|l|) / 2`` for the largest eigenvalue ``l``.

    Equal to 1 for a linearly stable orbit; larger values mean faster divergence.
    """
    lam = float(np.abs(np.linalg.eigvals(np.asarray(monodromy_matrix))).max())
    return 0.5 * (lam + 1.0 / lam)
