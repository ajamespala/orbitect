"""Fly a control history through a controlled model.

The control is given at node times and is linear in between, which is how
:mod:`orbitect.optimize.collocation` represents it. Each interval is integrated
separately, so the integrator never steps across a corner of the control.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import ControlledModel
from orbitect.models.thrust import OpenLoop
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, propagate

__all__ = ["propagate_control"]


def propagate_control(
    model: ControlledModel,
    x0: ArrayLike,
    t: ArrayLike,
    u: ArrayLike,
    *,
    samples: int = 1,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate a controlled model along a piecewise-linear control history.

    Parameters
    ----------
    model : ControlledModel
        The dynamics.
    x0 : array_like, shape (n,)
        State at ``t[0]``, nondimensional.
    t : array_like, shape (k,)
        Strictly increasing node times, nondimensional.
    u : array_like, shape (k, m)
        Control at the nodes; linear in between.
    samples : int
        Number of states stored per interval. 1 stores the nodes only; more adds
        evenly spaced points inside each interval.
    rtol, atol : float
        Integrator tolerances; see :func:`orbitect.propagate.propagator.propagate`.

    Returns
    -------
    times : numpy.ndarray, shape ((k - 1) * samples + 1,)
        Times of the stored states. Every ``samples``-th one is a node.
    states : numpy.ndarray, shape ((k - 1) * samples + 1, n)
        The propagated states.
    """
    nodes = np.asarray(t, dtype=np.float64)
    controls = np.asarray(u, dtype=np.float64)
    if nodes.ndim != 1 or nodes.size < 2 or np.any(np.diff(nodes) <= 0.0):
        raise ValueError("t must be one-dimensional and strictly increasing")
    if controls.shape != (nodes.size, model.control_dim):
        raise ValueError(
            f"u must have shape {(nodes.size, model.control_dim)}, got {controls.shape}"
        )
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")

    state = np.array(x0, dtype=np.float64)
    times = [nodes[:1]]
    states = [state[None, :]]
    for k in range(nodes.size - 1):
        ta, tb = nodes[k], nodes[k + 1]
        ua = controls[k]
        slope = (controls[k + 1] - ua) / (tb - ta)

        def control(
            time: float,
            ta: float = ta,
            ua: NDArray[np.float64] = ua,
            slope: NDArray[np.float64] = slope,
        ) -> NDArray[np.float64]:
            return np.asarray(ua + (time - ta) * slope)

        grid = np.linspace(ta, tb, samples + 1)
        grid[-1] = tb
        leg = propagate(
            OpenLoop(model, control), state, (ta, tb), t_eval=grid, rtol=rtol, atol=atol
        )
        state = leg.x[-1]
        times.append(leg.t[1:])
        states.append(leg.x[1:])
    return np.concatenate(times), np.concatenate(states)
