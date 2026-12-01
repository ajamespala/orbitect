"""Fly a control history through a controlled model.

The control is given piece by piece: one function of time for each interval
between consecutive times. Each interval is integrated separately, so the
integrator never steps across a corner or a jump of the control.
:func:`propagate_control` is the common case of a control given at node times and
linear in between.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from orbitect.models.base import ControlledModel
from orbitect.models.thrust import OpenLoop
from orbitect.propagate.propagator import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    PropagationError,
    propagate,
)

__all__ = ["propagate_control", "propagate_held", "propagate_pieces"]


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
    pieces = []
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

        pieces.append(control)
    return propagate_pieces(model, x0, nodes, pieces, samples=samples, rtol=rtol, atol=atol)


def propagate_pieces(
    model: ControlledModel,
    x0: ArrayLike,
    t: ArrayLike,
    controls: Sequence[Callable[[float], NDArray[np.float64]]],
    *,
    paid: Sequence[Callable[[float], float]] | None = None,
    jumps: ArrayLike | None = None,
    samples: int = 1,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Integrate a controlled model along a control given piece by piece.

    Parameters
    ----------
    model : ControlledModel
        The dynamics.
    x0 : array_like, shape (n,)
        State at ``t[0]``, nondimensional.
    t : array_like, shape (k,)
        Strictly increasing times that bound the pieces, nondimensional.
    controls : sequence of callables, length k - 1
        ``controls[i]`` maps a time between ``t[i]`` and ``t[i + 1]`` to the
        control vector there, shape (m,). Each should be smooth on its interval.
    paid : sequence of callables, length k - 1, optional
        For a model that carries mass: the thrust paid for on each piece, as a
        function of time, when it is commanded separately from the thrust.
    jumps : array_like, shape (k - 1, n), optional
        A change of state applied at the start of each piece, such as a burn
        that acts in an instant. The stored state at each of ``t`` is the one
        on arrival, before the jump there.
    samples : int
        Number of states stored per interval. 1 stores the bounding times only;
        more adds evenly spaced points inside each interval.
    rtol, atol : float
        Integrator tolerances; see :func:`orbitect.propagate.propagator.propagate`.

    Returns
    -------
    times : numpy.ndarray, shape ((k - 1) * samples + 1,)
        Times of the stored states. Every ``samples``-th one is one of ``t``.
    states : numpy.ndarray, shape ((k - 1) * samples + 1, n)
        The propagated states.
    """
    nodes = np.asarray(t, dtype=np.float64)
    if nodes.ndim != 1 or nodes.size < 2 or np.any(np.diff(nodes) <= 0.0):
        raise ValueError("t must be one-dimensional and strictly increasing")
    if len(controls) != nodes.size - 1:
        raise ValueError(f"expected {nodes.size - 1} control pieces, got {len(controls)}")
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")

    state = np.array(x0, dtype=np.float64)
    kicks = None if jumps is None else np.asarray(jumps, dtype=np.float64)
    if kicks is not None and kicks.shape != (len(controls), state.size):
        raise ValueError(f"jumps must have shape {(len(controls), state.size)}, got {kicks.shape}")
    times = [nodes[:1]]
    states = [state[None, :]]
    for k, control in enumerate(controls):
        ta, tb = nodes[k], nodes[k + 1]
        if kicks is not None:
            state = state + kicks[k]
        grid = np.linspace(ta, tb, samples + 1)
        grid[-1] = tb
        flown = OpenLoop(model, control, None if paid is None else paid[k])
        leg = propagate(flown, state, (ta, tb), t_eval=grid, rtol=rtol, atol=atol)
        state = leg.x[-1]
        times.append(leg.t[1:])
        states.append(leg.x[1:])
    return np.concatenate(times), np.concatenate(states)


def propagate_held(
    model: ControlledModel,
    x0: ArrayLike,
    u: ArrayLike,
    t_span: tuple[float, float],
    *,
    t_eval: ArrayLike | None = None,
    control_sensitivity: bool = True,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Integrate a controlled model under a held control, with its sensitivities.

    Beside the state this integrates how the state depends on where it started
    and on the control: the state transition matrix :math:`\Phi = \partial
    x(t) / \partial x_0` and :math:`\Psi = \partial x(t) / \partial u`, from

    .. math::

        \dot\Phi = A\,\Phi, \qquad \dot\Psi = A\,\Psi + B,

    with ``A`` and ``B`` the model's own Jacobians along the path. These are
    what a shooting method needs to correct an arc.

    Parameters
    ----------
    model : ControlledModel
        The dynamics.
    x0 : array_like, shape (n,)
        State at ``t_span[0]``, nondimensional.
    u : array_like, shape (m,)
        Control, held constant over the whole span.
    t_span : tuple of float
        Start and end times, nondimensional.
    t_eval : array_like, optional
        Times at which to store the results. Defaults to the end time only.
    control_sensitivity : bool
        Whether to integrate :math:`\Psi`. Left out it is returned as zeros,
        which is exact for a model whose control plays no part between burns.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    times : numpy.ndarray, shape (k,)
    states : numpy.ndarray, shape (k, n)
    stm : numpy.ndarray, shape (k, n, n)
    control_stm : numpy.ndarray, shape (k, n, m)

    Raises
    ------
    PropagationError
        If the integrator stops before the final time.
    """
    n, m = model.state_dim, model.control_dim
    start = np.array(x0, dtype=np.float64)
    held = np.array(u, dtype=np.float64)
    if start.shape != (n,) or held.shape != (m,):
        raise ValueError(f"x0 must have shape ({n},) and u shape ({m},)")
    t0, tf = float(t_span[0]), float(t_span[1])
    grid = np.array([tf]) if t_eval is None else np.asarray(t_eval, dtype=np.float64)
    width = n + (m if control_sensitivity else 0)

    def augmented(t: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        x = y[:n]
        A, B = model.jacobians(t, x, held)
        rate = A @ y[n:].reshape(n, width)
        if control_sensitivity:
            rate[:, n:] += B
        return np.concatenate([model.rhs(t, x, held), rate.ravel()])

    y0 = np.concatenate([start, np.eye(n, width).ravel()])
    if not np.all(np.isfinite(start)):
        raise PropagationError("the starting state is not finite")
    # A flight into a body overflows before the integrator gives up. That is
    # reported below as a failure, not as a warning.
    with np.errstate(all="ignore"):
        sol = solve_ivp(
            augmented, (t0, tf), y0, method="DOP853", t_eval=grid, rtol=rtol, atol=atol
        )
    if sol.status < 0 or not np.all(np.isfinite(sol.y)):
        raise PropagationError(f"integration failed at t = {sol.t[-1]!r}: {sol.message}")
    y = sol.y.T
    both = y[:, n:].reshape(-1, n, width)
    control_stm = both[:, :, n:].copy() if control_sensitivity else np.zeros((len(y), n, m))
    return sol.t, y[:, :n].copy(), both[:, :, :n].copy(), control_stm
