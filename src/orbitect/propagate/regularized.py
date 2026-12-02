r"""Propagation in a stretched time, for close approaches.

Near a body the motion is fast and the equations are stiffening toward their
singularity: the acceleration grows as :math:`1/d^2` and the time scale
shrinks as :math:`d^{3/2}`. An integrator that controls its step in time has
to take a great many small steps through a close pass, and loses accuracy
there however small they are.

Sundman's remedy is to integrate in another variable. Replace time by
:math:`s` with

.. math::

    \frac{dt}{ds} = g(x, t), \qquad
    g = \Bigl(\sum_i d_i^{-p}\Bigr)^{-1},

where :math:`d_i` is the distance to body :math:`i`. Near a body
:math:`g \approx d^{\,p}`, so equal steps in :math:`s` are short steps in time
there and long ones far away. The equations become

.. math::

    \frac{dx}{ds} = g\, f(t, x), \qquad \frac{dt}{ds} = g ,

with time carried as one more state. With :math:`p = 3/2` a step in :math:`s`
is a fixed fraction of the local orbital period, wherever on the orbit it is;
with :math:`p = 1` and one body, :math:`s` is the eccentric anomaly.

The state transition matrix is carried the same way,
:math:`d\Phi/ds = g\,A\,\Phi`. That is the ordinary matrix, for a fixed final
time, followed along the stretched variable: it is not the sensitivity at a
fixed :math:`s`.

**Pitfalls.**

- **It is not a regularization in the strict sense.** The singularity at
  :math:`d = 0` is still there; the stretched time only approaches it
  gracefully. Passing through a collision takes a change of coordinates as
  well (Levi-Civita, Kustaanheimo-Stiefel).
- **Output times are the integrator's.** The steps are even in :math:`s`, not
  in time, and states at requested times are not offered. The last state is
  at the requested final time exactly, found as an event.
- **The bodies must be named.** The stretching is built from distances to
  given centers. Leave one out and its close passes are not helped.

Reference: Berry and Healy, "The generalized Sundman transformation for
propagation of high-eccentricity elliptical orbits", *Advances in the
Astronautical Sciences* 112 (2002).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp

from orbitect.models.base import Model
from orbitect.propagate.propagator import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    Method,
    PropagationError,
    Trajectory,
)

__all__ = ["propagate_regularized"]

Center = ArrayLike | Callable[[float], ArrayLike]


def _fixed(place: NDArray[np.float64]) -> Callable[[float], NDArray[np.float64]]:
    """Return a center that does not move."""
    return lambda t: place


def propagate_regularized(
    model: Model,
    x0: ArrayLike,
    t_span: tuple[float, float],
    *,
    centers: Sequence[Center],
    power: float = 1.5,
    stm: bool = False,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    method: Method = "DOP853",
) -> Trajectory:
    """Integrate ``model`` from ``t_span[0]`` to ``t_span[1]`` in a stretched time.

    Parameters
    ----------
    model : Model
        Dynamics to integrate. Its first three state components are the
        position.
    x0 : array_like
        Initial state, nondimensional.
    t_span : tuple of float
        Start and end times, nondimensional. The end may be earlier than the
        start.
    centers : sequence
        The bodies to slow down near: each a fixed position, shape (3,), or a
        callable giving the position at a time, in the model's frame and
        length unit.
    power : float
        The exponent :math:`p` of the distance in the stretching. 1.5 follows
        the local orbital period; 1 is the classical choice; 0 is ordinary
        time.
    stm : bool
        Also integrate the state transition matrix.
    rtol, atol : float
        Relative and absolute error tolerances per step, on the state.
    method : str
        Any ``scipy.integrate.solve_ivp`` method.

    Returns
    -------
    Trajectory
        As from :func:`~orbitect.propagate.propagator.propagate`, at the
        integrator's own steps, ending exactly at ``t_span[1]``. It has no
        events.

    Raises
    ------
    PropagationError
        If the integration fails or cannot reach the final time.
    """
    n = model.state_dim
    start = np.array(x0, dtype=np.float64)
    if start.shape != (n,):
        raise ValueError(f"x0 must have shape ({n},), got {start.shape}")
    if not centers:
        raise ValueError("at least one center is needed")
    if power < 0.0:
        raise ValueError(f"power must not be negative, got {power!r}")
    t0, tf = float(t_span[0]), float(t_span[1])
    if tf == t0:
        raise ValueError("the final time must differ from the initial time")
    direction = 1.0 if tf > t0 else -1.0
    places: list[Callable[[float], ArrayLike]] = []
    for center in centers:
        if callable(center):
            places.append(center)
        else:
            places.append(_fixed(np.array(center, dtype=np.float64)))

    def stretch(t: float, x: NDArray[np.float64]) -> float:
        if power == 0.0:
            return 1.0
        total = 0.0
        for place in places:
            offset = x[:3] - np.asarray(place(t), dtype=np.float64)
            total += float(offset @ offset) ** (-0.5 * power)
        return 1.0 / total

    def rate(s: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
        x, t = y[:n], float(y[n])
        g = direction * stretch(t, x)
        out = np.empty_like(y)
        out[:n] = g * model.rhs(t, x)
        out[n] = g
        if stm:
            out[n + 1 :] = (g * model.jacobian(t, x) @ y[n + 1 :].reshape(n, n)).ravel()
        return out

    def arrived(s: float, y: NDArray[np.float64]) -> float:
        return float(y[n]) - tf

    arrived.terminal = True  # type: ignore[attr-defined]

    y = np.concatenate([start, [t0], np.eye(n).ravel()] if stm else [start, [t0]])
    # The time variable needs no error control of its own beyond the state's.
    tolerances = np.full(y.size, atol)
    # Enough stretched time to finish if the vehicle stayed where it starts;
    # doubled until the final time is reached.
    span = 2.0 * abs(tf - t0) / stretch(t0, start)
    times: list[NDArray[np.float64]] = []
    states: list[NDArray[np.float64]] = []
    for _ in range(60):
        sol = solve_ivp(
            rate, (0.0, span), y, method=method, events=arrived, rtol=rtol, atol=tolerances
        )
        if sol.status < 0:
            raise PropagationError(f"integration failed at t = {sol.y[n, -1]!r}: {sol.message}")
        times.append(sol.t)
        states.append(sol.y.T)
        if sol.status == 1:
            states[-1] = np.vstack([sol.y.T[:-1], sol.y_events[0][-1]])
            break
        y = sol.y[:, -1]
        span *= 2.0
    else:  # pragma: no cover - sixty doublings is astronomically long
        raise PropagationError("the final time was not reached")
    table = np.vstack([block if k == 0 else block[1:] for k, block in enumerate(states)])
    t_out = table[:, n].copy()
    t_out[-1] = tf
    if not math.isfinite(float(np.abs(table).max())):
        raise PropagationError("the state is not finite")
    return Trajectory(
        t=t_out,
        x=table[:, :n].copy(),
        stm=table[:, n + 1 :].reshape(-1, n, n).copy() if stm else None,
        t_events=(),
        x_events=(),
        terminated=False,
    )
