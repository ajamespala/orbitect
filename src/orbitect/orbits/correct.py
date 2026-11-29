r"""Differential correction of periodic orbits.

The CR3BP is unchanged by mirroring through the x-z plane while reversing time. An
orbit that crosses that plane perpendicularly twice is therefore periodic: the
second half is the mirror image of the first. :func:`correct_symmetric` uses this.
Starting on the plane with state :math:`(x, 0, z, 0, v_y, 0)`, it adjusts the
start and the half period :math:`\tau` until the state at :math:`\tau` is again a
perpendicular crossing:

.. math::

    y(\tau) = 0, \qquad v_x(\tau) = 0, \qquad v_z(\tau) = 0.

Each Newton step solves a small linear system built from the state transition
matrix (how the end state responds to the start) and the end-state derivative (how
it responds to :math:`\tau`). One of :math:`x`, :math:`z`, :math:`v_y` or the
period is held fixed, which selects one member of the orbit's family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import Model
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, propagate

__all__ = ["Correction", "CorrectorError", "correct_symmetric"]

Fixed = Literal["x", "z", "vy", "period"]

# Index of each free variable in the state; the half period is handled separately.
_STATE_INDEX = {"x": 0, "z": 2, "vy": 4}


class CorrectorError(RuntimeError):
    """The corrector did not converge."""


@dataclass(frozen=True)
class Correction:
    """Result of a differential correction.

    Attributes
    ----------
    x0 : numpy.ndarray
        Corrected initial state, nondimensional, rotating frame, shape (6,).
    period : float
        Corrected full period, nondimensional time.
    iterations : int
        Number of Newton updates applied. Zero if the seed already met the tolerance.
    residual : float
        Largest absolute constraint violation at the half period, nondimensional.
    """

    x0: NDArray[np.float64]
    period: float
    iterations: int
    residual: float


def correct_symmetric(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    fix: Fixed = "x",
    tol: float = 1e-11,
    max_iterations: int = 20,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Correction:
    """Correct a seed into an orbit that is symmetric about the x-z plane.

    Parameters
    ----------
    model : Model
        Dynamics with the CR3BP's mirror symmetry about the x-z plane.
    x0 : array_like
        Seed state on the x-z plane, ``[x, 0, z, 0, vy, 0]``, nondimensional,
        rotating frame.
    period : float
        Seed for the full period, nondimensional time.
    fix : {"x", "z", "vy", "period"}
        Quantity held at its seed value. Fixing the period finds the family member
        with exactly that period. Planar orbits (``z = 0``) stay planar, so
        ``fix="z"`` is not meaningful for them.
    tol : float
        Converged when every constraint is below this in absolute value.
    max_iterations : int
        Give up after this many Newton updates.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    Correction

    Raises
    ------
    ValueError
        If the seed is not a perpendicular crossing of the x-z plane.
    CorrectorError
        If the iteration does not converge.
    """
    state = np.array(x0, dtype=np.float64)
    if state.shape != (6,):
        raise ValueError(f"x0 must have shape (6,), got {state.shape}")
    if state[1] != 0.0 or state[3] != 0.0 or state[5] != 0.0:
        raise ValueError("seed must lie on the x-z plane with vx = vz = 0")
    planar = state[2] == 0.0
    if planar and fix == "z":
        raise ValueError('fix="z" is not meaningful for a planar orbit')

    # Unknowns: start-state components that may move, then the half period.
    names = ["x", "vy"] if planar else ["x", "z", "vy"]
    free = [_STATE_INDEX[name] for name in names if name != fix]
    free_time = fix != "period"
    # Constraints at the half period: y = 0, vx = 0 and, off the plane, vz = 0.
    rows = [1, 3] if planar else [1, 3, 5]

    half = 0.5 * float(period)
    residual = np.inf
    for iteration in range(max_iterations + 1):
        traj = propagate(model, state, (0.0, half), stm=True, rtol=rtol, atol=atol)
        assert traj.stm is not None
        end = traj.x[-1]
        constraint = end[rows]
        residual = float(np.abs(constraint).max())
        if residual < tol:
            return Correction(state, 2.0 * half, iteration, residual)
        if iteration == max_iterations:
            break

        jac = traj.stm[-1][np.ix_(rows, free)]
        if free_time:
            jac = np.column_stack([jac, model.rhs(half, end)[rows]])
        try:
            step = np.linalg.solve(jac, -constraint)
        except np.linalg.LinAlgError as error:
            raise CorrectorError(f"singular correction at iteration {iteration}") from error
        state[free] += step[: len(free)]
        if free_time:
            half += float(step[-1])

    raise CorrectorError(
        f"no convergence after {max_iterations} iterations; residual {residual:.3e}"
    )
