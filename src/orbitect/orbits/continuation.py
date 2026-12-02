r"""Continuation: following a curve of solutions from one to the next.

Equations :math:`F(X) = 0` with one more unknown than independent equations have
a curve of solutions. For shooting equations that curve is a family of periodic
orbits. :func:`trace_curve` walks along it by predicting the next solution from
the last and correcting the prediction with Newton's method. Two ways of taking
the step are provided.

**Natural parameter.** One unknown :math:`p` is stepped by a fixed amount and
held there while the others are solved for. It is simple and gives members at
round values of :math:`p`. It fails at a fold, where the curve turns back in
:math:`p`: beyond the fold there is no solution to find, and at it the Jacobian
of the remaining unknowns is singular.

**Pseudo-arclength.** The curve is followed by distance along itself. With the
unit tangent :math:`t_k` at the last solution :math:`X_k`, a null vector of the
Jacobian :math:`DF(X_k)`, the prediction is

.. math::

    \hat X = X_k + \Delta s\; t_k,

and the correction solves the equations together with one more that keeps the
iterate in the plane through the prediction at right angles to the tangent,

.. math::

    F(X) = 0, \qquad t_k \cdot (X - \hat X) = 0.

A fold is an ordinary point of the curve, so this system stays well posed
through it. The tangent's sign is kept from step to step,
:math:`t_{k+1} \cdot t_k > 0`, so the walk never turns around.

The step grows when corrections converge quickly and halves when one fails, when
the curve bends too sharply between two solutions, or when the corrector lands
far from its prediction. The last two are the signs of having jumped onto
another branch.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.orbits.shooting import ShootingEquations, ShootingError, correct
from orbitect.propagate.propagator import time_limit

__all__ = ["ContinuationError", "Curve", "tangent", "trace_curve"]

Method = Literal["pseudo_arclength", "natural"]


class ContinuationError(RuntimeError):
    """The curve could not be followed from the starting point."""


@dataclass(frozen=True)
class Curve:
    """Solutions found along a curve, in the order they were reached.

    Attributes
    ----------
    points : numpy.ndarray
        The solutions, shape (n, size). The first is the corrected start.
    tangents : numpy.ndarray
        Unit tangent to the curve at each solution, pointing the way the walk
        went, shape (n, size).
    arclength : numpy.ndarray
        Distance along the curve from the first solution, measured along the
        straight steps between solutions, shape (n,).
    iterations : numpy.ndarray
        Newton updates each solution took, shape (n,).
    reason : str
        Why the walk ended, in plain words.
    closed : bool
        True if the curve returned to its start: the family is a closed loop.
    complete : bool
        False if a time limit ended the walk. The solutions it holds are then
        the ones it reached.
    """

    points: NDArray[np.float64]
    tangents: NDArray[np.float64]
    arclength: NDArray[np.float64]
    iterations: NDArray[np.int64]
    reason: str
    closed: bool = False
    complete: bool = True

    def __len__(self) -> int:
        return int(self.arclength.size)


def tangent(jacobian: ArrayLike) -> NDArray[np.float64]:
    """Return the unit vector the Jacobian sends closest to zero.

    At an ordinary point of a solution curve this is the curve's tangent, up to
    sign. It is the right singular vector of the smallest singular value, which
    also copes with equations that repeat each other.
    """
    matrix = np.atleast_2d(np.asarray(jacobian, dtype=np.float64))
    _, _, rows = np.linalg.svd(matrix, full_matrices=True)
    direction: NDArray[np.float64] = rows[-1]
    return direction


def trace_curve(
    equations: ShootingEquations,
    start: ArrayLike,
    *,
    toward: tuple[str, int] = ("period", 1),
    method: Method = "pseudo_arclength",
    parameter: str | None = None,
    step: float = 0.01,
    min_step: float = 1e-7,
    max_step: float = 0.05,
    max_points: int = 500,
    stop: Callable[[NDArray[np.float64]], bool] | None = None,
    stop_before: Callable[[NDArray[np.float64]], bool] | None = None,
    max_turn_deg: float = 20.0,
    tol: float = 1e-11,
    max_iterations: int = 8,
    max_seconds: float | None = None,
    patience: float = 25.0,
    progress: ProgressCallback | None = None,
    on_point: Callable[[NDArray[np.float64]], None] | None = None,
) -> Curve:
    """Follow a curve of solutions from a starting point.

    Parameters
    ----------
    equations : ShootingEquations
        Equations with a curve of solutions.
    start : array_like
        A solution, or a point close to one. It is corrected first.
    toward : (str, int)
        Which way to set off: the name of an unknown and +1 or -1 for whether it
        should rise or fall at first. With ``method="natural"`` and no
        ``parameter`` given, this unknown is also the one stepped.
    method : {"pseudo_arclength", "natural"}
        How the step is taken; see the module's description.
    parameter : str, optional
        For ``method="natural"``: the unknown that is stepped. Defaults to the
        one named in ``toward``.
    step : float
        First step: distance along the curve, or for the natural method the
        change in the parameter. Both in the unknowns' own units.
    min_step : float
        The walk ends when a step this small still fails.
    max_step : float
        The step never grows beyond this.
    max_points : int
        The walk ends after this many solutions.
    stop : callable, optional
        ``stop(unknowns)`` returns True to end the walk. The solution it is
        called on is kept.
    stop_before : callable, optional
        ``stop_before(unknowns)`` returns True to end the walk and leave that
        solution out, so the curve ends at the last one before it. The starting
        point is never left out.
    max_turn_deg : float
        Largest angle allowed between the tangents at two consecutive solutions.
        A step that turns further is retried at half the size.
    tol : float
        Tolerance on the equations at each solution.
    max_iterations : int
        Newton updates allowed per solution before the step is halved.
    patience : float
        How long one trial solution may take before the walk gives up on it
        and shortens the step: this many times the slowest solution accepted
        so far, and never less than one second. A trial that dives at a body
        can otherwise take minutes to fly.
    max_seconds : float, optional
        Wall-clock limit in seconds. The walk stops within one solution of it
        and returns what it has, with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        solution is found.
    on_point : callable, optional
        ``on_point(unknowns)`` is called once with each solution as it is found,
        the corrected start included.

    Returns
    -------
    Curve

    Raises
    ------
    ValueError
        If a name is not an unknown or a step size is not positive.
    ContinuationError
        If the start cannot be corrected, or the curve does not move in the
        direction asked for at the start.
    """
    names = equations.names
    name, sign = toward
    if name not in names:
        raise ValueError(f"cannot head toward {name!r}; the unknowns are {list(names)}")
    if sign not in (1, -1):
        raise ValueError("the second entry of toward must be +1 or -1")
    if method not in ("pseudo_arclength", "natural"):
        raise ValueError(f"unknown method {method!r}")
    stepped = parameter if parameter is not None else name
    if stepped not in names:
        raise ValueError(f"cannot step {stepped!r}; the unknowns are {list(names)}")
    if not 0.0 < min_step <= step <= max_step:
        raise ValueError("need 0 < min_step <= step <= max_step")
    if patience <= 0.0:
        raise ValueError("patience must be positive")
    heading, index = names.index(name), names.index(stepped)
    min_cos = float(np.cos(np.radians(max_turn_deg)))

    try:
        began = time.monotonic()
        with time_limit(max_seconds):
            first = correct(equations, start, tol=tol, max_iterations=max_iterations + 12)
        slowest = time.monotonic() - began
    except ShootingError as error:
        raise ContinuationError(f"the starting point could not be corrected: {error}") from error
    direction = tangent(first.jacobian)
    if abs(direction[heading]) < 1e-9:
        raise ContinuationError(
            f"{name!r} does not change along the curve at the start; head toward another unknown"
        )
    if direction[heading] * sign < 0.0:
        direction = -direction

    points = [first.unknowns]
    tangents = [direction]
    lengths = [0.0]
    counts = [first.iterations]
    reason = f"reached the limit of {max_points} solutions"
    closed = False
    complete = True
    size = float(step)
    watch = Watch(max_seconds, progress)

    def found(unknowns: NDArray[np.float64]) -> None:
        if on_point is not None:
            on_point(unknowns)
        watch.tell(len(points), None, f"solution {len(points)}")

    found(first.unknowns)
    while len(points) < max_points:
        if stop_before is not None and stop_before(points[-1]):
            reason = "the stopping condition was met"
            if len(points) > 1:
                for kept in (points, tangents, lengths, counts):
                    kept.pop()
            break
        if stop is not None and stop(points[-1]):
            reason = "the stopping condition was met"
            break
        if watch.expired:
            reason, complete = watch.reason, False
            break
        here, along = points[-1], tangents[-1]
        accepted = None
        out_of_time = False
        while accepted is None:
            # A step that keeps being halved must not outlast the time limit.
            if watch.expired:
                out_of_time = True
                break
            if method == "natural":
                slope = along[index]
                if abs(slope) < 1e-12:
                    break
                # Along the curve, far enough to change the parameter by one step.
                change = size * np.sign(slope)
                predicted = here + (change / slope) * along
                row = np.zeros(here.size)
                row[index] = 1.0
                target = here[index] + change
            else:
                predicted = here + size * along
                row, target = along, float(along @ predicted)
            began = time.monotonic()
            try:
                with time_limit(watch.remaining), time_limit(max(1.0, patience * slowest)):
                    trial = correct(
                        equations,
                        predicted,
                        rows=row,
                        targets=[target],
                        tol=tol,
                        max_iterations=max_iterations,
                    )
                    new_tangent = tangent(trial.jacobian)
                    if new_tangent @ along < 0.0:
                        new_tangent = -new_tangent
                    moved = float(np.linalg.norm(trial.unknowns - here))
                    wandered = float(np.linalg.norm(trial.unknowns - predicted))
                    if new_tangent @ along >= min_cos and wandered <= 0.5 * moved:
                        accepted = (trial, new_tangent, moved)
            except ShootingError:
                pass
            if accepted is None:
                size *= 0.5
                if size < min_step:
                    break
                watch.tell(len(points), None, f"shortening the step to {size:.3g}")
            else:
                slowest = max(slowest, time.monotonic() - began)
        if out_of_time:
            reason, complete = watch.reason, False
            break
        if accepted is None:
            if method == "natural":
                reason = (
                    f"{stepped!r} stops changing along the curve near "
                    f"{here[index]:.6g}: a fold. Pseudo-arclength steps pass it"
                )
            else:
                reason = f"no solution found even with a step of {min_step:g}"
            break

        trial, new_tangent, moved = accepted
        points.append(trial.unknowns)
        tangents.append(new_tangent)
        lengths.append(lengths[-1] + moved)
        counts.append(trial.iterations)
        found(trial.unknowns)
        # Back at the start, heading the same way: the curve is a closed loop.
        back = float(np.linalg.norm(trial.unknowns - points[0]))
        if len(points) > 3 and back < moved and new_tangent @ tangents[0] > min_cos:
            reason, closed = "the curve returned to its start", True
            break
        if trial.iterations <= 3:
            size = min(max_step, 1.5 * size)

    return Curve(
        np.array(points),
        np.array(tangents),
        np.array(lengths),
        np.array(counts, dtype=np.int64),
        reason,
        closed,
        complete,
    )
