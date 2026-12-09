r"""Mesh refinement: put nodes where the solution needs them.

A collocation solution satisfies the dynamics and the path constraints only
approximately between nodes. :func:`inspect_intervals` measures both directly: it
flies each interval's control through the propagator, starting from the solver's
state at the left node, compares the end with the solver's state at the right
node, and evaluates the path constraints along the way.

:func:`solve` then alternates solving and refining until three things hold:

* every interval's error is below ``mesh_tol``,
* no path constraint is violated between nodes by more than its tolerance, and
* every thrust switch is confined to an interval shorter than
  ``switch_resolution`` times the flight time.

The first two make the trajectory flyable. The third sharpens bang-bang controls:
the piecewise-linear control ramps across one interval at each switch, and the
cost is off by the square of that interval's length.

Hermite-Simpson has local error :math:`O(h^5)`, so an interval with error
:math:`e` is cut into :math:`\lceil (e / \text{tol})^{1/5} \rceil` pieces. A
trajectory that grazes a constraint dips past it between nodes by :math:`O(h^2)`,
so a violation :math:`v` calls for :math:`\lceil (v / \text{tol})^{1/2} \rceil`.

Refinement can also stop short of these, and then says why in the solution's
``refinement``. From the second refinement on, it measures the order the largest
error actually falls with as the mesh grows,
:math:`p = \log(e_{j-1}/e_j) / \log(N_j/N_{j-1})` for :math:`N` intervals, and
predicts the mesh that would reach the tolerance,
:math:`N_j (e_j / \text{tol})^{1/p}`. It does so only once both passes match
the propagator to 1e-5 on every interval, both are more than 100 times over
the tolerance, and their costs agree to 1e-5: otherwise the trajectory is still
moving from pass to pass, or the mesh is nearly there and its error moves by
small amounts, and the two errors say nothing about the rate. Where that is
more than ``max_intervals``,
or the error did not fall at all, another pass would not pay for itself:
the error is set by something no number of points removes at this rate, such
as a corner in the answer that the mesh treats as smooth. The answer on the
current mesh is returned. And a refinement pass that does not converge no
longer throws away the answer before it: that answer is returned, with the
reason.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.optimize.collocation import (
    TIMED_OUT,
    Guess,
    Scaling,
    Solution,
    auto_scaling,
    solve_on_mesh,
)
from orbitect.optimize.problem import Cost, Problem
from orbitect.propagate.controlled import propagate_pieces
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, PropagationError

__all__ = [
    "STOPPED",
    "UNFLOWN",
    "inspect_intervals",
    "interval_errors",
    "refine_mesh",
    "solve",
    "switch_intervals",
]

# An interval holds a switch when a control component moves by more than this
# fraction of its allowed range across it.
_SWITCH_FRACTION = 0.05

# A control node is on a limit when it is within this share of the limit's range.
_ON_LIMIT = 1e-4

# For burns that act in an instant: a refinement pass starts from a solution, so
# it should settle quickly and cost about the same. One that needs more
# iterations than this, or comes back dearer than the best pass so far by more
# than this fraction, has left the answer it was refining.
_BURN_PASS_ITERATIONS = 500
_BURN_COST_RISE = 1e-3

# And refining the mesh around a burn, to time it better, stops once this many
# passes in a row have each lowered the cost by less than this fraction. Where
# the timing of a burn hardly matters to the cost, chasing it is work without
# end. One such pass is not enough to tell: a burn can sit still on its mesh
# point until the points beside it are close enough for it to step across.
_BURN_TIMING_GAIN = 1e-4
_BURN_IDLE_PASSES = 2

# The status of a solve whose refinement stopped before the mesh was accurate.
STOPPED = "Refinement_Stopped"

# The status of a solve whose answer the propagator could not fly, so its
# accuracy could not be checked: it is returned as it stands, not as an answer.
UNFLOWN = "Not_Flown"

# The rate at which refinement lowers the error is only measured, to decide
# whether another pass would pay for itself, once both passes compared match the
# propagator this closely on every interval, nondimensional. Coarser than that,
# the trajectory itself is still moving from pass to pass, and an error that
# rises or falls slowly says nothing about what more points would do.
_RESOLVED = 1e-5

# And only while both passes are well over ``mesh_tol``, by this factor: a mesh
# that is nearly there is still being refined to narrow a thrust switch or
# reach the last decade, and its error moves up and down by small amounts that
# say nothing about the rate.
_OVER_TOL = 100.0

# And only once the answer has settled: the cost of the two passes agrees to
# this fraction. Between passes the solver can move to a different trajectory,
# such as one that runs closer to the Moon, where the dynamics are faster and
# the error larger at the same mesh, and then the two errors say nothing about
# the rate. The electric escape at 120 days does this: its cost moves by 7e-4
# from 60 to 225 intervals, and the error looks to fall at an order of 1.1
# while each trajectory on its own errs at the method's fifth order.
_SETTLED = 1e-5

# With several starts: an answer counts as one that can be flown if the propagator
# reproduces every mesh interval this closely, nondimensional.
_FLOWN_TOL = 1e-6

# An answer whose interval the propagator misses by more than this,
# nondimensional, is no trajectory: there the flight does what the dynamics
# cannot, such as pass inside a body between two mesh points. Refining from it
# chases that, so it is neither refined nor returned. The first such answer is
# solved again once, cold, from the guess, on its mesh with points added where
# the dynamics are fast along its flight: each interval it misses is cut where
# the revolutions of the local time scale |x'| / |x''| (an orbit's period over
# 2 pi; a swing-by's time to pass its closest point) reach each eighth, sampled
# at this many points along the flown arc.
_UNRESOLVED = 1e-2
_PIECES_PER_REVOLUTION = 8
_TIMESCALE_SAMPLES = 200


def inspect_intervals(
    solution: Solution,
    *,
    samples: int = 4,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Measure each mesh interval against the propagator.

    Parameters
    ----------
    solution : Solution
        A collocation solution.
    samples : int
        Points per interval at which the path constraints are evaluated.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    errors : numpy.ndarray, shape (N,)
        For each interval, the largest absolute state component difference between
        the propagated end state and the solver's, nondimensional.
    violations : numpy.ndarray, shape (N,)
        For each interval, the worst path-constraint violation along the propagated
        arc, as a multiple of that constraint's tolerance. Zero where every
        constraint is met; above one where a violation exceeds its tolerance.
    """
    problem = solution.problem
    knots = solution.knot_index
    mesh = solution.knot_times
    errors = np.empty(knots.size - 1)
    violations = np.zeros(errors.size)
    for k in range(errors.size):
        paid = solution.interval_paid(k)
        _, states = propagate_pieces(
            problem.model,
            solution.interval_start(k),
            mesh[k : k + 2],
            [solution.interval_control(k)],
            paid=None if paid is None else [paid],
            samples=samples if problem.path else 1,
            rtol=rtol,
            atol=atol,
        )
        errors[k] = np.abs(states[-1] - solution.x[knots[k + 1]]).max()
        for constraint in problem.path:
            worst = -float(constraint.margin(states).min())
            if worst > 0.0:
                scale = constraint.tolerance if constraint.tolerance > 0.0 else worst
                violations[k] = max(violations[k], worst / scale)
    return errors, violations


def _close_pass_points(solution: Solution, errors: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mesh fractions that split each unresolved interval by its local time scale.

    For each interval whose error is over ``_UNRESOLVED``, the control is flown
    across it and the rate of revolution ``|x''| / (2 pi |x'|)`` is integrated
    along the arc. The interval is then cut where that integral reaches each
    multiple of ``1 / _PIECES_PER_REVOLUTION``, so the points gather where the
    dynamics are fast, at the closest approach.
    """
    problem = solution.problem
    times = solution.knot_times
    mesh = solution.mesh
    points: list[NDArray[np.float64]] = []
    for k in (int(i) for i in np.flatnonzero(errors > _UNRESOLVED)):
        paid = solution.interval_paid(k)
        control = solution.interval_control(k)
        try:
            t, x = propagate_pieces(
                problem.model,
                solution.interval_start(k),
                times[k : k + 2],
                [control],
                paid=None if paid is None else [paid],
                samples=_TIMESCALE_SAMPLES,
            )
        except PropagationError:
            continue
        rate = np.array(
            [
                problem.model.rhs(float(ti), xi, np.asarray(control(float(ti))))
                for ti, xi in zip(t, x, strict=True)
            ]
        )
        speed = np.linalg.norm(rate, axis=1)
        change = np.linalg.norm(np.gradient(rate, t, axis=0), axis=1)
        turns = np.divide(change, 2.0 * np.pi * speed, out=np.zeros_like(speed), where=speed > 0.0)
        revolutions = np.concatenate(
            [[0.0], np.cumsum(0.5 * (turns[1:] + turns[:-1]) * np.diff(t))]
        )
        pieces = math.ceil(revolutions[-1] * _PIECES_PER_REVOLUTION)
        if pieces < 2:
            continue
        share = np.interp(
            np.linspace(0.0, revolutions[-1], pieces + 1)[1:-1],
            revolutions,
            (t - t[0]) / (t[-1] - t[0]),
        )
        points.append(mesh[k] + share * (mesh[k + 1] - mesh[k]))
    return np.concatenate(points) if points else np.zeros(0)


def interval_errors(
    solution: Solution, *, rtol: float = DEFAULT_RTOL, atol: float = DEFAULT_ATOL
) -> NDArray[np.float64]:
    """Error of each mesh interval against the propagator; see :func:`inspect_intervals`."""
    return inspect_intervals(solution, samples=1, rtol=rtol, atol=atol)[0]


def switch_intervals(solution: Solution) -> NDArray[np.bool_]:
    """Flag the intervals across which the control switches.

    Returns
    -------
    numpy.ndarray of bool, shape (N,)
        For burns that act in an instant: True on both sides of every mesh point
        inside the flight that holds a burn larger than 5 percent of the largest.
        Refining there pins down when each burn happens.

        For a control that is linear between nodes: True where some component
        changes by more than 5 percent of its allowed range across the interval.

        A polynomial control follows any smooth change, so only a change it
        cannot follow counts. Under a fuel cost thrust is either on a limit or
        off, so True where the thrust level changes by more than 5 percent of
        its range: per component for the per-axis cost, in magnitude for the
        delta-v cost. Under the other costs, True where the control reaches or
        leaves a limit inside the interval: some of the interval's control nodes
        sit on a limit and others are more than 5 percent of its range away.
    """
    problem = solution.problem
    lower, upper = problem.control_lower, problem.control_upper
    span = upper - lower
    intervals = solution.knot_index.size - 1
    if solution.impulses is not None:
        size = np.linalg.norm(solution.impulses, axis=1)
        firing = size > _SWITCH_FRACTION * size.max()
        # A burn at the very start or end is timed already. If it belonged a
        # little inside the flight, part of it would sit on the next mesh point.
        firing[0] = firing[-1] = False
        beside: NDArray[np.bool_] = firing[:-1] | firing[1:]
        return beside
    nodes = [solution.control_nodes(k)[1] for k in range(intervals)]
    if solution.knots is None or problem.cost is Cost.L1_CONTROL:
        change = np.array([np.ptp(values, axis=0) for values in nodes])
        varies: NDArray[np.bool_] = np.any(change > _SWITCH_FRACTION * span, axis=1)
        return varies
    corner = float(np.linalg.norm(np.maximum(np.abs(lower), np.abs(upper))))
    limit = corner if problem.control_norm_max is None else problem.control_norm_max
    if problem.cost is Cost.DELTA_V:
        level = np.array([np.ptp(np.linalg.norm(values, axis=1)) for values in nodes])
        throttles: NDArray[np.bool_] = level > _SWITCH_FRACTION * limit
        return throttles
    flags = np.zeros(intervals, dtype=bool)
    for k, values in enumerate(nodes):
        # Distance of each node from each limit, as a share of the limit's range.
        gaps = [(values - lower) / span, (upper - values) / span]
        if problem.control_norm_max is not None:
            gaps.append(((limit - np.linalg.norm(values, axis=1)) / limit)[:, None])
        flags[k] = any(
            bool(np.any(np.any(gap < _ON_LIMIT, axis=0) & np.any(gap > _SWITCH_FRACTION, axis=0)))
            for gap in gaps
        )
    return flags


def refine_mesh(
    mesh: ArrayLike,
    errors: ArrayLike,
    tol: float,
    *,
    violations: ArrayLike | None = None,
    switches: ArrayLike | None = None,
    switch_resolution: float = 0.0,
    max_pieces: int = 4,
    order: int = 5,
) -> NDArray[np.float64]:
    """Subdivide the intervals of a mesh that need it.

    Parameters
    ----------
    mesh : array_like, shape (N + 1,)
        Mesh fractions from 0 to 1.
    errors : array_like, shape (N,)
        Error of each interval, as from :func:`interval_errors`.
    tol : float
        Target interval error.
    violations : array_like, shape (N,), optional
        Path-constraint violation of each interval as a multiple of its tolerance,
        as from :func:`inspect_intervals`. Intervals above one are cut.
    switches : array_like of bool, shape (N,), optional
        Intervals that hold a thrust switch, as from :func:`switch_intervals`.
    switch_resolution : float
        A switch interval, and its two neighbors, are cut in three while the switch
        interval is longer than this fraction of the flight time.
    max_pieces : int
        Most pieces one interval is cut into in a single pass.
    order : int
        Power of the interval length that the interval's error scales with: 5 for
        Hermite-Simpson, twice the degree for Radau.

    Returns
    -------
    numpy.ndarray
        The refined mesh. Equal to the input if nothing needed refining.
    """
    tau = np.asarray(mesh, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    if err.shape != (tau.size - 1,):
        raise ValueError(f"errors must have shape {(tau.size - 1,)}, got {err.shape}")
    if not tol > 0.0:
        raise ValueError(f"tol must be positive, got {tol!r}")

    pieces = np.ones(err.size, dtype=int)
    over = err > tol
    pieces[over] = np.minimum(max_pieces, np.ceil((err[over] / tol) ** (1.0 / order))).astype(int)
    pieces[over] = np.maximum(pieces[over], 2)
    if violations is not None:
        ratio = np.asarray(violations, dtype=np.float64)
        if ratio.shape != err.shape:
            raise ValueError(f"violations must have shape {err.shape}, got {ratio.shape}")
        past = ratio > 1.0
        wanted = np.clip(np.ceil(np.sqrt(ratio[past])), 2, max_pieces).astype(int)
        pieces[past] = np.maximum(pieces[past], wanted)
    if switches is not None:
        wide = np.asarray(switches, dtype=bool) & (np.diff(tau) > switch_resolution)
        for index in np.flatnonzero(wide):
            neighbors = slice(max(int(index) - 1, 0), int(index) + 2)
            pieces[neighbors] = np.maximum(pieces[neighbors], 3)

    out = [tau[:1]]
    for k, count in enumerate(pieces):
        out.append(np.linspace(tau[k], tau[k + 1], count + 1)[1:])
    refined = np.concatenate(out)
    refined[-1] = 1.0
    return refined


def _solve_once(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int = 60,
    *,
    method: str = "hermite_simpson",
    degree: int = 4,
    mesh_tol: float = 1e-9,
    switch_resolution: float = 1e-3,
    max_refinements: int = 10,
    max_intervals: int = 5000,
    stop_early: bool = True,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
    callback: Callable[[Solution, float], None] | None = None,
    warm_start: bool = False,
    scaling: Scaling | None = None,
    engine: str | Sequence[str] = "ipopt",
) -> Solution:
    """Solve from one starting point, refining the mesh; see :func:`solve`."""
    started = time.monotonic()

    def left() -> float | None:
        """Seconds left of the limit, or None if there is none."""
        return None if max_seconds is None else max_seconds - (time.monotonic() - started)

    def out_of_time(latest: Solution) -> Solution:
        return replace(latest, success=False, status=TIMED_OUT)

    impulsive = bool(getattr(problem.model, "impulsive", False))
    idle = 0  # refinement passes in a row that hardly lowered the cost
    lowest = math.inf  # cheapest pass so far
    solution = solve_on_mesh(
        problem,
        guess,
        mesh,
        method=method,
        degree=degree,
        tol=tol,
        # A warm start is from a solution, like a refinement pass.
        max_iter=min(max_iter, _BURN_PASS_ITERATIONS) if impulsive and warm_start else max_iter,
        max_seconds=left(),
        verbose=verbose,
        warm_start=warm_start,
        scaling=scaling,
        engine=engine,
    )
    # Intervals, largest interval error and cost of each pass.
    history: list[tuple[int, float, float]] = []
    held: Solution | None = None  # the last pass that converged
    retried = False  # solved again from the guess after an answer that is no trajectory
    held_errors = np.zeros(0)  # interval errors of the answer held
    held_largest = 0.0

    def no_trajectory(answer: Solution, largest: float) -> Solution:
        return replace(
            answer,
            success=False,
            status=UNFLOWN,
            refinement=(
                f"No trajectory found: the answer on {answer.mesh.size - 1} intervals is "
                f"not one the propagator can follow (largest interval error "
                f"{largest:.2g}), and refining it did not give one."
            ),
        )

    for remaining in range(max_refinements, -1, -1):
        if not solution.success:
            if held is None or impulsive:
                return solution
            if held_largest > _UNRESOLVED:
                # The answer held is no trajectory: somewhere it does what the
                # dynamics cannot, such as pass through a body between two mesh
                # points, and refining it failed. It is no answer to return.
                if retried:
                    return no_trajectory(held, held_largest)
                # Once, from the guess again, cold, on its mesh with points
                # where its flight was fast.
                retried = True
                seconds = left()
                if seconds is not None and seconds <= 0.0:
                    return out_of_time(replace(held, success=False))
                solution = solve_on_mesh(
                    problem,
                    guess,
                    np.union1d(held.mesh, _close_pass_points(held, held_errors)),
                    method=method,
                    degree=degree,
                    tol=tol,
                    max_iter=max_iter,
                    max_seconds=seconds,
                    verbose=verbose,
                    scaling=scaling,
                    engine=engine,
                )
                held = None
                continue
            # A refinement pass that did not converge says nothing about the
            # answer before it, which converged: keep that one, and say why
            # refinement ended there.
            return replace(
                held,
                refinement=(
                    f"Mesh refinement stopped on {held.mesh.size - 1} intervals: the "
                    f"next pass, on {solution.mesh.size - 1}, did not converge "
                    f"({solution.status})."
                ),
            )
        try:
            errors, violations = inspect_intervals(solution)
        except PropagationError:
            # The solver's answer cannot be flown between its nodes: the mesh
            # is far too coarse for it, or the flight passes through a body.
            # Stop refining and return it as it stands, marked as no answer.
            return replace(solution, success=False, status=UNFLOWN)
        largest = float(errors.max())
        intervals = solution.mesh.size - 1
        history.append((intervals, largest, float(solution.cost)))
        if callback is not None:
            callback(solution, largest)
        refined = refine_mesh(
            solution.mesh,
            errors,
            mesh_tol,
            violations=violations,
            switches=switch_intervals(solution) if idle < _BURN_IDLE_PASSES else None,
            switch_resolution=switch_resolution,
            order={"radau": 2 * degree, "birkhoff": 2 * degree + 1}.get(method, 5),
        )
        if not impulsive and largest > _UNRESOLVED:
            # Cut where the dynamics are fast along the flight, not by the error.
            refined = np.union1d(refined, _close_pass_points(solution, errors))
        if refined.size == solution.mesh.size:
            return solution
        if (
            not impulsive
            and largest > _UNRESOLVED
            and (remaining == 0 or refined.size - 1 > max_intervals)
        ):
            return no_trajectory(solution, largest)
        if remaining == 0:
            return _stopped(
                solution,
                f"Mesh refinement stopped after {max_refinements} refinements "
                f"(max_refinements), on {intervals} intervals",
                largest,
                mesh_tol,
            )
        if refined.size - 1 > max_intervals:
            return _stopped(
                solution,
                f"Mesh refinement stopped on {intervals} intervals: the next mesh would "
                f"have {refined.size - 1}, more than max_intervals ({max_intervals})",
                largest,
                mesh_tol,
            )
        if stop_early and not impulsive and largest > mesh_tol:
            hopeless = _hopeless(history, mesh_tol, max_intervals)
            if hopeless:
                return replace(solution, refinement=hopeless)
        previous = solution.as_guess()
        held = solution
        held_errors, held_largest = errors, largest
        lowest = min(lowest, held.cost)
        # A warm start can stall where a cold start from the same point does not.
        # Not for burns that act in an instant: a cold start pushes every
        # candidate burn off zero at once and sends the solve wandering, so
        # their passes are warm-started only and limited in iterations.
        for warm in (True,) if impulsive else (True, False):
            seconds = left()
            if seconds is not None and seconds <= 0.0:
                # The mesh still needed refining, so the answer so far is not one.
                return out_of_time(held)
            solution = solve_on_mesh(
                problem,
                previous,
                refined,
                tol=tol,
                max_iter=min(max_iter, _BURN_PASS_ITERATIONS) if impulsive else max_iter,
                max_seconds=seconds,
                verbose=verbose,
                warm_start=warm,
                method=method,
                degree=degree,
                scaling=scaling,
                engine=engine,
            )
            if solution.success:
                break
            if solution.status == TIMED_OUT:
                # Time ran out inside the pass. Its unfinished iterate is no
                # answer; the last pass that converged is, on its coarser mesh.
                return replace(
                    out_of_time(held),
                    refinement=(
                        f"Time ran out while refining from {held.mesh.size - 1} to "
                        f"{refined.size - 1} intervals; this is the answer on "
                        f"{held.mesh.size - 1}."
                    ),
                )
        if impulsive and solution.status != TIMED_OUT:
            lost = solution.cost > lowest + _BURN_COST_RISE * abs(lowest)
            if not solution.success or lost:
                # The pass failed or came back dearer: it left the answer it was
                # refining. Keep that answer and stop. If its mesh still needed
                # refining for accuracy, say so.
                rough = errors.max() > mesh_tol or violations.max() > 1.0
                return replace(held, success=False, status=STOPPED) if rough else held
            gained = held.cost - solution.cost >= _BURN_TIMING_GAIN * abs(held.cost)
            idle = 0 if gained else idle + 1
    raise AssertionError("unreachable")  # pragma: no cover


def _stopped(solution: Solution, reason: str, largest: float, mesh_tol: float) -> Solution:
    """Return the solution with why refinement stopped, if its mesh is not yet accurate."""
    if largest <= mesh_tol:
        # Only switches or path constraints were still being sharpened.
        return solution
    return replace(
        solution,
        refinement=f"{reason}, with its largest interval error {largest:.1e} against "
        f"mesh_tol {mesh_tol:.0e}.",
    )


def _hopeless(history: list[tuple[int, float, float]], mesh_tol: float, max_intervals: int) -> str:
    """Say why another pass would not pay for itself, or return an empty string.

    From the last two passes, the order the largest error falls with as the mesh
    grows, and the mesh that order would need to reach ``mesh_tol``. Only once
    both passes match the propagator to ``_RESOLVED`` on every interval.
    """
    if len(history) < 2:
        return ""
    (n0, e0, c0), (n1, e1, c1) = history[-2], history[-1]
    # The rate says what more points do to one trajectory. If the answer itself
    # moved between the passes, the two errors belong to different trajectories.
    if abs(c1 - c0) > _SETTLED * max(abs(c0), abs(c1), 1e-12):
        return ""
    # Both passes must be well over the tolerance: a mesh refined only to narrow
    # a thrust switch, or nearly there, says nothing about the rate.
    if n1 <= n0 or max(e0, e1) > _RESOLVED or min(e0, e1) <= _OVER_TOL * mesh_tol:
        return ""
    if e1 >= e0:
        return (
            f"Mesh refinement stopped on {n1} intervals: the largest interval error did not "
            f"fall ({e0:.1e} on {n0} intervals, {e1:.1e} on {n1}), so more points would not "
            f"reach mesh_tol {mesh_tol:.0e}."
        )
    order = math.log(e0 / e1) / math.log(n1 / n0)
    needed = n1 * (e1 / mesh_tol) ** (1.0 / order)
    if needed <= max_intervals:
        return ""
    return (
        f"Mesh refinement stopped on {n1} intervals: the largest interval error fell from "
        f"{e0:.1e} to {e1:.1e} as the mesh grew from {n0} intervals, an order of {order:.1f}, "
        f"so reaching mesh_tol {mesh_tol:.0e} would need about {needed:,.0f} intervals, "
        f"more than max_intervals ({max_intervals})."
    )


def solve(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int = 60,
    *,
    method: str = "hermite_simpson",
    degree: int = 4,
    mesh_tol: float = 1e-9,
    switch_resolution: float = 1e-3,
    max_refinements: int = 10,
    max_intervals: int = 5000,
    stop_early: bool = True,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
    callback: Callable[[Solution, float], None] | None = None,
    warm_start: bool = False,
    starts: int | None = None,
    scaling: Scaling | str | None = "auto",
    engine: str | Sequence[str] = "ipopt",
) -> Solution:
    """Solve a problem by collocation, refining the mesh until it is accurate.

    Parameters
    ----------
    problem : Problem
        The problem to solve.
    guess : Guess
        Starting point for the first solve. Later solves start from the previous
        solution.
    mesh : array_like or int
        First mesh: fractions from 0 to 1, or a number of even intervals.
    method : {"hermite_simpson", "radau", "birkhoff"}
        The transcription; see :func:`orbitect.optimize.collocation.solve_on_mesh`.
    degree : int
        For Radau and Birkhoff: the degree of each interval's polynomial.
    mesh_tol : float
        Target for every interval's error against the propagator, nondimensional.
        Path constraints are refined to their own tolerances.
    switch_resolution : float
        Thrust switches are narrowed to intervals shorter than this fraction of
        the flight time.
    max_refinements : int
        Most refinement passes after the first solve.
    max_intervals : int
        Largest mesh to solve on. Refinement stops, and the last solution is
        returned, when the next mesh would be larger, or when the error is
        falling so slowly that reaching ``mesh_tol`` would need more than this
        many intervals (see ``stop_early``). It guards against a mesh that keeps
        growing without its errors falling.
    stop_early : bool
        Stop refining once the measured rate at which the error falls says
        ``mesh_tol`` cannot be reached within ``max_intervals``, or the error
        stops falling. On by default; the solution's ``refinement`` says why
        it stopped. Off, refinement runs until ``max_refinements`` or
        ``max_intervals``. Not used for burns that act in an instant, which
        have rules of their own.
    tol, max_iter, verbose
        IPOPT settings; see :func:`orbitect.optimize.collocation.solve_on_mesh`.
    max_seconds : float, optional
        Wall-clock limit on the whole solve, refinements included, in seconds. If
        it runs out before the mesh is accurate, the result has ``success`` False
        and the status ``"Maximum_WallTime_Exceeded"``; it holds the last answer
        that converged, on its mesh, not the unfinished pass. No limit by default.
    callback : callable, optional
        Called after each successful solve with the solution and its largest
        interval error.
    warm_start : bool
        Set when the guess already solves a nearby problem, such as the same
        trajectory under another cost. The first solve then stays close to it
        instead of first pushing every variable away from its bounds, which can
        carry a solve to a different local optimum. Pass the guess's own mesh
        with it.

    starts : int, optional
        How many different starts to solve from, keeping the cheapest answer
        that can be flown. A problem can have more than one local optimum, and
        a hard one can fail from one start and solve from another; which
        happens can depend on the mesh and even the machine. The starts are
        the guess as given; for one engine with instant burns, the answer for a
        thruster on each axis, which is quick and steady; and the guess on
        finer meshes. The default is 3 for burns that act in an instant, where
        this matters most, and 1 otherwise. With ``warm_start`` the guess is
        taken as it stands and solved once.
    scaling : Scaling, "auto" or None
        Typical sizes of the unknowns, which the solver divides them by; see
        :class:`orbitect.optimize.collocation.Scaling`. ``"auto"`` reads them
        once from the bounds and the guess and changes nothing for a problem
        already near unit size; None turns scaling off.
    engine : str or sequence of str
        The nonlinear programming engine for every solve, or several to try
        in order on each mesh until one converges; see
        :func:`orbitect.optimize.collocation.solve_on_mesh`.
        ``("ipopt", "sleqp")`` retries with a trust-region method whatever
        IPOPT does not finish.

    Returns
    -------
    Solution
        The last solution, or with several starts the cheapest that can be
        flown. Solves after the first are warm-started from the previous
        solution, and retried once from a cold start if that fails. If a solve
        still fails it is returned at once with ``success`` False. For burns
        that act in an instant, refining the mesh around a burn to time it
        better stops once two passes in a row have each lowered the cost by
        less than a ten-thousandth, and a pass that fails, needs more than 500
        iterations or comes back dearer ends the refinement: the
        answer it started from is returned, with ``success`` False and the
        status ``"Refinement_Stopped"`` if its mesh was not yet accurate.

    Notes
    -----
    Several starts lower the chance of a poor local optimum; they do not rule
    one out. The Pontryagin report checks the answer that comes back.
    """
    impulsive = bool(getattr(problem.model, "impulsive", False))
    count = (3 if impulsive else 1) if starts is None else int(starts)
    if count < 1:
        raise ValueError(f"starts must be at least 1, got {starts!r}")
    settings: dict[str, Any] = {
        "method": method,
        "degree": degree,
        "mesh_tol": mesh_tol,
        "switch_resolution": switch_resolution,
        "max_refinements": max_refinements,
        "max_intervals": max_intervals,
        "stop_early": stop_early,
        "tol": tol,
        "max_iter": max_iter,
        "verbose": verbose,
        "callback": callback,
        "scaling": auto_scaling(problem, guess) if scaling == "auto" else scaling,
        "engine": engine,
    }
    if isinstance(settings["scaling"], str):
        raise ValueError(f"scaling must be a Scaling, 'auto' or None, got {scaling!r}")
    if count == 1 or warm_start:
        return _solve_once(
            problem, guess, mesh, max_seconds=max_seconds, warm_start=warm_start, **settings
        )

    started = time.monotonic()
    # One engine: the same problem for a thruster on each axis has a cost that is
    # linear in its unknowns, solves quickly and lands in the same place on every
    # machine. Its answer is a trajectory of this problem too, so start there.
    plans = ["as given"]
    if impulsive and problem.cost is Cost.DELTA_V and problem.model.control_dim > 1:
        plans.append("per axis first")
    plans = plans[:count]
    plans += ["finer mesh"] * (count - len(plans))
    runs: list[Solution] = []
    finer = mesh
    for index, plan in enumerate(plans):
        seconds = None
        if max_seconds is not None:
            # Share what is left evenly among the starts still to run.
            seconds = (max_seconds - (time.monotonic() - started)) / (len(plans) - index)
            if seconds <= 0.0:
                break
        if plan == "as given":
            runs.append(_solve_once(problem, guess, mesh, max_seconds=seconds, **settings))
        elif plan == "per axis first":
            half = None if seconds is None else 0.5 * seconds
            by_axis = _solve_once(
                problem.with_cost(Cost.L1_CONTROL), guess, mesh, max_seconds=half, **settings
            )
            if by_axis.success:
                runs.append(
                    _solve_once(
                        problem,
                        by_axis.as_guess(),
                        by_axis.mesh,
                        max_seconds=half,
                        warm_start=True,
                        **settings,
                    )
                )
        else:
            finer = _finer(finer)
            runs.append(_solve_once(problem, guess, finer, max_seconds=seconds, **settings))
    converged = [run for run in runs if run.success]
    flown = [run for run in converged if _flies(run)]
    for group in (flown, converged):
        if group:
            return min(group, key=lambda run: run.cost)
    if runs:
        return runs[0]
    return _solve_once(problem, guess, mesh, max_seconds=max_seconds, **settings)


def _finer(mesh: ArrayLike | int) -> NDArray[np.float64] | int:
    """Return a mesh with half as many intervals again, or twice as many if it is uneven."""
    if isinstance(mesh, int):
        return mesh + max(mesh // 2, 1)
    tau = np.asarray(mesh, dtype=np.float64)
    return np.sort(np.concatenate([tau, 0.5 * (tau[:-1] + tau[1:])]))


def _flies(solution: Solution) -> bool:
    """Whether the propagator reproduces a solution and keeps it inside its path limits."""
    try:
        errors, violations = inspect_intervals(solution)
    except PropagationError:
        return False
    return bool(errors.max() <= _FLOWN_TOL and violations.max() <= 1.0)
