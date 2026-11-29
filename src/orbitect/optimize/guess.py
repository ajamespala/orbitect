"""Starting guesses by burn-then-coast shooting.

Collocation needs a starting point, and one that obeys the dynamics converges far
more reliably than a straight line. :func:`burn_coast_guess` finds one by brute
force: hold each control axis at a bound or at zero for a while, then coast, and
see whether the trajectory ends up satisfying the terminal constraints without
breaking a path constraint. Candidates are tried cheapest first, so the first one
that works is the cheapest of its kind.

The guess is feasible but crude. The optimizer does the rest.
"""

from __future__ import annotations

import itertools

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.thrust import OpenLoop
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.problem import Cost, Problem
from orbitect.propagate.controlled import propagate_control
from orbitect.propagate.propagator import PropagationError, Trajectory, propagate

__all__ = ["GuessError", "burn_coast_guess", "coast_guess"]


class GuessError(RuntimeError):
    """No burn-then-coast candidate reached the target."""


def _candidates(
    problem: Problem, durations: NDArray[np.float64]
) -> list[tuple[float, float, NDArray[np.float64]]]:
    """Return ``(cost, duration, control)`` for every candidate burn, cheapest first.

    Minimum-time problems cannot be ranked before flying, so their cost is zero here.
    """
    levels = [
        sorted({float(lo), 0.0, float(hi)} & {v for v in (lo, 0.0, hi) if lo <= v <= hi})
        for lo, hi in zip(problem.control_lower, problem.control_upper, strict=True)
    ]
    out = []
    for combo in itertools.product(*levels):
        control = np.array(combo)
        if not np.any(control):
            continue
        size = float(np.linalg.norm(control))
        if problem.control_norm_max is not None and size > problem.control_norm_max:
            control = control * (problem.control_norm_max / size)
        for duration in durations:
            if problem.cost is Cost.L1_CONTROL:
                cost = float(np.abs(control).sum() * duration)
            elif problem.cost is Cost.DELTA_V:
                cost = float(np.linalg.norm(control) * duration)
            elif problem.cost is Cost.CONTROL_ENERGY:
                cost = float(0.5 * control @ control * duration)
            else:
                cost = 0.0
            out.append((cost, float(duration), control))
    out.sort(key=lambda item: (item[0], item[1]))
    return out


def burn_coast_guess(
    problem: Problem,
    burn_durations: ArrayLike | None = None,
    *,
    points: int = 200,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> Guess:
    """Find a feasible burn-then-coast trajectory to start the optimizer from.

    Parameters
    ----------
    problem : Problem
        A problem with at least one terminal constraint and no fixed final state.
    burn_durations : array_like, optional
        Burn lengths to try, nondimensional time. Defaults to 16 values spread
        geometrically from 0.2 to 20 percent of the longest allowed flight.
    points : int
        Number of times in the returned guess.
    rtol, atol : float
        Integrator tolerances for the search.

    Returns
    -------
    Guess
        States and controls along the cheapest candidate that satisfies every
        terminal constraint within the allowed flight time without violating a
        path constraint. For a minimum-time problem, the fastest one.

    Raises
    ------
    GuessError
        If no candidate works.
    """
    if not problem.terminal:
        raise ValueError("the problem needs a terminal constraint to aim for")
    if problem.xf is not None:
        raise ValueError("a fixed final state cannot be reached by burn-then-coast shooting")
    t0, (tf_lo, tf_hi) = problem.t0, problem.tf_bounds
    durations = (
        np.geomspace(0.002, 0.2, 16) * (tf_hi - t0)
        if burn_durations is None
        else np.atleast_1d(np.asarray(burn_durations, dtype=np.float64))
    )
    if np.any(durations <= 0.0) or np.any(durations >= tf_hi - t0):
        raise ValueError("burn durations must be positive and shorter than the longest flight")
    zero = np.zeros(problem.model.control_dim)

    def arrived(t: float, x: NDArray[np.float64]) -> float:
        return min(float(c.margin(x)) for c in problem.terminal)

    def clear(t: float, x: NDArray[np.float64]) -> float:
        return min((float(c.margin(x)) for c in problem.path), default=1.0)

    arrived.terminal = True  # type: ignore[attr-defined]
    arrived.direction = 1  # type: ignore[attr-defined]
    clear.terminal = True  # type: ignore[attr-defined]
    clear.direction = -1  # type: ignore[attr-defined]

    def leg(
        control: NDArray[np.float64], x: NDArray[np.float64], ta: float, tb: float
    ) -> Trajectory:
        flown = OpenLoop(problem.model, lambda time: control)
        return propagate(flown, x, (ta, tb), events=[arrived, clear], rtol=rtol, atol=atol)

    def fly(duration: float, control: NDArray[np.float64]) -> float | None:
        """Return the arrival time of one candidate, or None if it fails."""
        try:
            burn = leg(control, np.asarray(problem.x0), t0, t0 + duration)
            if burn.terminated:
                return None  # arrived or hit a constraint while still burning
            coast = leg(zero, burn.x[-1], t0 + duration, tf_hi)
        except PropagationError:
            return None
        if coast.t_events[0].size == 0:
            return None
        arrival = float(coast.t_events[0][0])
        return arrival if arrival >= tf_lo else None

    best: tuple[float, float, NDArray[np.float64]] | None = None
    for _, duration, control in _candidates(problem, durations):
        arrival = fly(duration, control)
        if arrival is None:
            continue
        if problem.cost is not Cost.TIME:
            best = (arrival, duration, control)
            break  # candidates are sorted by cost, so the first success is the cheapest
        if best is None or arrival < best[0]:
            best = (arrival, duration, control)
    if best is None:
        raise GuessError(
            "no burn-then-coast candidate satisfied the terminal constraints; "
            "try other burn durations or a longer allowed flight time"
        )

    arrival, duration, control = best
    burn_points = max(points // 5, 2)
    switch = t0 + duration
    # The control drops to zero across a sliver of time just after the burn.
    sliver = 1e-6 * (arrival - switch)
    times = np.concatenate(
        [
            np.linspace(t0, switch, burn_points),
            np.linspace(switch + sliver, arrival, points - burn_points),
        ]
    )
    controls = np.where((times <= switch)[:, None], control, 0.0)
    _, states = propagate_control(problem.model, problem.x0, times, controls)
    return Guess(times, states, controls)


def coast_guess(solution: Solution, tf: float, *, points: int = 60) -> Guess:
    """Extend a solution with an unpowered coast, as a guess for a longer flight.

    Useful when a harder problem is a known one plus something that happens
    later: solve the known one, coast on, and start the harder solve from there.

    Parameters
    ----------
    solution : Solution
        A solved trajectory.
    tf : float
        Time to coast to, nondimensional; later than the solution's final time.
    points : int
        Number of times added along the coast.

    Returns
    -------
    Guess
        The solution's control followed by zero control, with the states flown
        through the propagator from the problem's initial state.
    """
    if not tf > solution.tf:
        raise ValueError(f"tf must be later than the solution's final time {solution.tf!r}")
    if points < 1:
        raise ValueError(f"points must be at least 1, got {points}")
    # Any control still on at the end of the solution is cut over a sliver of time.
    sliver = 1e-6 * (tf - solution.tf)
    coast = np.linspace(solution.tf + sliver, tf, points)
    times = np.concatenate([solution.t, coast])
    controls = np.vstack([solution.u, np.zeros((points, solution.u.shape[1]))])
    _, states = propagate_control(solution.problem.model, solution.x[0], times, controls)
    return Guess(times, states, controls, solution.departure_phase)
