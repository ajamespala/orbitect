r"""Engines that only switch: on or off, or between fixed throttle steps.

Many engines cannot throttle. The thrust is then :math:`u = \omega(t)\, T\, d`
with a direction :math:`d` and a level :math:`\omega` that may only take a few
values, :math:`\{0, 1\}` for on-or-off. A problem with such a choice at every
instant is not one a gradient method can solve directly. Two steps make it one.

**Relax.** Let the level take any value between the smallest and the largest,
:math:`\alpha(t) \in [0, 1]`. The dynamics are linear in the level, so this is
the convex hull of the allowed choices (*outer convexification*), and the
relaxed problem is an ordinary one. Its optimum cannot be dearer than any
switched answer: it is a lower bound.
That holds for the exact relaxed optimum. The solved one
is a local optimum on a mesh, with a ramp of one interval at each switch, so
a switched answer can undercut it by the mesh's error (2e-4 has been seen).

**Round.** On a grid of cells of length :math:`h_k`, with :math:`a_k` the
relaxed level averaged over cell :math:`k`, *sum-up rounding* picks

.. math::

    \omega_k = 1 \quad \text{if} \quad
    \sum_{j \le k} a_j h_j - \sum_{j < k} \omega_j h_j \ge \tfrac12 h_k,
    \qquad \text{else } 0 .

It switches on whenever the thrust owed so far exceeds the thrust given by
half a cell. The integral of :math:`\omega - \alpha` then never exceeds one
cell, so as the grid is refined the switched trajectory tends to the relaxed
one and its cost to the lower bound. With several levels the same rule picks,
cell by cell, the level whose owed share is largest.

**Time the switches.** Rounding fixes the *order* of the levels. The moments
of switching are then freed again: each stretch at one level becomes a phase
of a multi-phase problem (:mod:`orbitect.optimize.phases`) whose duration the
solver chooses, with the thrust held at that level and only its direction
free. The answer is an ordinary phased solution, flown and checked like any
other, and its distance from the relaxed bound says what switching costs.

Pitfalls. The bound is only approached when the cost, like the dynamics, is
linear in the level: delta-v, propellant, time. Thrust energy is not (half
thrust for twice as long costs half as much), so it is refused; for an engine
that only runs flat out, energy is delta-v anyway. A relaxed answer that is
already on-or-off rounds to itself, and for a fuel cost it nearly always is:
thrust at the limit or none. Rounding earns its keep where the relaxed optimum
throttles: on a singular arc, or under a constraint that holds the thrust
back, as when a vehicle must hold its height against gravity. There the
switched engine pulses, more often on a finer grid, and nothing but the
engine's own shortest pulse says when to stop refining. A coarse grid rounds
badly and a fine one makes many short phases. Only one engine that can point
anywhere is covered, not a thruster per axis.

Reference: Sager, *Numerical Methods for Mixed-Integer Optimal Control
Problems* (2005), chapter 5; Sager, Bock and Diehl, "The integer approximation
error in mixed-integer optimal control", *Mathematical Programming* 133 (2012).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.phases import PhasedSolution, Phases, solve_phases
from orbitect.optimize.problem import Cost, Problem
from orbitect.optimize.refine import solve

__all__ = ["SwitchedSolution", "solve_switching", "sum_up_rounding", "switching_phases"]


def sum_up_rounding(shares: ArrayLike, durations: ArrayLike) -> NDArray[np.intp]:
    """Round relaxed shares of several modes to one mode per cell.

    Parameters
    ----------
    shares : array_like, shape (cells, modes)
        The share of each mode in each cell of the relaxed answer; each row
        adds up to one.
    durations : array_like, shape (cells,)
        Length of each cell.

    Returns
    -------
    numpy.ndarray of int, shape (cells,)
        The mode chosen for each cell: the one that is owed the most time so
        far. The time given to any mode never differs from its relaxed share
        by more than ``(modes - 1)`` cells.
    """
    relaxed = np.asarray(shares, dtype=np.float64)
    lengths = np.asarray(durations, dtype=np.float64)
    if relaxed.ndim != 2 or lengths.shape != (relaxed.shape[0],) or np.any(lengths <= 0.0):
        raise ValueError("shares must be (cells, modes) and durations (cells,), positive")
    if not np.allclose(relaxed.sum(axis=1), 1.0, atol=1e-6) or np.any(relaxed < -1e-9):
        raise ValueError("each row of shares must be non-negative and add up to one")
    owed = np.zeros(relaxed.shape[1])
    chosen = np.zeros(relaxed.shape[0], dtype=np.intp)
    for k, (row, length) in enumerate(zip(relaxed, lengths, strict=True)):
        owed += row * length
        chosen[k] = int(np.argmax(owed))
        owed[chosen[k]] -= length
    return chosen


def _limit(problem: Problem) -> float:
    """Return the thrust an engine that switches gives when on, or refuse plainly."""
    if problem.control_norm_max is None:
        raise ValueError("switching needs a limit on the thrust's magnitude (control_norm_max)")
    if problem.cost is Cost.CONTROL_ENERGY:
        raise ValueError(
            "thrust energy is not linear in the throttle, so the relaxed answer is no "
            "close bound for an engine that only switches; minimize delta-v or propellant"
        )
    return float(problem.control_norm_max)


def _cells(solution: Solution, cells: int, levels: NDArray[np.float64]) -> tuple[Any, ...]:
    """Average the relaxed throttle over a uniform grid and express it as shares of levels."""
    limit = solution.problem.control_norm_max
    assert limit is not None
    edges = np.linspace(solution.t[0], solution.t[-1], cells + 1)
    fine = np.linspace(solution.t[0], solution.t[-1], 40 * cells + 1)
    throttle = np.linalg.norm(solution.control(fine), axis=1) / limit
    mean = throttle[:-1].reshape(cells, 40).mean(axis=1)
    mean = np.clip(mean, levels[0], levels[-1])
    # A throttle between two levels is a mix of just those two.
    shares = np.zeros((cells, levels.size))
    upper = np.clip(np.searchsorted(levels, mean, side="right"), 1, levels.size - 1)
    low, high = levels[upper - 1], levels[upper]
    part = (mean - low) / (high - low)
    shares[np.arange(cells), upper - 1] = 1.0 - part
    shares[np.arange(cells), upper] = part
    return edges, shares, mean


def switching_phases(
    solution: Solution,
    levels: Sequence[float] = (0.0, 1.0),
    *,
    cells: int = 60,
    min_duration: float | None = None,
) -> tuple[Phases, list[Guess], NDArray[np.float64]]:
    """Round a relaxed solution's throttle and pose the result as phases.

    Parameters
    ----------
    solution : Solution
        A converged solution of a problem with one engine and a limit on the
        thrust's magnitude, its throttle free between zero and that limit.
    levels : sequence of float
        The throttle levels the engine has, as fractions of the limit,
        increasing. ``(0, 1)`` is on-or-off.
    cells : int
        Cells of the uniform grid the throttle is rounded on.
    min_duration : float, optional
        Shortest duration a phase may shrink to. By default a tenth of a cell.

    Returns
    -------
    phases : Phases
        One phase per stretch at one level, each the original problem with the
        thrust's magnitude held at that level.
    guesses : list of Guess
        The relaxed solution over each stretch, its thrust rescaled to the level.
    stretch_levels : numpy.ndarray
        The level of each phase.
    """
    problem = solution.problem
    limit = _limit(problem)
    if solution.impulses is not None:
        raise ValueError("burns that act in an instant have no throttle to round")
    steps = np.asarray(levels, dtype=np.float64)
    if steps.size < 2 or np.any(np.diff(steps) <= 0.0) or steps[0] < 0.0 or steps[-1] > 1.0:
        raise ValueError("levels must be at least two increasing fractions between 0 and 1")
    edges, shares, _ = _cells(solution, cells, steps)
    chosen = sum_up_rounding(shares, np.diff(edges))
    # Consecutive cells at one level are one stretch.
    starts = np.flatnonzero(np.diff(chosen, prepend=-1))
    bounds = np.append(edges[starts], edges[-1])
    stretch = steps[chosen[starts]]
    shortest = 0.1 * (edges[1] - edges[0]) if min_duration is None else float(min_duration)
    span = float(problem.tf_bounds[1] - problem.t0)
    problems, guesses = [], []
    for k, level in enumerate(stretch):
        size = float(level) * limit
        t = np.linspace(bounds[k], bounds[k + 1], 21)
        x = np.column_stack(
            [np.interp(t, solution.t, solution.x[:, j]) for j in range(solution.x.shape[1])]
        )
        u = solution.control(t)
        norms = np.linalg.norm(u, axis=1, keepdims=True)
        # Where the relaxed thrust is off, borrow the direction of flight.
        fallback = np.zeros_like(u)
        fallback[:, 0] = 1.0
        direction = np.where(norms > 1e-9 * limit, u / np.where(norms > 0.0, norms, 1.0), fallback)
        last = k == stretch.size - 1
        problems.append(
            problem.replace(
                x0=x[0] if k else problem.x0,
                departure_window=problem.departure_window if k == 0 else None,
                control_lower=np.full(u.shape[1], -size),
                control_upper=np.full(u.shape[1], size),
                control_norm_max=size if size > 0.0 else None,
                control_norm_min=size if size > 0.0 else None,
                tf_bounds=(problem.t0 + shortest, problem.t0 + span),
                terminal=problem.terminal if last else (),
                xf=problem.xf if last else None,
            )
        )
        guesses.append(Guess(t, x, size * direction, solution.departure_phase if k == 0 else 0.0))
    low, high = (float(bound - problem.t0) for bound in problem.tf_bounds)
    names = tuple(
        f"{k + 1}: {'coast' if level == 0.0 else f'thrust at {level:.0%}'}"
        for k, level in enumerate(stretch)
    )
    return Phases(tuple(problems), names=names, total_time=(low, high)), guesses, stretch


@dataclass(frozen=True)
class SwitchedSolution:
    """A flight with an engine that only switches, beside its relaxed lower bound.

    Attributes
    ----------
    relaxed : Solution
        The answer with the throttle free: a lower bound on the cost, up to
        its mesh's error.
    switched : PhasedSolution or None
        The answer with the engine held to its levels, one phase per stretch,
        with the switching times chosen by the solver. None if rounding was
        not reached.
    levels : numpy.ndarray
        The throttle level of each phase of ``switched``.
    """

    relaxed: Solution
    switched: PhasedSolution | None
    levels: NDArray[np.float64]

    @property
    def success(self) -> bool:
        """True if both the relaxed and the switched solve converged."""
        return bool(self.relaxed.success and self.switched is not None and self.switched.success)

    @property
    def gap(self) -> float | None:
        """Switched cost over the relaxed bound, less one; None without a switched answer."""
        if self.switched is None or self.relaxed.cost == 0.0:
            return None
        return float(self.switched.cost / self.relaxed.cost - 1.0)

    def summary(self) -> dict[str, Any]:
        """Headline numbers of both answers.

        Returns
        -------
        dict
            ``converged``, ``relaxed_cost`` and ``switched_cost``
            (nondimensional), ``switching_gap`` (what switching costs over the
            bound, as a fraction), ``switches`` (changes of level), ``levels``
            (one per phase) and the two solutions' own summaries under
            ``relaxed`` and ``switched``.
        """
        summary: dict[str, Any] = {
            "converged": self.success,
            "relaxed_cost": float(self.relaxed.cost),
            "relaxed": self.relaxed.summary(),
        }
        if self.switched is not None:
            summary |= {
                "switched_cost": float(self.switched.cost),
                "switching_gap": self.gap,
                "switches": int(self.levels.size - 1),
                "levels": [float(level) for level in self.levels],
                "switched": self.switched.summary(),
            }
        return summary

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per node of the switched flight; see ``PhasedSolution.rows``."""
        return [] if self.switched is None else self.switched.rows()


def solve_switching(
    problem: Problem,
    guess: Guess,
    mesh: Any = 40,
    *,
    levels: Sequence[float] = (0.0, 1.0),
    cells: int = 60,
    phase_mesh: int = 8,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    **settings: Any,
) -> SwitchedSolution:
    """Solve a problem for an engine that only switches between throttle levels.

    The problem is solved with the throttle free, the throttle is rounded to
    the engine's levels cell by cell, and the switching times are then chosen
    by solving the stretches as phases.

    Parameters
    ----------
    problem : Problem
        A problem for one engine with a limit on the thrust's magnitude.
    guess : Guess
        Starting point for the relaxed solve.
    mesh : array_like or int
        Starting mesh of the relaxed solve.
    levels : sequence of float
        The engine's throttle levels as fractions of the limit; ``(0, 1)`` is
        on-or-off.
    cells : int
        Cells of the grid the throttle is rounded on.
    phase_mesh : int
        Starting mesh intervals of each phase of the switched solve.
    max_seconds : float, optional
        Wall-clock limit on both solves together.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after the
        relaxed solve and after each pass of the switched one.
    **settings
        Passed to both solves: the transcription, tolerances, scaling.

    Returns
    -------
    SwitchedSolution
        Check ``success``; ``gap`` is what switching costs over the bound.
    """
    _limit(problem)
    watch = Watch(max_seconds, progress)
    relaxed = solve(problem, guess, mesh, max_seconds=watch.remaining, **settings)
    watch.tell(1, 2, "relaxed solve")
    if not relaxed.success or watch.expired:
        return SwitchedSolution(relaxed, None, np.zeros(0))
    phases, guesses, stretch = switching_phases(relaxed, levels, cells=cells)
    switched = solve_phases(
        phases, guesses, phase_mesh, max_seconds=watch.remaining, progress=progress, **settings
    )
    watch.tell(2, 2, "switched solve")
    return SwitchedSolution(relaxed, switched, stretch)
