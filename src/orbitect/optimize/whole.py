r"""Constants that must be whole numbers.

Some of the constants a solver may choose come only in whole numbers: how many
engines, how many revolutions, how many stages. A gradient method cannot step
between whole numbers, so the problem is first solved with the value allowed to
be any real number between its bounds (the *relaxed* problem). If the answer
is already whole, it is the answer. If not, say 2.4, the true optimum has the
value at most 2 or at least 3, and both smaller problems are solved in turn.
That is *branch and bound*:

* a relaxed answer is never dearer than any whole answer inside the same
  bounds, so a branch whose relaxed cost is no better than the best whole
  answer found so far cannot hold a better one and is dropped;
* every branch tightens a bound, so the search ends.

With one whole constant this costs a handful of solves. The answer is the best
whole value *among the local optima the solver finds*: each solve is local, so
the bound that drops a branch is the solver's, not a proof.

Pitfalls. A whole constant needs start bounds, and narrow ones keep the search
short. A value held at a whole number is a fixed constant, so its price is the
price of that fixing, shown in the Pontryagin report like any bound.

Reference: Land and Doig, "An automatic method of solving discrete programming
problems", *Econometrica* 28 (1960); for optimal control, Sager, *Numerical
Methods for Mixed-Integer Optimal Control Problems* (2005), chapter 3.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.collocation import TIMED_OUT, Guess, Solution
from orbitect.optimize.problem import Problem
from orbitect.optimize.refine import solve

__all__ = ["WholeSolution", "solve_whole"]


@dataclass(frozen=True)
class WholeSolution:
    """Result of a solve with whole-number constants.

    Attributes
    ----------
    solution : Solution or None
        The cheapest answer found whose marked constants are whole numbers, an
        ordinary solution for both reports. None if no branch had one.
    relaxed : Solution
        The answer with those constants allowed to be any real number: a lower
        bound on the cost, and what rounding gave up.
    branches : tuple of dict
        One row per problem solved, in order: ``bounds`` (lowest and highest
        allowed value of each whole constant), ``cost`` (nondimensional, None
        if the solve failed), ``values`` (what the solver chose) and ``kept``
        (``"whole"``, ``"split"``, ``"dearer"`` or ``"failed"``). The first is
        the relaxed problem itself when its bounds are whole numbers.
    complete : bool
        False if the time limit or the limit on problems ended the search with
        branches still open.
    """

    solution: Solution | None
    relaxed: Solution
    branches: tuple[dict[str, Any], ...]
    complete: bool

    @property
    def success(self) -> bool:
        """True if a whole answer was found and no branch was left open."""
        return self.solution is not None and self.solution.success and self.complete

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per problem solved; see ``branches``."""
        return [dict(branch) for branch in self.branches]

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the search.

        Returns
        -------
        dict
            ``found``, ``complete``, ``problems_solved``, ``relaxed_cost`` and
            ``cost`` (nondimensional), ``rounding_cost`` (what whole numbers
            cost over the relaxed answer), ``values`` (the whole constants
            chosen) and the chosen answer's own summary under ``solution``.
        """
        found = self.solution is not None
        summary: dict[str, Any] = {
            "found": found,
            "complete": self.complete,
            "problems_solved": len(self.branches),
            "relaxed_cost": float(self.relaxed.cost),
        }
        if self.solution is not None:
            whole = self.solution.problem.whole
            summary |= {
                "cost": float(self.solution.cost),
                "rounding_cost": float(self.solution.cost - self.relaxed.cost),
                "values": [round(float(self.solution.x[0, i])) for i in whole],
                "solution": self.solution.summary(),
            }
        return summary


def solve_whole(
    problem: Problem,
    guess: Guess,
    mesh: Any = 60,
    *,
    whole_tol: float = 1e-6,
    snap_tol: float = 1e-3,
    max_problems: int = 50,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    solver: Callable[..., Solution] = solve,
    **settings: Any,
) -> WholeSolution:
    """Solve a problem whose marked constants must be whole numbers.

    Parameters
    ----------
    problem : Problem
        A problem with ``whole`` naming the state components to hold at whole
        numbers; each has start bounds.
    guess : Guess
        Starting point for the relaxed solve. Every later solve starts from
        the answer of the branch it came from.
    mesh : array_like or int
        Starting mesh, as for :func:`orbitect.optimize.refine.solve`.
    whole_tol : float
        How far from a whole number a value may be and still count as one.
    snap_tol : float
        A value this near a whole number is taken to be on it: the branch is
        solved once more with the value held there, instead of being split. An
        interior-point solver stops a hair inside an active bound, and this
        keeps that hair from costing a branch.
    max_problems : int
        Most problems to solve before giving up on the open branches.
    max_seconds : float, optional
        Wall-clock limit on the whole search; it reaches into each solve.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each
        problem solved.
    solver : callable
        Solves one problem: ``solver(problem, guess, mesh, max_seconds=...,
        **settings)``. The refining solve by default.
    **settings
        Passed to ``solver``: the transcription, tolerances, scaling.

    Returns
    -------
    WholeSolution
        ``solution`` is the answer; check ``success``.

    Raises
    ------
    ValueError
        If the problem marks no component as whole.
    """
    if not problem.whole:
        raise ValueError("the problem marks no state component as a whole number")
    assert problem.start_lower is not None and problem.start_upper is not None
    watch = Watch(max_seconds, progress)
    marked = list(problem.whole)

    def bounded(low: np.ndarray, high: np.ndarray) -> Problem:
        lower, upper = np.array(problem.start_lower), np.array(problem.start_upper)
        lower[marked], upper[marked] = low, high
        x0 = np.array(problem.x0)
        x0[marked] = np.clip(x0[marked], low, high)
        return problem.replace(x0=x0, start_lower=lower, start_upper=upper)

    relaxed = solver(problem, guess, mesh, max_seconds=watch.remaining, **settings)
    best: Solution | None = None
    branches: list[dict[str, Any]] = []
    # Open branches: (bounds, the answer they were split from). Depth first,
    # the side nearer the parent's value first, so a whole answer comes early.
    low0 = np.ceil(problem.start_lower[marked] - whole_tol)
    high0 = np.floor(problem.start_upper[marked] + whole_tol)
    open_branches: list[tuple[np.ndarray, np.ndarray, Solution]] = [(low0, high0, relaxed)]
    complete = True
    while open_branches:
        if watch.expired or len(branches) >= max_problems:
            complete = False
            break
        low, high, parent = open_branches.pop()
        if np.any(low > high):
            continue
        if (
            not branches
            and np.all(low == problem.start_lower[marked])
            and np.all(high == problem.start_upper[marked])
        ):
            # The first branch is the relaxed problem itself.
            answer = relaxed
        else:
            answer = solver(
                bounded(low, high),
                parent.as_guess(),
                mesh,
                max_seconds=watch.remaining,
                **settings,
            )
        values = answer.x[0, marked]
        near = np.round(values)
        if (
            answer.success
            and np.all(np.abs(values - near) <= snap_tol)
            and np.any(np.abs(values - near) > whole_tol)
        ):
            # A hair off whole numbers: hold the values on them and solve once more.
            answer = solver(
                bounded(near, near),
                answer.as_guess(),
                mesh,
                max_seconds=watch.remaining,
                **settings,
            )
            values = answer.x[0, marked]
        row: dict[str, Any] = {
            "bounds": [[float(a), float(b)] for a, b in zip(low, high, strict=True)],
            "cost": float(answer.cost) if answer.success else None,
            "values": [float(v) for v in values],
        }
        off = np.abs(values - np.round(values))
        if not answer.success:
            row["kept"] = "failed"
            if answer.status == TIMED_OUT:
                complete = False
        elif best is not None and answer.cost >= best.cost:
            row["kept"] = "dearer"
        elif np.all(off <= whole_tol):
            row["kept"] = "whole"
            best = answer
        else:
            row["kept"] = "split"
            index = int(np.argmax(off))
            down, up = high.copy(), low.copy()
            down[index], up[index] = math.floor(values[index]), math.ceil(values[index])
            sides = [(low, down, answer), (up, high, answer)]
            # The nearer side is solved first: it is the last one pushed.
            if values[index] - down[index] < up[index] - values[index]:
                sides.reverse()
            open_branches.extend(sides)
        branches.append(row)
        watch.tell(len(branches), None, f"{row['kept']}: {row['values']}")
    return WholeSolution(best, relaxed, tuple(branches), complete)
