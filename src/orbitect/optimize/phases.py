r"""Several phases solved as one problem.

A flight is often several problems end to end: a chemical burn, a coast, an
electric spiral; a transfer in one model and an arrival in another; a stage
that is dropped. Each stretch is a *phase*, an ordinary
:class:`~orbitect.optimize.problem.Problem` with its own model, vehicle, cost
and limits. Phases are joined by *linkage conditions*: where and when one ends,
the next begins,

.. math::

    x^{(k+1)}(t_0^{(k+1)}) = L_k\big(x^{(k)}(t_f^{(k)})\big), \qquad
    t_0^{(k+1)} = t_f^{(k)} .

:math:`L_k` is the identity when the two phases share a state, and any map when
they do not: dropping a tank lowers the mass, a change of model may add or
remove states. The solver chooses every phase at once, with the junctions as
unknowns, and minimizes the sum of the phases' costs.

What the theory says at a junction, and the report checks: the costate carries
across through the linkage, :math:`\lambda^- = (\partial L / \partial x)^T
\lambda^+` (unchanged for a plain continuation), and when the time of the
junction is free the Hamiltonian is the same on both sides. A condition imposed
at a junction, such as passing a point, is an ordinary terminal constraint of
the earlier phase, and it makes the costate jump there by its multiplier times
its gradient.

Pitfalls. Each phase needs its own starting guess, and the guesses should meet
at the junctions. A phase's ``tf_bounds`` limit its own duration, measured from
its own ``t0``. A phase that can shrink to nothing gives the solver a flat
direction, so bound its duration away from zero. A budget shared between phases
is a state carried through the linkages, the mass above all, limited at the end
of the last phase.

Reference: Betts, *Practical Methods for Optimal Control and Estimation Using
Nonlinear Programming*, 2nd ed. (2010), section 4.7; Bryson and Ho, *Applied
Optimal Control* (1975), section 3.7.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.collocation import (
    _SUCCESS,
    TIMED_OUT,
    Guess,
    Scaling,
    Solution,
    SolverError,
    _solve_program,
    _transcribe,
    auto_scaling,
)
from orbitect.optimize.problem import Problem
from orbitect.optimize.refine import inspect_intervals, refine_mesh, switch_intervals
from orbitect.optimize.symbolic import split

__all__ = ["Link", "PhasedSolution", "Phases", "solve_phases", "solve_phases_on_mesh"]


@dataclass(frozen=True)
class Link:
    """How one phase's final state becomes the next phase's initial state.

    Parameters
    ----------
    name : str
        Plain-language label, for reports.
    function : callable, optional
        Maps the earlier phase's final state to the later phase's initial
        state, written on scalar components with arithmetic only. It returns
        one entry per state component of the later phase; an entry of None
        leaves that component to the later problem: free within its start
        bounds if it has them, and otherwise fixed at its ``x0``. Left out, the
        state carries over unchanged, which needs equal state sizes.
    """

    name: str = "Continuity"
    function: Callable[[Sequence[Any]], Sequence[Any]] | None = None


@dataclass(frozen=True)
class Phases:
    """Several problems flown one after another and solved together.

    Parameters
    ----------
    problems : sequence of Problem
        The phases, in order. The first starts as its own problem says. Each
        later one starts where and when the one before it ends; its ``x0`` and
        ``t0`` then only place its guess and its duration limits.
    links : sequence of Link, optional
        One per junction. By default every state carries over unchanged.
    names : sequence of str, optional
        A label per phase, for reports. By default "Phase 1", "Phase 2", ...
    total_time : tuple of float, optional
        Lowest and highest allowed time from the start of the first phase to
        the end of the last, nondimensional. Equal values fix it.
    weights : sequence of float, optional
        What each phase's cost counts for in the sum that is minimized; one by
        default. With a fuel cost and a mass, a phase's cost is its propellant
        times its exhaust velocity, so weights of one over each phase's exhaust
        velocity make the sum the propellant of the whole flight, whatever the
        engines.
    """

    problems: tuple[Problem, ...]
    links: tuple[Link, ...] = ()
    names: tuple[str, ...] = ()
    total_time: tuple[float, float] | None = None
    weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        problems = tuple(self.problems)
        if len(problems) < 1:
            raise ValueError("at least one phase is needed")
        links = tuple(self.links) or tuple(Link() for _ in problems[1:])
        names = tuple(self.names) or tuple(f"Phase {k + 1}" for k in range(len(problems)))
        if len(links) != len(problems) - 1:
            raise ValueError(f"{len(problems)} phases need {len(problems) - 1} links")
        if len(names) != len(problems) or len(set(names)) != len(names):
            raise ValueError("each phase needs a name of its own")
        for k, link in enumerate(links):
            before, after = problems[k].model.state_dim, problems[k + 1].model.state_dim
            if link.function is None and before != after:
                raise ValueError(
                    f"phases {k + 1} and {k + 2} have {before} and {after} state components: "
                    "give the link a function"
                )
            if problems[k + 1].departure_window is not None:
                raise ValueError("only the first phase can have a departure window")
        if self.total_time is not None:
            low, high = (float(v) for v in self.total_time)
            if not 0.0 < low <= high:
                raise ValueError(f"total_time must satisfy 0 < low <= high, got {(low, high)}")
            object.__setattr__(self, "total_time", (low, high))
        weights = tuple(float(w) for w in self.weights) or (1.0,) * len(problems)
        if len(weights) != len(problems) or not all(w > 0.0 and np.isfinite(w) for w in weights):
            raise ValueError("weights must be one positive number per phase")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "problems", problems)
        object.__setattr__(self, "links", links)
        object.__setattr__(self, "names", names)

    def carried(self, junction: int, x: ArrayLike) -> list[float | None]:
        """Apply a junction's link to a final state; None where it leaves a component free."""
        function = self.links[junction].function
        state = [float(v) for v in np.asarray(x, dtype=np.float64)]
        if function is None:
            return list(state)
        return [None if value is None else float(value) for value in function(state)]


@dataclass(frozen=True)
class PhasedSolution:
    """Result of a solve over several phases.

    Attributes
    ----------
    phases : Phases
        What was solved.
    solutions : tuple of Solution
        One per phase, each an ordinary solution with its own costates and
        multipliers, so every tool that takes a solution takes these.
    success : bool
        True if IPOPT converged on the joined problem.
    status : str
        IPOPT's return status.
    iterations : int
        IPOPT iterations used, for all phases together.
    link_multipliers : tuple of numpy.ndarray
        For each junction, the multipliers of its state linkage, one per state
        component of the later phase.
    total_time_multiplier : float
        Multiplier of the limit on the whole flight's time: positive on the
        longest allowed, negative on the shortest, zero without a limit.
    """

    phases: Phases
    solutions: tuple[Solution, ...]
    success: bool
    status: str
    iterations: int
    link_multipliers: tuple[NDArray[np.float64], ...] = ()
    total_time_multiplier: float = 0.0

    @property
    def cost(self) -> float:
        """Weighted sum of the phases' costs: what was minimized."""
        pairs = zip(self.phases.weights, self.solutions, strict=True)
        return float(sum(weight * solution.cost for weight, solution in pairs))

    @property
    def t(self) -> NDArray[np.float64]:
        """Node times of all phases end to end; a junction appears twice."""
        return np.concatenate([solution.t for solution in self.solutions])

    @property
    def duration_days(self) -> float:
        """Time from the start of the first phase to the end of the last, in days."""
        span = self.solutions[-1].t[-1] - self.solutions[0].t[0]
        return float(units.time_to_days(span, self.phases.problems[0].scales))

    def as_guess(self) -> tuple[Guess, ...]:
        """Return each phase's solution as a starting point for another solve."""
        return tuple(solution.as_guess() for solution in self.solutions)

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the whole flight and of each phase.

        Returns
        -------
        dict
            ``converged``, ``status``, ``iterations``, ``cost`` (the sum that
            was minimized, nondimensional), ``flight_days``, ``delta_v_ms``
            (summed over the phases), ``propellant_fraction`` (of the mass the
            first phase started with, when the last phase carries mass) and
            ``phases``: each phase's own summary with its ``name``. A phase's
            own ``propellant_fraction`` is of the mass that phase started
            with; when every phase carries mass, each also has
            ``flight_propellant_fraction``, its propellant as a share of the
            mass the first phase started with, and those add up to the
            flight's ``propellant_fraction``.
        """
        first, last = self.solutions[0], self.solutions[-1]
        summary: dict[str, Any] = {
            "converged": bool(self.success),
            "status": self.status,
            "iterations": int(self.iterations),
            "cost": self.cost,
            "flight_days": self.duration_days,
            "delta_v_ms": float(sum(solution.delta_v_ms for solution in self.solutions)),
        }
        start = getattr(first.problem.model, "mass_index", None)
        end = getattr(last.problem.model, "mass_index", None)
        if start is not None and end is not None:
            summary["propellant_fraction"] = float(1.0 - last.end_state[end] / first.x[0, start])
        summary["phases"] = [
            {"name": name, **solution.summary()}
            for name, solution in zip(self.phases.names, self.solutions, strict=True)
        ]
        indices = [getattr(s.problem.model, "mass_index", None) for s in self.solutions]
        if start is not None and all(index is not None for index in indices):
            # Each phase's own fraction is of the mass it started with, so
            # those do not add up; shares of the first mass do.
            initial = float(first.x[0, start])
            parts = zip(summary["phases"], self.solutions, indices, strict=True)
            for row, solution, index in parts:
                spent = float(solution.x[0, index] - solution.end_state[index])
                row["flight_propellant_fraction"] = spent / initial
        return summary

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per node of every phase, in order.

        Each is the phase's own row (see ``Solution.rows``) with ``phase``, the
        phase's name, and ``t_days`` counted from the start of the first phase.
        """
        scales = self.phases.problems[0].scales
        origin = self.solutions[0].t[0]
        rows = []
        for name, solution in zip(self.phases.names, self.solutions, strict=True):
            shift = float(units.time_to_days(solution.t[0] - origin, scales))
            for row in solution.rows():
                rows.append({"phase": name, **row, "t_days": row["t_days"] + shift})
        return rows


def _guesses(phases: Phases, guesses: Sequence[Guess]) -> list[Guess]:
    if len(guesses) != len(phases.problems):
        raise ValueError(f"{len(phases.problems)} phases need as many guesses")
    return list(guesses)


def solve_phases_on_mesh(
    phases: Phases,
    guesses: Sequence[Guess],
    meshes: Sequence[ArrayLike | int] | int = 30,
    *,
    method: str = "hermite_simpson",
    degree: int = 4,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
    warm_start: bool = False,
    scaling: Sequence[Scaling | None] | str | None = "auto",
) -> PhasedSolution:
    """Solve several linked phases by direct collocation on fixed meshes.

    Parameters
    ----------
    phases : Phases
        The phases and their links.
    guesses : sequence of Guess
        A starting point for each phase.
    meshes : sequence, or int
        A mesh for each phase (fractions from 0 to 1, or a number of evenly
        spaced intervals), or one number for all.
    method, degree, tol, max_iter, max_seconds, verbose, warm_start
        As for :func:`orbitect.optimize.collocation.solve_on_mesh`; the
        transcription is the same for every phase.
    scaling : sequence of Scaling, "auto" or None
        Typical sizes for each phase; ``"auto"`` reads them from each phase's
        bounds and guess.

    Returns
    -------
    PhasedSolution
        Check ``success`` before using it.
    """
    problems = phases.problems
    count = len(problems)
    starts = _guesses(phases, guesses)
    each_mesh = [meshes] * count if isinstance(meshes, int) else list(meshes)
    if len(each_mesh) != count:
        raise ValueError(f"{count} phases need as many meshes")
    if isinstance(scaling, str):
        if scaling != "auto":
            raise ValueError(f"scaling must be a sequence, 'auto' or None, got {scaling!r}")
        sizes: list[Scaling | None] = [
            auto_scaling(problem, guess) for problem, guess in zip(problems, starts, strict=True)
        ]
    else:
        sizes = [None] * count if scaling is None else list(scaling)
    if max_seconds is not None and not max_seconds > 0.0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")

    parts = [
        _transcribe(problem, guess, mesh, method=method, degree=degree, scaling=size, linked=k > 0)
        for k, (problem, guess, mesh, size) in enumerate(
            zip(problems, starts, each_mesh, sizes, strict=True)
        )
    ]
    w = ca.vertcat(*(part.w for part in parts))
    offsets = np.concatenate([[0], np.cumsum([part.w.numel() for part in parts])])
    row_offsets = np.concatenate([[0], np.cumsum([part.rows.size for part in parts])])

    # --- Linkage rows -----------------------------------------------------------
    # Per junction: the later start less what the link carries over, then the
    # later start time less the earlier end time. A component the link leaves
    # alone is held to the later problem's own start instead.
    links, link_lower, link_upper = [], [], []
    for k in range(count - 1):
        later = problems[k + 1]
        n = later.model.state_dim
        before = ca.SX.sym("x", problems[k].model.state_dim)
        function = phases.links[k].function
        mapped = split(before) if function is None else list(function(split(before)))
        if len(mapped) != n:
            raise ValueError(
                f"the link after phase {k + 1} returned {len(mapped)} components, expected {n}"
            )
        target = ca.vertcat(*(ca.SX(0.0) if value is None else value for value in mapped))
        carry = ca.Function("link", [before], [target])
        low, high = np.zeros(n), np.zeros(n)
        free = later.start_free
        for i, value in enumerate(mapped):
            if value is not None:
                continue
            if free[i] and later.start_lower is not None and later.start_upper is not None:
                low[i], high[i] = later.start_lower[i], later.start_upper[i]
            else:
                low[i] = high[i] = later.x0[i]
        links.append(parts[k + 1].start - carry(parts[k].end))
        links.append(parts[k + 1].start_time - parts[k].start_time - parts[k].duration)
        link_lower += [low, [0.0]]
        link_upper += [high, [0.0]]
    if phases.total_time is not None:
        links.append(sum((part.duration for part in parts), ca.MX(0.0)))
        link_lower.append([phases.total_time[0]])
        link_upper.append([phases.total_time[1]])
    link_rows = ca.vertcat(*links) if links else ca.MX(0, 1)
    constraints = ca.vertcat(*(part.constraints for part in parts), link_rows)
    lbg = np.concatenate([*(lo for part in parts for lo in part.rows.lower), *link_lower])
    ubg = np.concatenate([*(hi for part in parts for hi in part.rows.upper), *link_upper])
    row_sizes = [size is None or size.rows for size in sizes]
    values, lam_w, lam_g, status, iterations = _solve_program(
        w,
        sum(
            (w * part.objective for w, part in zip(phases.weights, parts, strict=True)),
            ca.MX(0.0),
        ),
        constraints,
        (
            np.concatenate([part.lower for part in parts]),
            np.concatenate([part.upper for part in parts]),
            lbg,
            ubg,
        ),
        np.concatenate([part.initial for part in parts]),
        np.concatenate([part.sizes for part in parts]),
        scale_rows=all(row_sizes),
        expand=all(part.expand for part in parts),
        tol=tol,
        max_iter=max_iter,
        max_seconds=max_seconds,
        verbose=verbose,
        warm_start=warm_start,
    )

    # --- What each linkage pulls on ---------------------------------------------
    # The gradient of the linkage part of the Lagrangian with respect to every
    # unknown: at a phase's first node it is the pull on its start, at its last
    # node the pull on its end, and at its duration the worth of ending later.
    link_duals = lam_g[int(row_offsets[-1]) :]
    try:
        if links:
            weights = ca.MX.sym("weights", link_rows.numel())
            pull = ca.Function("pull", [w, weights], [ca.jtimes(link_rows, w, weights, True)])
            pulled = np.array(pull(values, link_duals)).ravel()
        else:
            pulled = np.zeros(values.size)
        solutions = []
        for k, part in enumerate(parts):
            n = problems[k].model.state_dim
            own = slice(int(offsets[k]), int(offsets[k + 1]))
            # The solver's multipliers are of the weighted sum. Divided by the
            # phase's weight they are of the phase's own cost, which is what
            # the phase's costates and report are stated in.
            weight = phases.weights[k]
            local = pulled[own] / weight
            last = n * (part.nodes - 1)
            solutions.append(
                part.finish(
                    values[own],
                    lam_w[own] / weight,
                    lam_g[int(row_offsets[k]) : int(row_offsets[k + 1])] / weight,
                    status,
                    iterations,
                    start_pull=local[:n] if k > 0 else None,
                    end_pull=local[last : last + n] if k < count - 1 else None,
                    time_pull=float(local[part.time_index]),
                )
            )
    except RuntimeError as error:
        raise SolverError(str(error)) from error
    multipliers = []
    position = 0
    for k in range(count - 1):
        n = problems[k + 1].model.state_dim
        multipliers.append(link_duals[position : position + n].copy())
        position += n + 1
    return PhasedSolution(
        phases=phases,
        solutions=tuple(solutions),
        success=status in _SUCCESS and all(np.isfinite(s.cost) for s in solutions),
        status=status,
        iterations=iterations,
        link_multipliers=tuple(multipliers),
        total_time_multiplier=float(link_duals[-1]) if phases.total_time is not None else 0.0,
    )


def solve_phases(
    phases: Phases,
    guesses: Sequence[Guess],
    meshes: Sequence[ArrayLike | int] | int = 30,
    *,
    method: str = "hermite_simpson",
    degree: int = 4,
    mesh_tol: float = 1e-9,
    switch_resolution: float = 1e-3,
    max_refinements: int = 10,
    max_intervals: int = 5000,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    verbose: bool = False,
    scaling: Sequence[Scaling | None] | str | None = "auto",
) -> PhasedSolution:
    """Solve several linked phases, refining each phase's mesh until it is accurate.

    The phases are solved together on their meshes; then every phase's
    intervals are flown through the propagator, as for one problem (see
    :func:`orbitect.optimize.refine.solve`), and those that are inaccurate,
    cut into a path constraint or hold a thrust switch are divided. That
    repeats, each solve warm-started from the last, until no mesh changes.

    Parameters
    ----------
    phases : Phases
        The phases and their links.
    guesses : sequence of Guess
        A starting point for each phase.
    meshes : sequence, or int
        Starting mesh for each phase, or one number of intervals for all.
    method, degree, tol, max_iter, verbose, scaling
        As for :func:`solve_phases_on_mesh`.
    mesh_tol, switch_resolution, max_refinements, max_intervals
        As for :func:`orbitect.optimize.refine.solve`; ``max_intervals`` limits
        each phase.
    max_seconds : float, optional
        Wall-clock limit on the whole solve. When it runs out the latest
        answer is returned with ``success`` False and the status
        ``"Maximum_WallTime_Exceeded"``.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after every
        pass: passes done, passes allowed and the largest interval error.

    Returns
    -------
    PhasedSolution
        The last solution. If a solve fails it is returned at once with
        ``success`` False.
    """
    watch = Watch(max_seconds, progress)
    count = len(phases.problems)
    current: list[Guess] = _guesses(phases, guesses)
    each_mesh: list[ArrayLike | int] = (
        [meshes] * count if isinstance(meshes, int) else list(meshes)
    )
    if isinstance(scaling, str) and scaling == "auto":
        scaling = [auto_scaling(p, g) for p, g in zip(phases.problems, current, strict=True)]

    order = {"radau": 2 * degree, "birkhoff": 2 * degree + 1}.get(method, 5)
    solution: PhasedSolution | None = None
    for used in range(max_refinements + 1):
        if watch.expired and solution is not None:
            return replace(solution, success=False, status=TIMED_OUT)
        solution = solve_phases_on_mesh(
            phases,
            current,
            each_mesh,
            method=method,
            degree=degree,
            tol=tol,
            max_iter=max_iter,
            max_seconds=watch.remaining,
            verbose=verbose,
            warm_start=used > 0,
            scaling=scaling,
        )
        if not solution.success:
            return solution
        refined, changed, worst = [], False, 0.0
        for phase in solution.solutions:
            errors, violations = inspect_intervals(phase)
            worst = max(worst, float(errors.max()))
            finer = refine_mesh(
                phase.mesh,
                errors,
                mesh_tol,
                violations=violations,
                switches=switch_intervals(phase),
                switch_resolution=switch_resolution,
                order=order,
            )
            grew = finer.size != phase.mesh.size and finer.size - 1 <= max_intervals
            refined.append(finer if grew else phase.mesh)
            changed = changed or grew
        watch.tell(used + 1, max_refinements + 1, f"largest interval error {worst:.1e}")
        if not changed or used == max_refinements:
            return solution
        current, each_mesh = list(solution.as_guess()), list(refined)
    assert solution is not None
    return solution
