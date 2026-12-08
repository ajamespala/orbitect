r"""Integrated residuals: the dynamics held on average over each interval.

Collocation asks the dynamics to hold exactly at chosen points and says
nothing in between. An integrated-residual transcription asks instead that
the error of the dynamics, integrated over each mesh interval, be small:

.. math::

    \frac{1}{h_k} \int_{t_k}^{t_{k+1}}
        \left\lVert \dot{\tilde x}(t) - f\big(t, \tilde x(t), \tilde u(t)\big) \right\rVert^2 dt
    \;\le\; \varepsilon^2 \qquad \text{for every interval } k,

with :math:`\tilde x` a polynomial on each interval, continuous across them,
:math:`\tilde u` linear between mesh points, and the integral taken by a
Gauss rule with more points than the polynomial has freedoms. The cost is
minimized subject to that. Because nothing is tied to fixed points, the
interval boundaries can be unknowns too: the mesh moves to where the
solution needs it, a switch of the thrust for one.

Reference: Y. Nie and E. C. Kerrigan, "Solving dynamic optimization problems
to a specified accuracy: an alternating approach using integrated
residuals", *IEEE Transactions on Automatic Control* 68 (2023), 548-555.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from orbitect.optimize.collocation import (
    _SUCCESS,
    TIMED_OUT,
    Guess,
    Solution,
    _constraint_function,
    _controls,
    _row,
    _solve_program,
    lobatto_points,
)
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.symbolic import dynamics_function

__all__ = ["ResidualSolution", "solve_residuals"]

FLOOR = "Not_Solved (the mesh cannot follow the dynamics this closely)"
"""Status of a mesh too coarse for the residual asked of it."""


@dataclass(frozen=True)
class ResidualSolution:
    """An answer by integrated residuals, with how well the dynamics hold.

    Attributes
    ----------
    solution : Solution
        The trajectory at the mesh points, with the control linear between
        them: what every report and plot takes. Nondimensional, in the
        problem's frame.
    residual : numpy.ndarray
        Root-mean-square error of the dynamics on each interval,
        nondimensional state rate, shape (intervals,).
    tolerance : float
        The largest residual the solve allowed.
    mesh : numpy.ndarray
        Interval boundaries as fractions of the flight, shape (intervals + 1,).
    free_mesh : bool
        Whether the boundaries were unknowns of the solve.
    """

    solution: Solution
    residual: NDArray[np.float64]
    tolerance: float
    mesh: NDArray[np.float64]
    free_mesh: bool
    weight: float
    rounds: int

    @property
    def success(self) -> bool:
        """True if the solve converged; the residuals are then within the tolerance."""
        return bool(self.solution.success)

    def summary(self) -> dict[str, Any]:
        """Headline numbers: the solution's own, then the residual and the mesh."""
        widths = np.diff(self.mesh)
        return self.solution.summary() | {
            "method": "integrated residuals",
            "intervals": int(widths.size),
            "residual_tolerance": self.tolerance,
            "largest_residual": float(self.residual.max()),
            "free_mesh": self.free_mesh,
            "narrowest_interval": float(widths.min()),
            "widest_interval": float(widths.max()),
        }


def _basis(degree: int, at: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    """Lagrange polynomials through the Lobatto points of [0, 1], and their slopes, at ``at``."""
    nodes = 0.5 * (lobatto_points(degree)[0] + 1.0)
    powers = np.arange(degree + 1)
    coefficients = np.linalg.inv(nodes[:, None] ** powers)  # column i: polynomial i
    values = (at[:, None] ** powers) @ coefficients
    slopes = (powers * at[:, None] ** np.maximum(powers - 1, 0)) @ coefficients
    return nodes, values, slopes


def _solve_on(
    problem: Problem,
    guess: Guess,
    intervals: int,
    *,
    degree: int = 3,
    residual: float = 1e-4,
    free_mesh: bool = True,
    narrowest: float = 0.1,
    weight0: float = 100.0,
    max_rounds: int = 12,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
) -> ResidualSolution:
    """Solve on one mesh; see :func:`solve_residuals`."""
    model = problem.model
    n, m, N = int(model.state_dim), int(model.control_dim), int(intervals)
    count = degree + 2  # Gauss points: more than the polynomial has freedoms
    gauss, weights = np.polynomial.legendre.leggauss(count)
    gauss, weights = 0.5 * (gauss + 1.0), 0.5 * weights
    nodes, values, slopes = _basis(degree, gauss)

    T = ca.MX.sym("T")
    X = ca.MX.sym("X", n, N * degree + 1)
    controls = _controls(problem, N)
    U, paid = controls.U, controls.effort
    if free_mesh:
        W = ca.MX.sym("W", 1, N)
        width_unknowns = [ca.vec(W)]
    else:
        W = ca.MX(_row(np.full(N, 1.0 / N)))
        width_unknowns = []
    h = W * T  # interval lengths, 1 x N
    starts = ca.horzcat(0.0, ca.cumsum(h, 1)[:, :-1])  # interval start times

    f = dynamics_function(model)
    measure = []
    off = []  # the error of the rate at every Gauss point, interval by interval
    for k in range(N):
        local = X[:, k * degree : k * degree + degree + 1]
        state = ca.mtimes(local, ca.DM(values.T))  # n x count
        slope = ca.mtimes(local, ca.DM(slopes.T))  # d/d(sigma)
        blend = ca.DM(_row(gauss))
        control = ca.mtimes(U[:, k], 1.0 - blend) + ca.mtimes(U[:, k + 1], blend)
        times = starts[:, k] + blend * h[:, k]
        if f.n_in() == 3:
            rate = f.map(count)(times, state, control)
        else:
            assert paid is not None
            if controls.effort_of is not None:
                paying = controls.effort_of(control)
            else:
                paying = paid[:, k] * (1.0 - blend) + paid[:, k + 1] * blend
            rate = f.map(count)(times, state, control, paying)
        error = slope - h[:, k] * rate
        squared = ca.mtimes(ca.sum1(error * error), ca.DM(weights))
        # Mean square error of the rate over the interval. Its integral over
        # the interval is this times the interval's length.
        measure.append(squared / (h[:, k] * h[:, k]))
        off.append(ca.vec(error) / h[:, k])
    measures = ca.vertcat(*measure)
    integrated = ca.mtimes(h, measures)  # the squared residual integrated over the flight

    # --- Cost: the same rules as a Hermite-Simpson mesh, the control being linear.
    fuel_cost = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
    if fuel_cost:
        assert paid is not None
        J = ca.sum2(h * 0.5 * (paid[:, :-1] + paid[:, 1:]))
    elif problem.cost is Cost.CONTROL_ENERGY:
        middle = 0.5 * (U[:, :-1] + U[:, 1:])
        energy = 0.5 * ca.sum1(U * U)
        J = ca.sum2(h / 6.0 * (energy[:, :-1] + 2.0 * ca.sum1(middle * middle) + energy[:, 1:]))
    else:
        J = T
    X_end = X[:, -1]
    tiebreak = problem.time_tiebreak if fuel_cost else 0.0
    if problem.cost is Cost.END:
        assert problem.end_cost is not None
        J = _constraint_function(Constraint("end cost", problem.end_cost.function), n)(X_end)
        tiebreak = problem.end_cost.time_price
    objective = J + tiebreak * T

    # --- Rows -------------------------------------------------------------------
    parts: list[ca.MX] = []
    lower: list[NDArray[np.float64]] = []
    upper: list[NDArray[np.float64]] = []

    def add(expression: ca.MX, low: Any, high: Any) -> None:
        size = expression.numel()
        parts.append(ca.vec(expression))
        lower.append(np.broadcast_to(np.asarray(low, dtype=float), (size,)).copy())
        upper.append(np.broadcast_to(np.asarray(high, dtype=float), (size,)).copy())

    if free_mesh:
        add(ca.sum2(W), 1.0, 1.0)
    for expression, low, high in controls.rows.values():
        add(expression, low, high)
    for constraint in problem.path:
        fn = _constraint_function(constraint, n)
        add(fn.map(N * degree + 1)(X), constraint.lower, constraint.upper)
    for constraint in problem.terminal:
        add(_constraint_function(constraint, n)(X_end), constraint.lower, constraint.upper)
    constraints = ca.vertcat(*parts) if parts else ca.MX(0, 1)

    # --- Unknowns, their bounds and the start ------------------------------------
    x_low = np.full((n, N * degree + 1), -np.inf)
    x_high = np.full((n, N * degree + 1), np.inf)
    x_low[:, 0] = x_high[:, 0] = problem.x0
    if problem.xf is not None:
        fixed = np.isfinite(problem.xf)
        x_low[fixed, -1] = x_high[fixed, -1] = problem.xf[fixed]
    w = ca.vertcat(T, ca.vec(X), *controls.variables, *width_unknowns)
    low = [np.array([problem.tf_bounds[0]]), x_low.T.ravel(), *controls.lower]
    high = [np.array([problem.tf_bounds[1]]), x_high.T.ravel(), *controls.upper]
    if free_mesh:
        low.append(np.full(N, narrowest / N))
        high.append(np.ones(N))

    span = float(guess.t[-1] - guess.t[0])
    flight = float(np.clip(span, *problem.tf_bounds))
    mesh = np.linspace(0.0, 1.0, N + 1)
    fractions = (mesh[:-1, None] + nodes[None, :-1] / N).ravel()
    fractions = np.append(fractions, 1.0)
    at = guess.t[0] + fractions * span
    x_start = np.column_stack([np.interp(at, guess.t, guess.x[:, i]) for i in range(n)])
    x_start[0] = problem.x0
    at_mesh = guess.t[0] + mesh * span
    u_start = np.column_stack([np.interp(at_mesh, guess.t, guess.u[:, i]) for i in range(m)])
    initial = [np.array([flight]), x_start.ravel(), *controls.initial(u_start)]
    if free_mesh:
        initial.append(np.full(N, 1.0 / N))
    start = np.concatenate(initial)

    bounds = (
        np.concatenate(low),
        np.concatenate(high),
        np.concatenate(lower) if lower else np.zeros(0),
        np.concatenate(upper) if upper else np.zeros(0),
    )
    # The boundaries start where the uniform mesh puts them and are held
    # there until the trajectory has settled; see below.
    held_low, held_high = bounds[0].copy(), bounds[1].copy()
    if free_mesh:
        held_low[-N:] = held_high[-N:] = 1.0 / N
    measured_at = ca.Function("measured_at", [w], [objective, measures])
    started = time.monotonic()

    def left() -> float | None:
        return None if max_seconds is None else max_seconds - (time.monotonic() - started)

    def largest(at: NDArray[np.float64]) -> float:
        return float(np.sqrt(np.max(np.array(measured_at(at)[1]))))

    values_, iterations, weight = start, 0, float(weight0)
    status, rounds, before, moved = "Not_Solved", 0, np.inf, False
    # --- First, at a price -------------------------------------------------------
    # The cost plus the integrated squared residual at a price is a smooth
    # problem from any start. Each round raises the price from the answer of
    # the last, until the residual is within ten times its limit or stops
    # falling. A price alone cannot finish the job: it multiplies the
    # gradient's rounding too, and the cost is lost under it.
    while True:
        remaining = left()
        if remaining is not None and remaining <= 0.0:
            status = TIMED_OUT
            break
        values_, _, _, status, used = _solve_program(
            w,
            objective + weight * integrated,
            constraints,
            (held_low, held_high, bounds[2], bounds[3]),
            values_,
            np.ones(start.size),
            expand=True,
            tol=tol * max(1.0, weight / weight0),
            max_iter=max_iter,
            max_seconds=remaining,
            verbose=verbose,
            warm_start=rounds > 0,
        )
        iterations += used
        rounds += 1
        worst = largest(values_)
        if verbose:
            print(f"round {rounds}: price {weight:.3g}, largest residual {worst:.3g}, {status}")
        if status not in _SUCCESS:
            break
        if worst <= 10.0 * residual or worst > 0.5 * before or rounds >= max_rounds:
            break
        before = worst
        # The residual falls about in proportion as the price rises.
        weight *= float(np.clip(0.2 * worst / residual, 4.0, 100.0))
    # --- Then, within the limit ----------------------------------------------------
    # From there the limit is a constraint and the cost alone is minimized.
    # The error of the rate at each Gauss point becomes an unknown of its
    # own, in units of the limit: the dynamics hold up to it, and its
    # weighted mean square on each interval is at most one. The rows are then
    # as well behaved as collocation's, the limit is a plain convex bound,
    # and nothing swamps the cost.
    S = ca.MX.sym("S", n * count, N)
    errors = ca.horzcat(*off)
    apart = np.repeat(weights, n)  # each Gauss point's weight, for each state
    limited = ca.vertcat(
        ca.vec(errors - residual * S),
        ca.mtimes(ca.DM(_row(apart)), S * S).T,
        constraints,
    )
    limits = (
        np.concatenate([np.zeros(n * count * N), np.full(N, -np.inf), bounds[2]]),
        np.concatenate([np.zeros(n * count * N), np.ones(N), bounds[3]]),
    )
    both = ca.vertcat(w, ca.vec(S))
    errors_at = ca.Function("errors_at", [w], [errors])
    free_box = np.full(n * count * N, np.inf)
    for free in (False, True) if free_mesh else (False,):
        remaining = left()
        if status not in _SUCCESS:
            break
        if remaining is not None and remaining <= 0.0:
            status = TIMED_OUT
            break
        box = (bounds[0], bounds[1]) if free else (held_low, held_high)
        begin = np.concatenate([values_, np.array(errors_at(values_)).T.ravel() / residual])
        trial, _, _, outcome, used = _solve_program(
            both,
            objective,
            limited,
            (
                np.concatenate([box[0], -free_box]),
                np.concatenate([box[1], free_box]),
                *limits,
            ),
            begin,
            np.ones(begin.size),
            expand=True,
            tol=tol,
            max_iter=max_iter,
            max_seconds=remaining,
            verbose=verbose,
            warm_start=True,
        )
        iterations += used
        rounds += 1
        if verbose:
            print(f"within the limit, mesh {'free' if free else 'held'}: {outcome}")
        if outcome in _SUCCESS:
            values_, moved = trial[: start.size], free
        elif not free:
            # The limit cannot be met on this mesh, or the solve broke down
            # trying: either way a finer mesh is the next thing to try.
            status = outcome if outcome == TIMED_OUT else FLOOR
        # A free mesh that did not converge leaves the uniform mesh's answer.
    flight = float(values_[0])
    states = values_[1 : 1 + n * (N * degree + 1)].reshape(N * degree + 1, n)
    first_tail = 1 + n * (N * degree + 1)
    control_count = sum(int(variable.numel()) for variable in controls.variables)
    control_values = values_[first_tail : first_tail + control_count]
    widths = values_[first_tail + control_count :] if free_mesh else np.full(N, 1.0 / N)
    found = np.concatenate([[0.0], np.cumsum(widths)])
    found[-1] = 1.0
    cost, measured = measured_at(values_)
    paid_values = None
    if getattr(model, "effort", None) is not None and controls.paid is not None:
        paid_values = controls.paid(control_values)
    solution = Solution(
        problem=problem,
        t=found * flight,
        x=states[::degree].copy(),
        u=controls.decode(control_values),
        cost=float(cost),
        success=status in _SUCCESS,
        status=status,
        iterations=iterations,
        paid=paid_values,
    )
    rms = np.sqrt(np.maximum(np.array(measured).ravel(), 0.0))
    return ResidualSolution(solution, rms, residual, found, moved, weight, rounds)


def solve_residuals(
    problem: Problem,
    guess: Guess,
    intervals: int = 20,
    *,
    degree: int = 3,
    residual: float = 1e-4,
    free_mesh: bool = True,
    narrowest: float = 0.1,
    refinements: int = 3,
    weight0: float = 100.0,
    max_rounds: int = 12,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
) -> ResidualSolution:
    """Solve a problem with the dynamics held by integrated residuals.

    Parameters
    ----------
    problem : Problem
        A problem with continuous thrust and a marked start.
    guess : Guess
        Starting trajectory and flight time.
    intervals : int
        Mesh intervals.
    degree : int
        Degree of the state polynomial on each interval, at least 2.
    residual : float
        Largest root-mean-square error of the dynamics allowed on any
        interval, nondimensional state rate. The state can drift from a
        flown trajectory by about this times the flight time, more where
        the dynamics are unstable.
    free_mesh : bool
        Make the interval boundaries unknowns. Each interval stays at least
        ``narrowest`` times the uniform width.
    narrowest : float
        See ``free_mesh``; between 0 and 1.
    tol, max_iter, max_seconds, verbose
        As for :func:`orbitect.optimize.collocation.solve_on_mesh`.

    Returns
    -------
    ResidualSolution
        Check ``success``. Costates are not recovered: ``solution.duals`` is
        None, so the Pontryagin report does not run on it.
    """
    model = problem.model
    if getattr(model, "impulsive", False):
        raise ValueError("integrated residuals need continuous thrust, not instant burns")
    if getattr(model, "effort", None) in ("energy", "pulsed"):
        raise ValueError("an engine at constant power is not supported by integrated residuals")
    if problem.departure_window is not None or problem.start_lower is not None:
        raise ValueError("integrated residuals need a marked start with nothing left to choose")
    if problem.whole:
        raise ValueError("whole-number unknowns are not supported by integrated residuals")
    if intervals < 1 or degree < 2:
        raise ValueError("need at least one interval and a degree of at least 2")
    if not residual > 0.0 or not 0.0 < narrowest <= 1.0:
        raise ValueError("need residual > 0 and 0 < narrowest <= 1")
    started = time.monotonic()
    count, start = int(intervals), guess
    while True:
        left = None if max_seconds is None else max_seconds - (time.monotonic() - started)
        answer = _solve_on(
            problem,
            start,
            count,
            degree=degree,
            residual=residual,
            free_mesh=free_mesh,
            narrowest=narrowest,
            weight0=weight0,
            max_rounds=max_rounds,
            tol=tol,
            max_iter=max_iter,
            max_seconds=left,
            verbose=verbose,
        )
        refined = count // int(intervals)
        if answer.solution.status != FLOOR or refined >= 2**refinements:
            return answer
        # The residual is the error estimate: where it will not come down,
        # halve every interval and start from the answer so far.
        count *= 2
        start = answer.solution.as_guess()
