r"""Hermite-Simpson direct collocation, solved with IPOPT through CasADi.

Time is cut into intervals by a mesh :math:`0 = \tau_0 < \dots < \tau_N = 1` of
fractions of the flight time. The unknowns are the state and control at every
node and the final time. On each interval of length :math:`h` the state is a cubic
that must obey the dynamics at the midpoint:

.. math::

    x_c = \tfrac12 (x_k + x_{k+1}) + \tfrac{h}{8} (f_k - f_{k+1}), \qquad
    x_{k+1} - x_k - \tfrac{h}{6} (f_k + 4 f_c + f_{k+1}) = 0 .

This is Simpson's rule applied to :math:`\dot x`, with local error
:math:`O(h^5)`. All intervals are solved together as one sparse nonlinear program.
CasADi differentiates it exactly and IPOPT, an interior-point method, solves it.

The control is piecewise linear between nodes. Its bounds therefore hold at every
instant, not just at the nodes, and :meth:`Solution.control` is exactly the control
the solver optimized, so it can be flown through the propagator as a check.

The per-axis L1 cost :math:`\int \sum |u_i|\,dt` is not differentiable at zero. It
is posed in the standard smooth form: :math:`u = p - n` with :math:`p, n \ge 0`,
minimizing :math:`\int \sum (p_i + n_i)\,dt`.

A converged solve is a local optimum of the discretized problem. Whether it can be
flown is a separate question, answered by :mod:`orbitect.verify.feasibility`.

Reference: M. Kelly, "An Introduction to Trajectory Optimization: How to Do Your
Own Direct Collocation", SIAM Review 59(4), 2017.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.symbolic import dynamics_function, split

__all__ = ["Guess", "Solution", "SolverError", "solve_on_mesh", "uniform_mesh"]

# 5-point Gauss-Legendre rule on [0, 1], for integrals along one mesh interval.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)
_GL_NODES = 0.5 * (_GL_NODES + 1.0)
_GL_WEIGHTS = 0.5 * _GL_WEIGHTS

_SUCCESS = ("Solve_Succeeded", "Solved_To_Acceptable_Level")


class SolverError(RuntimeError):
    """The nonlinear program could not be set up or evaluated."""


@dataclass(frozen=True)
class Guess:
    """A starting point for the solver: states and controls on any time grid.

    Attributes
    ----------
    t : numpy.ndarray
        Increasing times, shape (k,), nondimensional. The last is the guessed
        final time.
    x : numpy.ndarray
        States at those times, shape (k, n).
    u : numpy.ndarray
        Controls at those times, shape (k, m).
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]

    def __post_init__(self) -> None:
        t = np.array(self.t, dtype=np.float64)
        x = np.array(self.x, dtype=np.float64)
        u = np.array(self.u, dtype=np.float64)
        if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0.0):
            raise ValueError("t must be one-dimensional and strictly increasing")
        if x.ndim != 2 or u.ndim != 2 or x.shape[0] != t.size or u.shape[0] != t.size:
            raise ValueError("x and u must have one row per time")
        for name, arr in (("t", t), ("x", x), ("u", u)):
            object.__setattr__(self, name, arr)


@dataclass(frozen=True)
class Solution:
    """Result of a collocation solve, in the problem's nondimensional units.

    Attributes
    ----------
    problem : Problem
        The problem that was solved.
    t : numpy.ndarray
        Node times, shape (N + 1,).
    x : numpy.ndarray
        States at the nodes, shape (N + 1, n).
    u : numpy.ndarray
        Controls at the nodes, shape (N + 1, m). The control is linear in between.
    cost : float
        Value of the problem's cost.
    success : bool
        True if IPOPT converged to a local optimum of the discretized problem. It
        does not say the trajectory can be flown; see
        :func:`orbitect.verify.feasibility.feasibility_report`.
    status : str
        IPOPT's return status.
    iterations : int
        IPOPT iterations used.
    """

    problem: Problem
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    cost: float
    success: bool
    status: str
    iterations: int

    @property
    def tf(self) -> float:
        """Final time, nondimensional."""
        return float(self.t[-1])

    @property
    def mesh(self) -> NDArray[np.float64]:
        """Node times as fractions of the flight time, from 0 to 1."""
        return np.asarray((self.t - self.t[0]) / (self.t[-1] - self.t[0]))

    def control(self, t: ArrayLike) -> NDArray[np.float64]:
        """Control at times ``t``: linear between nodes, held at the ends.

        Parameters
        ----------
        t : array_like, shape (...)
            Nondimensional times.

        Returns
        -------
        numpy.ndarray, shape (..., m)
        """
        times = np.asarray(t, dtype=np.float64)
        columns = [np.interp(times, self.t, self.u[:, j]) for j in range(self.u.shape[1])]
        return np.stack(columns, axis=-1)

    def as_guess(self) -> Guess:
        """Return this solution as a starting point for another solve, such as on a finer mesh."""
        return Guess(self.t, self.x, self.u)

    @property
    def control_l1(self) -> float:
        r"""Per-axis control effort :math:`\int \sum_i |u_i|\,dt`, nondimensional velocity."""
        a, b = np.abs(self.u[:-1]), np.abs(self.u[1:])
        same_sign = self.u[:-1] * self.u[1:] >= 0.0
        # A linear segment that crosses zero is two triangles, not a trapezoid.
        crossing = (a * a + b * b) / np.where(same_sign, 1.0, a + b)
        per_axis = np.where(same_sign, a + b, crossing)
        return float(0.5 * np.sum(np.diff(self.t)[:, None] * per_axis))

    @property
    def delta_v(self) -> float:
        r"""Delta-v :math:`\int |u|\,dt` (Euclidean norm), nondimensional velocity."""
        h = np.diff(self.t)
        a, d = self.u[:-1], self.u[1:] - self.u[:-1]
        # On an interval u = a + s d, so |u| is smooth except where u comes closest
        # to zero, at s = -(a.d)/(d.d). Splitting each interval there keeps the
        # quadrature accurate even when the control passes through zero.
        dd = np.sum(d * d, axis=1)
        closest = np.clip(-np.sum(a * d, axis=1) / np.where(dd > 0.0, dd, 1.0), 0.0, 1.0)
        total = 0.0
        for lo, hi in ((np.zeros_like(closest), closest), (closest, np.ones_like(closest))):
            s = lo[:, None] + (hi - lo)[:, None] * _GL_NODES
            speed = np.linalg.norm(a[:, None, :] + s[:, :, None] * d[:, None, :], axis=-1)
            total += float(np.sum(h * (hi - lo) * (speed @ _GL_WEIGHTS)))
        return total

    @property
    def delta_v_ms(self) -> float:
        """Delta-v (Euclidean norm of the control acceleration, integrated), in m/s."""
        return 1e3 * float(units.velocity_to_kms(self.delta_v, self.problem.scales))

    @property
    def control_l1_ms(self) -> float:
        """Per-axis control effort, in m/s."""
        return 1e3 * float(units.velocity_to_kms(self.control_l1, self.problem.scales))

    @property
    def duration_days(self) -> float:
        """Flight time in days."""
        return float(units.time_to_days(self.t[-1] - self.t[0], self.problem.scales))


def uniform_mesh(intervals: int) -> NDArray[np.float64]:
    """Evenly spaced mesh fractions from 0 to 1 with ``intervals`` intervals."""
    if intervals < 1:
        raise ValueError(f"intervals must be at least 1, got {intervals}")
    return np.linspace(0.0, 1.0, intervals + 1)


def _mesh(mesh: ArrayLike | int) -> NDArray[np.float64]:
    tau = uniform_mesh(mesh) if isinstance(mesh, int) else np.array(mesh, dtype=np.float64)
    if tau.ndim != 1 or tau.size < 2 or np.any(np.diff(tau) <= 0.0):
        raise ValueError("mesh must be one-dimensional and strictly increasing")
    if tau[0] != 0.0 or tau[-1] != 1.0:
        raise ValueError("mesh must run from 0 to 1")
    return tau


def _constraint_function(constraint: Constraint, n: int) -> ca.Function:
    x = ca.SX.sym("x", n)
    return ca.Function("g", [x], [constraint.function(split(x))])


def _row(values: NDArray[np.float64]) -> ca.DM:
    return ca.DM(values.tolist()).T


def solve_on_mesh(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int = 50,
    *,
    tol: float = 1e-8,
    max_iter: int = 3000,
    verbose: bool = False,
    warm_start: bool = False,
) -> Solution:
    """Solve a problem by Hermite-Simpson collocation on a fixed mesh.

    Parameters
    ----------
    problem : Problem
        The problem to solve.
    guess : Guess
        Starting point. It is interpolated onto the mesh by fraction of flight
        time, so any grid and any final time will do. A guess that roughly obeys
        the dynamics converges far more reliably than a straight line.
    mesh : array_like or int
        Mesh fractions from 0 to 1, or a number of evenly spaced intervals.
    tol : float
        IPOPT convergence tolerance on the scaled optimality error.
    max_iter : int
        Iteration limit.
    verbose : bool
        Print IPOPT's iteration log.
    warm_start : bool
        Set when the guess is already close to a solution, such as the solution on
        a coarser mesh. The solver then starts near it instead of first pushing
        every variable away from its bounds.

    Returns
    -------
    Solution
        Check ``success`` before using it.
    """
    tau = _mesh(mesh)
    N = tau.size - 1
    n, m = problem.model.state_dim, problem.model.control_dim
    if guess.x.shape[1] != n or guess.u.shape[1] != m:
        raise ValueError(f"guess must have {n} state and {m} control columns")
    t0 = problem.t0
    lower, upper = problem.control_lower, problem.control_upper
    split_control = problem.cost is Cost.L1_CONTROL

    # --- Unknowns ---------------------------------------------------------------
    X = ca.MX.sym("X", n, N + 1)
    T = ca.MX.sym("T")  # flight time, tf - t0
    if split_control:
        P = ca.MX.sym("P", m, N + 1)
        Q = ca.MX.sym("Q", m, N + 1)
        U = P - Q
        controls = [ca.vec(P), ca.vec(Q)]
    else:
        U = ca.MX.sym("U", m, N + 1)
        controls = [ca.vec(U)]
    w = ca.vertcat(ca.vec(X), *controls, T)

    # --- Dynamics defects -------------------------------------------------------
    f = dynamics_function(problem.model)
    t_nodes = t0 + _row(tau) * T
    h = _row(np.diff(tau)) * T
    H = ca.repmat(h, n, 1)
    F = f.map(N + 1)(t_nodes, X, U)
    Xa, Xb, Fa, Fb = X[:, :-1], X[:, 1:], F[:, :-1], F[:, 1:]
    Xc = 0.5 * (Xa + Xb) + H / 8.0 * (Fa - Fb)
    Uc = 0.5 * (U[:, :-1] + U[:, 1:])
    Fc = f.map(N)(0.5 * (t_nodes[:, :-1] + t_nodes[:, 1:]), Xc, Uc)
    defects = Xb - Xa - H / 6.0 * (Fa + 4.0 * Fc + Fb)

    g = [ca.vec(defects)]
    lbg = [np.zeros(n * N)]
    ubg = [np.zeros(n * N)]

    # --- Path and terminal constraints ------------------------------------------
    # Path constraints are imposed at every node after the first (the fixed start
    # was checked when the problem was built) and at every interval midpoint.
    for constraint in problem.path:
        fn = _constraint_function(constraint, n)
        g += [fn.map(N)(Xb).T, fn.map(N)(Xc).T]
        lbg.append(np.full(2 * N, constraint.lower))
        ubg.append(np.full(2 * N, constraint.upper))
    for constraint in problem.terminal:
        g.append(_constraint_function(constraint, n)(X[:, N]))
        lbg.append(np.array([constraint.lower]))
        ubg.append(np.array([constraint.upper]))

    # --- Cost -------------------------------------------------------------------
    if problem.cost is Cost.L1_CONTROL:
        # The integrand is linear on each interval, so the trapezoid rule is exact.
        effort = ca.sum1(P + Q)
        J = ca.sum2(h * 0.5 * (effort[:, :-1] + effort[:, 1:]))
    elif problem.cost is Cost.CONTROL_ENERGY:
        # The integrand is quadratic on each interval, so Simpson's rule is exact.
        energy = 0.5 * ca.sum1(U * U)
        J = ca.sum2(h / 6.0 * (energy[:, :-1] + 2.0 * ca.sum1(Uc * Uc) + energy[:, 1:]))
    else:
        J = T

    # --- Bounds -----------------------------------------------------------------
    lbx = np.full((N + 1, n), -np.inf)
    ubx = np.full((N + 1, n), np.inf)
    lbx[0] = ubx[0] = problem.x0
    if problem.xf is not None:
        fixed = ~np.isnan(problem.xf)
        lbx[N, fixed] = ubx[N, fixed] = problem.xf[fixed]
    if split_control:
        zeros = np.zeros((N + 1, m))
        control_lb = [zeros.ravel(), zeros.ravel()]
        control_ub = [np.tile(upper, N + 1), np.tile(-lower, N + 1)]
    else:
        control_lb = [np.tile(lower, N + 1)]
        control_ub = [np.tile(upper, N + 1)]
    T_lo, T_hi = problem.tf_bounds[0] - t0, problem.tf_bounds[1] - t0
    lbw = np.concatenate([lbx.ravel(), *control_lb, [T_lo]])
    ubw = np.concatenate([ubx.ravel(), *control_ub, [T_hi]])

    # --- Starting point ---------------------------------------------------------
    s = (guess.t - guess.t[0]) / (guess.t[-1] - guess.t[0])
    x_init = np.column_stack([np.interp(tau, s, guess.x[:, j]) for j in range(n)])
    u_init = np.column_stack([np.interp(tau, s, guess.u[:, j]) for j in range(m)])
    u_init = np.clip(u_init, lower, upper)
    x_init[0] = problem.x0
    T_init = float(np.clip(guess.t[-1] - t0, T_lo, T_hi))
    control_init = (
        [np.maximum(u_init, 0.0).ravel(), np.maximum(-u_init, 0.0).ravel()]
        if split_control
        else [u_init.ravel()]
    )
    w0 = np.concatenate([x_init.ravel(), *control_init, [T_init]])

    # --- Solve ------------------------------------------------------------------
    options = {
        "expand": True,
        "print_time": False,
        "ipopt.tol": tol,
        "ipopt.max_iter": max_iter,
        "ipopt.print_level": 5 if verbose else 0,
        "ipopt.sb": "yes",
    }
    # IPOPT's default starting barrier parameter, 0.1, suits costs of order 100.
    # These problems are nondimensional with costs of order one, and at 0.1 the
    # barrier outweighs the cost: the first iterations fling the controls off
    # their bounds and away from the guess. Starting two orders lower keeps the
    # iterates near the guess; a warm start goes lower still and keeps the guess
    # on its bounds.
    if warm_start:
        options |= {
            "ipopt.warm_start_init_point": "yes",
            "ipopt.mu_init": 1e-4,
            "ipopt.warm_start_bound_push": 1e-8,
            "ipopt.warm_start_bound_frac": 1e-8,
            "ipopt.warm_start_slack_bound_push": 1e-8,
            "ipopt.warm_start_slack_bound_frac": 1e-8,
            "ipopt.warm_start_mult_bound_push": 1e-8,
        }
    else:
        options["ipopt.mu_init"] = 1e-3
    try:
        solver = ca.nlpsol("collocation", "ipopt", {"x": w, "f": J, "g": ca.vertcat(*g)}, options)
        result = solver(x0=w0, lbx=lbw, ubx=ubw, lbg=np.concatenate(lbg), ubg=np.concatenate(ubg))
    except RuntimeError as error:
        raise SolverError(str(error)) from error
    stats = solver.stats()

    values = np.array(result["x"]).ravel()
    x_sol = values[: n * (N + 1)].reshape(N + 1, n)
    rest = values[n * (N + 1) : -1]
    if split_control:
        p_sol, q_sol = rest.reshape(2, N + 1, m)
        u_sol = p_sol - q_sol
    else:
        u_sol = rest.reshape(N + 1, m)
    flight_time = float(values[-1])
    cost = float(result["f"])
    return Solution(
        problem=problem,
        t=t0 + tau * flight_time,
        x=x_sol,
        u=u_sol,
        cost=cost,
        success=stats["return_status"] in _SUCCESS and math.isfinite(cost),
        status=str(stats["return_status"]),
        iterations=int(stats["iter_count"]),
    )
