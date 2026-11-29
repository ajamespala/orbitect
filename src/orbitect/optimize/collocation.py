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

Two costs are not differentiable where the control is zero, and each is posed in
a standard smooth form:

* The per-axis L1 cost :math:`\int \sum |u_i|\,dt`: :math:`u = p - q` with
  :math:`p, q \ge 0`, minimizing :math:`\int \sum (p_i + q_i)\,dt`.
* The delta-v cost :math:`\int |u|\,dt`: :math:`u = \Gamma d` with a throttle
  :math:`\Gamma \ge 0` and a unit direction :math:`d`, minimizing
  :math:`\int \Gamma\,dt`. Between nodes the control is still linear, so where the
  direction turns within an interval the solver's cost slightly exceeds the
  delta-v of the control it returns; the gap shrinks with the square of the
  interval length.

A converged solve is a local optimum of the discretized problem. Whether it can be
flown is a separate question, answered by :mod:`orbitect.verify.feasibility`.

Costates
--------
IPOPT returns a multiplier for every constraint and bound, and :class:`Duals` maps
them back to the continuous problem. The costate :math:`\lambda(t)` is the
gradient of the remaining optimal cost with respect to the state at time
:math:`t`. For the discretized problem that gradient is exact: write the
Lagrangian of the nonlinear program as a sum over intervals, and the costate at a
node is the gradient with respect to that node's state of the part that belongs
to the interval after it. Equally, it is minus the gradient of the part that
belongs to the interval before it; the two differ only by the multiplier of a
path constraint active at the node, which is the jump the theory predicts.
CasADi computes both from the program that was solved, so no adjoint equation is
written by hand. (To first order the multiplier of an interval's defect is minus
the costate at its midpoint.)

References: M. Kelly, "An Introduction to Trajectory Optimization: How to Do Your
Own Direct Collocation", SIAM Review 59(4), 2017. W. Hager, "Runge-Kutta methods
in optimal control and the transformed adjoint system", Numerische Mathematik
87, 2000.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.models.thrust import OpenLoop
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.symbolic import dynamics_function, split
from orbitect.propagate.propagator import propagate

__all__ = [
    "TIMED_OUT",
    "Duals",
    "Guess",
    "Solution",
    "SolverError",
    "minimize_over_controls",
    "solve_on_mesh",
    "uniform_mesh",
]

# 5-point Gauss-Legendre rule on [0, 1], for integrals along one mesh interval.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)
_GL_NODES = 0.5 * (_GL_NODES + 1.0)
_GL_WEIGHTS = 0.5 * _GL_WEIGHTS

_SUCCESS = ("Solve_Succeeded", "Solved_To_Acceptable_Level")

TIMED_OUT = "Maximum_WallTime_Exceeded"
"""The status of a solution whose solve ran out of its ``max_seconds``."""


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
    phase : float
        For a problem with a departure window: where on the unpowered path the
        guess starts, in time units from the problem's ``x0``.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    phase: float = 0.0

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

    @property
    def mesh(self) -> NDArray[np.float64]:
        """The guess's own times as mesh fractions from 0 to 1.

        Pass it as the mesh to solve on the grid the guess was made on, which
        matters when that grid is already dense where the motion is fast.
        """
        fractions = (self.t - self.t[0]) / (self.t[-1] - self.t[0])
        fractions[0], fractions[-1] = 0.0, 1.0
        return np.asarray(fractions)


@dataclass(frozen=True)
class Duals:
    r"""Costates and multipliers of a solution, in nondimensional units.

    Everything here is a sensitivity of the quantity the solver minimized: the
    problem's cost plus, for the fuel costs, the small price on flight time
    (:attr:`Problem.time_tiebreak <orbitect.optimize.problem.Problem>`).

    The costate :math:`\lambda(t)` is the gradient of the remaining optimal cost
    with respect to the state at time :math:`t`. With the Hamiltonian
    :math:`H = F + \lambda^T f` it obeys :math:`\dot\lambda = -\partial H /
    \partial x`, and the optimal control minimizes :math:`H`.

    A multiplier is positive where an upper bound is active and negative where a
    lower bound is; its magnitude is what the minimized quantity would drop by per
    unit that bound were loosened, at that one node. Summed over the nodes it is
    the saving from loosening the bound for the whole flight.

    Attributes
    ----------
    costate_before, costate_after : numpy.ndarray
        Costate just before and just after each node, shape (N + 1, n). The two
        differ only at a node where a path constraint is active, by that
        constraint's multiplier times its gradient: the jump the theory predicts
        where a trajectory touches a limit on its state.
    path : tuple of numpy.ndarray
        For each path constraint, its multipliers at the nodes, shape (N + 1,).
    path_mid : tuple of numpy.ndarray
        For each path constraint, its multipliers at the interval midpoints,
        shape (N,).
    terminal : numpy.ndarray
        Multiplier of each terminal constraint, shape (number of constraints,).
    control : numpy.ndarray
        Multipliers of the bounds on each control component, shape (N + 1, m).
    control_norm : numpy.ndarray or None
        Multipliers of the limit on the control's magnitude, per unit of
        magnitude, shape (N + 1,); never negative. None if there is no limit.
    final_state : numpy.ndarray
        Multipliers of a fixed final state, shape (n,); zero for free components.
    flight_time : float
        Multiplier of the limits on flight time.
    departure : float
        Multiplier of the limits of the departure window; zero without one.
    """

    costate_before: NDArray[np.float64]
    costate_after: NDArray[np.float64]
    path: tuple[NDArray[np.float64], ...]
    path_mid: tuple[NDArray[np.float64], ...]
    terminal: NDArray[np.float64]
    control: NDArray[np.float64]
    control_norm: NDArray[np.float64] | None
    final_state: NDArray[np.float64]
    flight_time: float
    departure: float

    @property
    def costate(self) -> NDArray[np.float64]:
        """Costate at every node, shape (N + 1, n): the middle of any jump there.

        Along a stretch where the trajectory rides a path constraint, the solver's
        multipliers act as a kick at every node, and the costate zigzags about
        the smooth costate of the continuous problem. The middle of each jump is
        the estimate of that smooth value.
        """
        return np.asarray(0.5 * (self.costate_before + self.costate_after))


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
    departure_phase : float
        For a problem with a departure window: where on the unpowered path through
        the problem's ``x0`` the trajectory starts, in time units from ``x0``.
        Zero otherwise.
    duals : Duals or None
        Costates and constraint multipliers, mapped from the solver's own. They
        are what :func:`orbitect.verify.pontryagin.pontryagin_report` checks.
    """

    problem: Problem
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    cost: float
    success: bool
    status: str
    iterations: int
    departure_phase: float = 0.0
    duals: Duals | None = None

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
        return Guess(self.t, self.x, self.u, self.departure_phase)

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
    def control_energy(self) -> float:
        r"""Thrust energy :math:`\int \tfrac12 |u|^2\,dt`, nondimensional."""
        a, b = self.u[:-1], self.u[1:]
        # Exact for a control that is linear on each interval.
        integrand = np.sum(a * a + a * b + b * b, axis=1) / 6.0
        return float(np.sum(np.diff(self.t) * integrand))

    @property
    def control_energy_m2s3(self) -> float:
        """Thrust energy, in m^2/s^3. Not a propellant measure for a chemical engine."""
        scales = self.problem.scales
        return self.control_energy * (1e3 * scales.AU_kms2) ** 2 * scales.TU_s

    def measures(self) -> dict[str, float | str]:
        """Every measure of this trajectory, in engineering units.

        The same four numbers are reported whichever cost was minimized, so that
        answers to the same problem under different costs can be compared.

        Returns
        -------
        dict
            ``minimized`` (the cost's plain-language name), ``delta_v_ms``,
            ``per_axis_effort_ms``, ``thrust_energy_m2s3`` and ``flight_days``.
        """
        return {
            "minimized": self.problem.cost.label,
            "delta_v_ms": self.delta_v_ms,
            "per_axis_effort_ms": self.control_l1_ms,
            "thrust_energy_m2s3": self.control_energy_m2s3,
            "flight_days": self.duration_days,
        }

    @property
    def delta_v_ms(self) -> float:
        """Delta-v (Euclidean norm of the control acceleration, integrated), in m/s."""
        return 1e3 * float(units.velocity_to_kms(self.delta_v, self.problem.scales))

    @property
    def control_l1_ms(self) -> float:
        """Per-axis control effort, in m/s."""
        return 1e3 * float(units.velocity_to_kms(self.control_l1, self.problem.scales))

    @property
    def departure_phase_days(self) -> float:
        """Departure point as days along the unpowered path from the problem's ``x0``."""
        return float(units.time_to_days(self.departure_phase, self.problem.scales))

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


def _departure_table(problem: Problem) -> ca.Function:
    """Spline of the unpowered path through ``x0`` over the departure window.

    The propagator supplies the states. The grid follows its own step sizes, so it
    is dense where the path changes quickly, with each step cut in eight to make
    the cubic spline as accurate as the propagation.
    """
    assert problem.departure_window is not None
    coast = OpenLoop(problem.model, lambda t: np.zeros(problem.model.control_dim))
    phases = [np.zeros(1)]
    states = [np.array(problem.x0)[None, :]]
    # The table reaches a little past each end of the window: the solver may
    # evaluate a hair outside its bounds, where a spline has nothing to offer.
    early, late = problem.departure_window
    pad = 1e-3 * (late - early)
    for end in (early - pad, late + pad):
        span = (problem.t0, problem.t0 + end)
        steps = propagate(coast, problem.x0, span).t
        grid = np.concatenate(
            [np.linspace(a, b, 8, endpoint=False) for a, b in itertools.pairwise(steps)]
            + [steps[-1:]]
        )
        leg = propagate(coast, problem.x0, span, t_eval=grid)
        phases.append(leg.t[1:] - problem.t0)
        states.append(leg.x[1:])
    order = np.argsort(np.concatenate(phases))
    grid = np.concatenate(phases)[order]
    values = np.concatenate(states)[order]
    return ca.interpolant("departure", "bspline", [grid.tolist()], values.ravel().tolist())


def _row(values: NDArray[np.float64]) -> ca.DM:
    return ca.DM(values.tolist()).T


@dataclass
class _Controls:
    """How the control at the nodes is represented in the nonlinear program."""

    U: ca.MX  # the control at the nodes, m x (N + 1), as an expression
    variables: list[ca.MX]
    lower: list[NDArray[np.float64]]
    upper: list[NDArray[np.float64]]
    initial: Callable[[NDArray[np.float64]], list[NDArray[np.float64]]]
    decode: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    effort: ca.MX | None  # integrand of a cost that is linear in the unknowns
    # Constraints the representation needs, by name: (expression, lower, upper).
    rows: dict[str, tuple[ca.MX, NDArray[np.float64], NDArray[np.float64]]]
    # Maps the control at the nodes and the multipliers of `variables` and of
    # `rows` to the multipliers of the problem's own limits: the component bounds,
    # shape (N + 1, m), and the magnitude limit per unit of magnitude, shape
    # (N + 1,), or None if the problem has none.
    multipliers: Callable[
        [NDArray[np.float64], NDArray[np.float64], dict[str, NDArray[np.float64]]],
        tuple[NDArray[np.float64], NDArray[np.float64] | None],
    ]


def _norm_multipliers(
    problem: Problem, rows: dict[str, NDArray[np.float64]]
) -> NDArray[np.float64] | None:
    """Multipliers of ``|u|^2 <= r^2`` restated per unit of ``|u|``: d(r^2)/dr = 2 r."""
    if problem.control_norm_max is None:
        return None
    return np.asarray(2.0 * problem.control_norm_max * np.maximum(rows["norm"], 0.0))


def _direct_controls(problem: Problem, N: int) -> _Controls:
    """Use the control components themselves as unknowns."""
    m = problem.model.control_dim
    U = ca.MX.sym("U", m, N + 1)
    return _Controls(
        U=U,
        variables=[ca.vec(U)],
        lower=[np.tile(problem.control_lower, N + 1)],
        upper=[np.tile(problem.control_upper, N + 1)],
        initial=lambda u: [u.ravel()],
        decode=lambda values: values.reshape(N + 1, m),
        effort=None,
        rows={},
        multipliers=lambda u, variables, rows: (
            variables.reshape(N + 1, m),
            _norm_multipliers(problem, rows),
        ),
    )


def _split_controls(problem: Problem, N: int) -> _Controls:
    """Split each component into positive and negative parts, for the L1 cost."""
    m = problem.model.control_dim
    P = ca.MX.sym("P", m, N + 1)
    Q = ca.MX.sym("Q", m, N + 1)
    zeros = np.zeros((N + 1) * m)

    def decode(values: NDArray[np.float64]) -> NDArray[np.float64]:
        p, q = values.reshape(2, N + 1, m)
        return np.asarray(p - q)

    def multipliers(
        u: NDArray[np.float64],
        variables: NDArray[np.float64],
        rows: dict[str, NDArray[np.float64]],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        # P at its upper bound is u at its upper bound; Q at its upper bound is u
        # at its lower. Multipliers of P >= 0 and Q >= 0 belong to the split, not
        # to the problem.
        p, q = np.maximum(variables.reshape(2, N + 1, m), 0.0)
        return np.asarray(p - q), _norm_multipliers(problem, rows)

    return _Controls(
        U=P - Q,
        variables=[ca.vec(P), ca.vec(Q)],
        lower=[zeros, zeros],
        upper=[np.tile(problem.control_upper, N + 1), np.tile(-problem.control_lower, N + 1)],
        initial=lambda u: [np.maximum(u, 0.0).ravel(), np.maximum(-u, 0.0).ravel()],
        decode=decode,
        effort=ca.sum1(P + Q),
        rows={},
        multipliers=multipliers,
    )


def _throttle_controls(problem: Problem, N: int) -> _Controls:
    """Use a throttle and a unit direction as unknowns, for the delta-v cost."""
    m = problem.model.control_dim
    lower, upper = problem.control_lower, problem.control_upper
    corner = float(np.linalg.norm(np.maximum(np.abs(lower), np.abs(upper))))
    limit = corner if problem.control_norm_max is None else min(problem.control_norm_max, corner)
    G = ca.MX.sym("G", 1, N + 1)
    D = ca.MX.sym("D", m, N + 1)
    U = D * ca.repmat(G, m, 1)
    rows = {"direction": (ca.sum1(D * D).T, np.ones(N + 1), np.ones(N + 1))}
    if np.any(lower > -limit) or np.any(upper < limit):
        # The component bounds cut into the ball of radius `limit`.
        rows["box"] = (ca.vec(U), np.tile(lower, N + 1), np.tile(upper, N + 1))

    def initial(u: NDArray[np.float64]) -> list[NDArray[np.float64]]:
        size = np.minimum(np.linalg.norm(u, axis=1), limit)
        burning = np.flatnonzero(size > 1e-9 * limit)
        direction = np.zeros_like(u)
        direction[:, 0] = 1.0
        if burning.size:
            # Where the guess coasts, borrow the direction of the nearest burn.
            nearest = burning[np.abs(np.arange(u.shape[0])[:, None] - burning).argmin(axis=1)]
            direction = u[nearest] / np.linalg.norm(u[nearest], axis=1, keepdims=True)
        return [size, direction.ravel()]

    def decode(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(values[: N + 1, None] * values[N + 1 :].reshape(N + 1, m))

    def multipliers(
        u: NDArray[np.float64],
        variables: NDArray[np.float64],
        rows: dict[str, NDArray[np.float64]],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        box = rows["box"].reshape(N + 1, m) if "box" in rows else np.zeros((N + 1, m))
        throttle = np.maximum(variables[: N + 1], 0.0)
        if problem.control_norm_max is not None and problem.control_norm_max <= corner:
            # The throttle's upper bound is the problem's magnitude limit.
            return box, throttle
        # The throttle's upper bound is the far corner of the box, which the
        # control reaches only with every component on a bound. It moves with
        # each of those bounds in proportion to that component's share of the
        # magnitude, so its multiplier belongs to them in the same shares.
        size = np.linalg.norm(u, axis=1)
        share = u / np.where(size > 0.0, size, 1.0)[:, None]
        box = box + throttle[:, None] * share
        return box, None if problem.control_norm_max is None else np.zeros(N + 1)

    return _Controls(
        U=U,
        variables=[ca.vec(G), ca.vec(D)],
        # The direction needs no bounds of its own: the unit-length constraint
        # confines it. Bounds at +-1 would coincide with that constraint whenever
        # the direction lies along an axis, which stalls an interior-point solver.
        lower=[np.zeros(N + 1), np.full((N + 1) * m, -np.inf)],
        upper=[np.full(N + 1, limit), np.full((N + 1) * m, np.inf)],
        initial=initial,
        decode=decode,
        effort=G,
        rows=rows,
        multipliers=multipliers,
    )


def _controls(problem: Problem, N: int) -> _Controls:
    """Choose the control representation that makes the problem's cost smooth."""
    m = problem.model.control_dim
    if problem.cost is Cost.DELTA_V and m > 1:
        return _throttle_controls(problem, N)
    if problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V):
        # With one control component the magnitude is the absolute value.
        controls = _split_controls(problem, N)
    else:
        controls = _direct_controls(problem, N)
    if problem.control_norm_max is not None:
        controls.rows["norm"] = (
            ca.sum1(controls.U * controls.U).T,
            np.zeros(N + 1),
            np.full(N + 1, problem.control_norm_max**2),
        )
    return controls


def minimize_over_controls(
    problem: Problem, q: ArrayLike, start: ArrayLike
) -> NDArray[np.float64]:
    r"""Minimize :math:`F(u) + q \cdot u` over a problem's allowed controls.

    :math:`F` is the integrand of the problem's cost. The controls are represented
    exactly as in the transcription, so the allowed set is the one the solver
    used. The program is convex in the control, and IPOPT solves it once for each
    row of ``q``.

    Parameters
    ----------
    problem : Problem
        Supplies the cost and the control limits.
    q : array_like, shape (k, m)
        One linear term per row, nondimensional.
    start : array_like, shape (k, m)
        Starting control for each row. For the delta-v cost it should be nonzero
        wherever thrust might pay, because zero thrust has no direction to improve.

    Returns
    -------
    numpy.ndarray, shape (k,)
        The minimum for each row.
    """
    m = problem.model.control_dim
    linear = np.asarray(q, dtype=np.float64).reshape(-1, m)
    begin = np.asarray(start, dtype=np.float64).reshape(-1, m)
    controls = _controls(problem, 0)
    U = controls.U
    if controls.effort is not None:
        cost = controls.effort
    elif problem.cost is Cost.CONTROL_ENERGY:
        cost = 0.5 * ca.sumsqr(U)
    else:
        cost = ca.MX(1.0)
    weight = ca.MX.sym("q", m)
    rows = _Rows()
    for name, (expression, low, high) in controls.rows.items():
        rows.add(name, expression, low, high)
    program: dict[str, Any] = {
        "x": ca.vertcat(*controls.variables),
        "p": weight,
        "f": cost + ca.dot(weight, U),
    }
    bounds: dict[str, NDArray[np.float64]] = {
        "lbx": np.concatenate(controls.lower),
        "ubx": np.concatenate(controls.upper),
    }
    if rows.size:
        program["g"] = ca.vertcat(*rows.expressions)
        bounds |= {"lbg": np.concatenate(rows.lower), "ubg": np.concatenate(rows.upper)}
    options: dict[str, Any] = {
        "print_time": False,
        "ipopt.print_level": 0,
        "ipopt.sb": "yes",
        "ipopt.tol": 1e-10,
    }
    try:
        solver = ca.nlpsol("controls", "ipopt", program, options)
        values = [
            float(solver(x0=np.concatenate(controls.initial(u0[None, :])), p=row, **bounds)["f"])
            for row, u0 in zip(linear, begin, strict=True)
        ]
    except RuntimeError as error:
        raise SolverError(str(error)) from error
    return np.array(values)


class _Rows:
    """The constraints of the nonlinear program, as named blocks of rows."""

    def __init__(self) -> None:
        self.expressions: list[ca.MX] = []
        self.lower: list[NDArray[np.float64]] = []
        self.upper: list[NDArray[np.float64]] = []
        self.blocks: dict[str, slice] = {}
        self.size = 0

    def add(self, name: str, expression: ca.MX, lower: ArrayLike, upper: ArrayLike) -> None:
        """Append a block ``lower <= expression <= upper``; bounds broadcast to its size."""
        count = expression.numel()
        self.expressions.append(ca.vec(expression))
        self.lower.append(np.broadcast_to(np.asarray(lower, dtype=np.float64), count))
        self.upper.append(np.broadcast_to(np.asarray(upper, dtype=np.float64), count))
        self.blocks[name] = slice(self.size, self.size + count)
        self.size += count


def solve_on_mesh(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int = 50,
    *,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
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
    max_seconds : float, optional
        Wall-clock limit on the solve, in seconds. When it runs out the solve
        stops and the result has ``success`` False and the status
        ``"Maximum_WallTime_Exceeded"``. No limit by default.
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

    # --- Unknowns ---------------------------------------------------------------
    X = ca.MX.sym("X", n, N + 1)
    T = ca.MX.sym("T")  # flight time, tf - t0
    controls = _controls(problem, N)
    U = controls.U
    window = problem.departure_window
    phase = ca.MX.sym("phase") if window is not None else ca.MX(0.0)
    w = ca.vertcat(ca.vec(X), *controls.variables, T, *([phase] if window is not None else []))

    # --- Dynamics defects -------------------------------------------------------
    f = dynamics_function(problem.model)
    t_nodes = t0 + phase + _row(tau) * T
    h = _row(np.diff(tau)) * T
    H = ca.repmat(h, n, 1)
    F = f.map(N + 1)(t_nodes, X, U)
    Xa, Xb, Fa, Fb = X[:, :-1], X[:, 1:], F[:, :-1], F[:, 1:]
    Xc = 0.5 * (Xa + Xb) + H / 8.0 * (Fa - Fb)
    Uc = 0.5 * (U[:, :-1] + U[:, 1:])
    Fc = f.map(N)(0.5 * (t_nodes[:, :-1] + t_nodes[:, 1:]), Xc, Uc)
    defects = Xb - Xa - H / 6.0 * (Fa + 4.0 * Fc + Fb)

    rows = _Rows()
    rows.add("defects", defects, 0.0, 0.0)
    for name, (expression, low, high) in controls.rows.items():
        rows.add(f"control {name}", expression, low, high)

    # --- Free point of departure ------------------------------------------------
    if window is not None:
        rows.add("departure", X[:, 0] - _departure_table(problem)(phase), 0.0, 0.0)

    # --- Path and terminal constraints ------------------------------------------
    # Path constraints are imposed at every interval midpoint and at every node
    # after the first. A fixed start was checked when the problem was built; a
    # free one is constrained here like any other node.
    for index, constraint in enumerate(problem.path):
        fn = _constraint_function(constraint, n)
        rows.add(f"path {index} nodes", fn.map(N)(Xb), constraint.lower, constraint.upper)
        rows.add(f"path {index} midpoints", fn.map(N)(Xc), constraint.lower, constraint.upper)
        if window is not None:
            rows.add(f"path {index} start", fn(X[:, 0]), constraint.lower, constraint.upper)
    for index, constraint in enumerate(problem.terminal):
        fn = _constraint_function(constraint, n)
        rows.add(f"terminal {index}", fn(X[:, N]), constraint.lower, constraint.upper)

    # --- Cost -------------------------------------------------------------------
    if controls.effort is not None:
        # The integrand is linear in the unknowns on each interval: trapezoid rule.
        effort = controls.effort
        J = ca.sum2(h * 0.5 * (effort[:, :-1] + effort[:, 1:]))
    elif problem.cost is Cost.CONTROL_ENERGY:
        # The integrand is quadratic on each interval, so Simpson's rule is exact.
        energy = 0.5 * ca.sum1(U * U)
        J = ca.sum2(h / 6.0 * (energy[:, :-1] + 2.0 * ca.sum1(Uc * Uc) + energy[:, 1:]))
    else:
        J = T
    # Prefer the shorter of two equally cheap trajectories; see Problem.time_tiebreak.
    # Only the fuel costs need it: their trajectories end in a coast.
    fuel_cost = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
    tiebreak = problem.time_tiebreak if fuel_cost else 0.0
    objective = J + tiebreak * T

    # --- Bounds -----------------------------------------------------------------
    lbx = np.full((N + 1, n), -np.inf)
    ubx = np.full((N + 1, n), np.inf)
    if window is None:
        lbx[0] = ubx[0] = problem.x0
    if problem.xf is not None:
        fixed = ~np.isnan(problem.xf)
        lbx[N, fixed] = ubx[N, fixed] = problem.xf[fixed]
    T_lo, T_hi = problem.tf_bounds[0] - t0, problem.tf_bounds[1] - t0
    tail_lo, tail_hi = (
        ([T_lo], [T_hi]) if window is None else ([T_lo, window[0]], [T_hi, window[1]])
    )
    lbw = np.concatenate([lbx.ravel(), *controls.lower, tail_lo])
    ubw = np.concatenate([ubx.ravel(), *controls.upper, tail_hi])

    # --- Starting point ---------------------------------------------------------
    s = (guess.t - guess.t[0]) / (guess.t[-1] - guess.t[0])
    x_init = np.column_stack([np.interp(tau, s, guess.x[:, j]) for j in range(n)])
    u_init = np.column_stack([np.interp(tau, s, guess.u[:, j]) for j in range(m)])
    u_init = np.clip(u_init, lower, upper)
    T_init = float(np.clip(guess.t[-1] - guess.t[0], T_lo, T_hi))
    if window is None:
        x_init[0] = problem.x0
        tail_init = [T_init]
    else:
        tail_init = [T_init, float(np.clip(guess.phase, *window))]
    w0 = np.concatenate([x_init.ravel(), *controls.initial(u_init), tail_init])

    # --- Solve ------------------------------------------------------------------
    options = {
        # Expanding to scalar operations is faster, but a spline cannot be expanded.
        "expand": window is None,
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
    if max_seconds is not None:
        if not max_seconds > 0.0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
        options["ipopt.max_wall_time"] = float(max_seconds)
    try:
        constraints = ca.vertcat(*rows.expressions)
        nlp = {"x": w, "f": objective, "g": constraints}
        solver = ca.nlpsol("collocation", "ipopt", nlp, options)
        result = solver(
            x0=w0,
            lbx=lbw,
            ubx=ubw,
            lbg=np.concatenate(rows.lower),
            ubg=np.concatenate(rows.upper),
        )
        stats = solver.stats()
        values = np.array(result["x"]).ravel()
        lam_w = np.array(result["lam_x"]).ravel()
        lam_g = np.array(result["lam_g"]).ravel()
        tail = 1 if window is None else 2

        # --- Costates; see the module docstring ---------------------------------
        # Every node's state sits between a past and a future part of the
        # Lagrangian. The future of node k is interval k: its defects and its
        # midpoint path constraints. Beyond the last node the future is the
        # terminal constraints; before the first node the past is the departure
        # condition. Neighboring parts alternate in parity, so the gradient of
        # the even parts alone holds one side of every node, and the gradient of
        # the odd parts the other. Two transposed-Jacobian products give both.
        owner = np.full(rows.size, -2)
        owner[rows.blocks["defects"]] = np.repeat(np.arange(N), n)
        for index in range(len(problem.path)):
            owner[rows.blocks[f"path {index} midpoints"]] = np.arange(N)
        for index in range(len(problem.terminal)):
            owner[rows.blocks[f"terminal {index}"]] = N
        if window is not None:
            owner[rows.blocks["departure"]] = -1
        weights = ca.MX.sym("weights", rows.size)
        pullback = ca.Function(
            "pullback", [w, weights], [ca.jtimes(constraints, w, weights, True)]
        )
        sides = []
        for parity in (0, 1):
            masked = np.where((owner > -2) & (owner % 2 == parity), lam_g, 0.0)
            gradient = np.array(pullback(values, masked)).ravel()
            sides.append(gradient[: n * (N + 1)].reshape(N + 1, n))
        even = (np.arange(N + 1) % 2 == 0)[:, None]
        costate_after = np.where(even, sides[0], sides[1])
        costate_before = -np.where(even, sides[1], sides[0])
        # A fixed start or end adds its own multipliers on that side.
        costate_before[0] -= lam_w[:n]
        costate_after[N] += lam_w[n * N : n * (N + 1)]
    except RuntimeError as error:
        raise SolverError(str(error)) from error

    path_nodes = []
    for index in range(len(problem.path)):
        at_nodes = np.zeros(N + 1)
        at_nodes[1:] = lam_g[rows.blocks[f"path {index} nodes"]]
        if window is not None:
            at_nodes[0] = lam_g[rows.blocks[f"path {index} start"]][0]
        path_nodes.append(at_nodes)
    final_state = np.zeros(n)
    if problem.xf is not None:
        fixed = ~np.isnan(problem.xf)
        final_state[fixed] = lam_w[n * N : n * (N + 1)][fixed]
    x_sol = values[: n * (N + 1)].reshape(N + 1, n)
    u_sol = controls.decode(values[n * (N + 1) : -tail])
    control_multipliers, norm_multipliers = controls.multipliers(
        u_sol,
        lam_w[n * (N + 1) : -tail],
        {name: lam_g[rows.blocks[f"control {name}"]] for name in controls.rows},
    )
    duals = Duals(
        costate_before=costate_before,
        costate_after=costate_after,
        path=tuple(path_nodes),
        path_mid=tuple(
            lam_g[rows.blocks[f"path {index} midpoints"]] for index in range(len(problem.path))
        ),
        terminal=np.array(
            [lam_g[rows.blocks[f"terminal {index}"]][0] for index in range(len(problem.terminal))]
        ),
        control=control_multipliers,
        control_norm=norm_multipliers,
        final_state=final_state,
        flight_time=float(lam_w[-tail]),
        departure=0.0 if window is None else float(lam_w[-1]),
    )

    flight_time = float(values[-tail])
    start_phase = 0.0 if window is None else float(values[-1])
    cost = float(result["f"]) - tiebreak * flight_time
    return Solution(
        problem=problem,
        t=t0 + start_phase + tau * flight_time,
        x=x_sol,
        u=u_sol,
        cost=cost,
        success=stats["return_status"] in _SUCCESS and math.isfinite(cost),
        status=str(stats["return_status"]),
        iterations=int(stats["iter_count"]),
        departure_phase=start_phase,
        duals=duals,
    )
