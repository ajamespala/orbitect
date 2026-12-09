r"""Direct collocation, solved with IPOPT through CasADi.

Three transcriptions share one program: Hermite-Simpson, described first, then
Radau collocation and Birkhoff collocation.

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

Radau collocation
-----------------
On each mesh interval the state is a polynomial through its values at
:math:`K` Legendre-Gauss-Radau points :math:`s_1 = -1 < \dots < s_K < 1` and at
the interval's end, and it must obey the dynamics at the :math:`K` points:

.. math::

    x(s_{i+1}) = x(-1) + \tfrac{h}{2} \sum_j A_{ij}\, f(x_j, u_j), \qquad
    J = \tfrac{h}{2} \sum_j w_j F(u_j),

with :math:`A` the integration matrix and :math:`w` the quadrature weights of
:func:`radau_matrices`. The error over an interval falls as
:math:`h^{2K - 1}`, against :math:`h^4` for Hermite-Simpson, so a smooth stretch
needs far fewer intervals. The control has a value at each Radau point and is
the polynomial through them; the end of an interval has no control of its own,
so the control may jump from one interval to the next.

Birkhoff collocation
--------------------
On each mesh interval the nodes are the :math:`K + 1` Legendre-Gauss-Lobatto
points, which include both ends, and the state's rate of change at each node is
an unknown of its own, :math:`v_j`. Two sets of equations tie them down: the
rates equal the dynamics, node by node, and the states are the integral of the
polynomial through the rates,

.. math::

    v_j = f(x_j, u_j), \qquad
    x_i = x_0 + \tfrac{h}{2} \sum_j B_{ij}\, v_j ,

with :math:`B` the integration matrix of :func:`birkhoff_matrix`. The error
falls as :math:`h^{2K}`; with :math:`K = 2` the equations are Hermite-Simpson's.
Nothing is differentiated, the dynamics appear one node at a time, and the
entries of :math:`B` do not grow with :math:`K`, so a single interval of degree
100 is as well behaved as many short ones. The control has a value at every
node, is the polynomial through them on each interval, and is continuous across
the mesh.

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

For Radau and Birkhoff the same construction gives the costate at the mesh
points.

References: I. M. Ross, R. J. Proulx and C. F. Borges, "A universal Birkhoff
pseudospectral method for solving boundary value problems", Applied Mathematics
and Computation 454, 2023. D. Garg and others, "A unified framework for the numerical solution
of optimal control problems using pseudospectral methods", Automatica 46, 2010.
M. Kelly, "An Introduction to Trajectory Optimization: How to Do Your
Own Direct Collocation", SIAM Review 59(4), 2017. W. Hager, "Runge-Kutta methods
in optimal control and the transformed adjoint system", Numerische Mathematik
87, 2000.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.models.extended import position_dim
from orbitect.models.thrust import OpenLoop
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.symbolic import dynamics_function, split
from orbitect.propagate.propagator import propagate

__all__ = [
    "ENGINES",
    "TIMED_OUT",
    "Duals",
    "Guess",
    "Scaling",
    "Solution",
    "SolverError",
    "auto_scaling",
    "bernstein_matrix",
    "birkhoff_matrix",
    "lobatto_points",
    "minimize_over_controls",
    "radau_matrices",
    "radau_points",
    "solve_on_mesh",
    "uniform_mesh",
]

# 5-point Gauss-Legendre rule on [0, 1], for integrals along one mesh interval.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)
_GL_NODES = 0.5 * (_GL_NODES + 1.0)
_GL_WEIGHTS = 0.5 * _GL_WEIGHTS

_SUCCESS = ("Solve_Succeeded", "Solved_To_Acceptable_Level")

# Above this degree the change from node values to Bernstein coefficients loses
# too many digits to bound a control polynomial with, and the control is bounded
# at its nodes only.
_MAX_BERNSTEIN_DEGREE = 10

ENGINES = ("ipopt", "sleqp", "scp")
"""The nonlinear programming engines a solve can use; see :func:`solve_on_mesh`."""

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
    impulses : numpy.ndarray, optional
        For a model whose burns act in an instant: the velocity change at each of
        the times, shape (k, m); zero where there is no burn. Left out, the
        guess's thrust ``u`` is gathered into burns at the solver's mesh points.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    phase: float = 0.0
    impulses: NDArray[np.float64] | None = None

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
        if self.impulses is not None:
            impulses = np.array(self.impulses, dtype=np.float64)
            if impulses.shape != u.shape:
                raise ValueError(f"impulses must have shape {u.shape}, got {impulses.shape}")
            object.__setattr__(self, "impulses", impulses)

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
    between : numpy.ndarray, optional
        For a polynomial control, which is also held within its limits between
        nodes through its Bernstein coefficients (see :func:`bernstein_matrix`):
        the nominal position of each coefficient after the first, from -1 (the
        interval's start) to 1 (its end), shape (points,).
    between_map : numpy.ndarray, optional
        The matrix that takes the control at one interval's control nodes to
        those coefficients, shape (points, control nodes per interval).
    control_between, control_norm_between : numpy.ndarray, optional
        Multipliers like ``control`` and ``control_norm`` for those coefficients,
        interval after interval, shapes (intervals * points, m) and
        (intervals * points,).
    impulse : numpy.ndarray, optional
        For a model whose burns act in an instant: multipliers of the bounds on
        each burn's components, shape (mesh points, m).
    start : numpy.ndarray, optional
        Multipliers of the bounds on the initial state, shape (n,): of the
        fixed value for a fixed component, and of the start bounds for one the
        solver chose, where it is zero unless the value sits on a bound.
    linked_time : float
        For a phase followed by another: what the later phases would save per
        unit of time if this one ended later. It adds to ``flight_time`` in
        the balance the Hamiltonian must meet. Zero for a single phase.
    linked_end : numpy.ndarray, optional
        For a phase followed by another: the pull of the linkage on this
        phase's final state, shape (n,), which the costate at the end must
        balance together with the end conditions.
    path_stops : tuple
        For a solver that imposes path constraints at points that are neither
        nodes nor interval midpoints, as multiple shooting does along its
        arcs: for each such point with an active constraint, its time, the
        mesh interval it lies in, the multiplier of each path constraint
        there and the state there. Empty for collocation.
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
    between: NDArray[np.float64] | None = None
    between_map: NDArray[np.float64] | None = None
    control_between: NDArray[np.float64] | None = None
    control_norm_between: NDArray[np.float64] | None = None
    impulse: NDArray[np.float64] | None = None
    start: NDArray[np.float64] | None = None
    linked_time: float = 0.0
    linked_end: NDArray[np.float64] | None = None
    path_stops: tuple[tuple[float, int, tuple[float, ...], tuple[float, ...]], ...] = ()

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
        Controls at the nodes, shape (N + 1, m). What the control does between
        nodes depends on the transcription; see ``knots`` and :meth:`control`.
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
    knots : numpy.ndarray of int, optional
        Indices of the nodes that bound the mesh intervals, first and last node
        included. Within an interval the control is the polynomial through that
        interval's control nodes. The default, every node, makes the control
        linear between nodes, which is Hermite-Simpson's.
    paid : numpy.ndarray, optional
        For a model that carries mass: the thrust the vehicle pays for at each
        node, shape (N + 1,), as the solver commanded it. It is at least the
        thrust delivered and exceeds it only minutely, where the solver leaves
        an opposing thruster a hair above off; between nodes it follows the same
        polynomial as the control. Flying it, rather than recomputing it from the
        thrust, flies exactly what the solver optimized.
    closed : bool
        Whether an interval's last node is one of its control nodes. If so the
        control is continuous across the mesh. If not, as with Radau points, the
        polynomial through the earlier nodes is carried to the interval's end,
        and the control may jump there.
    impulses : numpy.ndarray, optional
        For a model whose burns act in an instant: the velocity change at each
        mesh point, shape (mesh points, m), nondimensional velocity; zero where
        there is no burn. ``x`` then holds the state on arrival at each node,
        before any burn there, and ``u`` is zero. See :meth:`burns`.
    refinement : str
        Empty when mesh refinement reached its tolerance, or was not asked for.
        Otherwise a plain sentence saying why it stopped early and on what mesh,
        for example that the error was falling too slowly to reach the
        tolerance within the largest allowed mesh. The answer is then the
        converged one on that mesh; the feasibility and accuracy reports say
        what it is worth.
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
    knots: NDArray[np.intp] | None = None
    closed: bool = True
    paid: NDArray[np.float64] | None = None
    impulses: NDArray[np.float64] | None = None
    refinement: str = ""

    @property
    def tf(self) -> float:
        """Final time, nondimensional."""
        return float(self.t[-1])

    @property
    def thrust_factor(self) -> float:
        """What turns the control into thrust: one, unless the model scales its control.

        A model that carries a thrust level as a constant takes a throttle as its
        control (see :class:`orbitect.models.extended.Extended`); the measures
        below are of the thrust, so they are multiplied by this.
        """
        factor = getattr(self.problem.model, "factor", None)
        return 1.0 if factor is None else float(factor(self.x[0]))

    @property
    def jumps(self) -> NDArray[np.float64] | None:
        """Change of the state at each mesh point from the burn there, shape (mesh points, n).

        None unless the model's burns act in an instant.
        """
        if self.impulses is None:
            return None
        kick = np.asarray(self.problem.model.kick_matrix)  # type: ignore[attr-defined]
        return np.asarray(self.impulses @ kick.T)

    def interval_start(self, interval: int) -> NDArray[np.float64]:
        """State at the start of one mesh interval, after any burn at that mesh point."""
        start = self.x[self.knot_index[interval]]
        jumps = self.jumps
        return np.array(start) if jumps is None else np.asarray(start + jumps[interval])

    @property
    def end_state(self) -> NDArray[np.float64]:
        """Final state, after any burn at the final time."""
        jumps = self.jumps
        return np.array(self.x[-1]) if jumps is None else np.asarray(self.x[-1] + jumps[-1])

    def burns(self, apart: float = 0.01) -> list[tuple[float, NDArray[np.float64]]]:
        """List the burns of a solution whose burns act in an instant.

        The solver may place a burn only at a mesh point, so it splits one whose
        best time falls between two of them across both. Neighbors are merged
        back here.

        Parameters
        ----------
        apart : float
            Burns closer together than this fraction of the flight time count
            as one.

        Returns
        -------
        list of (time, velocity change)
            In order of time, nondimensional. The time of a merged burn is the
            average of its parts, weighted by their size. A burn smaller than a
            thousandth of the total, with no larger one beside it, is left out.
            Empty if the model's burns are not instantaneous.
        """
        if self.impulses is None:
            return []
        times = self.knot_times
        size = np.linalg.norm(self.impulses, axis=1)
        window = apart * (self.t[-1] - self.t[0])
        # Start from the mesh points that hold a real share of the total, and
        # join those that are close together.
        groups: list[list[int]] = []
        for index in np.flatnonzero(size > 1e-3 * float(size.sum())):
            if groups and times[index] - times[groups[-1][-1]] <= window:
                groups[-1].append(int(index))
            else:
                groups.append([int(index)])
        burns = []
        for group in groups:
            # Add the slivers the solver left beside them. Anything further from
            # a burn than that is what it left a hair above zero, and is dropped.
            near = (times >= times[group[0]] - window) & (times <= times[group[-1]] + window)
            burns.append(
                (
                    float(times[near] @ size[near] / size[near].sum()),
                    np.asarray(self.impulses[near].sum(axis=0)),
                )
            )
        return burns

    @property
    def knot_index(self) -> NDArray[np.intp]:
        """Indices of the nodes that bound the mesh intervals."""
        return np.arange(self.t.size) if self.knots is None else np.asarray(self.knots)

    @property
    def knot_times(self) -> NDArray[np.float64]:
        """Times of the mesh points, shape (number of intervals + 1,)."""
        return np.asarray(self.t[self.knot_index])

    @property
    def mesh(self) -> NDArray[np.float64]:
        """Mesh points as fractions of the flight time, from 0 to 1."""
        return np.asarray((self.knot_times - self.t[0]) / (self.t[-1] - self.t[0]))

    def control_nodes(self, interval: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the times and values of the control nodes of one mesh interval."""
        index = self.knot_index
        last = index[interval + 1] + (1 if self.closed else 0)
        return self.t[index[interval] : last], self.u[index[interval] : last]

    def interval_control(self, interval: int) -> Callable[[float], NDArray[np.float64]]:
        """Control on one mesh interval, as a function of time.

        It is the polynomial through the interval's control nodes: a straight
        line for Hermite-Simpson. This is the control the solver optimized, so it
        is the one to fly through the propagator as a check.
        """
        nodes, values = self.control_nodes(interval)
        return _polynomial(nodes, values)

    def interval_paid(self, interval: int) -> Callable[[float], float] | None:
        """Thrust paid for on one mesh interval, as a function of time, or None.

        See ``paid``. It follows the same polynomial as the control.
        """
        if self.paid is None:
            return None
        index = self.knot_index
        last = index[interval + 1] + (1 if self.closed else 0)
        history = _polynomial(self.t[index[interval] : last], self.paid[index[interval] : last])
        return lambda time: float(history(time))

    def flight_pieces(
        self,
    ) -> tuple[
        list[Callable[[float], NDArray[np.float64]]], list[Callable[[float], float]] | None
    ]:
        """Control and thrust paid for on every mesh interval, to fly through the propagator."""
        intervals = range(self.knot_index.size - 1)
        controls = [self.interval_control(k) for k in intervals]
        if self.paid is None:
            return controls, None
        paid = [self.interval_paid(k) for k in intervals]
        return controls, [piece for piece in paid if piece is not None]

    def control(self, t: ArrayLike) -> NDArray[np.float64]:
        """Control at times ``t``, held at its end values outside the flight.

        Linear between nodes for Hermite-Simpson; in general the polynomial
        through the control nodes of the mesh interval that holds each time. At a
        mesh point where the control jumps, the value just after the jump.

        Parameters
        ----------
        t : array_like, shape (...)
            Nondimensional times.

        Returns
        -------
        numpy.ndarray, shape (..., m)
        """
        times = np.asarray(t, dtype=np.float64)
        if self.knots is None:
            columns = [np.interp(times, self.t, self.u[:, j]) for j in range(self.u.shape[1])]
            return np.stack(columns, axis=-1)
        flat = np.clip(times.ravel(), self.t[0], self.t[-1])
        mesh = self.knot_times
        interval = np.clip(np.searchsorted(mesh, flat, side="right") - 1, 0, mesh.size - 2)
        out = np.empty((flat.size, self.u.shape[1]))
        for k in np.unique(interval):
            inside = interval == k
            nodes, values = self.control_nodes(int(k))
            out[inside] = _lagrange_matrix(nodes, flat[inside]) @ values
        return out.reshape(*times.shape, self.u.shape[1])

    def control_margins(
        self, samples: int = 13
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Smallest distance of the control from its limits on each mesh interval.

        A control that is linear between nodes is within its limits everywhere if
        it is at the nodes. A polynomial through several nodes can swing past
        them in between, so it is sampled along each interval.

        Parameters
        ----------
        samples : int
            Points per interval at which a polynomial control is evaluated.

        Returns
        -------
        components : numpy.ndarray, shape (intervals,)
            Smallest margin to the bounds on the control's components; negative
            where a bound is exceeded.
        magnitude : numpy.ndarray, shape (intervals,)
            Smallest margin to the limit on the control's magnitude; infinite if
            the problem has none.
        """
        lower, upper = self.problem.control_lower, self.problem.control_upper
        limit = self.problem.control_norm_max
        mesh = self.knot_times
        components = np.empty(mesh.size - 1)
        magnitude = np.full(mesh.size - 1, np.inf)
        for k in range(mesh.size - 1):
            nodes, values = self.control_nodes(k)
            if nodes.size > 2:
                inside = np.linspace(mesh[k], mesh[k + 1], samples)
                values = np.vstack([values, _lagrange_matrix(nodes, inside) @ values])
            components[k] = np.minimum(values - lower, upper - values).min()
            if limit is not None:
                magnitude[k] = limit - np.linalg.norm(values, axis=1).max()
        return components, magnitude

    def _integrate_control(
        self, integrand: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    ) -> float:
        """Integrate a function of the control over the flight, interval by interval."""
        points, weights = np.polynomial.legendre.leggauss(16)
        mesh = self.knot_times
        total = 0.0
        for k in range(mesh.size - 1):
            half = 0.5 * (mesh[k + 1] - mesh[k])
            nodes, values = self.control_nodes(k)
            sampled = _lagrange_matrix(nodes, mesh[k] + half * (points + 1.0)) @ values
            total += half * float(weights @ integrand(sampled))
        return total

    def as_guess(self) -> Guess:
        """Return this solution as a starting point for another solve, such as on a finer mesh."""
        impulses = None
        if self.impulses is not None:
            impulses = np.zeros_like(self.u)
            impulses[self.knot_index] = self.impulses
        return Guess(self.t, self.x, self.u, self.departure_phase, impulses)

    @property
    def control_l1(self) -> float:
        r"""Per-axis control effort :math:`\int \sum_i |u_i|\,dt`, nondimensional velocity.

        For burns that act in an instant, the sum of their components' magnitudes.
        """
        if self.impulses is not None:
            return float(np.abs(self.impulses).sum())
        if self.knots is not None:
            return self._integrate_control(lambda u: np.abs(u).sum(axis=1))
        a, b = np.abs(self.u[:-1]), np.abs(self.u[1:])
        same_sign = self.u[:-1] * self.u[1:] >= 0.0
        # A linear segment that crosses zero is two triangles, not a trapezoid.
        crossing = (a * a + b * b) / np.where(same_sign, 1.0, a + b)
        per_axis = np.where(same_sign, a + b, crossing)
        return float(0.5 * np.sum(np.diff(self.t)[:, None] * per_axis))

    @property
    def delta_v(self) -> float:
        r"""Delta-v :math:`\int |u|\,dt` (Euclidean norm), nondimensional velocity.

        For burns that act in an instant, the sum of their magnitudes. A model
        that adds up its own delta-v as a state (one whose independent variable
        is not time) is read from that state.
        """
        index = getattr(self.problem.model, "delta_v_index", None)
        if index is not None:
            return float(self.end_state[index] - self.x[0, index])
        if self.impulses is not None:
            return float(np.linalg.norm(self.impulses, axis=1).sum())
        if self.knots is not None:
            return self._integrate_control(lambda u: np.linalg.norm(u, axis=1))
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
        r"""Thrust energy :math:`\int \tfrac12 |u|^2\,dt`, nondimensional.

        Infinite for burns that act in an instant, unless there are none.
        """
        if self.impulses is not None:
            return math.inf if np.any(self.impulses) else 0.0
        if self.knots is not None:
            return self._integrate_control(lambda u: 0.5 * np.sum(u * u, axis=1))
        a, b = self.u[:-1], self.u[1:]
        # Exact for a control that is linear on each interval.
        integrand = np.sum(a * a + a * b + b * b, axis=1) / 6.0
        return float(np.sum(np.diff(self.t) * integrand))

    @property
    def control_energy_m2s3(self) -> float:
        """Thrust energy, in m^2/s^3. Not a propellant measure for a chemical engine."""
        scales = self.problem.scales
        energy = self.control_energy * self.thrust_factor**2
        return energy * (1e3 * scales.AU_kms2) ** 2 * scales.TU_s

    @property
    def propellant_fraction(self) -> float | None:
        """Share of the initial mass spent as propellant; None if the model carries no mass."""
        index = getattr(self.problem.model, "mass_index", None)
        if index is None:
            return None
        return float(1.0 - self.x[-1, index] / self.x[0, index])

    def measures(self) -> dict[str, float | str]:
        """Every measure of this trajectory, in engineering units.

        The same four numbers are reported whichever cost was minimized, so that
        answers to the same problem under different costs can be compared.

        Returns
        -------
        dict
            ``minimized`` (the cost's plain-language name), ``delta_v_ms``,
            ``per_axis_effort_ms``, ``thrust_energy_m2s3`` and ``flight_days``,
            and for a model that carries mass ``propellant_fraction``.
        """
        end_cost = self.problem.end_cost
        measures: dict[str, float | str] = {
            "minimized": self.problem.cost.label if end_cost is None else end_cost.name,
            "delta_v_ms": self.delta_v_ms,
            "per_axis_effort_ms": self.control_l1_ms,
            "thrust_energy_m2s3": float(self.control_energy_m2s3),
            "flight_days": self.duration_days,
        }
        clock = getattr(self.problem.model, "independent_unit", None)
        if clock is not None:
            # The independent variable is not time, so integrals over it are
            # not the two measures below; the length of the flight in its own
            # unit is reported instead.
            del measures["per_axis_effort_ms"], measures["thrust_energy_m2s3"]
            measures[f"{clock[0]}s"] = float(self.t[-1] - self.t[0]) / clock[1]
        spent = self.propellant_fraction
        if spent is not None:
            # With a mass the control is thrust per unit of initial mass, so the
            # two figures above are total impulse per unit of initial mass.
            measures["propellant_fraction"] = spent
        model = self.problem.model
        names = getattr(model, "state_names", ())
        for name in getattr(model, "constants", None) or ():
            # A constant the solver may have chosen, nondimensional.
            measures[f"constant: {name}"] = float(self.x[0, names.index(name)])
        for total in getattr(model, "totals", ()):
            label = f"total: {total.name}" + (f" [{total.unit}]" if total.unit else "")
            measures[label] = float(self.end_state[names.index(total.name)]) * total.factor
        return measures

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the solve, for a table or a front end.

        Keys that hold a physical quantity end in its unit.

        Returns
        -------
        dict
            Everything :meth:`measures` reports, and with it: ``converged`` and
            ``status`` (the solver's own account), ``refinement`` (empty, or why
            mesh refinement stopped early; see the attribute), ``iterations``, ``nodes`` and
            ``mesh_intervals``, ``cost`` (the minimized quantity, nondimensional),
            ``departure_days``, and for burns that act in an instant ``burns``,
            a list of ``t_days``, ``delta_v_ms`` (the velocity change on each
            axis) and ``size_ms``. ``converged`` says the solver finished; it
            does not say the trajectory can be flown or is optimal, which the
            two reports do.
        """
        scales = self.problem.scales
        summary: dict[str, Any] = {
            "converged": bool(self.success),
            "status": self.status,
            "refinement": self.refinement,
            "iterations": int(self.iterations),
            "nodes": int(self.t.size),
            "mesh_intervals": int(self.mesh.size - 1),
            "cost": float(self.cost),
            **self.measures(),
            "departure_days": self.departure_phase_days,
        }
        if self.impulses is not None:
            to_ms = 1e3 * float(units.velocity_to_kms(1.0, scales))
            summary["burns"] = [
                {
                    "t_days": float(units.time_to_days(when - self.t[0], scales)),
                    "delta_v_ms": [float(v) * to_ms for v in change],
                    "size_ms": float(np.linalg.norm(change)) * to_ms,
                }
                for when, change in self.burns()
            ]
        return summary

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per node, for a table or a front end.

        Returns
        -------
        list of dict
            ``t_days`` from the start of the flight; ``state`` and ``control``
            as the solver holds them, nondimensional; ``acceleration_ms2``, the
            control in m/s^2 (for a model that carries mass, thrust per unit of
            initial mass); for a state of six or more components
            ``position_km`` and ``velocity_kms`` in the frame of the state; and
            for a model that carries mass ``mass_fraction``. These are the
            solver's nodes; the flown trajectory is in the feasibility report.
        """
        scales = self.problem.scales
        model = self.problem.model
        clock = getattr(model, "time_index", None)
        elapsed = self.t - self.t[0] if clock is None else self.x[:, clock] - self.x[0, clock]
        days = np.asarray(units.time_to_days(elapsed, scales))
        to_ms2 = 1e3 * float(units.accel_to_kms2(1.0, scales)) * self.thrust_factor
        mass = getattr(model, "mass_index", None)
        # A model whose state is not positions and velocities converts it.
        located = model.cartesian(self.t, self.x) if hasattr(model, "cartesian") else self.x
        rows = []
        for k in range(self.t.size):
            row: dict[str, Any] = {
                "t_days": float(days[k]),
                "state": [float(v) for v in self.x[k]],
                "control": [float(v) for v in self.u[k]],
                "acceleration_ms2": [float(v) * to_ms2 for v in self.u[k]],
            }
            if located.shape[1] >= 6:
                row["position_km"] = [
                    float(v) for v in np.asarray(units.length_to_km(located[k, :3], scales))
                ]
                row["velocity_kms"] = [
                    float(v) for v in np.asarray(units.velocity_to_kms(located[k, 3:6], scales))
                ]
            if mass is not None:
                row["mass_fraction"] = float(self.x[k, mass] / self.x[0, mass])
            rows.append(row)
        return rows

    @property
    def delta_v_ms(self) -> float:
        """Delta-v (Euclidean norm of the control acceleration, integrated), in m/s."""
        dv = self.delta_v * self.thrust_factor
        return 1e3 * float(units.velocity_to_kms(dv, self.problem.scales))

    @property
    def control_l1_ms(self) -> float:
        """Per-axis control effort, in m/s."""
        effort = self.control_l1 * self.thrust_factor
        return 1e3 * float(units.velocity_to_kms(effort, self.problem.scales))

    @property
    def departure_phase_days(self) -> float:
        """Departure point as days along the unpowered path from the problem's ``x0``."""
        return float(units.time_to_days(self.departure_phase, self.problem.scales))

    @property
    def duration_days(self) -> float:
        """Flight time in days."""
        clock = getattr(self.problem.model, "time_index", None)
        span = self.t[-1] - self.t[0]
        if clock is not None:
            # The independent variable is not time; the model keeps the time.
            span = self.end_state[clock] - self.x[0, clock]
        return float(units.time_to_days(span, self.problem.scales))


def _polynomial(
    nodes: NDArray[np.float64], values: NDArray[np.float64]
) -> Callable[[float], NDArray[np.float64]]:
    """Return the polynomial through values at nodes, as a function of time."""
    if nodes.size == 1:
        return lambda time: values[0]
    if nodes.size == 2:
        start, first = nodes[0], values[0]
        slope = (values[1] - first) / (nodes[1] - start)
        return lambda time: np.asarray(first + (time - start) * slope)
    weights = _barycentric_weights(nodes)

    def evaluate(time: float) -> NDArray[np.float64]:
        gap = time - nodes
        if np.any(gap == 0.0):
            return np.asarray(values[int(np.argmin(np.abs(gap)))])
        ratio = weights / gap
        return np.asarray(ratio @ values / ratio.sum())

    return evaluate


def _barycentric_weights(nodes: NDArray[np.float64]) -> NDArray[np.float64]:
    """Weights of the barycentric form of the polynomial through values at ``nodes``."""
    gaps = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(gaps, 1.0)
    return np.asarray(1.0 / gaps.prod(axis=1))


def _lagrange_matrix(
    nodes: NDArray[np.float64], points: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Matrix taking values at ``nodes`` to the polynomial through them at ``points``.

    Shape (points, nodes). One node gives a constant.
    """
    if nodes.size == 1:
        return np.ones((points.size, 1))
    gap = points[:, None] - nodes[None, :]
    exact = gap == 0.0
    ratio = _barycentric_weights(nodes) / np.where(exact, 1.0, gap)
    matrix = ratio / ratio.sum(axis=1, keepdims=True)
    # A point that sits on a node takes that node's value.
    on_node = exact.any(axis=1)
    matrix[on_node] = exact[on_node]
    return np.asarray(matrix)


def radau_points(degree: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Legendre-Gauss-Radau points and weights on :math:`[-1, 1)`.

    The points are -1 and the roots of :math:`P_{K-1} + P_K`, with :math:`P` the
    Legendre polynomials and :math:`K` the degree. The quadrature
    :math:`\int_{-1}^{1} g \approx \sum_j w_j g(s_j)` is exact for polynomials
    up to degree :math:`2K - 2`.

    Parameters
    ----------
    degree : int
        Number of points, at least 1.

    Returns
    -------
    points, weights : numpy.ndarray, shape (degree,)
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")
    series = np.zeros(degree + 1)
    series[-2:] = 1.0
    points = np.sort(np.real(np.polynomial.legendre.legroots(series)))
    points[0] = -1.0
    lower = np.polynomial.legendre.legval(points, np.eye(degree)[-1])  # P_{K-1}
    weights = (1.0 - points) / (degree * lower) ** 2
    return points, weights


def radau_matrices(
    degree: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    r"""Radau collocation on :math:`[-1, 1]`: points, weights and integration matrix.

    The state is the polynomial through its values at the Radau points and at +1.
    With :math:`D` the matrix that differentiates it at the Radau points, the
    integration matrix is the inverse of :math:`D` without its first column:

    .. math::

        x(s_{i+1}) = x(-1) + \sum_j A_{ij}\, \dot x(s_j), \qquad s_{K+1} = 1 .

    Its last row is the quadrature weights.

    Returns
    -------
    points, weights : numpy.ndarray, shape (degree,)
    integration : numpy.ndarray, shape (degree, degree)
    """
    points, weights = radau_points(degree)
    support = np.append(points, 1.0)
    bary = _barycentric_weights(support)
    gap = points[:, None] - support[None, :]
    on_node = np.arange(degree)
    gap[on_node, on_node] = 1.0
    differentiate = (bary[None, :] / bary[:degree, None]) / gap
    differentiate[on_node, on_node] = 0.0
    differentiate[on_node, on_node] = -differentiate.sum(axis=1)
    return points, weights, np.linalg.inv(differentiate[:, 1:])


def lobatto_points(degree: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Legendre-Gauss-Lobatto points and weights on :math:`[-1, 1]`.

    The points are -1, 1 and the roots of :math:`P_K'`, with :math:`P_K` the
    Legendre polynomial of the given degree :math:`K`. The quadrature is exact
    for polynomials up to degree :math:`2K - 1`.

    Parameters
    ----------
    degree : int
        Degree :math:`K`, at least 1. There are :math:`K + 1` points.

    Returns
    -------
    points, weights : numpy.ndarray, shape (degree + 1,)
    """
    if degree < 1:
        raise ValueError(f"degree must be at least 1, got {degree}")
    legendre = np.polynomial.legendre.Legendre.basis(degree)
    inside = np.sort(np.real(legendre.deriv().roots()))
    points = np.concatenate([[-1.0], inside, [1.0]])
    weights = 2.0 / (degree * (degree + 1) * legendre(points) ** 2)
    return points, weights


def birkhoff_matrix(degree: int) -> NDArray[np.float64]:
    r"""Birkhoff integration matrix on the Lobatto points.

    Given the rate of change of a state at the Lobatto points, the state itself
    follows by integrating the polynomial through those rates:

    .. math::

        x(s_i) = x(-1) + \sum_j B_{ij}\, \dot x(s_j), \qquad
        B_{ij} = \int_{-1}^{s_i} \ell_j(s)\, ds,

    with :math:`\ell_j` the Lagrange polynomials on the points. Its first row is
    zero and its last row is the Lobatto quadrature weights. Unlike a matrix that
    differentiates a polynomial, its entries stay of order one however many
    points there are, which is what keeps a transcription built on it well
    conditioned at high degree.

    Returns
    -------
    numpy.ndarray, shape (degree + 1, degree + 1)
    """
    points, _ = lobatto_points(degree)
    # Gauss quadrature that is exact for the degree of the Lagrange polynomials.
    nodes, weights = np.polynomial.legendre.leggauss(degree // 2 + 1)
    matrix = np.zeros((degree + 1, degree + 1))
    for i, end in enumerate(points):
        half = 0.5 * (end + 1.0)
        matrix[i] = half * weights @ _lagrange_matrix(points, -1.0 + half * (nodes + 1.0))
    return matrix


def bernstein_matrix(points: ArrayLike) -> NDArray[np.float64]:
    r"""Matrix from a polynomial's values at given points to its Bernstein coefficients.

    The polynomial through values at :math:`K + 1` points on :math:`[-1, 1]` can
    be written

    .. math::

        p(s) = \sum_{i=0}^{K} c_i \binom{K}{i} z^i (1 - z)^{K-i},
        \qquad z = \tfrac{1 + s}{2} .

    The basis functions are never negative and add up to one, so :math:`p` lies
    between the smallest and the largest :math:`c_i` everywhere on the interval,
    and a vector-valued :math:`p` stays inside any convex set that holds its
    coefficients. Bounding the coefficients therefore bounds the polynomial at
    every instant, not just at the points. The first coefficient is
    :math:`p(-1)` and the last is :math:`p(1)`.

    Parameters
    ----------
    points : array_like, shape (K + 1,)
        Distinct points on :math:`[-1, 1]` where the polynomial's values are given.

    Returns
    -------
    numpy.ndarray, shape (K + 1, K + 1)
        Row ``i`` gives :math:`c_i` from the values at the points.
    """
    z = 0.5 * (1.0 + np.asarray(points, dtype=np.float64))
    order = z.size - 1
    basis = np.array(
        [math.comb(order, i) * z**i * (1.0 - z) ** (order - i) for i in range(order + 1)]
    ).T
    return np.asarray(np.linalg.inv(basis))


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
    parts: list[ca.MX]  # the unknown matrices, one column per node
    variables: list[ca.MX]  # the same, each flattened
    lower: list[NDArray[np.float64]]
    upper: list[NDArray[np.float64]]
    initial: Callable[[NDArray[np.float64]], list[NDArray[np.float64]]]
    decode: Callable[[NDArray[np.float64]], NDArray[np.float64]]
    # What a fuel cost or a propellant flow charges for at the nodes, 1 x (N + 1).
    # Linear in the unknowns unless `effort_of` says otherwise.
    effort: ca.MX | None
    # The same at the solution, from the values of `variables`; None with `effort`.
    paid: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None
    # Constraints the representation needs, by name: (expression, lower, upper).
    rows: dict[str, tuple[ca.MX, NDArray[np.float64], NDArray[np.float64]]]
    # Maps the control at some points and the multipliers of `variables` and of
    # `rows` there to the multipliers of the problem's own limits: the component
    # bounds, shape (points, m), and the magnitude limit per unit of magnitude,
    # shape (points,), or None if the problem has none. The points are the nodes
    # or, for a polynomial control, samples between them.
    multipliers: Callable[
        [NDArray[np.float64], NDArray[np.float64], dict[str, NDArray[np.float64]]],
        tuple[NDArray[np.float64], NDArray[np.float64] | None],
    ]
    # For an effort that is a function of the control alone, that function, to
    # evaluate it between nodes. None for one that is linear between nodes.
    effort_of: Callable[[ca.MX], ca.MX] | None = None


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
        parts=[U],
        variables=[ca.vec(U)],
        lower=[np.tile(problem.control_lower, N + 1)],
        upper=[np.tile(problem.control_upper, N + 1)],
        initial=lambda u: [u.ravel()],
        decode=lambda values: values.reshape(N + 1, m),
        effort=None,
        paid=None,
        rows={},
        multipliers=lambda u, variables, rows: (
            variables.reshape(-1, m),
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
        p, q = np.maximum(variables.reshape(2, -1, m), 0.0)
        return np.asarray(p - q), _norm_multipliers(problem, rows)

    return _Controls(
        U=P - Q,
        parts=[P, Q],
        variables=[ca.vec(P), ca.vec(Q)],
        lower=[zeros, zeros],
        upper=[np.tile(problem.control_upper, N + 1), np.tile(-problem.control_lower, N + 1)],
        initial=lambda u: [np.maximum(u, 0.0).ravel(), np.maximum(-u, 0.0).ravel()],
        decode=decode,
        effort=ca.sum1(P + Q),
        paid=lambda values: np.asarray(values.reshape(2, N + 1, m).sum(axis=(0, 2))),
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
        count = u.shape[0]
        box = rows["box"].reshape(count, m) if "box" in rows else np.zeros((count, m))
        throttle = np.maximum(variables[:count], 0.0)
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
        return box, None if problem.control_norm_max is None else np.zeros(count)

    return _Controls(
        U=U,
        parts=[G, D],
        variables=[ca.vec(G), ca.vec(D)],
        # The direction needs no bounds of its own: the unit-length constraint
        # confines it. Bounds at +-1 would coincide with that constraint whenever
        # the direction lies along an axis, which stalls an interior-point solver.
        lower=[np.full(N + 1, problem.control_norm_min or 0.0), np.full((N + 1) * m, -np.inf)],
        upper=[np.full(N + 1, limit), np.full((N + 1) * m, np.inf)],
        initial=initial,
        decode=decode,
        effort=G,
        paid=lambda values: np.asarray(values[: N + 1]),
        rows=rows,
        multipliers=multipliers,
    )


def _controls(problem: Problem, N: int) -> _Controls:
    r"""Choose the control representation that makes the problem smooth.

    A fuel cost needs the thrust it charges for as a smooth expression, and so
    does a model that carries mass, for its propellant flow. One engine pays for
    the thrust's magnitude: a throttle and a direction. A thruster per axis pays
    for each component's magnitude: positive and negative parts. An engine at
    constant power pays for thrust energy, which is smooth as it stands. With a
    smallest thrust while firing it pays for :math:`a \max(a, F_{min}) / 2`
    in the thrust's size :math:`a`, carried as an unknown of its own above both
    pieces.
    """
    m = problem.model.control_dim
    paid = getattr(problem.model, "effort", None)
    if paid == "pulsed":
        return _pulsed_controls(problem, N)
    if paid == "energy":
        if problem.cost is not Cost.CONTROL_ENERGY:
            raise ValueError(
                "an engine at constant power spends propellant on thrust energy: "
                "minimize it with Cost.CONTROL_ENERGY, the only cost supported for it"
            )
        controls = _direct_controls(problem, N)
        controls.effort_of = lambda U: 0.5 * ca.sum1(U * U)
        controls.effort = controls.effort_of(controls.U)
        if problem.control_norm_max is not None:
            controls.rows["norm"] = (
                ca.sum1(controls.U * controls.U).T,
                np.zeros(N + 1),
                np.full(N + 1, problem.control_norm_max**2),
            )
        return controls
    if m > 1 and (
        (paid == "per_axis" and problem.cost is Cost.DELTA_V)
        or (paid == "magnitude" and problem.cost is Cost.L1_CONTROL)
    ):
        raise ValueError(
            "the cost and the model's thrusters disagree on what propellant is spent on: "
            "use Cost.DELTA_V with one engine and Cost.L1_CONTROL with a thruster per axis"
        )
    if paid is not None and problem.cost is Cost.CONTROL_ENERGY:
        # Thrust energy charges for net thrust only, so a vehicle could shed mass
        # for nothing by firing opposing thrusters, and the optimum does.
        raise ValueError(
            "thrust energy is not supported as a cost for a model that carries mass; "
            "minimize propellant with Cost.DELTA_V or Cost.L1_CONTROL, or time with Cost.TIME"
        )
    if problem.control_norm_min and (m == 1 or paid == "per_axis"):
        raise ValueError(
            "a lowest thrust magnitude needs one engine that can point anywhere, "
            "not a thruster per axis or a single control component"
        )
    if m > 1 and (problem.cost is Cost.DELTA_V or paid == "magnitude" or problem.control_norm_min):
        # A lowest magnitude is a bound on the throttle, whatever the cost.
        return _throttle_controls(problem, N)
    if problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V) or paid is not None:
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


def _pulsed_controls(problem: Problem, N: int) -> _Controls:
    r"""Use a throttle in two parts and a direction, for an engine with a floor.

    The engine pays :math:`E = a \max(a, F) / 2` for a thrust of size
    :math:`a` and a floor :math:`F`: a straight line up to the floor and a
    parabola above it. The throttle is carried as :math:`a = p + r` with
    :math:`0 \le p \le F` and :math:`r \ge 0`, and

    .. math::

        E = \tfrac12 F p + F r + \tfrac12 r^2 .

    A unit of :math:`p` costs :math:`F / 2` and a unit of :math:`r` at least
    :math:`F`, so wherever propellant is worth saving the first part fills
    before the second starts, and then :math:`E` is the engine's law exactly:
    :math:`\tfrac12 F a` below the floor and :math:`\tfrac12 a^2` above. It is
    smooth, and its only limits are bounds on separate unknowns, so nothing
    is degenerate where the engine is off or sits on the floor. (Carried as an
    unknown :math:`E` above two rows, :math:`E \ge a^2 / 2` and
    :math:`E \ge F a / 2`, the same law has three limits active on two
    unknowns wherever the engine is off, and an interior-point method
    converges through that only from close by.)
    """
    floor = float(getattr(problem.model, "min_thrust", 0.0))
    if problem.cost not in (Cost.END, Cost.TIME):
        raise ValueError(
            "an engine with a smallest thrust spends propellant on a pulsed flow: minimize "
            "the propellant as a cost at the end (Cost.END on minus the final mass) or the time"
        )
    m = problem.model.control_dim
    base = _throttle_controls(problem, N)
    G = base.parts[0]
    # The sharp law, exactly and smoothly: the throttle in two parts, the part
    # up to the floor and the part above it, each paid for at its own rate.
    limit = float(base.upper[0][0])
    within = min(floor, limit)
    P = ca.MX.sym("P", 1, N + 1)
    R = ca.MX.sym("R", 1, N + 1)
    D = base.parts[1]
    U = ca.substitute(base.U, G, P + R)
    rows = {
        name: (ca.substitute(expression, G, P + R), low, high)
        for name, (expression, low, high) in base.rows.items()
    }
    E = 0.5 * floor * P + R * (floor + 0.5 * R)

    def initial(u: NDArray[np.float64]) -> list[NDArray[np.float64]]:
        size, direction = base.initial(u)
        below = np.minimum(size, within)
        return [below, size - below, direction]

    def parts_of(values: NDArray[np.float64]) -> tuple[Any, Any, Any]:
        points = values.size // (2 + m)
        return values[:points], values[points : 2 * points], values[2 * points :]

    def decode(values: NDArray[np.float64]) -> NDArray[np.float64]:
        below, above, direction = parts_of(values)
        return np.asarray(base.decode(np.concatenate([below + above, direction])))

    def paid(values: NDArray[np.float64]) -> NDArray[np.float64]:
        below, above, _ = parts_of(values)
        return np.asarray(0.5 * floor * below + above * (floor + 0.5 * above))

    def multipliers(
        u: NDArray[np.float64],
        variables: NDArray[np.float64],
        rows: dict[str, NDArray[np.float64]],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
        below, above, direction = parts_of(variables)
        # The limit on the thrust's size is the upper bound of whichever part
        # reaches it: the part above the floor, or the first if the limit is
        # no higher than the floor.
        reaching = above if limit > floor else below
        return base.multipliers(u, np.concatenate([reaching, direction]), rows)

    return _Controls(
        U=U,
        parts=[P, R, D],
        variables=[ca.vec(P), ca.vec(R), ca.vec(D)],
        lower=[np.zeros(N + 1), np.zeros(N + 1), base.lower[1]],
        upper=[np.full(N + 1, within), np.full(N + 1, limit - within), base.upper[1]],
        initial=initial,
        decode=decode,
        effort=E,
        paid=paid,
        rows=rows,
        multipliers=multipliers,
    )


def _rates(f: ca.Function, count: int, t: ca.MX, x: ca.MX, u: ca.MX, paid: ca.MX | None) -> ca.MX:
    """Evaluate the dynamics at ``count`` points, with the thrust paid for where needed."""
    if f.n_in() == 3:
        return f.map(count)(t, x, u)
    assert paid is not None
    return f.map(count)(t, x, u, paid)


def _between_rows(
    controls: _Controls, sample: NDArray[np.float64]
) -> dict[str, tuple[ca.MX, NDArray[np.float64], NDArray[np.float64]]]:
    """Restate a representation's limits for a polynomial control between its nodes.

    A polynomial control can swing past its limits between nodes, and a cost that
    adds up node values would not see it. ``sample``, shape (nodes, points),
    takes node values to quantities that confine the polynomial between the
    nodes: its Bernstein coefficients. Each bounded unknown and each limit on
    the control gets the same bounds on them.
    """
    count = sample.shape[1]
    weights = ca.DM(sample)
    rows = {}

    def free(
        low: NDArray[np.float64], high: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # A quantity pinned at its nodes is pinned between them already; saying
        # so again would only add equations that repeat others.
        pinned = low == high
        return np.where(pinned, -np.inf, low), np.where(pinned, np.inf, high)

    for index, part in enumerate(controls.parts):
        size = part.shape[0]
        low, high = controls.lower[index][:size], controls.upper[index][:size]
        if np.all(np.isinf(low)) and np.all(np.isinf(high)):
            continue
        low, high = free(low, high)
        rows[f"part {index}"] = (
            ca.vec(ca.mtimes(part, weights)),
            np.tile(low, count),
            np.tile(high, count),
        )
    sampled = ca.mtimes(controls.U, weights)
    size = sampled.shape[0]
    if "box" in controls.rows:
        _, low, high = controls.rows["box"]
        rows["box"] = (ca.vec(sampled), np.tile(low[:size], count), np.tile(high[:size], count))
    if "norm" in controls.rows:
        _, low, high = controls.rows["norm"]
        rows["norm"] = (
            ca.sum1(sampled * sampled).T,
            np.tile(low[:1], count),
            np.tile(high[:1], count),
        )
    return rows


def _between_multipliers(
    controls: _Controls,
    rows: dict[str, NDArray[np.float64]],
    sampled: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Map the multipliers of :func:`_between_rows` to those of the problem's limits."""
    count = sampled.shape[0]
    like_variables = np.concatenate(
        [
            rows.get(f"part {index}", np.zeros(part.shape[0] * count))
            for index, part in enumerate(controls.parts)
        ]
    )
    like_rows = {name: values for name, values in rows.items() if name in ("box", "norm")}
    return controls.multipliers(sampled, like_variables, like_rows)


def minimize_over_controls(
    problem: Problem, q: ArrayLike, start: ArrayLike
) -> NDArray[np.float64]:
    r"""Minimize :math:`F(u) + q \cdot u` over a problem's allowed controls.

    :math:`F` is the integrand of the problem's cost. It does not include what a
    model that carries mass adds through its propellant flow. The controls are represented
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
    if problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V):
        assert controls.effort is not None
        cost = controls.effort
    elif problem.cost is Cost.CONTROL_ENERGY:
        cost = 0.5 * ca.sumsqr(U)
    elif problem.cost is Cost.END:
        # A cost on the final state has no integrand.
        cost = ca.MX(0.0)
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


@dataclass(frozen=True)
class Scaling:
    """Typical sizes of a problem's unknowns, used to bring them all near one.

    The solver works with each unknown divided by its size. Nothing about the
    problem or its answer changes; what changes is how hard the solver finds
    it. A low Earth orbit in Earth-Moon units has positions near 0.02,
    velocities near 8 and a period near 0.01, and a solver that treats a step
    of 0.01 alike in all three makes slow work of it.

    Parameters
    ----------
    state : array_like, shape (n,)
        Typical size of each state component, positive.
    control : float
        Typical size of the control.
    time : float
        Typical flight time.
    rows : bool
        Also scale each constraint and the cost, from their derivatives at the
        starting guess: a constraint whose largest derivative with respect to
        the scaled unknowns is outside ``band`` is divided by it.
    band : tuple of float
        Sizes inside this band are left alone, by :func:`auto_scaling` and for
        the constraints. A problem already near unit size is then solved exactly
        as it would be without scaling.
    """

    state: NDArray[np.float64]
    control: float = 1.0
    time: float = 1.0
    rows: bool = True
    band: tuple[float, float] = (1e-2, 1e2)

    def __post_init__(self) -> None:
        state = np.array(self.state, dtype=np.float64)
        sizes = np.concatenate([state, [self.control, self.time]])
        if state.ndim != 1 or not (np.all(np.isfinite(sizes)) and np.all(sizes > 0.0)):
            raise ValueError("every size must be finite and positive")
        if not 0.0 < self.band[0] <= 1.0 <= self.band[1]:
            raise ValueError(f"band must satisfy 0 < low <= 1 <= high, got {self.band}")
        state.flags.writeable = False
        object.__setattr__(self, "state", state)

    @property
    def trivial(self) -> bool:
        """Whether every size is one, so that nothing is scaled."""
        return bool(np.all(self.state == 1.0) and self.control == 1.0 and self.time == 1.0)

    def summary(self) -> dict[str, Any]:
        """Return the sizes as plain numbers, nondimensional."""
        return {
            "state": [float(v) for v in self.state],
            "control": float(self.control),
            "time": float(self.time),
            "rows": bool(self.rows),
        }


def auto_scaling(
    problem: Problem, guess: Guess, *, band: tuple[float, float] = (1e-2, 1e2), rows: bool = True
) -> Scaling:
    """Read a problem's typical sizes from its bounds and its starting guess.

    Positions share one size, the largest distance from the origin along the
    guess, and velocities share another, so the geometry is not distorted. Any
    other state component (a mass, a constant, a total) takes the larger of its
    start bounds and its largest value along the guess. The control takes its
    largest bound and the time the guess's duration. A size inside ``band`` is
    set to one.

    Parameters
    ----------
    problem : Problem
        The problem to be solved.
    guess : Guess
        The starting guess.
    band : tuple of float
        Sizes between these two values are left at one.
    rows : bool
        Passed on to :class:`Scaling`.

    Returns
    -------
    Scaling
    """
    half = position_dim(problem.model)
    reach = np.abs(guess.x).max(axis=0)
    state = reach.copy()
    state[:half] = float(np.linalg.norm(guess.x[:, :half], axis=1).max())
    state[half : 2 * half] = float(np.linalg.norm(guess.x[:, half : 2 * half], axis=1).max())
    if problem.start_lower is not None and problem.start_upper is not None:
        free = problem.start_free
        bound = np.maximum(np.abs(problem.start_lower), np.abs(problem.start_upper))
        state[free] = np.maximum(state[free], bound[free])
    control = float(np.maximum(np.abs(problem.control_lower), np.abs(problem.control_upper)).max())
    if problem.control_norm_max is not None:
        control = min(control, problem.control_norm_max)
    time = float(guess.t[-1] - guess.t[0])

    def settle(size: float) -> float:
        return 1.0 if band[0] <= size <= band[1] or not size > 0.0 else float(size)

    return Scaling(
        state=np.array([settle(float(v)) for v in state]),
        control=settle(control),
        time=settle(time),
        rows=rows,
        band=band,
    )


@dataclass
class _Transcription:
    """One phase as a nonlinear program: unknowns, bounds, rows and a decoder."""

    w: ca.MX
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    initial: NDArray[np.float64]
    sizes: NDArray[np.float64]
    rows: _Rows
    constraints: ca.MX
    objective: ca.MX
    start: ca.MX  # the state the phase starts from
    end: ca.MX  # the state it ends in, after any last burn
    start_time: ca.MX
    duration: ca.MX
    nodes: int  # state nodes, each a column of n unknowns at the front of w
    time_index: int  # where the duration sits in w
    expand: bool
    finish: Callable[..., Solution]


def _solve_program(
    w: ca.MX,
    objective: ca.MX,
    constraints: ca.MX,
    bounds: tuple[NDArray[np.float64], ...],
    initial: NDArray[np.float64],
    sizes: NDArray[np.float64],
    *,
    scale_rows: bool = True,
    band: tuple[float, float] = (1e-2, 1e2),
    expand: bool,
    tol: float,
    max_iter: int,
    max_seconds: float | None,
    verbose: bool,
    warm_start: bool | str,
    engine: str = "ipopt",
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], str, int]:
    """Solve a nonlinear program with the chosen engine, scaled if asked.

    Returns the unknowns, the multipliers of their bounds and of the rows, all
    in the program's own units whatever the scaling, then the return status
    in IPOPT's words and the iteration count.
    """
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {engine!r}")
    lbw, ubw, lbg, ubg = bounds
    # --- Solve ------------------------------------------------------------------
    options: dict[str, Any] = {
        # Expanding to scalar operations is faster, but a spline cannot be expanded.
        "expand": expand,
        "print_time": False,
        "ipopt.tol": tol,
        "ipopt.max_iter": max_iter,
        "ipopt.print_level": 5 if verbose else 0,
        "ipopt.sb": "yes",
        # A trial step into a region where the model has no value (a square
        # root of a negative number, say) is routine: IPOPT shortens the step.
        # CasADi's warning about each one is only shown when asked for.
        "show_eval_warnings": verbose,
    }
    # IPOPT's default starting barrier parameter, 0.1, suits costs of order 100.
    # These problems are nondimensional with costs of order one, and at 0.1 the
    # barrier outweighs the cost: the first iterations fling the controls off
    # their bounds and away from the guess. Starting two orders lower keeps the
    # iterates near the guess; a warm start goes lower still and keeps the guess
    # on its bounds.
    #
    # A warm start has only the guess's values, not its multipliers. IPOPT's own
    # warm start would take the multipliers as zero, which is far from a central
    # point at any barrier parameter: re-solving an answer on its own mesh then
    # took over 500 iterations. Instead IPOPT estimates them: the bound
    # multipliers from the barrier parameter (z = mu / s) and the constraint
    # multipliers by least squares, with the iterate pushed only 1e-8 off its
    # bounds. The same re-solve then takes 60 iterations, and a refinement
    # pass that halves every interval five times fewer. At mu = 1e-4 that
    # halved pass wandered off; 1e-6 holds it near the answer.
    #
    # Holding near the answer is wrong when the answer is far off, as on a mesh
    # too coarse for the flight. Then a warm start from the values alone, with
    # the multipliers at zero, lets the solver range farther; refinement tries
    # it after the warm start above fails and before a cold start.
    if warm_start == "values":
        options |= {
            "ipopt.warm_start_init_point": "yes",
            "ipopt.mu_init": 1e-4,
            "ipopt.warm_start_bound_push": 1e-8,
            "ipopt.warm_start_bound_frac": 1e-8,
            "ipopt.warm_start_slack_bound_push": 1e-8,
            "ipopt.warm_start_slack_bound_frac": 1e-8,
            "ipopt.warm_start_mult_bound_push": 1e-8,
        }
    elif warm_start:
        options |= {
            "ipopt.mu_init": 1e-6,
            "ipopt.bound_push": 1e-8,
            "ipopt.bound_frac": 1e-8,
            "ipopt.slack_bound_push": 1e-8,
            "ipopt.slack_bound_frac": 1e-8,
            "ipopt.bound_mult_init_method": "mu-based",
            "ipopt.constr_mult_init_max": 1e6,
        }
    else:
        options["ipopt.mu_init"] = 1e-3
    if max_seconds is not None:
        if not max_seconds > 0.0:
            raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
        options["ipopt.max_wall_time"] = float(max_seconds)
    if engine == "sleqp" and not ca.has_nlpsol("sleqp"):
        raise SolverError("this build of CasADi does not include the SLEQP engine")
    if engine == "sleqp":
        # A trust-region method: each step is the best one inside a region
        # whose size it adapts, so no step is longer than the model can be
        # trusted for. It starts from the guess as it stands, so a warm start
        # needs nothing more.
        options = {
            "expand": expand,
            "print_time": False,
            "print_level": 5 if verbose else 0,
            "max_iter": max_iter,
            "show_eval_warnings": verbose,
            "sleqp": {"stat_tol": tol, "feas_tol": tol, "slack_tol": tol},
        }
        if max_seconds is not None:
            options["max_wall_time"] = float(max_seconds)

    def run(
        nlp: dict[str, Any], x0: Any, lbx: Any, ubx: Any, lbg: Any, ubg: Any
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], str, int]:
        if engine == "scp":
            return _sequential_convex(
                nlp,
                (x0, lbx, ubx, lbg, ubg),
                tol=tol,
                max_iter=max_iter,
                max_seconds=max_seconds,
                expand=expand,
                verbose=verbose,
            )
        solver = ca.nlpsol("collocation", engine, nlp, options)
        result = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        stats = solver.stats()
        status = str(stats["return_status"])
        if engine != "ipopt":
            status = _in_ipopts_words(status)
        return (
            np.array(result["x"]).ravel(),
            np.array(result["lam_x"]).ravel(),
            np.array(result["lam_g"]).ravel(),
            status,
            int(stats["iter_count"]),
        )

    try:
        if np.all(sizes == 1.0):
            nlp = {"x": w, "f": objective, "g": constraints}
            values, lam_w, lam_g, status, iterations = run(nlp, initial, lbw, ubw, lbg, ubg)
        else:
            # The solver's unknowns are the program's divided by their sizes.
            program = ca.Function("program", [w], [objective, constraints])
            scaled = ca.MX.sym("scaled", w.numel())
            f, g = program(scaled * ca.DM(sizes))
            row_sizes = np.ones(g.numel())
            cost_size = 1.0
            if scale_rows:
                # Each row, and the cost, divided by its largest derivative at
                # the guess when that is outside the band.
                low, high = band
                slopes = ca.Function(
                    "slopes", [scaled], [ca.jacobian(g, scaled), ca.gradient(f, scaled)]
                )
                jacobian, gradient = slopes(initial / sizes)
                steepest = np.abs(jacobian.sparse()).max(axis=1).toarray().ravel()
                outside = (steepest > high) | ((steepest < low) & (steepest > 0.0))
                row_sizes = np.where(outside, steepest, 1.0)
                top = float(np.abs(np.array(gradient)).max())
                if top > high or 0.0 < top < low:
                    cost_size = top
            nlp = {"x": scaled, "f": f / cost_size, "g": g / ca.DM(row_sizes)}
            values, lam_w, lam_g, status, iterations = run(
                nlp, initial / sizes, lbw / sizes, ubw / sizes, lbg / row_sizes, ubg / row_sizes
            )
            values = values * sizes
            lam_w = lam_w * cost_size / sizes
            lam_g = lam_g * cost_size / row_sizes
    except RuntimeError as error:
        raise SolverError(str(error)) from error
    return values, lam_w, lam_g, status, iterations


def _sequential_convex(
    nlp: dict[str, Any],
    start: tuple[Any, Any, Any, Any, Any],
    *,
    tol: float,
    max_iter: int,
    max_seconds: float | None,
    expand: bool,
    verbose: bool,
    radius: float = 0.1,
    penalty: float = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], str, int]:
    """Solve a nonlinear program as a sequence of convex ones.

    At each iterate the rows are replaced by their linearization and the cost
    by its linear part, plus its own curvature when that is convex; the step
    minimizes this model inside a box of half-width ``radius`` around the
    iterate. Rows may be missed at the price ``penalty`` per unit, so every
    subproblem has an answer, and a step is kept when the true cost plus
    priced misses fell by a fair share of what the model promised. The box
    grows after a good step and shrinks after a poor one. Each subproblem is
    a linear or convex quadratic program, solved by HiGHS.

    Returns the unknowns, the multipliers of their bounds and of the rows,
    the status in IPOPT's words and the number of accepted steps.
    """
    x, f, g = nlp["x"], nlp["f"], nlp["g"]
    n, m = x.numel(), g.numel()
    x0, lbx, ubx, lbg, ubg = (np.asarray(part, dtype=float).ravel() for part in start)
    jacobian = ca.jacobian(g, x)
    hessian = ca.hessian(f, x)[0]
    values = ca.Function("values", [x], [f, g])
    slopes = ca.Function("slopes", [x], [ca.gradient(f, x), jacobian, hessian])
    if expand:
        values, slopes = values.expand(), slopes.expand()
    free = ca.diag(ca.DM((ubx > lbx).astype(float)))
    # The step, then what each row is missed by, above and below.
    rows = ca.horzcat(jacobian.sparsity(), ca.Sparsity.diag(m), ca.Sparsity.diag(m))
    quiet: dict[str, Any] = {"error_on_fail": False, "highs": {"output_flag": False}}
    linear = ca.conic("linear", "highs", {"a": rows}, quiet)
    curved = ca.diagcat(
        (free @ ca.DM(hessian.sparsity()) @ free).sparsity(), ca.Sparsity(2 * m, 2 * m)
    )
    # HiGHS is dependable on linear programs; its quadratic solver stalls on
    # some of these, so a subproblem with curvature goes to an interior-point
    # method, tightly converged.
    inner: dict[str, Any] = {"print_level": 0, "sb": "yes", "tol": 1e-11, "max_iter": 500}
    quadratic = ca.conic(
        "quadratic",
        "nlpsol",
        {"a": rows, "h": curved},
        {
            "error_on_fail": False,
            "nlpsol": "ipopt",
            "nlpsol_options": {"ipopt": inner, "print_time": False},
        },
    )
    eye = ca.DM.eye(m)

    def missed(at: NDArray[np.float64]) -> float:
        return float(np.sum(np.maximum(lbg - at, 0.0) + np.maximum(at - ubg, 0.0)))

    def worst(at: NDArray[np.float64]) -> float:
        return float(np.max(np.maximum(np.maximum(lbg - at, 0.0), at - ubg), initial=0.0))

    def evaluate(at: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        cost, row_values = values(at)
        return float(cost), np.array(row_values).ravel()

    z = np.clip(x0, lbx, ubx)
    cost, at_rows = evaluate(z)
    lam_x, lam_g = np.zeros(n), np.zeros(m)
    started = time.monotonic()
    convex: bool | None = None
    # A stationary point leaves nothing on the box: the multipliers of the
    # box's own sides are what is left of the gradient.
    stationary = 10.0 * max(tol, 1e-6)
    for iteration in range(1, max_iter + 1):
        if max_seconds is not None and time.monotonic() - started > max_seconds:
            return z, lam_x, lam_g, TIMED_OUT, iteration - 1
        slope_values = slopes(z)
        gradient = np.array(slope_values[0]).ravel()
        slope, curvature = slope_values[1], slope_values[2]
        # An unknown held at one value (a fixed flight time, say) cannot move,
        # so the cost's curvature along it is no part of the model.
        curvature = free @ curvature @ free
        if convex is None:
            # The cost's own curvature is kept only if it is convex: a cost
            # that bends the other way would make the subproblem nonconvex.
            convex = bool(
                hessian.nnz() > 0
                and n <= 4000
                and np.linalg.eigvalsh(np.array(curvature)).min() >= -1e-10
            )
        before = missed(at_rows)
        while True:
            if not np.isfinite(gradient).all() or radius < 1e-9:
                return z, lam_x, lam_g, "Not_Solved (no step improves the model)", iteration - 1
            program: dict[str, Any] = {
                "g": np.concatenate([gradient, np.full(2 * m, penalty)]),
                "a": ca.horzcat(slope, eye, -eye),
                "lbx": np.concatenate([np.maximum(lbx - z, -radius), np.zeros(2 * m)]),
                "ubx": np.concatenate([np.minimum(ubx - z, radius), np.full(2 * m, np.inf)]),
                "lba": lbg - at_rows,
                "uba": ubg - at_rows,
            }
            if convex:
                answer = quadratic(h=ca.diagcat(curvature, ca.DM(2 * m, 2 * m)), **program)
            else:
                answer = linear(**program)
            full = np.array(answer["x"]).ravel()
            if not np.isfinite(full).all():
                raise RuntimeError("the convex subproblem was not solved")
            step, still_missed = full[:n], float(full[n:].sum())
            if still_missed > tol and penalty < 1e7:
                # Is the price too low, or can no step this short do better?
                program["g"] = np.concatenate([np.zeros(n), np.ones(2 * m)])
                least = float(np.array(linear(**program)["x"]).ravel()[n:].sum())
                if still_missed - least > 0.1 * (before - least) + tol:
                    penalty *= 10.0
                    continue
            trial = np.clip(z + step, lbx, ubx)
            step = trial - z
            # What the linear rows say of the step taken, not what the inner
            # solver reports: its answer is only as exact as its tolerance.
            still_missed = missed(at_rows + np.array(slope @ step).ravel())
            bend = 0.5 * float(step @ np.array(curvature @ step).ravel()) if convex else 0.0
            promised = -(float(gradient @ step) + bend) + penalty * (before - still_missed)
            trial_cost, trial_rows = evaluate(trial)
            gained = cost + penalty * before - trial_cost - penalty * missed(trial_rows)
            share = gained / promised if promised > 0.0 else (1.0 if gained >= 0.0 else -1.0)
            longest = float(np.abs(step).max())
            bounds = np.array(answer["lam_x"]).ravel()[:n]
            on_box = ((step <= -radius * (1 - 1e-9)) & (lbx - z < -radius)) | (
                (step >= radius * (1 - 1e-9)) & (ubx - z > radius)
            )
            left = float(np.abs(bounds[on_box]).max()) if on_box.any() else 0.0
            if verbose:
                print(
                    f"{iteration:5d} cost {cost:.8e} missed {before:.1e} promised {promised:.1e}"
                    f" share {share:5.2f} step {longest:.1e} radius {radius:.1e} left {left:.1e}"
                )
            # A promise within rounding of nothing is no step at all.
            if promised <= 1e-11 * (1.0 + abs(cost)) or share >= 1e-4:
                break
            radius *= 0.25
        z, cost, at_rows = trial, trial_cost, trial_rows
        lam_x, lam_g = bounds, np.array(answer["lam_a"]).ravel()
        if share > 0.75 and longest >= radius * (1 - 1e-9):
            radius = min(2.0 * radius, 10.0)
        elif share < 0.25:
            radius *= 0.5
        settled = longest <= np.sqrt(tol) or promised <= 1e-2 * tol * (1.0 + abs(cost))
        if worst(at_rows) <= tol and left <= stationary and settled:
            return z, lam_x, lam_g, "Solve_Succeeded", iteration
    return z, lam_x, lam_g, "Maximum_Iterations_Exceeded", max_iter


def _in_ipopts_words(status: str) -> str:
    """Translate another engine's return status into the ones the package reads.

    The engine's own word is what counts: its success flag is also set when
    it stops at an iteration limit.
    """
    lowered = status.lower()
    if lowered == "optimal":
        return "Solve_Succeeded"
    if "time" in lowered:
        return TIMED_OUT
    if "iteration" in lowered:
        return "Maximum_Iterations_Exceeded"
    return f"Not_Solved ({status})"


def _transcribe(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int,
    *,
    method: str,
    degree: int,
    scaling: Scaling | None = None,
    linked: bool = False,
) -> _Transcription:
    """Turn a problem into a nonlinear program on a fixed mesh, without solving it.

    ``linked`` says the phase follows another: its start state and start time
    are then unknowns for a linkage row to tie down, instead of the problem's
    ``x0`` and ``t0``.
    """
    tau = _mesh(mesh)
    N = tau.size - 1  # mesh intervals
    n, m = problem.model.state_dim, problem.model.control_dim
    if guess.x.shape[1] != n or guess.u.shape[1] != m:
        raise ValueError(f"guess must have {n} state and {m} control columns")
    if method not in ("hermite_simpson", "radau", "birkhoff"):
        raise ValueError(
            f"method must be 'hermite_simpson', 'radau' or 'birkhoff', got {method!r}"
        )
    if method != "hermite_simpson" and degree < 2:
        raise ValueError(f"degree must be at least 2, got {degree}")
    impulsive = bool(getattr(problem.model, "impulsive", False))
    if impulsive and problem.cost not in (Cost.L1_CONTROL, Cost.DELTA_V):
        raise ValueError(
            "burns that act in an instant need a fuel cost: Cost.DELTA_V for one "
            "engine, or Cost.L1_CONTROL for a thruster on each axis"
        )
    t0 = problem.t0
    free = problem.start_free
    lower, upper = problem.control_lower, problem.control_upper

    # --- Nodes ------------------------------------------------------------------
    # State nodes as fractions of the flight, the nodes that bound mesh intervals,
    # and how many of the nodes carry a control.
    knots: NDArray[np.intp] | None
    if method in ("radau", "birkhoff"):
        # Each interval holds `degree` nodes of its own and ends on the first
        # node of the next. Radau's points stop short of the interval's end, and
        # the last node carries no control. Lobatto's include both ends.
        points = radau_points(degree)[0] if method == "radau" else lobatto_points(degree)[0][:-1]
        knots = np.arange(0, N * degree + 1, degree)
        control_count = N * degree + (method == "birkhoff")
        inside = tau[:-1, None] + np.diff(tau)[:, None] * 0.5 * (points + 1.0)
        fractions = np.append(inside.ravel(), 1.0)
    else:
        fractions, knots, control_count = tau, None, N + 1
    P = fractions.size - 1  # index of the last node
    knot_nodes = np.arange(P + 1) if knots is None else knots

    # --- Unknowns ---------------------------------------------------------------
    X = ca.MX.sym("X", n, P + 1)
    T = ca.MX.sym("T")  # flight time, tf - t0
    X_from = X  # each node as the start of what follows it
    X_end = X[:, P]
    if impulsive:
        # The unknowns are a velocity change at every mesh point, and there is no
        # thrust between them. X holds the state on arrival at each node. The
        # interval that starts at a mesh point starts from the state after its
        # burn, and the end conditions apply after the last burn.
        controls = _controls(problem, N)
        U = ca.MX.zeros(m, control_count)
        lift = ca.mtimes(ca.DM(np.asarray(problem.model.kick_matrix)), controls.U)  # type: ignore[attr-defined]
        place = np.zeros((N, P + 1))
        place[np.arange(N), knot_nodes[:-1]] = 1.0
        X_from = X + ca.mtimes(lift[:, :N], ca.DM(place))
        X_end = X[:, P] + lift[:, N]
    else:
        controls = _controls(problem, control_count - 1)
        U = controls.U
    window = problem.departure_window
    phase = ca.MX.sym("phase") if window is not None else ca.MX(0.0)
    if linked and window is not None:
        raise ValueError("a phase that follows another cannot have a departure window")
    # A phase that follows another starts when and where that one ends: its
    # start time is an unknown, tied to the earlier phase by a linkage row.
    t_start = ca.MX.sym("t_start") if linked else ca.MX(t0)
    # Birkhoff's own unknowns: the state's rate of change at every node of every
    # interval. A node shared by two intervals has one for each.
    local = (np.arange(N)[:, None] * degree + np.arange(degree + 1)[None, :]).ravel()
    V = ca.MX.sym("V", n, local.size if method == "birkhoff" else 0)
    w = ca.vertcat(
        ca.vec(X),
        *controls.variables,
        T,
        *([phase] if window is not None else []),
        *([t_start] if linked else []),
        ca.vec(V),
    )
    # After the states and controls come the flight time and, if there is one,
    # the departure phase.
    first_tail = n * (P + 1) + sum(variable.numel() for variable in controls.variables)
    tail = 1 + (window is not None) + linked

    # --- Dynamics defects and cost ----------------------------------------------
    f = dynamics_function(problem.model)
    fuel_cost = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
    running_fuel = fuel_cost and not impulsive  # a fuel cost that accrues over time
    # The thrust a fuel cost or a propellant flow charges for.
    paid = None if impulsive else controls.effort
    t_nodes = t_start + phase + _row(fractions) * T
    Xb = X[:, 1:]
    Xc = None  # states at interval midpoints, where Hermite-Simpson also has them
    dynamics = None  # Birkhoff's link between its rates and the model
    if method == "birkhoff":
        # The rates must equal the model's dynamics at their nodes, and on each
        # interval the state at node i is the state at the interval's start plus
        # the integral of the polynomial through the rates.
        _, quadrature = lobatto_points(degree)
        integration = birkhoff_matrix(degree)
        pick = np.zeros((P + 1, local.size))
        pick[local, np.arange(local.size)] = 1.0
        select = ca.DM(pick)
        X_local = ca.mtimes(X, select)
        if impulsive:
            first = np.zeros((N, local.size))
            first[np.arange(N), np.arange(N) * (degree + 1)] = 1.0
            X_local = X_local + ca.mtimes(lift[:, :N], ca.DM(first))
        F = _rates(
            f,
            local.size,
            ca.mtimes(t_nodes, select),
            X_local,
            ca.mtimes(U, select),
            None if paid is None else ca.mtimes(paid, select),
        )
        dynamics = V - F
        start = np.zeros((P + 1, P))
        start[np.repeat(knot_nodes[:-1], degree), np.arange(P)] = 1.0
        accumulate = np.zeros((local.size, P))
        node_weights = np.zeros(P + 1)
        for k in range(N):
            half_length = 0.5 * (tau[k + 1] - tau[k])
            rates = slice(k * (degree + 1), (k + 1) * (degree + 1))
            accumulate[rates, k * degree : (k + 1) * degree] = half_length * integration[1:].T
            node_weights[k * degree : (k + 1) * degree + 1] += half_length * quadrature
        defects = Xb - ca.mtimes(X_from, ca.DM(start)) - T * ca.mtimes(V, ca.DM(accumulate))
        defect_owner = np.repeat(np.arange(P) // degree, n)
        dynamics_owner = np.repeat(np.repeat(np.arange(N), degree + 1), n)
        # Lobatto quadrature of the cost, interval by interval.
        if running_fuel:
            assert paid is not None
            J = T * ca.mtimes(paid, ca.DM(node_weights))
        elif problem.cost is Cost.CONTROL_ENERGY:
            J = T * ca.mtimes(0.5 * ca.sum1(U * U), ca.DM(node_weights))
        else:
            J = T
    elif method == "radau":
        # Every node but the last is a collocation point. On each interval the
        # state at point i + 1 is the state at the interval's start plus the
        # integral of the dynamics' interpolant, which is a fixed combination of
        # the dynamics at the interval's points.
        _, quadrature, integration = radau_matrices(degree)
        F = _rates(f, P, t_nodes[:, :P], X_from[:, :P], U, paid)
        start = np.zeros((P + 1, P))
        start[np.repeat(knot_nodes[:-1], degree), np.arange(P)] = 1.0
        combine = np.kron(np.eye(N), integration.T)
        weights = ca.DM(np.tile(quadrature, N))
        # Half the length of the interval each collocation point belongs to.
        half = _row(np.repeat(0.5 * np.diff(tau), degree))
        scaled = F * ca.repmat(half, n, 1)
        defects = Xb - ca.mtimes(X_from, ca.DM(start)) - T * ca.mtimes(scaled, ca.DM(combine))
        defect_owner = np.repeat(np.arange(P) // degree, n)
        # Radau quadrature, exact for the polynomial integrands of each cost.
        if running_fuel:
            assert paid is not None
            J = T * ca.mtimes(paid * half, weights)
        elif problem.cost is Cost.CONTROL_ENERGY:
            J = T * ca.mtimes(0.5 * ca.sum1(U * U) * half, weights)
        else:
            J = T
    else:
        h = _row(np.diff(tau)) * T
        H = ca.repmat(h, n, 1)
        F = _rates(f, N + 1, t_nodes, X, U, paid)
        Xa, Fa, Fb = X_from[:, :-1], F[:, :-1], F[:, 1:]
        if impulsive:
            Fa = _rates(f, N, t_nodes[:, :-1], Xa, U[:, :-1], None)
        Xc = 0.5 * (Xa + Xb) + H / 8.0 * (Fa - Fb)
        Uc = 0.5 * (U[:, :-1] + U[:, 1:])
        if paid is None:
            paid_c = None
        elif controls.effort_of is not None:
            paid_c = controls.effort_of(Uc)
        else:
            paid_c = 0.5 * (paid[:, :-1] + paid[:, 1:])
        Fc = _rates(f, N, 0.5 * (t_nodes[:, :-1] + t_nodes[:, 1:]), Xc, Uc, paid_c)
        defects = Xb - Xa - H / 6.0 * (Fa + 4.0 * Fc + Fb)
        defect_owner = np.repeat(np.arange(N), n)
        if running_fuel:
            assert paid is not None
            # The integrand is linear in the unknowns on each interval: trapezoid rule.
            effort = paid
            J = ca.sum2(h * 0.5 * (effort[:, :-1] + effort[:, 1:]))
        elif problem.cost is Cost.CONTROL_ENERGY:
            # The integrand is quadratic on each interval, so Simpson's rule is exact.
            energy = 0.5 * ca.sum1(U * U)
            J = ca.sum2(h / 6.0 * (energy[:, :-1] + 2.0 * ca.sum1(Uc * Uc) + energy[:, 1:]))
        else:
            J = T
    if impulsive:
        # The cost is the sum of the burns.
        assert controls.effort is not None
        J = ca.sum2(controls.effort)
    if problem.cost is Cost.END:
        assert problem.end_cost is not None
        end_cost = problem.end_cost
        J = _constraint_function(Constraint("end cost", end_cost.function), n)(X_end)
    # Prefer the shorter of two equally cheap trajectories; see Problem.time_tiebreak.
    # Only the fuel costs need it: their trajectories end in a coast.
    tiebreak = problem.time_tiebreak if fuel_cost else 0.0
    if problem.cost is Cost.END and problem.end_cost is not None:
        tiebreak = problem.end_cost.time_price
    objective = J + tiebreak * T

    rows = _Rows()
    rows.add("defects", defects, 0.0, 0.0)
    if dynamics is not None:
        rows.add("dynamics", dynamics, 0.0, 0.0)
    for name, (expression, low, high) in controls.rows.items():
        rows.add(f"control {name}", expression, low, high)
    between = between_map = None
    if method != "hermite_simpson" and degree <= _MAX_BERNSTEIN_DEGREE and not impulsive:
        # Hold the control polynomial within its limits between the nodes too,
        # through its Bernstein coefficients; see bernstein_matrix. A coefficient
        # that is the value at a control node is already bounded there: the
        # first for Radau, the first and the last for Lobatto.
        if method == "radau":
            between_map = bernstein_matrix(radau_points(degree)[0])[1:]
            between = np.linspace(-1.0, 1.0, degree)[1:]
        else:
            between_map = bernstein_matrix(lobatto_points(degree)[0])[1:-1]
            between = np.linspace(-1.0, 1.0, degree + 1)[1:-1]
        count, width = between_map.shape
        sample = np.zeros((control_count, N * count))
        for k in range(N):
            sample[k * degree : k * degree + width, k * count : (k + 1) * count] = between_map.T
        between_rows = _between_rows(controls, sample)
        for name, (expression, low, high) in between_rows.items():
            rows.add(f"between {name}", expression, low, high)

    # --- Free point of departure ------------------------------------------------
    if window is not None:
        # The start lies on the unpowered path through x0. A component the
        # solver may choose, such as a constant, is bounded below instead.
        slide = X[:, 0] - _departure_table(problem)(phase)
        rows.add("departure", slide[np.flatnonzero(~free).tolist()], 0.0, 0.0)

    # --- Path and terminal constraints ------------------------------------------
    # Path constraints are imposed at every node after the first and, with
    # Hermite-Simpson, at every interval midpoint. A fixed start was checked when
    # the problem was built; a free one is constrained here like any other node.
    open_start = window is not None or linked or bool(free.any())
    for index, constraint in enumerate(problem.path):
        fn = _constraint_function(constraint, n)
        rows.add(f"path {index} nodes", fn.map(P)(Xb), constraint.lower, constraint.upper)
        if Xc is not None:
            rows.add(f"path {index} midpoints", fn.map(N)(Xc), constraint.lower, constraint.upper)
        if open_start:
            rows.add(f"path {index} start", fn(X[:, 0]), constraint.lower, constraint.upper)
    for index, constraint in enumerate(problem.terminal):
        fn = _constraint_function(constraint, n)
        rows.add(f"terminal {index}", fn(X_end), constraint.lower, constraint.upper)
    if impulsive and problem.xf is not None:
        # A fixed final state is reached after the last burn, so it is a
        # constraint and not a bound on the state on arrival.
        fixed_end = np.flatnonzero(~np.isnan(problem.xf))
        rows.add(
            "final state", X_end[fixed_end.tolist()], problem.xf[fixed_end], problem.xf[fixed_end]
        )

    # --- Bounds -----------------------------------------------------------------
    lbx = np.full((P + 1, n), -np.inf)
    ubx = np.full((P + 1, n), np.inf)
    if window is None and not linked:
        lbx[0] = ubx[0] = problem.x0
    if not linked and problem.start_lower is not None and problem.start_upper is not None:
        lbx[0, free], ubx[0, free] = problem.start_lower[free], problem.start_upper[free]
    if problem.xf is not None and not impulsive:
        fixed = ~np.isnan(problem.xf)
        lbx[P, fixed] = ubx[P, fixed] = problem.xf[fixed]
    T_lo, T_hi = problem.tf_bounds[0] - t0, problem.tf_bounds[1] - t0
    tail_lo, tail_hi = (
        ([T_lo], [T_hi]) if window is None else ([T_lo, window[0]], [T_hi, window[1]])
    )
    if linked:
        tail_lo, tail_hi = [*tail_lo, -np.inf], [*tail_hi, np.inf]
    unbounded = np.full(V.numel(), np.inf)
    lbw = np.concatenate([lbx.ravel(), *controls.lower, tail_lo, -unbounded])
    ubw = np.concatenate([ubx.ravel(), *controls.upper, tail_hi, unbounded])

    # --- Starting point ---------------------------------------------------------
    s = (guess.t - guess.t[0]) / (guess.t[-1] - guess.t[0])
    at_controls = fractions[:control_count]
    x_init = np.column_stack([np.interp(fractions, s, guess.x[:, j]) for j in range(n)])
    u_init = np.column_stack([np.interp(at_controls, s, guess.u[:, j]) for j in range(m)])
    u_init = np.clip(u_init, lower, upper)
    T_init = float(np.clip(guess.t[-1] - guess.t[0], T_lo, T_hi))
    if linked:
        tail_init = [T_init, float(guess.t[0])]
    elif window is None:
        chosen = np.clip(x_init[0], lbx[0], ubx[0])
        x_init[0] = np.where(free, chosen, problem.x0)
        tail_init = [T_init]
    else:
        x_init[0, free] = np.clip(x_init[0, free], lbx[0, free], ubx[0, free])
        tail_init = [T_init, float(np.clip(guess.phase, *window))]
    rate_init = np.zeros(0)
    if method == "birkhoff":
        # Start the rates at the model's dynamics along the guess.
        begin = float(guess.t[0]) if linked else t0 + (0.0 if window is None else tail_init[1])
        times = begin + fractions * T_init
        rate_init = np.concatenate(
            [problem.model.rhs(float(times[i]), x_init[i], u_init[i]) for i in local]
        )
    if impulsive:
        burn_init = np.zeros((N + 1, m))
        if guess.impulses is not None:
            # Move each burn of the guess to the nearest mesh point.
            nearest = np.abs(s[:, None] - tau[None, :]).argmin(axis=1)
            np.add.at(burn_init, nearest, guess.impulses)
        else:
            # Gather the guess's thrust around each mesh point into one burn there.
            share = np.zeros(N + 1)
            share[:-1] += 0.5 * np.diff(tau)
            share[1:] += 0.5 * np.diff(tau)
            at_mesh = np.column_stack([np.interp(tau, s, guess.u[:, j]) for j in range(m)])
            burn_init = at_mesh * (share * (guess.t[-1] - guess.t[0]))[:, None]
        control_init = controls.initial(np.clip(burn_init, lower, upper))
        u_init = np.zeros_like(u_init)
    else:
        control_init = controls.initial(u_init)
    w0 = np.concatenate([x_init.ravel(), *control_init, tail_init, rate_init])

    # --- Sizes ------------------------------------------------------------------
    # One typical size per unknown; see Scaling. A direction has size one.
    sizes = np.ones(w0.size)
    if scaling is not None:
        if scaling.state.shape != (n,):
            raise ValueError(f"scaling.state must have shape ({n},), got {scaling.state.shape}")
        thrust = [np.where(np.isfinite(high), scaling.control, 1.0) for high in controls.upper]
        sizes = np.concatenate(
            [
                np.tile(scaling.state, P + 1),
                *thrust,
                np.full(tail, scaling.time),
                np.tile(scaling.state / scaling.time, V.numel() // n),
            ]
        )
    constraints = ca.vertcat(*rows.expressions)
    row_weights = ca.MX.sym("weights", rows.size)
    pullback = ca.Function(
        "pullback", [w, row_weights], [ca.jtimes(constraints, w, row_weights, True)]
    )

    def finish(
        values: NDArray[np.float64],
        lam_w: NDArray[np.float64],
        lam_g: NDArray[np.float64],
        status: str,
        iterations: int,
        start_pull: NDArray[np.float64] | None = None,
        end_pull: NDArray[np.float64] | None = None,
        time_pull: float = 0.0,
    ) -> Solution:
        trailing = values[first_tail : first_tail + tail]
        # --- Costates; see the module docstring ---------------------------------
        # The state at every mesh point sits between a past and a future part of
        # the Lagrangian. The future of mesh point k is interval k: its defects
        # and, with Hermite-Simpson, its midpoint path constraints. Beyond the
        # last mesh point the future is the terminal constraints; before the
        # first, the past is the departure condition. Neighboring parts alternate
        # in parity, so the gradient of the even parts alone holds one side of
        # every mesh point, and the gradient of the odd parts the other. Two
        # transposed-Jacobian products give both.
        owner = np.full(rows.size, -2)
        owner[rows.blocks["defects"]] = defect_owner
        if dynamics is not None:
            owner[rows.blocks["dynamics"]] = dynamics_owner
        for index in range(len(problem.path)):
            if Xc is not None:
                owner[rows.blocks[f"path {index} midpoints"]] = np.arange(N)
        for index in range(len(problem.terminal)):
            owner[rows.blocks[f"terminal {index}"]] = N
        if "final state" in rows.blocks:
            owner[rows.blocks["final state"]] = N
        if window is not None:
            owner[rows.blocks["departure"]] = -1
        sides = []
        for parity in (0, 1):
            masked = np.where((owner > -2) & (owner % 2 == parity), lam_g, 0.0)
            gradient = np.array(pullback(values, masked)).ravel()
            sides.append(gradient[: n * (P + 1)].reshape(P + 1, n)[knot_nodes])
        even = (np.arange(N + 1) % 2 == 0)[:, None]
        costate_after = np.where(even, sides[0], sides[1])
        costate_before = -np.where(even, sides[1], sides[0])
        # A fixed start or end adds its own multipliers on that side.
        costate_before[0] -= lam_w[:n]
        costate_after[N] += lam_w[n * P : n * (P + 1)]
        if problem.cost is Cost.END:
            # A cost on the final state is part of what lies beyond the last node.
            slope = np.array(objective_slope(values)).ravel()
            costate_after[N] += slope[n * P : n * (P + 1)]
        # So does a linkage to the phase before or after.
        if start_pull is not None:
            costate_before[0] -= start_pull
        if end_pull is not None:
            costate_after[N] += end_pull

        path_nodes = []
        for index in range(len(problem.path)):
            at_nodes = np.zeros(P + 1)
            at_nodes[1:] = lam_g[rows.blocks[f"path {index} nodes"]]
            if open_start:
                at_nodes[0] = lam_g[rows.blocks[f"path {index} start"]][0]
            path_nodes.append(at_nodes)
        final_state = np.zeros(n)
        if problem.xf is not None:
            fixed = ~np.isnan(problem.xf)
            if impulsive:
                final_state[fixed] = lam_g[rows.blocks["final state"]]
            else:
                final_state[fixed] = lam_w[n * P : n * (P + 1)][fixed]
        x_sol = values[: n * (P + 1)].reshape(P + 1, n)
        u_sol = controls.decode(values[n * (P + 1) : first_tail])
        control_multipliers, norm_multipliers = controls.multipliers(
            u_sol,
            lam_w[n * (P + 1) : first_tail],
            {name: lam_g[rows.blocks[f"control {name}"]] for name in controls.rows},
        )
        impulses = impulse_multipliers = None
        if impulsive:
            # What was decoded are the burns, with the multipliers of their limits.
            impulses, impulse_multipliers = u_sol, control_multipliers
            u_sol = np.zeros((P + 1, m))
            control_multipliers, norm_multipliers = np.zeros((P + 1, m)), None
        paid_sol = None
        if getattr(problem.model, "effort", None) is not None and controls.paid is not None:
            paid_sol = controls.paid(values[n * (P + 1) : first_tail])
        if control_count == P and not impulsive:
            # The last node carries no control of its own: give it the value the last
            # interval's control polynomial takes there, and no multiplier.
            last = slice(P - degree, P)
            carry = _lagrange_matrix(fractions[last], fractions[P:]) @ u_sol[last]
            u_sol = np.vstack([u_sol, carry])
            if paid_sol is not None:
                reach = _lagrange_matrix(fractions[last], fractions[P:]) @ paid_sol[last]
                paid_sol = np.append(paid_sol, reach)
            control_multipliers = np.vstack([control_multipliers, np.zeros((1, m))])
            if norm_multipliers is not None:
                norm_multipliers = np.append(norm_multipliers, 0.0)
        control_between = norm_between = None
        if between is not None:
            control_between, norm_between = _between_multipliers(
                controls,
                {name: lam_g[rows.blocks[f"between {name}"]] for name in between_rows},
                sample.T @ u_sol[:control_count],
            )
        duals = Duals(
            between=between,
            between_map=between_map,
            control_between=control_between,
            control_norm_between=norm_between,
            costate_before=costate_before,
            costate_after=costate_after,
            path=tuple(path_nodes),
            path_mid=tuple(
                lam_g[rows.blocks[f"path {index} midpoints"]] if Xc is not None else np.zeros(0)
                for index in range(len(problem.path))
            ),
            terminal=np.array(
                [
                    lam_g[rows.blocks[f"terminal {index}"]][0]
                    for index in range(len(problem.terminal))
                ]
            ),
            control=control_multipliers,
            control_norm=norm_multipliers,
            final_state=final_state,
            flight_time=float(lam_w[first_tail]),
            departure=0.0 if window is None else float(lam_w[first_tail + 1]),
            start=lam_w[:n].copy(),
            linked_time=float(time_pull),
            linked_end=None if end_pull is None else np.array(end_pull),
            impulse=impulse_multipliers,
        )

        flight_time = float(trailing[0])
        start_phase = 0.0 if window is None else float(trailing[1])
        begin = float(trailing[-1]) if linked else t0
        cost = float(objective_value(values)) - tiebreak * flight_time
        return Solution(
            problem=problem,
            t=begin + start_phase + fractions * flight_time,
            x=x_sol,
            u=u_sol,
            cost=cost,
            success=status in _SUCCESS and math.isfinite(cost),
            status=status,
            iterations=iterations,
            departure_phase=start_phase,
            duals=duals,
            knots=knots,
            closed=method != "radau",
            paid=paid_sol,
            impulses=impulses,
        )

    objective_value = ca.Function("objective", [w], [objective])
    objective_slope = ca.Function("slope", [w], [ca.gradient(objective, w)])
    return _Transcription(
        w=w,
        lower=lbw,
        upper=ubw,
        initial=w0,
        sizes=sizes,
        rows=rows,
        constraints=constraints,
        objective=objective,
        start=X[:, 0],
        end=X_end,
        start_time=t_start + phase,
        duration=T,
        nodes=P + 1,
        time_index=first_tail,
        expand=window is None,
        finish=finish,
    )


def solve_on_mesh(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | int = 50,
    *,
    method: str = "hermite_simpson",
    degree: int = 4,
    tol: float = 1e-8,
    max_iter: int = 3000,
    max_seconds: float | None = None,
    verbose: bool = False,
    warm_start: bool | Literal["values"] = False,
    scaling: Scaling | str | None = "auto",
    engine: str | Sequence[str] = "ipopt",
) -> Solution:
    """Solve a problem by direct collocation on a fixed mesh.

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
    method : {"hermite_simpson", "radau", "birkhoff"}
        The transcription. Hermite-Simpson puts a cubic on each mesh interval and
        is fourth-order accurate. Radau puts a polynomial of the given degree on
        each interval and is accurate to order ``2 * degree - 1``, so smooth
        stretches need far fewer intervals; its thrust may jump at mesh points.
        Birkhoff collocates at Lobatto points with the state's rates of change
        as unknowns of their own; it is accurate to order ``2 * degree`` and
        stays well conditioned at high degree.
    degree : int
        For Radau: collocation points per mesh interval. For Birkhoff: degree of
        the control polynomial on each interval, which has one more node than
        that. At least 2. Above 10 the control is held within its limits at its
        nodes only, which suits thrust that stays clear of them.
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
    warm_start : bool or "values"
        Set when the guess is already close to a solution, such as the solution on
        a coarser mesh. The solver then starts near it instead of first pushing
        every variable away from its bounds, and estimates the multipliers the
        guess does not carry. ``"values"`` starts from the guess's values with
        the multipliers at zero, which lets the solver range farther from a guess
        that is not close; mesh refinement tries it when a warm pass fails.

    scaling : Scaling, "auto" or None
        Typical sizes of the unknowns, which the solver divides them by.
        ``"auto"`` reads them from the bounds and the guess with
        :func:`auto_scaling` and changes nothing for a problem already near
        unit size; None turns scaling off.
    engine : str or sequence of str
        The nonlinear programming engine: ``"ipopt"``, an interior-point
        method with a line search; ``"sleqp"``, a trust-region method that
        limits the size of every step; or ``"scp"``, sequential convex
        programming, which solves a linear or convex quadratic model of the
        program inside a box it adapts. Several, as a sequence, are tried in
        order from the same start until one converges, sharing ``max_seconds``:
        ``("ipopt", "sleqp")`` retries a solve that IPOPT did not finish. The
        answer's ``status`` names the engine when it is not the first. SLEQP
        as shipped with CasADi suits programs of up to about a thousand
        unknowns: 60 Hermite-Simpson intervals of a six-state problem. On
        larger ones its linear solver runs out of room; as one engine of
        several that counts as not having converged, and alone it raises
        :class:`SolverError`.

    Returns
    -------
    Solution
        Check ``success`` before using it.
    """
    engines = (engine,) if isinstance(engine, str) else tuple(engine)
    if not engines or any(name not in ENGINES for name in engines):
        raise ValueError(f"engine must be one or more of {ENGINES}, got {engine!r}")
    if scaling == "auto":
        scaling = auto_scaling(problem, guess)
    elif isinstance(scaling, str):
        raise ValueError(f"scaling must be a Scaling, 'auto' or None, got {scaling!r}")
    if max_seconds is not None and not max_seconds > 0.0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
    part = _transcribe(problem, guess, mesh, method=method, degree=degree, scaling=scaling)
    started = time.monotonic()
    answer: Solution | None = None
    tried: list[str] = []
    for name in engines:
        seconds = max_seconds
        if max_seconds is not None and tried:
            seconds = max_seconds - (time.monotonic() - started)
            if seconds <= 0.0:
                break
        try:
            values, lam_w, lam_g, status, iterations = _solve_program(
                part.w,
                part.objective,
                part.constraints,
                (
                    part.lower,
                    part.upper,
                    np.concatenate(part.rows.lower),
                    np.concatenate(part.rows.upper),
                ),
                part.initial,
                part.sizes,
                scale_rows=scaling is None or scaling.rows,
                band=(1e-2, 1e2) if scaling is None else scaling.band,
                expand=part.expand,
                tol=tol,
                max_iter=max_iter,
                max_seconds=seconds,
                verbose=verbose,
                warm_start=warm_start,
                engine=name,
            )
        except SolverError as error:
            if len(engines) == 1:
                raise
            # One engine of several broke down: note it and try the next.
            last = str(error).strip().splitlines()[-1] if str(error).strip() else "error"
            tried.append(f"{name}: broke down ({last})")
            continue
        try:
            latest = part.finish(values, lam_w, lam_g, status, iterations)
        except RuntimeError as error:
            raise SolverError(str(error)) from error
        if tried:
            # Say which engine this is, and what the ones before it reported.
            before = ", ".join(tried)
            latest = replace(latest, status=f"{latest.status} ({name}, after {before})")
        tried.append(f"{name}: {status}")
        if answer is None or latest.success:
            answer = latest
        if latest.success:
            break
    if answer is None:
        raise SolverError("every engine broke down: " + "; ".join(tried))
    return answer
