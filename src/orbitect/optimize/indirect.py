r"""Indirect shooting: solve Pontryagin's conditions themselves.

A direct method turns a trajectory into a large optimization problem. The
indirect method goes after the conditions an optimal trajectory must meet. With
the Hamiltonian :math:`H = F(u) + \lambda^T f(t, x, u)`, state and costate obey

.. math::

    \dot x = f(t, x, u^*), \qquad \dot\lambda = -\Big(\frac{\partial f}{\partial x}\Big)^T \lambda,
    \qquad u^* = \arg\min_u H ,

so the whole trajectory follows from the costate at the start. Shooting looks for
the starting costate (and, if they are free, the flight time and the multipliers
of the end conditions) that makes the end come out right: the fixed final state
reached, the terminal constraints met, the costate there lined up with them, and
the Hamiltonian at the value the flight time's price implies. That is a handful
of unknowns and as many equations, solved by Newton's method. The answer has
the thrust switches at their exact times, because the switches are computed
from the costate rather than resolved on a mesh.

Smoothing and homotopy
----------------------
A fuel-optimal thrust law is bang-bang: full thrust or none, switching where a
switching function crosses a threshold. That makes the end conditions depend on
the unknowns in a kinked way, and Newton's method needs a very good first guess.
The cure is to smooth the cost and tighten it step by step:

.. math::

    F_\varepsilon(u) = (1 - \varepsilon)\,|u| + \varepsilon\, \frac{|u|^2}{u_{max}} .

At :math:`\varepsilon = 1` this is a thrust-energy cost, whose optimal thrust is
smooth; at :math:`\varepsilon = 0` it is the fuel cost. In between, thrust ramps
from zero to full while the switching function climbs from
:math:`1 - \varepsilon` to :math:`1 + \varepsilon`. Each stage starts from the
solution of the one before.

What it starts from
-------------------
Shooting needs a starting costate, and a direct solution has one: its multipliers
(:class:`orbitect.optimize.collocation.Duals`). :func:`solve_indirect` takes a
direct solution as its seed, either of the same problem, or of the same problem
under the thrust-energy cost, which is the easy smooth one to solve first.

What it returns
---------------
An ordinary :class:`~orbitect.optimize.collocation.Solution`, with mesh points at
the thrust switches and its costates and multipliers filled in. The feasibility
report and the Pontryagin report apply to it exactly as to a direct solution.

Limits
------
The trajectory is found by integrating from one end, so it suits flights short
enough that the end still responds smoothly to the start; long flights through
sensitive dynamics need the direct methods. Path constraints must not become
active, since a trajectory that rides or touches one has a costate that jumps
there, and this solver does not place such jumps. The start is fixed.

Reference: R. Bertrand and R. Epenoy, "New smoothing techniques for solving
bang-bang optimal control problems: numerical results and statistical
interpretation", Optimal Control Applications and Methods 23, 2002.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from orbitect.optimize.collocation import Duals, Solution, radau_points
from orbitect.optimize.problem import Cost, Problem
from orbitect.optimize.symbolic import split
from orbitect.propagate.propagator import propagate

__all__ = ["DEFAULT_SMOOTHING", "IndirectError", "solve_indirect"]

DEFAULT_SMOOTHING = (1.0, 0.6, 0.3, 0.15, 0.07, 0.03, 0.01, 0.003, 0.001, 0.0)
"""Smoothing levels from a thrust-energy seed down to the exact fuel cost."""

CONVERGED = "Indirect_Converged"
"""The status of a solution whose shooting equations were solved."""


class IndirectError(ValueError):
    """The problem is outside what indirect shooting covers, or its seed cannot be used."""


@dataclass(frozen=True)
class _Law:
    """The thrust law: the control that minimizes the Hamiltonian, and where it switches.

    ``kind`` is ``"per_axis"`` (a fuel cost charged per component, in a box),
    ``"magnitude"`` (a fuel cost on the thrust's magnitude, in a ball), or
    ``"energy_box"`` / ``"energy_ball"`` (thrust energy).

    The law is evaluated in two steps so that an integrator never steps across a
    corner of it. :meth:`events` returns quantities whose signs say which piece of
    the law applies; :meth:`control` evaluates the law with those signs held
    fixed, which makes it smooth until one of the events crosses zero.
    """

    kind: str
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    radius: float
    smoothing: float

    def events(self, q: NDArray[np.float64], weight: float) -> NDArray[np.float64]:
        """Quantities that cross zero where the law changes piece."""
        eps = self.smoothing
        # Thrust starts where a switching function passes weight - eps and is
        # full where it passes weight + eps. With no smoothing the two coincide,
        # and are watched as one so that they cannot disagree.
        edges = (weight - eps, weight + eps) if eps > 0.0 else (weight,)
        if self.kind == "per_axis":
            sizes = np.abs(q)
            return np.concatenate([sizes - edge for edge in edges])
        if self.kind == "magnitude":
            size = float(np.linalg.norm(q))
            return np.array([size - edge for edge in edges])
        if self.kind == "energy_box":
            return np.concatenate([-q - self.upper, self.lower + q])
        return np.array([float(np.linalg.norm(q)) - self.radius])

    def control(
        self, q: NDArray[np.float64], weight: float, positive: NDArray[np.bool_]
    ) -> NDArray[np.float64]:
        """Control that minimizes the Hamiltonian, on the piece the signs select."""
        eps = self.smoothing
        m = q.size
        if self.kind == "per_axis":
            started, full = positive[:m], positive[-m:]
            # Thrust opposes q: toward the upper bound where q is negative.
            reach = np.where(q < 0.0, self.upper, self.lower)
            ramp = (np.abs(q) - (weight - eps)) / (2.0 * eps) if eps > 0.0 else np.ones(m)
            levels = np.where(full, 1.0, np.where(started, ramp, 0.0))
            return np.asarray(levels * reach)
        if self.kind == "magnitude":
            size = float(np.linalg.norm(q))
            if not positive[0] or size == 0.0:
                return np.zeros(m)
            level = 1.0 if positive[-1] else (size - (weight - eps)) / (2.0 * eps)
            return np.asarray(-level * self.radius * q / size)
        if self.kind == "energy_box":
            at_upper, at_lower = positive[:m], positive[m:]
            return np.asarray(np.where(at_upper, self.upper, np.where(at_lower, self.lower, -q)))
        size = float(np.linalg.norm(q))
        return np.asarray(-q * (self.radius / size if positive[0] else 1.0))

    def running_cost(self, u: NDArray[np.float64]) -> float:
        """Evaluate the cost's integrand at this smoothing level."""
        eps = self.smoothing
        if self.kind == "per_axis":
            reach = np.where(u >= 0.0, self.upper, -self.lower)
            reach = np.where(reach > 0.0, reach, 1.0)
            return float(np.sum((1.0 - eps) * np.abs(u) + eps * u * u / reach))
        if self.kind == "magnitude":
            size = float(np.linalg.norm(u))
            return (1.0 - eps) * size + eps * size * size / self.radius
        return 0.5 * float(u @ u)

    def excess(self, q: NDArray[np.float64], weight: float) -> tuple[NDArray[np.float64], float]:
        """How far the switching functions are past what holds thrust on its limits.

        These are the multipliers of the thrust limits, per unit time: on the
        component bounds, signed like a multiplier (positive on an upper bound),
        and on the magnitude limit.
        """
        if self.kind == "per_axis":
            return -np.sign(q) * np.maximum(np.abs(q) - weight, 0.0), 0.0
        if self.kind == "magnitude":
            return np.zeros(q.size), max(float(np.linalg.norm(q)) - weight, 0.0)
        if self.kind == "energy_box":
            return np.maximum(-q - self.upper, 0.0) - np.maximum(self.lower + q, 0.0), 0.0
        return np.zeros(q.size), max(float(np.linalg.norm(q)) - self.radius, 0.0)


def _law(problem: Problem, smoothing: float) -> _Law:
    """Choose the thrust law for a problem, or refuse it."""
    cost, lower, upper = problem.cost, problem.control_lower, problem.control_upper
    radius = problem.control_norm_max
    m = problem.model.control_dim
    paid = getattr(problem.model, "effort", None)
    corner = float(np.linalg.norm(np.maximum(np.abs(lower), np.abs(upper))))
    ball = radius is not None and radius < corner
    box = radius is None or bool(np.any(upper < radius) or np.any(lower > -radius))
    if ball and box:
        raise IndirectError(
            "indirect shooting needs per-axis limits or a magnitude limit, not both"
        )
    if np.any(lower > 0.0) or np.any(upper < 0.0):
        raise IndirectError("indirect shooting needs control limits that include zero")
    per_axis_fuel = cost is Cost.L1_CONTROL or (cost is Cost.DELTA_V and m == 1)
    if per_axis_fuel and not ball and (m == 1 or paid in (None, "per_axis")):
        return _Law("per_axis", lower, upper, 0.0, smoothing)
    if cost is Cost.DELTA_V and not box and paid in (None, "magnitude"):
        assert radius is not None
        return _Law("magnitude", lower, upper, radius, smoothing)
    if cost is Cost.CONTROL_ENERGY and paid is None:
        if not ball:
            return _Law("energy_box", lower, upper, 0.0, 0.0)
        assert radius is not None
        return _Law("energy_ball", lower, upper, radius, 0.0)
    raise IndirectError(
        "indirect shooting covers the per-axis fuel cost with per-axis limits, the delta-v "
        "cost with a magnitude limit, and thrust energy without a mass"
    )


@dataclass
class _Flow:
    """State and costate under the thrust law, on one piece of the law at a time."""

    problem: Problem
    law: _Law
    positive: NDArray[np.bool_]

    @property
    def state_dim(self) -> int:
        return 2 * self.problem.model.state_dim

    def switching(self, t: float, z: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """Switching functions and the weight on the thrust paid for."""
        model = self.problem.model
        n = model.state_dim
        x, lam = z[:n], z[n:]
        if getattr(model, "effort", None) is None:
            linear = model.jacobians(t, x, np.zeros(model.control_dim))[1]
            return linear.T @ lam, 1.0
        linear, paid_rate = model.effort_jacobians(t, x)  # type: ignore[attr-defined]
        return linear.T @ lam, 1.0 + float(paid_rate @ lam)

    def control(self, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        q, weight = self.switching(t, z)
        return self.law.control(q, weight, self.positive)

    def rhs(self, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        model = self.problem.model
        n = model.state_dim
        x, lam = z[:n], z[n:]
        u = self.control(t, z)
        A = model.jacobians(t, x, u)[0]
        return np.concatenate([model.rhs(t, x, u), -A.T @ lam])

    def jacobian(self, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        raise NotImplementedError("shooting integrates without a transition matrix")

    def hamiltonian(self, t: float, z: NDArray[np.float64]) -> float:
        model = self.problem.model
        n = model.state_dim
        u = self.control(t, z)
        return self.law.running_cost(u) + float(z[n:] @ model.rhs(t, z[:n], u))


@dataclass(frozen=True)
class _Arc:
    """One stretch of the flight on which the thrust law stays on one piece."""

    start: float
    end: float
    positive: NDArray[np.bool_]
    z_start: NDArray[np.float64]


def _fly(
    problem: Problem,
    law: _Law,
    z0: NDArray[np.float64],
    flight_time: float,
    rtol: float,
    atol: float,
) -> tuple[NDArray[np.float64], list[_Arc]]:
    """Integrate state and costate from the start, stopping at every switch of the law.

    Returns the state and costate at the end, and the arcs between switches.
    """
    t, end = problem.t0, problem.t0 + flight_time
    z = np.array(z0, dtype=np.float64)
    flow = _Flow(problem, law, np.zeros(0, dtype=bool))
    q, weight = flow.switching(t, z)
    flow.positive = law.events(q, weight) > 0.0
    arcs: list[_Arc] = []
    for _ in range(_MAX_ARCS):
        watchers = []
        for index in range(flow.positive.size):

            def watch(time: float, state: NDArray[np.float64], index: int = index) -> float:
                return float(law.events(*flow.switching(time, state))[index])

            watch.terminal = True  # type: ignore[attr-defined]
            # Look only for the crossing that leaves the current piece, so the
            # event that just fired, which starts at zero, cannot fire again.
            watch.direction = -1.0 if flow.positive[index] else 1.0  # type: ignore[attr-defined]
            watchers.append(watch)
        leg = propagate(flow, z, (t, end), events=watchers, rtol=rtol, atol=atol)
        arcs.append(_Arc(t, float(leg.t[-1]), flow.positive.copy(), z))
        t, z = float(leg.t[-1]), leg.x[-1]
        if not leg.terminated:
            return z, arcs
        fired = [index for index, times in enumerate(leg.t_events) if times.size]
        flow.positive = flow.positive.copy()
        flow.positive[fired] = ~flow.positive[fired]
    raise IndirectError(f"the thrust law switched more than {_MAX_ARCS} times")


# Most stretches between switches of the thrust law in one flight.
_MAX_ARCS = 200

# Radau points per mesh interval of the solution that is returned.
_DEGREE = 6


def _gradient(function: Callable[[Sequence[Any]], Any], n: int) -> ca.Function:
    x = ca.SX.sym("x", n)
    value = function(split(x))
    return ca.Function("gradient", [x], [value, ca.gradient(value, x)])


def solve_indirect(
    problem: Problem,
    seed: Solution,
    *,
    smoothing: Sequence[float] | None = None,
    tol: float = 1e-9,
    intervals: int = 40,
    rtol: float = 1e-12,
    atol: float = 1e-13,
) -> Solution:
    """Solve a problem by indirect shooting, starting from a direct solution's costates.

    Parameters
    ----------
    problem : Problem
        The problem to solve. Its start must be fixed and its path constraints
        must stay inactive; see the module's notes on limits.
    seed : Solution
        A direct solution that carries its multipliers. Either a solution of
        ``problem`` itself, whose costates are then polished, or a solution of
        the same problem under ``Cost.CONTROL_ENERGY``, from which the smoothing
        is tightened step by step to the fuel cost.
    smoothing : sequence of float, optional
        Smoothing levels to solve at, in order, each from 1 (thrust energy) to 0
        (the exact cost). Defaults to :data:`DEFAULT_SMOOTHING` from a
        thrust-energy seed and to ``(0,)`` otherwise. Ignored for a thrust-energy
        problem, which needs none.
    tol : float
        Largest acceptable residual in the end conditions, nondimensional.
    intervals : int
        The flight is cut into about this many mesh intervals in the solution
        that is returned, with a mesh point at every thrust switch.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    Solution
        With ``status`` ``"Indirect_Converged"`` if the end conditions were met
        at the last smoothing level and no path constraint was crossed. Its mesh
        has a point at every switch of the thrust law, its control may jump
        there, and its ``duals`` hold the costates. Check it with the
        feasibility and Pontryagin reports as any other solution.

    Raises
    ------
    IndirectError
        If the problem or the seed is outside what the solver covers.
    """
    if problem.departure_window is not None:
        raise IndirectError("indirect shooting needs a fixed start")
    if getattr(problem.model, "impulsive", False):
        raise IndirectError("indirect shooting does not cover burns that act in an instant")
    if seed.duals is None:
        raise IndirectError("the seed carries no multipliers to start from")
    model = problem.model
    n = model.state_dim
    fuel = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
    from_energy = fuel and seed.problem.cost is Cost.CONTROL_ENERGY
    if not from_energy and seed.problem.cost is not problem.cost:
        raise IndirectError(
            "the seed must solve the same problem, or the same problem under thrust energy"
        )
    if problem.cost is Cost.CONTROL_ENERGY:
        levels: tuple[float, ...] = (0.0,)
    elif smoothing is not None:
        levels = tuple(float(level) for level in smoothing)
    else:
        levels = DEFAULT_SMOOTHING if from_energy else (0.0,)
    if not levels or any(not 0.0 <= level <= 1.0 for level in levels):
        raise IndirectError("smoothing levels must lie between 0 and 1")
    _law(problem, levels[0])  # refuse an unsupported problem before any work
    for constraint, at_nodes, between in zip(
        problem.path, seed.duals.path, seed.duals.path_mid, strict=True
    ):
        # A multiplier larger than the distance from the limit marks a limit the
        # seed reaches; see the Pontryagin report.
        margin = np.abs(
            constraint.value(seed.x) - np.where(at_nodes > 0, constraint.upper, constraint.lower)
        )
        if np.any(np.abs(at_nodes) > margin) or np.any(np.abs(between) > 1e-6):
            raise IndirectError(
                f"the seed reaches the path constraint {constraint.name!r}; indirect shooting "
                "does not place the costate jumps that needs"
            )

    # --- What is unknown, read off the seed ------------------------------------
    duals = seed.duals
    flight = float(seed.t[-1] - seed.t[0])
    low, high = (bound - problem.t0 for bound in problem.tf_bounds)
    # The flight time is an unknown unless the seed has it pinned on a bound.
    slack = high - flight if duals.flight_time > 0.0 else flight - low
    free_time = high > low and abs(duals.flight_time) <= slack
    fixed = np.zeros(n, dtype=bool) if problem.xf is None else ~np.isnan(problem.xf)
    target = np.zeros(n) if problem.xf is None else np.where(fixed, problem.xf, 0.0)
    ends = [_gradient(constraint.function, n) for constraint in problem.terminal]
    active, bounds = [], []
    for index, constraint in enumerate(problem.terminal):
        value = float(constraint.value(seed.x[-1]))
        multiplier = float(duals.terminal[index])
        bound = constraint.upper if multiplier > 0.0 else constraint.lower
        if constraint.lower == constraint.upper or abs(multiplier) > abs(value - bound):
            active.append(index)
            bounds.append(bound)
    # A thrust-energy seed with cost u^2 / 2 has the costates of the smoothed
    # cost u^2 / u_max at level 1, up to the ratio of the two.
    scale = 1.0
    if from_energy:
        reach = _law(problem, 1.0)
        size = (
            reach.radius
            if reach.kind == "magnitude"
            else float(np.abs(problem.control_upper).max())
        )
        scale = 2.0 / size
    tiebreak = problem.time_tiebreak if fuel else 0.0
    unknowns = np.concatenate(
        [
            scale * duals.costate_before[0],
            scale * duals.terminal[active],
            [flight] if free_time else [],
        ]
    )

    def unpack(
        values: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
        costate = values[:n]
        multipliers = values[n : n + len(active)]
        return costate, multipliers, float(values[-1]) if free_time else flight

    def residual(values: NDArray[np.float64], law: _Law) -> NDArray[np.float64]:
        costate, multipliers, duration = unpack(values)
        if not low <= duration <= high or duration <= 0.0:
            # Outside the allowed flight times: steer back without integrating.
            return np.full(values.size, 1e3 * (1.0 + abs(duration)))
        z, arcs = _fly(problem, law, np.concatenate([problem.x0, costate]), duration, rtol, atol)
        x_end, costate_end = z[:n], z[n:]
        aligned = costate_end.copy()
        met = []
        for index, bound, multiplier in zip(active, bounds, multipliers, strict=True):
            value, gradient = ends[index](x_end)
            aligned -= multiplier * np.array(gradient).ravel()
            met.append(float(value) - bound)
        parts = [np.where(fixed, x_end - target, aligned), np.array(met)]
        if free_time:
            flow = _Flow(problem, law, arcs[-1].positive)
            parts.append(np.array([flow.hamiltonian(problem.t0 + duration, z) + tiebreak]))
        return np.concatenate(parts)

    # --- Tighten the smoothing step by step -------------------------------------
    iterations, worst, success = 0, np.inf, True
    for level in levels:
        law = _law(problem, level)
        result = least_squares(
            residual,
            unknowns,
            args=(law,),
            method="trf",
            x_scale="jac",
            xtol=1e-15,
            ftol=1e-15,
            gtol=1e-15,
        )
        iterations += int(result.nfev)
        worst = float(np.abs(result.fun).max())
        if worst > max(tol, 1e-6):
            success = False
            break
        unknowns = result.x
    success = success and worst <= tol

    # --- Lay the answer out as a solution ----------------------------------------
    law = _law(problem, levels[-1] if success else level)
    costate0, multipliers, duration = unpack(unknowns)
    _, arcs = _fly(problem, law, np.concatenate([problem.x0, costate0]), duration, rtol, atol)
    points, weights = radau_points(_DEGREE)
    t_nodes, z_nodes, u_nodes, node_weights, knots = [], [], [], [], [0]
    for arc in arcs:
        if arc.end - arc.start <= 1e-12 * duration:
            continue  # two switches at the same instant leave nothing between them
        pieces = max(1, int(np.ceil((arc.end - arc.start) * intervals / duration)))
        edges = np.linspace(arc.start, arc.end, pieces + 1)
        inside = (edges[:-1, None] + np.diff(edges)[:, None] * 0.5 * (points + 1.0)).ravel()
        flow = _Flow(problem, law, arc.positive)
        leg = propagate(
            flow, arc.z_start, (arc.start, arc.end), t_eval=inside, rtol=rtol, atol=atol
        )
        t_nodes.append(leg.t)
        z_nodes.append(leg.x)
        u_nodes.append(
            np.array([flow.control(time, z) for time, z in zip(leg.t, leg.x, strict=True)])
        )
        node_weights.append(np.outer(0.5 * np.diff(edges), weights).ravel())
        knots += [knots[-1] + _DEGREE * (piece + 1) for piece in range(pieces)]
    z_end, _ = _fly(problem, law, np.concatenate([problem.x0, costate0]), duration, rtol, atol)
    last = _Flow(problem, law, arcs[-1].positive)
    end_time = problem.t0 + duration
    t = np.append(np.concatenate(t_nodes), end_time)
    z = np.vstack([*z_nodes, z_end])
    u = np.vstack([*u_nodes, last.control(end_time, z_end)])
    quadrature = np.concatenate(node_weights)
    x, costate = z[:, :n], z[:, n:]
    knot_index = np.array(knots)

    # Multipliers of the thrust limits at the nodes: how far each switching
    # function is past what holds thrust on its limit, weighted by the time the
    # node stands for.
    m = model.control_dim
    control_multipliers = np.zeros((t.size, m))
    norm_multipliers = np.zeros(t.size)
    exact = _law(problem, 0.0)
    running = np.zeros(t.size - 1)
    for k in range(t.size - 1):
        q, weight = last.switching(float(t[k]), z[k])
        on_bounds, on_ball = exact.excess(q, weight)
        control_multipliers[k] = quadrature[k] * on_bounds
        norm_multipliers[k] = quadrature[k] * on_ball
        running[k] = exact.running_cost(u[k])
    paid = None
    if getattr(model, "effort", None) is not None:
        paid = np.array([model.spent(row) for row in u])  # type: ignore[attr-defined]

    terminal = np.zeros(len(problem.terminal))
    terminal[active] = multipliers
    end_condition = costate[-1].copy()
    for index in active:
        end_condition -= terminal[index] * np.array(ends[index](x[-1])[1]).ravel()
    hamiltonian_end = last.hamiltonian(end_time, z_end)
    status = CONVERGED if success else f"Indirect_Stalled_At_Smoothing_{level:g}"
    for constraint in problem.path:
        if success and float(constraint.margin(x).min()) < -constraint.tolerance:
            # The shooting equations know nothing of path constraints.
            success, status = False, "Indirect_Crossed_A_Path_Constraint"
    solution_duals = Duals(
        costate_before=costate[knot_index],
        costate_after=costate[knot_index],
        path=tuple(np.zeros(t.size) for _ in problem.path),
        path_mid=tuple(np.zeros(0) for _ in problem.path),
        terminal=terminal,
        control=control_multipliers,
        control_norm=norm_multipliers if problem.control_norm_max is not None else None,
        final_state=np.where(fixed, end_condition, 0.0),
        flight_time=0.0 if free_time else -hamiltonian_end - tiebreak,
        departure=0.0,
    )
    return Solution(
        problem=problem,
        t=t,
        x=x,
        u=u,
        cost=float(quadrature @ running),
        success=bool(success),
        status=status,
        iterations=iterations,
        duals=solution_duals,
        knots=knot_index,
        closed=False,
        paid=paid,
    )
