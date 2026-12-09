r"""Multiple shooting: a trajectory as short arcs that are made to join.

A long flight in three-body dynamics multiplies a small change at its start by
an enormous factor at its end, and a solver that linearizes that dependence is
only right for changes too small to be useful. Multiple shooting cuts the
flight into arcs. The state at the start of every arc is an unknown, each arc
is flown separately by the propagator, and the arcs are required to join:

.. math::

    \varphi\bigl(x_i^+, u_i;\ t_i, t_{i+1}\bigr) - x_{i+1} = 0,
    \qquad i = 0, \dots, N - 1,

with :math:`x_i^+` the state at node :math:`i` after any burn there. No arc is
long enough to grow a change by more than a chosen factor, so the linearization
holds over steps of useful size, and the errors of the arcs do not compound.

The control is the simplest one that covers both kinds of engine. A model whose
burns act in an instant gets a velocity change at every node. Any other model
gets a thrust held constant over each arc. :func:`shooting_mesh` places the
nodes so that every arc grows a deviation by the same factor at most, which
puts them close together through a lunar pass and far apart on a slow coast.

Each arc and its sensitivities come from the propagator and the model's own
Jacobians (:func:`orbitect.propagate.propagate_held`), so the answer is flown
by the same dynamics that will check it. The result is an ordinary
:class:`~orbitect.optimize.collocation.Solution`:
:func:`orbitect.verify.feasibility.feasibility_report` flies it in one piece.

Reference: Bock and Plitt, "A multiple shooting algorithm for direct solution
of optimal control problems", IFAC Proceedings 17 (1984).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import Bounds, lsq_linear

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.extended import mass_index, position_dim
from orbitect.optimize.collocation import (
    TIMED_OUT,
    Duals,
    Guess,
    Solution,
    _constraint_function,
)
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.propagate import PropagationError, propagate_held

__all__ = ["ShootingSolution", "polish_by_shooting", "shooting_mesh", "solve_shooting"]

_ACTIVE = 1e-7  # an inequality or a bound this close to its limit counts as active


@dataclass(frozen=True)
class ShootingSolution(Solution):
    """A :class:`Solution` found by multiple shooting.

    ``t`` and ``x`` hold the nodes: the state on arrival at each, before any
    burn there. For burns that act in an instant ``impulses`` holds the burn
    at each node; otherwise ``u[i]`` is the thrust held from node ``i`` to the
    next.

    Attributes
    ----------
    defect : float
        Largest gap between where an arc ends and where the next begins,
        nondimensional, over positions and velocities. Zero means the arcs
        form one trajectory.
    infeasibility : float
        Largest violation of any constraint, the gaps included, nondimensional.
    optimality : float
        How far the answer is from satisfying the first-order conditions of a
        local optimum: the part of the cost's gradient that the active
        constraints do not balance, as a fraction of that gradient. Zero at a
        local optimum of the discretized problem.
    growth : float
        Largest factor by which any arc multiplies a change at its start.
    """

    defect: float = 0.0
    infeasibility: float = 0.0
    optimality: float = math.nan
    growth: float = math.nan

    def summary(self) -> dict[str, Any]:
        """Headline numbers, as :meth:`Solution.summary`, with the shooting figures.

        Adds ``arcs``, ``defect_km`` and ``defect_ms`` (the largest gap between
        arcs, in position and in velocity), ``optimality`` and
        ``largest_arc_growth``.
        """
        summary = super().summary()
        scales = self.problem.scales
        summary.update(
            {
                "arcs": int(self.t.size - 1),
                "defect_km": float(units.length_to_km(self.defect, scales)),
                "defect_ms": 1e3 * float(units.velocity_to_kms(self.defect, scales)),
                "optimality": float(self.optimality),
                "largest_arc_growth": float(self.growth),
            }
        )
        return summary


def _fractions(guess: Guess) -> NDArray[np.float64]:
    return np.asarray((guess.t - guess.t[0]) / (guess.t[-1] - guess.t[0]))


def _filled(problem: Problem, guess: Guess, points: int = 600) -> Guess:
    """Return a guess with states close enough together to interpolate.

    A scan's guess has thousands of points. A solution used as a guess has only
    its nodes, days apart, and a straight line between two of them is nowhere
    near the path. Each stretch between two points of a sparse guess is flown
    from the first, after any burn there, under the thrust held there, and the
    flown states fill the stretch. A guess made without the vehicle's mass gets
    a full one.
    """
    model = problem.model
    n, m = model.state_dim, model.control_dim
    states = guess.x
    if states.shape[1] == n - 1:
        # The mass goes where the model keeps it, ahead of any further states.
        where = mass_index(model)
        states = np.insert(states, n - 1 if where is None else where, 1.0, axis=1)
    if guess.t.size >= points:
        return Guess(guess.t, states, guess.u, guess.phase, guess.impulses)
    kick = np.zeros((n, m))
    half = position_dim(model)
    kick[half : half + m] = np.eye(m)
    span = guess.t[-1] - guess.t[0]
    times, filled, thrust = [guess.t[:1]], [states[:1]], [guess.u[:1]]
    for k in range(guess.t.size - 1):
        ta, tb = float(guess.t[k]), float(guess.t[k + 1])
        count = max(1, math.ceil(points * (tb - ta) / span))
        grid = np.linspace(ta, tb, count + 1)[1:]
        leave = states[k] + (0.0 if guess.impulses is None else kick @ guess.impulses[k])
        try:
            _, flown, _, _ = propagate_held(
                model, leave, guess.u[k], (ta, tb), t_eval=grid, control_sensitivity=False
            )
        except PropagationError:
            share = ((grid - ta) / (tb - ta))[:, None]
            flown = states[k] + share * (states[k + 1] - states[k])
        # The guess's own next point is kept: it is where its next stretch starts.
        flown[-1] = states[k + 1]
        times.append(grid)
        filled.append(flown)
        thrust.append(np.tile(guess.u[k], (count, 1)))
    t = np.concatenate(times)
    impulses = None
    if guess.impulses is not None:
        impulses = np.zeros((t.size, m))
        impulses[np.searchsorted(t, guess.t)] = guess.impulses
    return Guess(t, np.concatenate(filled), np.concatenate(thrust), guess.phase, impulses)


def _burn_window(problem: Problem, guess: Guess, index: int) -> tuple[float, float]:
    """Return the stretch of the flight an engine of limited thrust needs for a burn.

    The stretch is centred on the instant of the guess's burn and long enough
    for the same velocity change at four fifths of full thrust. A burn too
    near an end of the flight to be centred keeps its length and is moved
    inside. Both ends are fractions of the flight.
    """
    span = float(guess.t[-1] - guess.t[0])
    reach = np.maximum(np.abs(problem.control_lower), np.abs(problem.control_upper))
    most = float(np.linalg.norm(reach))
    if problem.control_norm_max is not None:
        most = min(most, float(problem.control_norm_max))
    assert guess.impulses is not None
    at = float(_fractions(guess)[index])
    half = 0.5 * float(np.linalg.norm(guess.impulses[index])) / (0.8 * most) / span
    begin = min(max(0.0, at - half), max(0.0, 1.0 - 2.0 * half))
    return begin, min(1.0, begin + 2.0 * half)


def shooting_mesh(
    problem: Problem,
    guess: Guess,
    *,
    growth: float = 1000.0,
    burn_arcs: int = 1,
    min_arcs: int = 2,
    max_arcs: int = 200,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> NDArray[np.float64]:
    """Place the nodes of a shooting solve so that no arc is too sensitive.

    The guess is followed from its start. A node is placed wherever the state
    transition matrix since the last node reaches ``growth`` in its largest
    singular value: the most by which the arc can multiply a change at its
    start. On a periodic orbit that is about a node per revolution; through a
    close pass of a body it is several within hours.

    Nodes are also placed where the guess's thrust turns on or off, and at the
    burns of a guess that has them, so the solve can represent the guess. A
    thrust is held constant over an arc, so a long burn whose direction turns
    needs several: ``burn_arcs`` cuts every stretch of thrust into that many.

    Parameters
    ----------
    problem : Problem
        Supplies the model.
    guess : Guess
        The trajectory to cut into arcs.
    growth : float
        Largest allowed growth of a change over one arc. Smaller means more,
        shorter arcs: each is closer to linear, and the problem is larger.
    burn_arcs : int
        Arcs for each stretch of the guess's thrust.
    min_arcs, max_arcs : int
        Fewest and most arcs. With too few, the longest arcs are halved; a
        guess that needs more than ``max_arcs`` is refused.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    numpy.ndarray
        Node times as fractions of the flight, from 0 to 1.

    Raises
    ------
    ValueError
        If ``growth`` is not above 1, or the guess needs more than ``max_arcs``.
    """
    if not growth > 1.0:
        raise ValueError(f"growth must be above 1, got {growth!r}")
    if burn_arcs < 1:
        raise ValueError(f"burn_arcs must be at least 1, got {burn_arcs}")
    if min_arcs < 1 or max_arcs < min_arcs:
        raise ValueError("min_arcs must be at least 1 and no more than max_arcs")
    model = problem.model
    guess = _filled(problem, guess)
    s = _fractions(guess)
    coast = np.zeros(model.control_dim)
    nodes = [0.0]
    # Follow the guess between its own points, restarting from the guess at each
    # node so that the walk cannot drift away from it.
    keep = np.unique(np.round(np.linspace(0, s.size - 1, min(s.size, 600))).astype(int))
    state = np.array(guess.x[0])
    stm = np.eye(model.state_dim)
    for a, b in itertools.pairwise(keep):
        try:
            _, flown, step, _ = propagate_held(
                model,
                state,
                coast,
                (guess.t[a], guess.t[b]),
                control_sensitivity=False,
                rtol=rtol,
                atol=atol,
            )
        except PropagationError:
            nodes.append(float(s[b]))
            state, stm = np.array(guess.x[b]), np.eye(model.state_dim)
            continue
        stm = step[-1] @ stm
        state = flown[-1]
        if np.linalg.norm(stm, 2) >= growth and b != keep[-1]:
            nodes.append(float(s[b]))
            state, stm = np.array(guess.x[b]), np.eye(model.state_dim)
    nodes.append(1.0)
    # Where the thrust turns on or off, and where the guess has burns.
    size = np.linalg.norm(guess.u, axis=1)
    firing = size > 1e-3 * size.max(initial=0.0)
    edges = [
        float(s[k] if firing[k] else s[k + 1]) for k in np.flatnonzero(firing[1:] != firing[:-1])
    ]
    if firing[0]:
        edges.insert(0, 0.0)
    if firing[-1]:
        edges.append(1.0)
    for begin, end in zip(edges[::2], edges[1::2], strict=True):
        nodes.extend(np.linspace(begin, end, burn_arcs + 1))
    if guess.impulses is not None:
        for k in np.flatnonzero(np.any(guess.impulses != 0.0, axis=1)):
            if getattr(model, "impulsive", False):
                nodes.append(float(s[k]))
            else:
                # An engine of limited thrust needs time for the same burn.
                nodes.extend(np.linspace(*_burn_window(problem, guess, int(k)), burn_arcs + 1))
    mesh = np.unique(np.clip(nodes, 0.0, 1.0))
    mesh = mesh[np.concatenate([[True], np.diff(mesh) > 1e-9])]
    mesh[0], mesh[-1] = 0.0, 1.0
    while mesh.size - 1 < min_arcs:
        widest = int(np.argmax(np.diff(mesh)))
        mesh = np.insert(mesh, widest + 1, 0.5 * (mesh[widest] + mesh[widest + 1]))
    if mesh.size - 1 > max_arcs:
        raise ValueError(
            f"the guess needs {mesh.size - 1} arcs at a growth of {growth:g} an arc, "
            f"more than max_arcs = {max_arcs}; allow more growth or more arcs"
        )
    return np.asarray(mesh)


class _Transcription:
    """The shooting problem as a cost and constraints on one vector of unknowns.

    The unknowns are, in order: the flight time; the departure phase, if the
    problem has a window; the components of the initial state the solver may
    choose, if any; the states at nodes 1 to N; and the controls, a thrust for
    each arc or a burn at each node.

    A fuel cost has a corner where a control is zero, which is where most of
    them end up. The controls are therefore written so that the cost is exactly
    linear. For the delta-v each is a size, which cannot be negative, times a
    direction of unit length. For the per-axis effort each component is the
    difference of two parts that cannot be negative. Any other cost uses the
    control itself.
    """

    def __init__(
        self,
        problem: Problem,
        mesh: NDArray[np.float64],
        samples: int,
        rtol: float,
        atol: float,
    ) -> None:
        self.problem = problem
        self.model = problem.model
        self.tau = mesh
        self.N = mesh.size - 1
        self.n, self.m = self.model.state_dim, self.model.control_dim
        # Where along each arc the path constraints are imposed, as fractions
        # of the arc; the last is the arc's end.
        self.sigmas = [np.arange(1, samples + 1) / samples for _ in range(self.N)]
        self.rtol, self.atol = rtol, atol
        # What is minimized: the problem's cost, or the distance from `anchor`,
        # which finds the trajectory nearest a guess whose arcs join.
        self.joining = False
        self.anchor: NDArray[np.float64] | None = None
        self.impulsive = bool(getattr(self.model, "impulsive", False))
        if self.impulsive and problem.cost not in (Cost.L1_CONTROL, Cost.DELTA_V):
            raise ValueError(
                "burns that act in an instant need a fuel cost: Cost.DELTA_V for one "
                "engine, or Cost.L1_CONTROL for a thruster on each axis"
            )
        # Components of the initial state the solver may choose, such as a
        # constant carried in the state.
        self.free = np.flatnonzero(problem.start_free)
        self.window = problem.departure_window
        self.kick = (
            np.asarray(self.model.kick_matrix)  # type: ignore[attr-defined]
            if self.impulsive
            else np.zeros((self.n, self.m))
        )
        self.controls = self.N + 1 if self.impulsive else self.N
        # A thrust is carried as the velocity it adds over its arc at the
        # guess's flight time, so that an hour's burn and a month's count alike.
        self.scale = np.ones(self.controls)
        self.form = {Cost.DELTA_V: "throttle", Cost.L1_CONTROL: "split"}.get(problem.cost, "plain")
        if problem.cost is Cost.END:
            # A cost at the end is smooth in whatever the model pays for: the
            # size of the thrust for one engine, each part for a thruster per axis.
            paid = getattr(self.model, "effort", None)
            self.form = {"magnitude": "throttle", "per_axis": "split"}.get(str(paid), "plain")
        if self.form == "throttle" and self.m == 1:
            # On one axis a direction cannot turn around, and the two costs agree.
            self.form = "split"
        self.first_free = 1 if self.window is None else 2
        self.first_state = self.first_free + self.free.size
        self.first_control = self.first_state + self.N * self.n
        # Columns of the controls as the model sees them, and as the solver does.
        self.plain_size = self.first_control + self.controls * self.m
        per_control = {"throttle": 1 + self.m, "split": 2 * self.m, "plain": self.m}[self.form]
        self.size = self.first_control + self.controls * per_control
        reach = np.maximum(np.abs(problem.control_lower), np.abs(problem.control_upper))
        self.largest = float(np.linalg.norm(reach))
        if problem.control_norm_max is not None:
            self.largest = min(self.largest, float(problem.control_norm_max))
        # With sizes and directions, the limits on each axis are rows of their
        # own unless the limit on the size already implies them.
        self.box_rows = self.form == "throttle" and bool(
            np.any(np.minimum(-problem.control_lower, problem.control_upper) < self.largest)
        )
        x = ca.SX.sym("x", self.n)
        self.path = [self._with_gradient(c, x) for c in problem.path]
        self.terminal = [self._with_gradient(c, x) for c in problem.terminal]
        self.end_cost: ca.Function | None = None
        if problem.end_cost is not None:
            _, self.end_cost = self._with_gradient(
                Constraint("end cost", problem.end_cost.function), x
            )
        self._key: bytes | None = None
        # The last fit of multipliers to the cost's gradient, and its layout.
        self._fit: tuple[NDArray[np.float64], NDArray[np.intp]] = (
            np.zeros(0),
            np.zeros(0, np.intp),
        )
        self._fitted: dict[str, Any] = {}
        self._key_point = np.zeros(0)
        self._value: dict[str, Any] = {}
        self.evaluations = 0
        self.reference = np.zeros(self.size)
        self.limits = self.bounds()

    def _with_gradient(self, constraint: Constraint, x: ca.SX) -> tuple[Constraint, ca.Function]:
        g = _constraint_function(constraint, self.n)(x)
        return constraint, ca.Function("g", [x], [g, ca.jacobian(g, x)])

    def guarded(self, z: NDArray[np.float64]) -> dict[str, Any]:
        """Evaluate within the simple limits on the unknowns."""
        return self.evaluate(np.clip(z, self.limits.lb, self.limits.ub))

    # --- Unknowns -----------------------------------------------------------------

    def unpack(
        self, z: NDArray[np.float64]
    ) -> tuple[float, float, NDArray[np.float64], NDArray[np.float64]]:
        """Split the unknowns into flight time, phase, node states 1..N and controls."""
        phase = 0.0 if self.window is None else float(z[1])
        states = z[self.first_state : self.first_control].reshape(self.N, self.n)
        block = z[self.first_control :]
        count, m = self.controls, self.m
        if self.form == "throttle":
            controls = (block[:count] / self.scale)[:, None] * block[count:].reshape(count, m)
        elif self.form == "split":
            parts = (block[: count * m] - block[count * m :]).reshape(count, m)
            controls = parts / self.scale[:, None]
        else:
            controls = block.reshape(count, m)
        return float(z[0]), phase, states, np.asarray(controls)

    def state_columns(self, node: int) -> slice:
        """Columns of the unknowns that hold the state at a node from 1 to N."""
        first = self.first_state + (node - 1) * self.n
        return slice(first, first + self.n)

    def control_columns(self, index: int) -> slice:
        """Columns that hold one arc's thrust or one node's burn, as the model sees it."""
        first = self.first_control + index * self.m
        return slice(first, first + self.m)

    def _to_unknowns(
        self, z: NDArray[np.float64], jac: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Turn slopes with respect to the controls into slopes with respect to the unknowns."""
        if self.form == "plain":
            return jac
        count, m = self.controls, self.m
        by_control = jac[:, self.first_control :].reshape(-1, count, m)
        block = z[self.first_control :]
        if self.form == "throttle":
            sizes, directions = block[:count] / self.scale, block[count:].reshape(count, m)
            tail = [
                np.einsum("rcm,cm->rc", by_control, directions) / self.scale,
                (by_control * sizes[None, :, None]).reshape(-1, count * m),
            ]
        else:
            flat = (by_control / self.scale[None, :, None]).reshape(-1, count * m)
            tail = [flat, -flat]
        return np.hstack([jac[:, : self.first_control], *tail])

    def bounds(self) -> Bounds:
        """Return the simple limits on the unknowns: flight time, phase and controls."""
        problem = self.problem
        count, m = self.controls, self.m
        lower = np.full(self.size, -np.inf)
        upper = np.full(self.size, np.inf)
        lower[0], upper[0] = problem.tf_bounds[0] - problem.t0, problem.tf_bounds[1] - problem.t0
        if self.window is not None:
            lower[1], upper[1] = self.window
        if self.free.size:
            assert problem.start_lower is not None and problem.start_upper is not None
            chosen = slice(self.first_free, self.first_state)
            lower[chosen] = problem.start_lower[self.free]
            upper[chosen] = problem.start_upper[self.free]
        first = self.first_control
        if self.form == "throttle":
            lower[first : first + count] = 0.0
            upper[first : first + count] = self.largest * self.scale
            # Loose enough never to bind on a direction of unit length.
            lower[first + count :], upper[first + count :] = -1.5, 1.5
        elif self.form == "split":
            lower[first:] = 0.0
            wide = np.repeat(self.scale, m)
            upper[first : first + count * m] = np.tile(problem.control_upper, count) * wide
            upper[first + count * m :] = np.tile(-problem.control_lower, count) * wide
        else:
            lower[first:] = np.tile(problem.control_lower, count)
            upper[first:] = np.tile(problem.control_upper, count)
        return Bounds(lower, upper)

    def start(self, guess: Guess) -> NDArray[np.float64]:
        """Unknowns that follow a guess: its states at the nodes, its thrust by arc."""
        problem = self.problem
        count, m = self.controls, self.m
        guess = _filled(problem, guess)
        s = _fractions(guess)
        span = guess.t[-1] - guess.t[0]
        z = np.zeros(self.size)
        if not self.impulsive and self.form != "plain":
            self.scale = np.diff(self.tau) * span
            self.limits = self.bounds()
        z[0] = np.clip(span, self.limits.lb[0], self.limits.ub[0])
        if self.window is not None:
            z[1] = np.clip(guess.phase, *self.window)
        chosen = slice(self.first_free, self.first_state)
        z[chosen] = np.clip(guess.x[0, self.free], self.limits.lb[chosen], self.limits.ub[chosen])
        states = guess.x
        for node in range(1, self.N + 1):
            z[self.state_columns(node)] = [
                np.interp(self.tau[node], s, states[:, j]) for j in range(self.n)
            ]
        # The guess's thrust, integrated from its start to each node.
        steps = 0.5 * (guess.u[1:] + guess.u[:-1]) * np.diff(guess.t)[:, None]
        total = np.vstack([np.zeros(m), np.cumsum(steps, axis=0)])
        at_nodes = np.column_stack([np.interp(self.tau, s, total[:, j]) for j in range(m)])
        by_arc = np.diff(at_nodes, axis=0)
        if guess.impulses is not None and not self.impulsive:
            # An instant burn of the guess is spread over the arcs of the stretch
            # an engine needs for it, or goes to the arc that holds its instant.
            for k in np.flatnonzero(np.any(guess.impulses != 0.0, axis=1)):
                begin, end = _burn_window(problem, guess, int(k))
                share = np.minimum(self.tau[1:], end) - np.maximum(self.tau[:-1], begin)
                share = np.maximum(share, 0.0)
                if share.sum() <= 0.0:
                    hold = np.searchsorted(self.tau, s[k], side="right") - 1
                    share[int(np.clip(hold, 0, self.N - 1))] = 1.0
                by_arc += np.outer(share / share.sum(), guess.impulses[k])
        if self.impulsive:
            controls = np.zeros((count, m))
            if guess.impulses is not None:
                nearest = np.abs(s[:, None] - self.tau[None, :]).argmin(axis=1)
                np.add.at(controls, nearest, guess.impulses)
            else:
                # An arc's thrust becomes one burn at the node that starts it.
                controls[:-1] = by_arc
        else:
            controls = by_arc / (np.diff(self.tau) * span)[:, None]
        controls = np.clip(controls, problem.control_lower, problem.control_upper)
        sizes = np.linalg.norm(controls, axis=1)
        over = sizes > self.largest
        controls[over] *= (self.largest / sizes[over])[:, None]
        block = z[self.first_control :]
        if self.form == "throttle":
            sizes = np.linalg.norm(controls, axis=1)
            # Where there is no thrust the direction still has to be one: along
            # the motion at that node, which is where a small burn does most.
            half = position_dim(self.model)
            nodes = np.vstack(
                [problem.x0, z[self.first_state : self.first_control].reshape(-1, self.n)]
            )
            along = nodes[:count, half : half + m]
            along = along / np.maximum(np.linalg.norm(along, axis=1), 1e-300)[:, None]
            along[np.linalg.norm(along, axis=1) < 0.5] = np.eye(m)[0]
            directions = np.where(
                (sizes > 0.0)[:, None], controls / np.maximum(sizes, 1e-300)[:, None], along
            )
            block[:count] = sizes * self.scale
            block[count:] = directions.ravel()
        elif self.form == "split":
            block[: count * m] = (np.maximum(controls, 0.0) * self.scale[:, None]).ravel()
            block[count * m :] = (np.maximum(-controls, 0.0) * self.scale[:, None]).ravel()
        else:
            block[:] = controls.ravel()
        return z

    # --- Cost and constraints -------------------------------------------------------

    def evaluate(self, z: NDArray[np.float64]) -> dict[str, Any]:
        """Fly every arc and return the cost, the constraints and their gradients."""
        key = z.tobytes() + bytes([self.joining])
        if key == self._key:
            return self._value
        self.evaluations += 1
        problem, model = self.problem, self.model
        n, N = self.n, self.N
        T, phase, states, controls = self.unpack(z)
        coast = np.zeros(self.m)
        origin = problem.start_state(phase) if self.window is not None else np.array(problem.x0)
        begin = problem.t0 + phase
        drift = model.rhs(begin, origin, coast)  # how the start moves with the phase
        # What the solver chooses at the start replaces what the path gives.
        chosen = slice(self.first_free, self.first_state)
        origin[self.free] = z[chosen]
        drift[self.free] = 0.0
        times = begin + self.tau * T

        equalities: list[float] = []
        equality_rows: list[NDArray[np.float64]] = []
        inequalities: list[float] = []
        inequality_rows: list[NDArray[np.float64]] = []

        # What each row is, for reading its multiplier back: the kind of row,
        # where it sits, and for a limit which side of it the row holds.
        equality_tags: list[tuple[Any, ...]] = []
        inequality_tags: list[tuple[Any, ...]] = []

        def bounded(
            value: float,
            gradient: NDArray[np.float64],
            constraint: Constraint,
            tag: tuple[Any, ...],
        ) -> None:
            if constraint.lower == constraint.upper:
                equalities.append(value - constraint.lower)
                equality_rows.append(gradient)
                equality_tags.append((*tag, "fixed"))
                return
            if math.isfinite(constraint.lower):
                inequalities.append(value - constraint.lower)
                inequality_rows.append(gradient)
                inequality_tags.append((*tag, "lower"))
            if math.isfinite(constraint.upper):
                inequalities.append(constraint.upper - value)
                inequality_rows.append(-gradient)
                inequality_tags.append((*tag, "upper"))

        if self.window is not None or self.free.size:
            for which, (constraint, function) in enumerate(self.path):
                value, slope = function(origin)
                along = np.asarray(slope).ravel()
                row = np.zeros(self.plain_size)
                if self.window is not None:
                    row[1] = float(along @ drift)
                row[chosen] = along[self.free]
                bounded(float(value), row, constraint, ("start", which))

        growth = 0.0
        arrivals = np.empty((N + 1, n))
        arrivals[0] = origin
        arrivals[1:] = states
        # Each arc as flown: its times, its states and how they move with its start.
        arcs: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
        for i in range(N):
            ta, tb = float(times[i]), float(times[i + 1])
            held = coast if self.impulsive else controls[i]
            leave = arrivals[i] + (self.kick @ controls[i] if self.impulsive else 0.0)
            sigmas = self.sigmas[i]
            S = sigmas.size
            grid = ta + (tb - ta) * sigmas
            grid[-1] = tb
            _, flown, stm, control_stm = propagate_held(
                model,
                leave,
                held,
                (ta, tb),
                t_eval=grid,
                control_sensitivity=not self.impulsive,
                rtol=self.rtol,
                atol=self.atol,
            )
            growth = max(growth, float(np.linalg.norm(stm[-1], 2)))
            arcs.append((grid, np.asarray(flown), np.asarray(stm)))
            rate_start = model.rhs(ta, leave, held)
            for k in range(S):
                sigma = float(sigmas[k])
                rate = model.rhs(float(grid[k]), flown[k], held)
                # How this point of the arc moves with every unknown.
                jac = np.zeros((n, self.plain_size))
                when = self.tau[i] + sigma * (self.tau[i + 1] - self.tau[i])
                jac[:, 0] = rate * when - stm[k] @ rate_start * self.tau[i]
                if self.window is not None:
                    jac[:, 1] = rate - stm[k] @ rate_start
                    if i == 0:
                        jac[:, 1] += stm[k] @ drift
                if i > 0:
                    jac[:, self.state_columns(i)] = stm[k]
                else:
                    jac[:, chosen] = stm[k][:, self.free]
                if self.impulsive:
                    jac[:, self.control_columns(i)] = stm[k] @ self.kick
                else:
                    jac[:, self.control_columns(i)] = control_stm[k]
                for which, (constraint, function) in enumerate(self.path):
                    value, slope = function(flown[k])
                    bounded(
                        float(value),
                        np.asarray(slope).ravel() @ jac,
                        constraint,
                        ("path", which, i, k),
                    )
                if k == S - 1:
                    jac[:, self.state_columns(i + 1)] -= np.eye(n)
                    equalities.extend(flown[k] - arrivals[i + 1])
                    equality_rows.extend(jac)
                    equality_tags.extend(("defect", i, j) for j in range(n))

        # The end of the flight, after any burn at the last node.
        end = arrivals[N] + (self.kick @ controls[N] if self.impulsive else 0.0)
        end_jac = np.zeros((n, self.plain_size))
        end_jac[:, self.state_columns(N)] = np.eye(n)
        if self.impulsive:
            end_jac[:, self.control_columns(N)] = self.kick
        for which, (constraint, function) in enumerate(self.terminal):
            value, slope = function(end)
            bounded(
                float(value), np.asarray(slope).ravel() @ end_jac, constraint, ("terminal", which)
            )
        if problem.xf is not None:
            for fixed in np.flatnonzero(~np.isnan(problem.xf)):
                equalities.append(float(end[fixed] - problem.xf[fixed]))
                equality_rows.append(end_jac[fixed])
                equality_tags.append(("final state", int(fixed)))
        if problem.control_norm_max is not None and self.form != "throttle":
            for index in range(self.controls):
                row = np.zeros(self.plain_size)
                row[self.control_columns(index)] = -2.0 * controls[index]
                inequalities.append(
                    float(problem.control_norm_max**2 - controls[index] @ controls[index])
                )
                inequality_rows.append(row)
                inequality_tags.append(("magnitude", index))
        if self.box_rows:
            for index in range(self.controls):
                for j in range(self.m):
                    row = np.zeros(self.plain_size)
                    row[self.control_columns(index).start + j] = 1.0
                    inequalities.append(float(controls[index, j] - problem.control_lower[j]))
                    inequality_rows.append(row)
                    inequality_tags.append(("box", index, j, "lower"))
                    inequalities.append(float(problem.control_upper[j] - controls[index, j]))
                    inequality_rows.append(-row)
                    inequality_tags.append(("box", index, j, "upper"))

        eq_plain = np.array(equality_rows).reshape(-1, self.plain_size)
        ineq_plain = np.array(inequality_rows).reshape(-1, self.plain_size)
        eq_jac = self._to_unknowns(z, eq_plain)
        ineq_jac = self._to_unknowns(z, ineq_plain)
        if self.form == "throttle":
            # Every direction has unit length.
            count, m = self.controls, self.m
            directions = z[self.first_control + count :].reshape(count, m)
            unit = np.zeros((count, self.size))
            for index in range(count):
                first = self.first_control + count + index * m
                unit[index, first : first + m] = 2.0 * directions[index]
            equalities.extend(np.sum(directions * directions, axis=1) - 1.0)
            eq_jac = np.vstack([eq_jac, unit])

        self._key_point = z.copy()
        cost, objective, gradient = self._cost(z, T, controls)
        if self.end_cost is not None:
            assert problem.end_cost is not None
            worth, slope = self.end_cost(end)
            price = problem.end_cost.time_price
            cost, objective = float(worth), float(worth) + price * T
            end_gradient = (np.asarray(slope).reshape(1, n) @ end_jac)[0]
            end_gradient[0] += price
            gradient = self._to_unknowns(z, end_gradient[None, :])[0]
        if self.joining:
            assert self.anchor is not None
            gradient = z - self.anchor
            objective = 0.5 * float(gradient @ gradient)
        self._key = key
        self._value = {
            "cost": cost,
            "objective": objective,
            "gradient": gradient,
            "eq": np.array(equalities),
            "eq_jac": eq_jac,
            "ineq": np.array(inequalities),
            "ineq_jac": ineq_jac,
            "g": np.concatenate([equalities, inequalities]),
            "g_jac": np.vstack([eq_jac, ineq_jac]),
            "eq_plain": eq_plain,
            "ineq_plain": ineq_plain,
            "defect": float(np.abs(equalities[: N * n]).max()),
            "growth": growth,
            "arrivals": arrivals,
            "times": times,
            "eq_tags": equality_tags,
            "ineq_tags": inequality_tags,
            "arcs": arcs,
            "end": end,
        }
        if self.end_cost is not None:
            self._value["end_gradient"] = end_gradient
        return self._value

    def near(self, z: NDArray[np.float64], radius: float) -> Bounds:
        """Return the simple limits, narrowed to a box around a point.

        The flight time, the phase and every node state may move by ``radius``
        at most. The controls keep their own limits: they are what is being
        chosen, and the states they lead to are already held.
        """
        base = self.bounds()
        lower, upper = base.lb.copy(), base.ub.copy()
        held = slice(0, self.first_control)
        lower[held] = np.maximum(lower[held], z[held] - radius)
        upper[held] = np.minimum(upper[held], z[held] + radius)
        return Bounds(lower, upper)

    def infeasibility(self, z: NDArray[np.float64]) -> float:
        """Largest violation of any constraint, the gaps between arcs included."""
        value = self.evaluate(z)
        worst = float(np.abs(value["eq"]).max(initial=0.0))
        return max(worst, float(-value["ineq"].min(initial=0.0)))

    def watch_between(self, z: NDArray[np.float64], dense: int = 200) -> int:
        """Add a point wherever an arc breaks a path constraint between its points.

        Each arc is flown again and looked at ``dense`` times, and then as many
        times again around the place where each path constraint is nearest its
        limit. Where a constraint is broken by more than its tolerance, the
        worst place on that arc joins the points at which it is imposed.

        Returns
        -------
        int
            Number of points added; zero means every constraint holds all along.
        """
        if not self.path:
            return 0
        _, _, _, controls = self.unpack(z)
        value = self.evaluate(z)
        added = 0
        for i in range(self.N):
            ta, tb = float(value["times"][i]), float(value["times"][i + 1])
            fractions = np.arange(1, dense + 1) / dense
            leave = value["arrivals"][i] + (self.kick @ controls[i] if self.impulsive else 0.0)
            grid = ta + (tb - ta) * fractions
            grid[-1] = tb
            held = np.zeros(self.m) if self.impulsive else controls[i]
            _, flown, _, _ = propagate_held(
                self.model,
                leave,
                held,
                (ta, tb),
                t_eval=grid,
                control_sensitivity=False,
                rtol=self.rtol,
                atol=self.atol,
            )
            new = []
            for constraint, _ in self.path:
                worst = int(np.argmin(constraint.margin(flown)))
                # Look again, as closely, between the neighbors of the worst place.
                low = fractions[worst - 1] if worst > 0 else 0.0
                high = fractions[min(worst + 1, dense - 1)]
                close = low + (high - low) * np.arange(1, dense + 1) / dense
                base = leave if worst == 0 else flown[worst - 1]
                _, zoomed, _, _ = propagate_held(
                    self.model,
                    base,
                    held,
                    (ta + (tb - ta) * low, ta + (tb - ta) * high),
                    t_eval=ta + (tb - ta) * close,
                    control_sensitivity=False,
                    rtol=self.rtol,
                    atol=self.atol,
                )
                margins = constraint.margin(zoomed)
                lowest = int(np.argmin(margins))
                if margins[lowest] < -constraint.tolerance:
                    new.append(min(float(close[lowest]), 1.0))
            merged = np.unique(np.concatenate([self.sigmas[i], new]))
            added += merged.size - self.sigmas[i].size
            self.sigmas[i] = merged
        if added:
            self._key = None
        return added

    def _cost(
        self, z: NDArray[np.float64], T: float, controls: NDArray[np.float64]
    ) -> tuple[float, float, NDArray[np.float64]]:
        """Return the cost as reported, the quantity minimized, and its gradient."""
        problem = self.problem
        count, m = self.controls, self.m
        gradient = np.zeros(self.size)
        if problem.cost is Cost.TIME:
            gradient[0] = 1.0
            return T, T, gradient
        if problem.cost is Cost.END:
            return 0.0, 0.0, gradient  # found from the end state by the caller
        # A burn is paid for as it is; a thrust for as long as it is held.
        width = np.ones(count) if self.impulsive else np.diff(self.tau) * T
        per_time = np.zeros(count) if self.impulsive else np.diff(self.tau)
        block = z[self.first_control :]
        first = self.first_control
        if self.form == "throttle":
            each = block[:count] / self.scale
            gradient[first : first + count] = width / self.scale
        elif self.form == "split":
            each = block.reshape(2, count, m).sum(axis=(0, 2)) / self.scale
            gradient[first:] = np.tile(np.repeat(width / self.scale, m), 2)
        else:
            each = 0.5 * np.sum(controls * controls, axis=1)
            gradient[first:] = (controls * width[:, None]).ravel()
        gradient[0] = float(per_time @ each)
        cost = float(width @ each)
        objective = cost
        if self.form != "plain":
            # Prefer the shorter of two equally cheap flights; see Problem.time_tiebreak.
            objective += problem.time_tiebreak * T
            gradient[0] += problem.time_tiebreak
        return cost, objective, gradient

    def optimality(self, z: NDArray[np.float64]) -> tuple[float, dict[int, NDArray[np.float64]]]:
        """Measure how far a point is from a local optimum, and where a burn would help.

        The first-order conditions say that the cost's gradient is balanced by
        the active constraints. Where a control is zero the cost has a corner,
        and the condition there is the primer vector's: the pull of the
        constraints on that control, in whatever direction, must not exceed
        what the control costs.

        Returns
        -------
        measure : float
            The larger of two shortfalls: the share of the cost's gradient left
            unbalanced, and the most by which the pull on an idle control
            exceeds its cost, as a fraction of that cost.
        better : dict
            For each idle control that would lower the cost: its index and the
            direction to use it in.
        """
        value = self.evaluate(z)
        if self.form != "throttle":
            everywhere = np.ones(self.size, dtype=bool)
            measure, multipliers, _ = self._balance(
                z, value["gradient"], value["eq_jac"], value["ineq_jac"], rows=everywhere
            )
            self._fit = (multipliers, np.zeros(0, dtype=np.intp))
            return measure, {}
        # With sizes and directions the test is made on the controls themselves.
        count, m, first = self.controls, self.m, self.first_control
        T = float(z[0])
        width = np.ones(count) if self.impulsive else np.diff(self.tau) * T
        controls = self.unpack(z)[3]
        sizes = np.linalg.norm(controls, axis=1)
        idle = sizes <= _ACTIVE
        gradient = np.zeros(self.plain_size)
        gradient[0] = value["gradient"][0]
        pull = np.where(idle[:, None], 0.0, controls / np.maximum(sizes, 1e-300)[:, None])
        gradient[first:] = (pull * width[:, None]).ravel()
        if self.end_cost is not None:
            gradient = np.asarray(value["end_gradient"])
        rows = value["eq_plain"]  # the unit-length rows belong to the directions only
        # A control at its largest size is held there, along its own direction.
        full = np.flatnonzero(sizes >= self.largest - _ACTIVE)
        limit = np.zeros((full.size, self.plain_size))
        for row, index in enumerate(full):
            limit[row, self.control_columns(int(index))] = -controls[index] / sizes[index]
        # Leave the idle controls out of the balance, then see what pulls on them.
        smooth = np.ones(self.plain_size, dtype=bool)
        smooth[first:] = np.repeat(~idle, m)
        plain = np.concatenate([z[:first], controls.ravel()])
        lower = np.concatenate([self.limits.lb[:first], np.full(count * m, -np.inf)])
        upper = np.concatenate([self.limits.ub[:first], np.full(count * m, np.inf)])
        measure, multipliers, basis = self._balance(
            plain, gradient, rows, value["ineq_plain"], lower, upper, smooth, limit
        )
        self._fit = (multipliers, full)
        pulls = (basis @ multipliers)[first:].reshape(count, m)
        better = {}
        if self.end_cost is not None:
            # What an idle control costs is in the end state, not in a price
            # per unit of thrust, so there is no threshold to test. Each one
            # is turned to where the constraints pull it, and the next solve
            # decides whether it pays.
            directions = z[first + count :].reshape(count, m)
            for index in np.flatnonzero(idle):
                strength = float(np.linalg.norm(pulls[index]))
                if strength <= 1e-9 * float(np.abs(pulls).max(initial=0.0)) or strength == 0.0:
                    continue
                toward = pulls[index] / strength
                if float(toward @ directions[index]) < 0.99:
                    better[int(index)] = toward
            return measure, better
        for index in np.flatnonzero(idle):
            strength = float(np.linalg.norm(pulls[index])) / width[index]
            if strength > 1.0 + 1e-6:
                better[int(index)] = pulls[index] / np.linalg.norm(pulls[index])
            measure = max(measure, strength - 1.0)
        return measure, better

    def duals(self, z: NDArray[np.float64]) -> Duals:
        r"""Read the costates and the price of every limit from the answer's multipliers.

        At a local optimum the cost's gradient is a combination of the
        gradients of the active constraints,
        :math:`\nabla J = \sum_k a_k \nabla c_k`, and :meth:`optimality`
        fits the coefficients. The coefficient of a gap between two arcs is
        what the cost would change by if the later arc started that much short
        of where the earlier one ends. That is minus the gradient of the
        remaining cost with respect to the state there: the costate just after
        the node, by this package's convention. The coefficients of the path
        constraints at the points of an arc are the kicks the costate takes
        there, and the first arc's sensitivities carry the costate back from
        node 1 to the start.

        Everything follows the sign conventions of
        :class:`~orbitect.optimize.collocation.Duals`, so the Pontryagin
        report reads a shooting answer as it reads a collocation one.
        """
        value = self.evaluate(z)
        self.optimality(z)
        fit, full = self._fit
        layout = self._fitted
        problem = self.problem
        n, m, N, count = self.n, self.m, self.N, self.controls
        equal = fit[: layout["eq"]]
        held = np.zeros(value["ineq"].size)
        offset = layout["eq"] + layout["active"].size
        held[layout["active"]] = fit[layout["eq"] : offset]
        at_lower, at_upper = np.zeros(layout["size"]), np.zeros(layout["size"])
        at_lower[layout["at_lower"]] = fit[offset : offset + layout["at_lower"].size]
        offset += layout["at_lower"].size
        at_upper[layout["at_upper"]] = fit[offset : offset + layout["at_upper"].size]
        offset += layout["at_upper"].size
        at_largest = fit[offset:]
        bound = at_upper - at_lower  # positive on an upper limit, negative on a lower

        after = np.zeros((N + 1, n))
        path_nodes = [np.zeros(N + 1) for _ in self.path]
        inside: dict[tuple[int, int], NDArray[np.float64]] = {}
        terminal = np.zeros(len(self.terminal))
        final_state = np.zeros(n)
        component = np.zeros((count, m))
        magnitude = np.zeros(count)
        sign = {"fixed": -1.0, "lower": -1.0, "upper": 1.0}

        def place(tag: tuple[Any, ...], coefficient: float) -> None:
            kind = tag[0]
            if kind == "defect":
                after[tag[1] + 1, tag[2]] = -coefficient
            elif kind == "final state":
                final_state[tag[1]] = -coefficient
            elif kind == "start":
                path_nodes[tag[1]][0] += sign[tag[-1]] * coefficient
            elif kind == "terminal":
                terminal[tag[1]] += sign[tag[-1]] * coefficient
            elif kind == "path":
                _, which, arc, point, side = tag
                if point == self.sigmas[arc].size - 1:
                    path_nodes[which][arc + 1] += sign[side] * coefficient
                else:
                    kicks = inside.setdefault((arc, point), np.zeros(len(self.path)))
                    kicks[which] += sign[side] * coefficient
            elif kind == "magnitude":
                # The row holds the square of the size; the price is per unit of size.
                assert problem.control_norm_max is not None
                magnitude[tag[1]] += 2.0 * problem.control_norm_max * coefficient
            elif kind == "box":
                component[tag[1], tag[2]] += sign[tag[3]] * coefficient

        for tag, coefficient in zip(value["eq_tags"], equal, strict=True):
            place(tag, float(coefficient))
        for tag, coefficient in zip(value["ineq_tags"], held, strict=True):
            if coefficient != 0.0:
                place(tag, float(coefficient))

        def pull(which: int, x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(self.path[which][1](x)[1]).ravel()

        arrivals, arcs = value["arrivals"], value["arcs"]
        before = after.copy()
        for node in range(1, N + 1):
            for which, multipliers in enumerate(path_nodes):
                if multipliers[node] != 0.0:
                    before[node] += multipliers[node] * pull(which, arcs[node - 1][1][-1])
        # The first arc carries the costate back to the start.
        _, flown, stm = arcs[0]
        after[0] = stm[-1].T @ before[1]
        for (arc, point), kicks in inside.items():
            if arc == 0:
                for which, kick in enumerate(kicks):
                    if kick != 0.0:
                        after[0] += kick * (stm[point].T @ pull(which, flown[point]))
        before[0] = after[0]
        for which, multipliers in enumerate(path_nodes):
            if multipliers[0] != 0.0:
                before[0] += multipliers[0] * pull(which, arrivals[0])

        # Limits on the controls, by how the controls are carried.
        first = self.first_control
        if self.form == "split":
            wide = np.repeat(self.scale, m)
            up = (at_upper[first : first + count * m] * wide).reshape(count, m)
            down = (at_upper[first + count * m :] * wide).reshape(count, m)
            component += up - down
        elif self.form == "plain":
            component += bound[first:].reshape(count, m)
        elif problem.control_norm_max is not None and at_largest.size:
            magnitude[full] += at_largest
        nodes_m = np.zeros((N + 1, m))
        nodes_1 = np.zeros(N + 1)
        nodes_m[:count], nodes_1[:count] = component, magnitude
        limited = problem.control_norm_max is not None

        start = np.zeros(n)
        if self.window is None:
            start = -before[0].copy()
        start[self.free] = bound[self.first_free : self.first_state]
        times = value["times"]
        stops = tuple(
            (
                float(arcs[arc][0][point]),
                int(arc),
                tuple(float(kick) for kick in kicks),
                tuple(float(v) for v in arcs[arc][1][point]),
            )
            for (arc, point), kicks in sorted(inside.items())
            if np.any(kicks)
        )
        assert times.size == N + 1
        return Duals(
            costate_before=before,
            costate_after=after,
            path=tuple(path_nodes),
            path_mid=tuple(np.zeros(0) for _ in self.path),
            terminal=terminal,
            control=np.zeros((N + 1, m)) if self.impulsive else nodes_m,
            control_norm=nodes_1 if limited and not self.impulsive else None,
            final_state=final_state,
            flight_time=float(bound[0]),
            departure=0.0 if self.window is None else float(bound[1]),
            impulse=nodes_m if self.impulsive else None,
            start=start,
            path_stops=stops,
        )

    def _balance(
        self,
        z: NDArray[np.float64],
        gradient: NDArray[np.float64],
        eq_jac: NDArray[np.float64],
        ineq_jac: NDArray[np.float64],
        lower: NDArray[np.float64] | None = None,
        upper: NDArray[np.float64] | None = None,
        rows: NDArray[np.bool_] | None = None,
        more: NDArray[np.float64] | None = None,
    ) -> Any:
        """Fit multipliers of the active constraints to the cost's gradient.

        ``more`` holds the gradients of further active constraints, each with a
        multiplier that cannot be negative. With it, or with ``rows``, the
        multipliers and the gradients they multiply are returned as well.
        """
        full = more is not None or rows is not None
        value = self.evaluate(self._key_point)
        lower = self.limits.lb if lower is None else lower
        upper = self.limits.ub if upper is None else upper
        size = gradient.size
        rows = np.ones(size, dtype=bool) if rows is None else rows
        columns = [eq_jac.T]
        least = [np.full(eq_jac.shape[0], -np.inf)]
        active = value["ineq"] <= _ACTIVE
        columns.append(ineq_jac[active].T)
        least.append(np.zeros(int(active.sum())))
        identity = np.eye(size)
        at_lower = z - lower <= _ACTIVE
        at_upper = upper - z <= _ACTIVE
        columns.append(identity[:, at_lower])
        least.append(np.zeros(int(at_lower.sum())))
        columns.append(-identity[:, at_upper])
        least.append(np.zeros(int(at_upper.sum())))
        if more is not None:
            columns.append(more.T)
            least.append(np.zeros(more.shape[0]))
        basis = np.hstack(columns)
        scale = float(np.abs(gradient).max())
        if scale == 0.0 or basis.shape[1] == 0:
            measure = 0.0 if scale == 0.0 else 1.0
            self._fitted = {
                "eq": eq_jac.shape[0],
                "active": np.flatnonzero(active),
                "at_lower": np.flatnonzero(at_lower),
                "at_upper": np.flatnonzero(at_upper),
                "size": size,
            }
            return (measure, np.zeros(basis.shape[1]), basis) if full else measure
        fit = lsq_linear(basis[rows], gradient[rows], bounds=(np.concatenate(least), np.inf))
        measure = float(np.abs(basis[rows] @ fit.x - gradient[rows]).max() / scale)
        # Which constraint each fitted multiplier belongs to, for `multipliers`.
        self._fitted = {
            "eq": eq_jac.shape[0],
            "active": np.flatnonzero(active),
            "at_lower": np.flatnonzero(at_lower),
            "at_upper": np.flatnonzero(at_upper),
            "size": size,
        }
        return (measure, fit.x, basis) if full else measure


class _Rows(ca.Callback):
    """One vector-valued piece of the transcription, as a function CasADi can call."""

    def __init__(self, name: str, work: _Transcription, value: str, jacobian: str | None) -> None:
        ca.Callback.__init__(self)
        self.work, self.value, self.jacobian_key = work, value, jacobian
        self.rows = int(np.atleast_1d(work.evaluate(work.reference)[value]).size)
        self.derivative: _Rows | None = None
        self.construct(name, {})

    def get_n_in(self) -> int:
        return 1 if self.jacobian_key is not None else 2

    def get_n_out(self) -> int:
        return 1

    def get_sparsity_in(self, index: int) -> ca.Sparsity:
        if index == 0:
            return ca.Sparsity.dense(self.work.size, 1)
        return ca.Sparsity.dense(self.rows // self.work.size, 1)

    def get_sparsity_out(self, index: int) -> ca.Sparsity:
        if self.jacobian_key is None:
            return ca.Sparsity.dense(self.rows // self.work.size, self.work.size)
        return ca.Sparsity.dense(self.rows, 1)

    def eval(self, arg: Any) -> list[Any]:
        try:
            result = self.work.guarded(np.array(arg[0]).ravel())[self.value]
        except PropagationError:
            # An arc that cannot be flown: tell the optimizer to shorten its step.
            result = np.full(self.rows, np.nan)
        if self.jacobian_key is None:
            return [np.atleast_2d(result)]
        return [np.atleast_1d(result)]

    def has_jacobian(self) -> bool:
        return self.jacobian_key is not None

    def get_jacobian(self, name: str, inames: Any, onames: Any, opts: Any) -> ca.Function:
        assert self.jacobian_key is not None
        self.derivative = _Rows(name, self.work, self.jacobian_key, None)
        return self.derivative


class _Iteration(ca.Callback):
    """Hands every iterate of the optimizer to a function; a True reply stops it."""

    def __init__(self, unknowns: int, rows: int, each: Any) -> None:
        ca.Callback.__init__(self)
        self.unknowns, self.rows, self.each = unknowns, rows, each
        self.construct("iteration", {})

    def get_n_in(self) -> int:
        return int(ca.nlpsol_n_out())

    def get_n_out(self) -> int:
        return 1

    def get_name_in(self, index: int) -> str:
        return str(ca.nlpsol_out(index))

    def get_name_out(self, index: int) -> str:
        return "ret"

    def get_sparsity_in(self, index: int) -> ca.Sparsity:
        name = ca.nlpsol_out(index)
        if name == "f":
            return ca.Sparsity.scalar()
        if name in ("x", "lam_x"):
            return ca.Sparsity.dense(self.unknowns)
        if name in ("g", "lam_g"):
            return ca.Sparsity.dense(self.rows)
        return ca.Sparsity(0, 0)

    def eval(self, arg: Any) -> list[Any]:
        return [1 if self.each(np.array(arg[0]).ravel()) else 0]


def solve_shooting(
    problem: Problem,
    guess: Guess,
    mesh: ArrayLike | None = None,
    *,
    growth: float = 1000.0,
    samples: int = 4,
    step: float = 0.02,
    passes: int = 80,
    tol: float = 1e-9,
    max_iterations: int = 150,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> ShootingSolution:
    """Solve an optimal control problem by multiple shooting from a guess.

    Parameters
    ----------
    problem : Problem
        The problem. Its model decides the control: a burn at every node for a
        model whose burns act in an instant, a thrust held over each arc
        otherwise. A model that carries mass is handled as any other.
    guess : Guess
        A trajectory to start from, such as a scan candidate's
        (:meth:`orbitect.optimize.scan.BurnScan.guess`) or another solution's.
        A solution with instant burns can start a problem with an engine of
        limited thrust, and one without the vehicle's mass a problem with it:
        each burn becomes a short arc of thrust, and the mass starts full.
    mesh : array_like, optional
        Node times as fractions of the flight, from 0 to 1. Defaults to
        :func:`shooting_mesh` on the guess with the given ``growth``.
    growth : float
        With no ``mesh``: the most an arc may multiply a change at its start.
    samples : int
        Points of each arc, its end included, at which the path constraints
        are imposed to begin with. After each solve the arcs are flown again
        and looked at closely; wherever a path constraint is broken between
        those points, the worst place joins them and the solve is repeated.
    step : float
        Most that the flight time and any component of a node's state may move
        in the first solve, nondimensional. The cost is lowered inside a box of
        this size around the current trajectory and the box is moved to the
        answer, twice the size if the answer reached its edge, until an answer
        lies inside its box. A solve that ends worse than it began is undone
        and repeated in a box a quarter the size.
    passes : int
        Most solves inside a box. A solve that uses them all returns the last
        trajectory it reached, which joins and flies but may not be a local
        optimum; its status says so.
    tol : float
        Largest constraint violation, gaps between arcs included, that counts
        as solved, nondimensional.
    max_iterations : int
        Most iterations of the optimizer in each of its runs. A solve is a few
        runs: one that makes the arcs of the guess join, one that minimizes
        the cost, and one more for every pass that adds path-constraint points.
    rtol, atol : float
        Integrator tolerances for the arcs.
    max_seconds : float, optional
        Wall-clock limit. The solve stops after the iteration in progress and
        returns the last trajectory whose arcs joined, or failing that the
        point it had reached, with status ``TIMED_OUT``.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        every iteration.

    Returns
    -------
    ShootingSolution
        ``success`` is True when the arcs join and every constraint holds to
        ``tol`` and the first-order conditions of a local optimum hold to one
        part in a thousand; ``status`` says which of those failed. As with any
        solver, check the answer with
        :func:`orbitect.verify.feasibility.feasibility_report`.

    Raises
    ------
    ValueError
        If the mesh is not increasing from 0 to 1, ``samples`` is below 1, or
        the cost does not suit the model.
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    if passes < 1:
        raise ValueError(f"passes must be at least 1, got {passes}")
    if mesh is None:
        tau = shooting_mesh(problem, guess, growth=growth)
    else:
        tau = np.array(mesh, dtype=np.float64)
        if tau.ndim != 1 or tau.size < 2 or np.any(np.diff(tau) <= 0.0):
            raise ValueError("mesh must be one-dimensional and strictly increasing")
        if tau[0] != 0.0 or tau[-1] != 1.0:
            raise ValueError("mesh must run from 0 to 1")
    work = _Transcription(problem, tau, samples, rtol, atol)
    watch = Watch(max_seconds, progress)
    z = work.start(guess)
    bounds = work.limits
    work.reference = z
    latest: dict[str, Any] = {"z": z.copy(), "iterations": 0}

    def after(point: NDArray[np.float64]) -> bool:
        """Record an iterate, report it, and say whether the time has run out."""
        latest["z"] = np.clip(np.array(point), bounds.lb, bounds.ub)
        latest["iterations"] += 1
        value = work.evaluate(latest["z"])
        doing = "joining the arcs" if work.joining else f"cost {value['cost']:.6g}"
        watch.tell(
            latest["iterations"],
            None,
            f"{doing}, largest gap between arcs {value['defect']:.2e}",
        )
        return watch.expired

    def run(start: NDArray[np.float64]) -> tuple[NDArray[np.float64], str]:
        """Run the optimizer from a point on whatever the transcription now minimizes."""
        work.reference = start
        first = work.evaluate(start)
        cost = _Rows("cost", work, "objective", "gradient")
        rows = _Rows("rows", work, "g", "g_jac")
        each = _Iteration(work.size, rows.rows, after)
        unknowns = ca.MX.sym("z", work.size)
        options: dict[str, Any] = {
            "print_time": False,
            "iteration_callback": each,
            "ipopt.tol": 1e-8,
            "ipopt.constr_viol_tol": 0.1 * tol,
            "ipopt.acceptable_tol": 1e-6,
            "ipopt.acceptable_constr_viol_tol": tol,
            "ipopt.max_iter": max_iterations,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.hessian_approximation": "limited-memory",
            "ipopt.limited_memory_max_history": 30,
            # The start is a trajectory, not a blank: keep the first steps near
            # it, and leave the controls that are off where they are.
            "ipopt.mu_init": 1e-5,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.warm_start_bound_push": 1e-9,
            "ipopt.warm_start_bound_frac": 1e-9,
            "ipopt.warm_start_slack_bound_push": 1e-9,
            "ipopt.warm_start_slack_bound_frac": 1e-9,
            "ipopt.warm_start_mult_bound_push": 1e-9,
        }
        nlp: dict[str, Any] = {"x": unknowns, "f": cost(unknowns), "g": rows(unknowns)}
        solver = ca.nlpsol("shooting", "ipopt", nlp, options)
        upper = np.concatenate([np.zeros(first["eq"].size), np.full(first["ineq"].size, np.inf)])
        result = solver(x0=start, lbx=bounds.lb, ubx=bounds.ub, lbg=0.0, ubg=upper)
        return (
            np.clip(np.array(result["x"]).ravel(), bounds.lb, bounds.ub),
            str(solver.stats()["return_status"]),
        )

    status = ""
    stopped = ""
    clear = False  # whether the path constraints hold all along every arc
    settled = False  # whether the last solve ended inside its box
    radius, largest_box = step, 1.0
    kept: NDArray[np.float64] | None = None  # the last trajectory whose arcs join
    base = work.bounds()
    try:
        for _ in range(passes):
            if work.infeasibility(z) > tol:
                # First the nearest trajectory whose arcs join; then the cost.
                # It is looked for in a box too, widened if it is not in there.
                work.joining, work.anchor = True, z.copy()
                for wider in (5.0, 20.0, 80.0, math.inf):
                    work.limits = bounds = work.near(work.anchor, wider * step)
                    z, stopped = run(work.anchor)
                    if watch.expired or work.infeasibility(z) <= tol:
                        break
                work.limits = bounds = base
                work.joining = False
            if watch.expired or work.infeasibility(z) > tol:
                break
            kept = z.copy()
            # Lower the cost inside a box around this trajectory. The dynamics
            # are only nearly linear close to it, and a step taken on trust
            # further out can land anywhere.
            before, cost_before = z.copy(), work.evaluate(z)["cost"]
            work.limits = work.near(z, radius)
            bounds = work.limits
            z, stopped = run(z)
            work.limits = bounds = base
            if watch.expired:
                break
            held = slice(0, work.first_control)
            moved = float(np.abs(z[held] - before[held]).max())
            gained = cost_before - work.evaluate(z)["cost"]
            if work.infeasibility(z) > tol or gained < -1e-9 * max(1.0, abs(cost_before)):
                # The box was too large for the linearization: go back, shrink
                # it, and do not try a box that large again.
                largest_box = 0.5 * radius
                z, radius = before, 0.25 * radius
                if radius < 1e-7:
                    # No smaller step lowers the cost: this is where it ends.
                    settled, clear = True, not work.watch_between(z)
                    break
                continue
            if gained < 0.0:
                z = before
            kept = z.copy()
            settled = moved < 0.999 * radius
            if not settled:
                radius = min(2.0 * radius, largest_box)
            # An idle control keeps the direction it was given. Turn each one
            # that would pay toward where it pays most, and go on.
            _, better = work.optimality(z)
            for index, direction in better.items():
                slot = work.first_control + work.controls + index * work.m
                z[slot : slot + work.m] = direction
            clear = not work.watch_between(z)
            if clear and settled and not better:
                break
        if watch.expired:
            status = TIMED_OUT
            if kept is not None:
                # Stopped mid-solve: go back to the last trajectory that joins.
                z = kept
    except RuntimeError as error:
        z = latest["z"]
        status = f"the optimizer stopped: {error}"
    work.joining = False
    work.limits = base
    iterations = int(latest["iterations"])

    value = work.evaluate(z)
    worst = float(np.abs(value["eq"]).max(initial=0.0))
    worst = max(worst, float(-value["ineq"].min(initial=0.0)))
    optimality, _ = work.optimality(z)
    joined = worst <= tol
    stationary = optimality <= 1e-3
    if not status and joined and not clear:
        status = "a path constraint is still broken between the points where it is imposed"
        joined = False
    if not status and joined and not settled:
        status = "feasible, but still moving when the passes ran out"
        stationary = False
    if not status:
        if joined and stationary:
            status = f"local optimum of the shooting problem ({stopped})"
        elif joined:
            status = (
                f"feasible, but not a local optimum: {optimality:.1e} of the cost's "
                f"gradient is unbalanced ({stopped})"
            )
        else:
            status = f"not feasible: largest constraint violation {worst:.1e} ({stopped})"
    _, phase, _, controls = work.unpack(z)
    # Costates and prices need arcs that join; without them the fit means nothing.
    duals = work.duals(z) if joined else None
    u = np.zeros((work.N + 1, work.m))
    if not work.impulsive:
        u[:-1] = controls
        u[-1] = controls[-1]
    return ShootingSolution(
        problem=problem,
        t=np.asarray(value["times"]),
        x=np.asarray(value["arrivals"]),
        u=u,
        cost=float(value["cost"]),
        success=bool(joined and stationary and status != TIMED_OUT),
        status=status,
        iterations=iterations,
        departure_phase=phase,
        duals=duals,
        knots=None if work.impulsive else np.arange(work.N + 1),
        closed=work.impulsive,
        impulses=np.array(controls) if work.impulsive else None,
        defect=float(value["defect"]),
        infeasibility=worst,
        optimality=optimality,
        growth=float(value["growth"]),
    )


def polish_by_shooting(
    solution: Solution, *, arcs: int = 30, max_seconds: float | None = None
) -> ShootingSolution:
    """Solve a collocation answer again by multiple shooting, so that it flies.

    Collocation holds the dynamics only to its mesh tolerance. Over a long,
    unstable flight that small gap grows: a 40-day departure from a low lunar
    orbit, accurate on every interval to 1e-9, misses its final distance by a
    kilometre when flown. Shooting flies every arc by construction. The answer
    is solved again with ``arcs`` arcs, the thrust held on each, with node
    times taken from the answer's own mesh so the arcs follow its burns.

    Parameters
    ----------
    solution : Solution
        A collocation answer to polish.
    arcs : int
        About how many shooting arcs. More holds the thrust closer to the
        answer's, at a cost in time: on that departure 30 arcs gave 304.9 m/s
        against the answer's 302.9 m/s in 85 s, and 60 arcs ran past 25 minutes.
    max_seconds : float, optional
        Wall-clock limit on the shooting solve.

    Returns
    -------
    ShootingSolution
        The polished answer; check it with the feasibility report before using it.
    """
    if arcs < 1:
        raise ValueError(f"arcs must be at least 1, got {arcs}")
    mesh = np.asarray(solution.mesh, dtype=np.float64)
    step = max(1, round((mesh.size - 1) / arcs))
    nodes = mesh[::step]
    if nodes[-1] != 1.0:
        nodes = np.append(nodes, 1.0)
    return solve_shooting(
        solution.problem, solution.as_guess(), mesh=nodes, max_seconds=max_seconds
    )
