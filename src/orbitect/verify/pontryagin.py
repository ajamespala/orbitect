r"""Pontryagin report: check that a solution is a local optimum, and price its limits.

A solver returns a trajectory and, with it, a multiplier for every constraint.
Mapped back to the continuous problem those multipliers are the costate
:math:`\lambda(t)`, the gradient of the remaining optimal cost with respect to the
state. Pontryagin's principle says what a costate must do along an optimal
trajectory. With the Hamiltonian :math:`H = F(u) + \lambda^T f(t, x, u)`:

* **Costate equation.** :math:`\dot\lambda = -(\partial f / \partial x)^T \lambda`,
  with a jump along a path constraint's gradient where the trajectory touches it.
* **Thrust law.** At every instant the control minimizes :math:`H` over the
  allowed controls. With :math:`q = (\partial f / \partial u)^T \lambda`, a
  per-axis fuel cost burns an axis only while :math:`|q_i| > 1`, and a delta-v
  cost burns along :math:`-q` only while :math:`|q| > 1`. These :math:`q` are the
  switching functions; :math:`-q` is Lawden's primer vector.
* **Hamiltonian.** For a model that does not depend on time, :math:`H` is
  constant. Its value is the rate at which the optimal cost changes with the
  final time, so it is fixed by the price of flight time.
* **Transversality.** At the end, :math:`\lambda` is a combination of the
  gradients of the terminal constraints.
* **Complementarity.** A multiplier is nonzero only where its limit is reached.

The report evaluates each on the solver's trajectory with the same model the
solver and the propagator use. The costate equation is integrated by the
propagator with the model's own Jacobian, so no adjoint equation is derived by
hand. Each row is measured against the size of the quantities involved and gets a
plain pass or fail.

These are necessary conditions for a local optimum. Passing them says the answer
cannot be improved by small changes; it does not rule out a different, better
trajectory elsewhere.

Prices
------
A multiplier is also a price: how much the minimized quantity would drop if its
limit were loosened by one unit. The report lists the price of every limit in the
problem, in engineering units, such as m/s per km of keepout radius or m/s per day
of flight time. A price is never negative, and it is zero for a limit the
trajectory does not reach. Prices refer to what the solver minimized: the
problem's cost plus, for the fuel costs, the small price on flight time
(``Problem.time_tiebreak``).

Burns that act in an instant
----------------------------
When the control is a velocity change at chosen instants there is no running
cost, and the thrust law is Lawden's primer vector test. The primer vector
:math:`p = -q` must never be longer than one, measured the way the cost measures
a burn, and every burn must be along it at a moment when its length is one. It
is checked at the nodes and between them. The Hamiltonian is the costate times
the coasting rate; it keeps its value across a burn only if the burn is timed
where the primer vector peaks, so a mistimed burn shows up there too.

The state is taken to be positions followed by velocities, and the model's
dynamics to be linear in the control, as they are for thrust acceleration.
One step beyond that is covered. A running cost that depends on the state,
:math:`\int L(x, u)\,dt`, is posed by carrying it as a state :math:`q` with
:math:`\dot q = L` and minimizing :math:`q(t_f)`. If :math:`L` holds
:math:`\tfrac12 w(x)\,|u|^2`, the dynamics hold a square of the control, and
the part of the Hamiltonian that depends on the control is

.. math::

    \lambda^T B_0\, u + \tfrac12\, (\lambda_q w)\, |u|^2 ,

with :math:`B_0` the control's pull at zero control. That is the parabola of
the energy cost with the costates' own weight on it, and it is minimized the
same way. The square must weigh every direction alike and bend upward, which
is checked along the solution; anything else is declined.

Reference: A. Bryson and Y.-C. Ho, "Applied Optimal Control", 1975, chapters 2
and 3.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.models.base import ControlledModel
from orbitect.models.extended import mass_index, position_dim
from orbitect.optimize.collocation import Duals, Solution, minimize_over_controls
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.symbolic import dynamics_function, split
from orbitect.propagate.propagator import propagate
from orbitect.verify.feasibility import Check

__all__ = ["PontryaginReport", "Price", "pontryagin_report"]

# Costates of one kind are measured against the largest of that kind, or against
# this share of the largest costate of any kind if that is larger.
_SMALL_COSTATE = 1e-3

# Times within each stretch between nodes at which the primer vector of a
# solution with instantaneous burns is checked.
_PRIMER_SAMPLES = 3

# A limit counts as reached only where its multiplier is at least this share of
# its largest multiplier.
_ACTIVE_SHARE = 1e-3


@dataclass(frozen=True)
class Price:
    """What one limit of the problem costs.

    Attributes
    ----------
    name : str
        The limit, for example ``"Lunar keepout"`` or ``"Longest flight"``.
    active : str
        When the trajectory is on the limit, in words: ``"no"``, ``"day 4.29"``,
        ``"days 0.00 to 1.44"``, ``"at the end"``. Days count from the start of
        the flight.
    value : float
        How much the minimized quantity would drop per unit the limit were
        loosened, in ``unit``. Never negative; zero when the limit is not reached.
    unit : str
        Unit of the price, for example ``"m/s per km"``.
    """

    name: str
    active: str
    value: float
    unit: str


@dataclass(frozen=True)
class PontryaginReport:
    r"""Result of checking a solution against Pontryagin's necessary conditions.

    Attributes
    ----------
    checks : tuple of Check
        The rows of the report.
    prices : tuple of Price
        The price of every limit in the problem.
    t : numpy.ndarray
        Node times, shape (N + 1,), nondimensional.
    costate : numpy.ndarray
        Costate at the nodes, shape (N + 1, n), nondimensional: cost per unit of
        each state component.
    hamiltonian : numpy.ndarray
        The Hamiltonian at the nodes, shape (N + 1,).
    hamiltonian_expected : float
        The value the Hamiltonian should hold: minus the price of flight time.
    switching : numpy.ndarray
        The switching functions :math:`q = (\partial f / \partial u)^T \lambda`
        at the nodes, shape (N + 1, m). A per-axis fuel cost burns axis ``i``
        where ``|q[:, i]| > 1``; a delta-v cost burns where the norm exceeds 1.
    control_gap : numpy.ndarray
        How far the Hamiltonian at the solver's control is above its minimum over
        the allowed controls, at each node, shape (N + 1,). Zero where the thrust
        law holds exactly.
    hamiltonian_size : float
        Size of the largest terms that make up the Hamiltonian, which its drift
        and its distance from the expected value are measured against.
    """

    checks: tuple[Check, ...]
    prices: tuple[Price, ...]
    t: NDArray[np.float64]
    costate: NDArray[np.float64]
    hamiltonian: NDArray[np.float64]
    hamiltonian_expected: float
    switching: NDArray[np.float64]
    control_gap: NDArray[np.float64]
    hamiltonian_size: float = 1.0

    @property
    def passed(self) -> bool:
        """True if every check passed."""
        return all(check.passed for check in self.checks)

    def __getitem__(self, name: str) -> Check:
        """Return the check whose name starts with ``name``."""
        for check in self.checks:
            if check.name.startswith(name):
                return check
        raise KeyError(name)

    def price(self, name: str) -> Price:
        """Return the price whose name starts with ``name``."""
        for price in self.prices:
            if price.name.startswith(name):
                return price
        raise KeyError(name)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per check: ``name``, ``desired``, ``value`` and ``passed``.

        Each value is a fraction of the size of the quantities involved, so it
        has no unit.
        """
        return [check.row() for check in self.checks]

    def price_rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per limit: ``name``, ``active``, ``value`` and ``unit``.

        Prices come in different units, such as m/s per km and m/s per day, so
        each row names its own.
        """
        return [
            {"name": p.name, "active": p.active, "value": float(p.value), "unit": p.unit}
            for p in self.prices
        ]

    def summary(self) -> dict[str, Any]:
        """Return the report as plain data, for a table or a front end.

        Returns
        -------
        dict
            ``passed`` and ``verdict`` (the answer to "is it a local optimum?"
            in a sentence); ``checks``, the rows; ``prices``, what each limit
            costs; and ``hamiltonian_expected``, the value the Hamiltonian
            should hold, nondimensional.
        """
        return {
            "passed": self.passed,
            "verdict": (
                "The trajectory meets Pontryagin's conditions for a local optimum"
                if self.passed
                else "One or more of Pontryagin's conditions is not met"
            ),
            "checks": self.rows(),
            "prices": self.price_rows(),
            "hamiltonian_expected": float(self.hamiltonian_expected),
        }

    def __str__(self) -> str:
        rows = [("Test", "Desired", "Value", "Status")]
        rows += [
            (c.name, c.desired, f"{c.value:.3g}", "pass" if c.passed else "FAIL")
            for c in self.checks
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        lines = [
            f"{row[0]:<{widths[0]}}  {row[1]:>{widths[1]}}  {row[2]:>{widths[2]}}  {row[3]}"
            for row in rows
        ]
        rule = "-" * len(lines[0])
        verdict = (
            "PASS: the trajectory meets Pontryagin's conditions for a local optimum"
            if self.passed
            else "FAIL: see the rows above"
        )
        table = [("Limit", "On the limit", "Price")]
        table += [(p.name, p.active, f"{p.value:.4g} {p.unit}") for p in self.prices]
        sizes = [max(len(row[i]) for row in table) for i in range(3)]
        priced = [
            f"{row[0]:<{sizes[0]}}  {row[1]:<{sizes[1]}}  {row[2]:>{sizes[2]}}" for row in table
        ]
        bar = "-" * len(priced[0])
        return "\n".join(
            [
                lines[0],
                rule,
                *lines[1:],
                rule,
                verdict,
                "",
                "What each limit costs: the saving per unit it is loosened",
                priced[0],
                bar,
                *priced[1:],
            ]
        )


def _gradient(constraint: Constraint, n: int) -> ca.Function:
    """Gradient of a constraint's function with respect to the state, from its expression."""
    x = ca.SX.sym("x", n)
    return ca.Function("gradient", [x], [ca.gradient(constraint.function(split(x)), x)])


def _evaluate(gradient: ca.Function, x: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.array(gradient(x)).ravel()


def _running_cost(cost: Cost, u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Evaluate the cost's integrand :math:`F(u)` on controls of shape (..., m)."""
    if cost is Cost.L1_CONTROL:
        return np.asarray(np.abs(u).sum(axis=-1))
    if cost is Cost.DELTA_V:
        return np.asarray(np.linalg.norm(u, axis=-1))
    if cost is Cost.CONTROL_ENERGY:
        return np.asarray(0.5 * np.sum(u * u, axis=-1))
    if cost is Cost.END:
        return np.zeros(u.shape[:-1])
    return np.ones(u.shape[:-1])


def _minimum_over_controls(
    problem: Problem,
    q: NDArray[np.float64],
    paid_weight: NDArray[np.float64] | None = None,
    bend_weight: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""Smallest value of :math:`F(u) + q \cdot u + c\, E(u)` over the allowed controls.

    This is the part of the Hamiltonian that depends on the control, minimized as
    Pontryagin's principle requires. :math:`F` is the cost's integrand. For a
    model that carries mass, :math:`E` is what the vehicle pays for (thrust, or
    thrust energy :math:`|u|^2 / 2` for an engine at constant power) and
    :math:`c` the mass costate's pull on it; otherwise :math:`c = 0`.

    The allowed controls are a box, a ball, or both. Collected, the terms are a
    weight on :math:`\sum_i |u_i|`, a weight on :math:`|u|`, half the square of
    :math:`|u|` for the energy cost, and :math:`q \cdot u`. A box with no weight
    on :math:`|u|` separates by component, and a ball with no weight on the
    components' magnitudes depends only on the thrust along :math:`-q`; both are
    minimized exactly by comparing a few candidates. The rest are small programs
    solved numerically, which is supported only without a mass.

    Parameters
    ----------
    problem : Problem
        Supplies the cost, the control limits and what the model pays for.
    q : numpy.ndarray, shape (k, m)
        Switching functions, one row per instant.
    paid_weight : numpy.ndarray, shape (k,), optional
        :math:`c` at each instant.
    bend_weight : numpy.ndarray, shape (k,), optional
        A further weight on :math:`|u|^2 / 2` at each instant, not negative:
        what the costates add when the dynamics hold a square of the control,
        as a running cost carried as a state does.

    Returns
    -------
    numpy.ndarray, shape (k,)
    """
    cost, lower, upper = problem.cost, problem.control_lower, problem.control_upper
    radius = problem.control_norm_max
    corner = float(np.linalg.norm(np.maximum(np.abs(lower), np.abs(upper))))
    ball_matters = radius is not None and radius < corner
    box_matters = radius is None or bool(np.any(upper < radius) or np.any(lower > -radius))
    size = np.linalg.norm(q, axis=1)
    count, m = q.shape
    c = np.zeros(count) if paid_weight is None else np.asarray(paid_weight, dtype=np.float64)
    paid = getattr(problem.model, "effort", None)
    # Weights on the sum of the components' magnitudes and on the magnitude.
    per_axis = (1.0 if cost is Cost.L1_CONTROL else 0.0) + (c if paid == "per_axis" else 0.0)
    magnitude = (1.0 if cost is Cost.DELTA_V else 0.0) + (c if paid == "magnitude" else 0.0)
    per_axis, magnitude = np.broadcast_to(per_axis, count), np.broadcast_to(magnitude, count)
    if m == 1:
        # In one dimension the magnitude is the absolute value.
        per_axis, magnitude = per_axis + magnitude, np.zeros(count)
    # Weight on half the square of the magnitude: the energy cost, and what the
    # mass costate adds for an engine at constant power.
    square = np.broadcast_to(
        (1.0 if cost is Cost.CONTROL_ENERGY else 0.0) + (c if paid == "energy" else 0.0), count
    )
    if bend_weight is not None:
        square = square + np.asarray(bend_weight, dtype=np.float64)
    # Where that weight is positive the terms are an upward parabola with a flat
    # point inside the limits to try; elsewhere the minimum is on a limit or at zero.
    curved = square > 0.0
    bend = np.where(curved, square, 1.0)
    constant = 1.0 if cost is Cost.TIME else 0.0
    if not np.any(lower) and not np.any(upper):
        # A coast: no thrust is allowed, so there is nothing to choose.
        return np.full(count, constant)

    def best(values: list[NDArray[np.float64]]) -> NDArray[np.float64]:
        return np.asarray(np.min(np.stack(values), axis=0))

    if paid == "pulsed":
        # An engine at constant power with a smallest thrust F pays
        # a max(a, F) / 2 for a thrust of size a: a straight line in a below F
        # and an upward parabola above. Only the thrust along -q matters, so the
        # minimum is at zero, at F, at the largest thrust or where the parabola
        # is flat.
        floor = float(getattr(problem.model, "min_thrust", 0.0))
        reach = corner if radius is None else min(radius, corner)
        if box_matters:
            raise NotImplementedError(
                "an engine with a smallest thrust is checked with a limit on the thrust's "
                "size (control_norm_max) that the component bounds do not cut into"
            )
        weight = c + (1.0 if cost is Cost.CONTROL_ENERGY else 0.0)

        def pulsed(s: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(0.5 * weight * s * np.maximum(s, floor) - size * s)

        positive = np.where(weight > 0.0, weight, 1.0)
        candidates = [
            pulsed(np.zeros(count)),
            pulsed(np.full(count, min(floor, reach))),
            pulsed(np.full(count, reach)),
            pulsed(np.clip(size / positive, min(floor, reach), reach)),
        ]
        return np.asarray(constant + best(candidates))

    if not ball_matters and not magnitude.any():
        # Each component is on its own. On each side of zero its part is a
        # straight line or an upward parabola, so the minimum is at a bound, at
        # zero, or where the parabola is flat.
        weight = per_axis[:, None]

        def part(u: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(0.5 * square[:, None] * u * u + weight * np.abs(u) + q * u)

        low, high = np.broadcast_to(lower, q.shape), np.broadcast_to(upper, q.shape)
        candidates = [part(low), part(high), part(np.clip(0.0, low, high))]
        if curved.any():
            flat_up = -(q + weight) / bend[:, None]
            flat_down = -(q - weight) / bend[:, None]
            candidates.append(part(np.clip(flat_up, np.maximum(low, 0.0), np.maximum(high, 0.0))))
            candidates.append(
                part(np.clip(flat_down, np.minimum(low, 0.0), np.minimum(high, 0.0)))
            )
        return np.asarray(constant + best(candidates).sum(axis=1))

    if not box_matters and not per_axis.any():
        assert radius is not None
        # Only the thrust along -q matters: a line or an upward parabola in its size.

        def along(s: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(0.5 * square * s * s + (magnitude - size) * s)

        least = problem.control_norm_min or 0.0
        candidates = [along(np.full(count, least)), along(np.full(count, radius))]
        if curved.any():
            candidates.append(along(np.clip((size - magnitude) / bend, least, radius)))
        return np.asarray(constant + best(candidates))

    if c.any() or bend_weight is not None or problem.control_norm_min:
        raise ValueError(
            "the Pontryagin report does not cover this mix of cost, thrust limits and "
            "thrusters for a model that carries mass, an engine with a lowest thrust, or "
            "dynamics that hold a square of the control"
        )
    if not box_matters and cost is Cost.L1_CONTROL:
        assert radius is not None
        # Only the part of each |q_i| above 1 pays for thrust on that axis.
        excess = np.linalg.norm(np.maximum(np.abs(q) - 1.0, 0.0), axis=1)
        return np.asarray(-radius * excess)

    # A box that cuts into the ball, or the delta-v cost in a box. Start each
    # search from full thrust against q, pulled back into the box.
    reach = corner if radius is None else min(radius, corner)
    against = -reach * q / np.where(size > 0.0, size, 1.0)[:, None]
    values = minimize_over_controls(problem, q, np.clip(against, lower, upper))
    if cost is Cost.DELTA_V:
        # With |q| <= 1 no thrust pays for itself, exactly.
        values = np.where(size <= 1.0, 0.0, np.minimum(values, 0.0))
    return values


@dataclass(frozen=True)
class _Adjoint:
    r"""A state, its costate and the Hamiltonian's explicit time dependence, as one model.

    The state is ``[x, lambda, w]`` with :math:`\dot\lambda = -A^T \lambda` and
    :math:`\dot w = \lambda^T \partial f / \partial t`, flown along a given
    control. ``A`` is the model's own Jacobian.
    """

    model: ControlledModel
    time_rate: ca.Function | None
    control: Callable[[float], NDArray[np.float64]]
    paid: Callable[[float], float] | None = None

    @property
    def state_dim(self) -> int:
        return 2 * self.model.state_dim + 1

    def rhs(self, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        n = self.model.state_dim
        x, lam = z[:n], z[n : 2 * n]
        u = self.control(t)
        A = self.model.jacobians(t, x, u)[0]
        extra = () if self.paid is None else (self.paid(t),)
        drift = 0.0
        if self.time_rate is not None:
            drift = float(lam @ np.array(self.time_rate(t, x, u, *extra)).ravel())
        return np.concatenate([self.model.rhs(t, x, u, *extra), -A.T @ lam, [drift]])

    def jacobian(self, t: float, z: NDArray[np.float64]) -> NDArray[np.float64]:
        raise NotImplementedError("the costate equation is integrated without a transition matrix")


def _fly_costates(
    solution: Solution,
    duals: Duals,
    gradients: list[ca.Function],
    time_rate: ca.Function | None,
    rtol: float,
    atol: float,
    inside: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Integrate the costate equation across every mesh interval.

    Each interval starts from the solver's state and costate at its first mesh
    point and is flown by the propagator along the solver's control. A path
    constraint active at a point inside the interval (a node between mesh points,
    Hermite-Simpson's midpoint, or a point along a shooting arc) kicks the
    costate there by its multiplier times its gradient.

    Returns
    -------
    mismatch : numpy.ndarray, shape (intervals, n)
        Flown costate less the solver's, at the end of each interval.
    costate : numpy.ndarray, shape (N + 1, n)
        Costate at every node: the solver's at the mesh points and the flown one
        at nodes between them, each the middle of any jump there.
    drift : numpy.ndarray, shape (N + 1,)
        Change of the Hamiltonian from the start to each node owed to a model
        that depends on time; zero for one that does not.
    between : numpy.ndarray, shape (samples, n)
        The flown costate at ``inside`` evenly spaced times within each stretch
        between two nodes; empty if ``inside`` is zero.
    """
    model = solution.problem.model
    n = model.state_dim
    t = solution.t
    knots = solution.knot_index
    costate = np.zeros((t.size, n))
    costate[knots] = duals.costate
    drift = np.zeros(t.size)
    mismatch = np.zeros((knots.size - 1, n))
    between: list[NDArray[np.float64]] = []

    def fly(
        flow: _Adjoint, z: NDArray[np.float64], start: float, end: float
    ) -> NDArray[np.float64]:
        if not inside:
            return np.asarray(propagate(flow, z, (start, end), rtol=rtol, atol=atol).x[-1])
        grid = np.linspace(start, end, inside + 2)
        flown = propagate(flow, z, (start, end), t_eval=grid, rtol=rtol, atol=atol)
        between.extend(flown.x[1:-1, n : 2 * n])
        return np.asarray(flown.x[-1])

    for k in range(knots.size - 1):
        first, last = int(knots[k]), int(knots[k + 1])
        flow = _Adjoint(model, time_rate, solution.interval_control(k), solution.interval_paid(k))
        # Where the flight pauses inside the interval: (time, node or None, kicks).
        stops: list[tuple[float, int | None, list[float]]] = [
            (float(t[i]), i, [float(m[i]) for m in duals.path]) for i in range(first + 1, last)
        ]
        if any(m.size for m in duals.path_mid):
            middle = 0.5 * float(t[first] + t[last])
            stops.append((middle, None, [float(m[k]) for m in duals.path_mid]))
        # Points along a shooting arc where a path constraint is active.
        stops += [(stop[0], None, list(stop[2])) for stop in duals.path_stops if stop[1] == k]
        z = np.concatenate([solution.interval_start(k), duals.costate_after[k], [drift[first]]])
        now = float(t[first])
        for time, node, kicks in sorted(stops, key=lambda stop: stop[0]):
            z = fly(flow, z, now, time)
            before = z[n : 2 * n].copy()
            for gradient, kick in zip(gradients, kicks, strict=True):
                if kick != 0.0:
                    z[n : 2 * n] -= kick * _evaluate(gradient, z[:n])
            if node is not None:
                costate[node] = 0.5 * (before + z[n : 2 * n])
                drift[node] = z[-1]
            now = time
        z = fly(flow, z, now, float(t[last]))
        mismatch[k] = z[n : 2 * n] - duals.costate_before[k + 1]
        drift[last] = z[-1]
    return mismatch, costate, drift, np.array(between).reshape(-1, n)


def _cost_unit(problem: Problem) -> tuple[float, str]:
    """Factor from the nondimensional cost to engineering units, and the unit's name."""
    scales = problem.scales
    if problem.cost is Cost.END and problem.end_cost is not None:
        return problem.end_cost.factor, problem.end_cost.unit or "unit"
    if problem.cost is Cost.TIME:
        return float(units.time_to_days(1.0, scales)), "days"
    if problem.cost is Cost.CONTROL_ENERGY:
        return (1e3 * scales.AU_kms2) ** 2 * scales.TU_s, "m^2/s^3"
    return 1e3 * float(units.velocity_to_kms(1.0, scales)), "m/s"


def _slack(
    constraint: Constraint, x: NDArray[np.float64], multipliers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Distance of a constraint's function from the bound its multiplier belongs to."""
    value = constraint.value(x)
    return np.asarray(
        np.where(multipliers > 0.0, constraint.upper - value, value - constraint.lower)
    )


def _product(multipliers: NDArray[np.float64], slack: NDArray[np.float64]) -> float:
    """Largest multiplier times distance from its limit; a limit at infinity has none."""
    finite = np.isfinite(slack)
    if not finite.any():
        return 0.0
    return float(np.abs(multipliers[finite] * slack[finite]).max())


def _reached(multipliers: NDArray[np.float64], slack: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Say where a limit is reached, from its multipliers and distances to the limit.

    An interior-point solver leaves a tiny multiplier on every limit, with the
    product of multiplier and distance about equal everywhere. On a limit that is
    reached the multiplier is the larger of the two; elsewhere the distance is.
    Multipliers far below the largest are left out as well.
    """
    size = np.abs(multipliers)
    largest = float(size.max()) if size.size else 0.0
    reached: NDArray[np.bool_] = (size > slack) & (size >= _ACTIVE_SHARE * largest)
    return reached


def _when(
    problem: Problem,
    t: NDArray[np.float64],
    reached: NDArray[np.bool_],
    multipliers: NDArray[np.float64],
) -> str:
    """Say when a limit is reached, in days from the start, one stretch at a time."""
    index = np.flatnonzero(reached)
    if index.size == 0:
        return "no"
    days = np.asarray(units.time_to_days(t - t[0], problem.scales))
    stretches = []
    # Samples up to four apart belong to one stretch: along a limit the solver may
    # leave a sample or two just short of it.
    for run in np.split(index, np.flatnonzero(np.diff(index) > 4) + 1):
        if run.size <= 2:
            # A touch shows up on one sample or on two neighbors; place it between
            # them by the weight each carries.
            weight = np.abs(multipliers[run])
            stretches.append(f"day {float(days[run] @ weight / weight.sum()):.2f}")
        else:
            stretches.append(f"days {days[run[0]]:.2f} to {days[run[-1]]:.2f}")
    shown = stretches[:3] + ([f"and {len(stretches) - 3} more"] if len(stretches) > 3 else [])
    return ", ".join(shown)


def _margin_rate(constraint: Constraint, gradient: ca.Function, x: NDArray[np.float64]) -> float:
    """How fast a constraint's function changes per unit of its margin, at state ``x``.

    A multiplier prices a unit of the function the solver sees, such as a squared
    distance; a user thinks in the margin's unit, such as km. Both are functions
    of the state with the same level surfaces, so their rates of change along the
    function's gradient give the conversion. The margin is only available as a
    number, so its rate is a central difference.
    """
    if constraint.margin_function is None:
        return 1.0
    direction = _evaluate(gradient, x)
    size = float(np.linalg.norm(direction))
    if size == 0.0:
        return 1.0
    step = 1e-6 * max(1.0, float(np.linalg.norm(x)))
    ahead, behind = x + step * direction / size, x - step * direction / size
    d_margin = float(constraint.margin(ahead) - constraint.margin(behind))
    d_value = float(constraint.value(ahead) - constraint.value(behind))
    return abs(d_value / d_margin) if d_margin != 0.0 else 1.0


def _node_rates(solution: Solution) -> NDArray[np.float64]:
    """Evaluate the model's dynamics at every node, with the thrust paid for if it has one."""
    model = solution.problem.model
    t, x, u = solution.t, solution.x, solution.u
    if solution.paid is None:
        return np.array([model.rhs(float(t[k]), x[k], u[k]) for k in range(t.size)])
    return np.array(
        [model.rhs(float(t[k]), x[k], u[k], float(solution.paid[k])) for k in range(t.size)]  # type: ignore[call-arg]
    )


def _midpoint_states(solution: Solution) -> NDArray[np.float64]:
    """Return the solver's states at the interval midpoints, from its Hermite cubics."""
    t, x = solution.t, solution.x
    rates = _node_rates(solution)
    h = np.diff(t)[:, None]
    return np.asarray(0.5 * (x[:-1] + x[1:]) + h / 8.0 * (rates[:-1] - rates[1:]))


def _prices(
    solution: Solution,
    duals: Duals,
    path_gradients: list[ca.Function],
    terminal_gradients: list[ca.Function],
) -> tuple[list[Price], float]:
    """Price every limit of the problem, and measure complementarity.

    Returns
    -------
    prices : list of Price
    complementarity : float
        Largest product of a multiplier and the distance from its limit.
    """
    problem = solution.problem
    scales = problem.scales
    t, x, u = solution.t, solution.x, solution.u
    n, m = x.shape[1], u.shape[1]
    half = position_dim(problem.model)
    mass = mass_index(problem.model)
    factor, cost_unit = _cost_unit(problem)
    per_km = factor / float(units.length_to_km(1.0, scales))
    per_ms = factor / (1e3 * float(units.velocity_to_kms(1.0, scales)))
    per_day = factor / float(units.time_to_days(1.0, scales))
    per_mms2 = factor / (1e6 * float(units.accel_to_kms2(1.0, scales)))
    products = [0.0]
    prices: list[Price] = []

    # --- The start --------------------------------------------------------------
    if problem.departure_window is None and half > 0:
        start = duals.costate_before[0]
        prices += [
            Price(
                "Start position (fixed)",
                "at the start",
                float(np.linalg.norm(start[:half])) * per_km,
                f"{cost_unit} per km",
            ),
            Price(
                "Start velocity (fixed)",
                "at the start",
                float(np.linalg.norm(start[half : 2 * half])) * per_ms,
                f"{cost_unit} per m/s",
            ),
        ]
        if mass is not None and not problem.start_free[mass]:
            # The mass is carried as a fraction of the initial mass.
            prices.append(
                Price(
                    "Start mass (fixed)",
                    "at the start",
                    abs(float(start[mass])) * factor / 100.0,
                    f"{cost_unit} per percent",
                )
            )
    if problem.start_lower is not None and problem.start_upper is not None:
        # Values the solver chose at the start: a price only where one sits on
        # a bound.
        names = getattr(problem.model, "state_names", ())
        multipliers = np.zeros(n) if duals.start is None else duals.start
        for index in np.flatnonzero(problem.start_free):
            name = names[index] if index < len(names) else f"Start value {index}"
            multiplier, value = float(multipliers[index]), float(x[0, index])
            low, high = float(problem.start_lower[index]), float(problem.start_upper[index])
            distance = high - value if multiplier > 0.0 else value - low
            products.append(abs(multiplier) * distance)
            on_limit = abs(multiplier) > distance
            for label, side in (("lowest", multiplier < 0.0), ("highest", multiplier > 0.0)):
                on = bool(on_limit and side)
                prices.append(
                    Price(
                        f"{name}: {label} allowed",
                        "yes" if on else "no",
                        abs(multiplier) * factor if on else 0.0,
                        f"{cost_unit} per unit",
                    )
                )

    # --- Path constraints -------------------------------------------------------
    # Every point where the solver imposed the path constraints, in time order:
    # the nodes and, for Hermite-Simpson, the interval midpoints.
    midpoints = any(m.size for m in duals.path_mid)
    when, where = t, x
    if midpoints:
        when = np.concatenate([t, 0.5 * (t[:-1] + t[1:])])
        where = np.vstack([x, _midpoint_states(solution)])
    if duals.path_stops:
        # Points along a shooting arc where a constraint is active.
        when = np.concatenate([when, [stop[0] for stop in duals.path_stops]])
        where = np.vstack([where, [stop[3] for stop in duals.path_stops]])
    order = np.argsort(when, kind="stable")
    when, where = when[order], where[order]
    for which, (constraint, gradient, at_nodes, at_mid) in enumerate(
        zip(problem.path, path_gradients, duals.path, duals.path_mid, strict=True)
    ):
        along = np.array([stop[2][which] for stop in duals.path_stops], dtype=np.float64)
        pieces = [at_nodes, at_mid, along] if midpoints else [at_nodes, along]
        multipliers = np.concatenate(pieces)[order]
        slack = _slack(constraint, where, multipliers)
        products.append(_product(multipliers, slack))
        reached = _reached(multipliers, slack)
        total = sum(
            abs(multipliers[i]) * _margin_rate(constraint, gradient, where[i])
            for i in np.flatnonzero(reached)
        )
        prices.append(
            Price(
                constraint.name,
                _when(problem, when, reached, multipliers),
                float(total) * factor,
                f"{cost_unit} per {constraint.margin_unit or 'unit'}",
            )
        )

    # --- The end ----------------------------------------------------------------
    for constraint, gradient, multiplier in zip(
        problem.terminal, terminal_gradients, duals.terminal, strict=True
    ):
        single = np.array([multiplier])
        end = solution.end_state
        slack = _slack(constraint, end[None, :], single)
        products.append(_product(single, slack))
        at_limit = bool(abs(multiplier) > slack[0])
        rate = _margin_rate(constraint, gradient, end)
        prices.append(
            Price(
                constraint.name,
                "at the end" if at_limit else "no",
                abs(multiplier) * rate * factor if at_limit else 0.0,
                f"{cost_unit} per {constraint.margin_unit or 'unit'}",
            )
        )
    if problem.xf is not None:
        fixed = ~np.isnan(problem.xf)
        for name, part, scale, unit in (
            ("End position (fixed)", slice(0, half), per_km, "km"),
            ("End velocity (fixed)", slice(half, 2 * half), per_ms, "m/s"),
        ):
            if fixed[part].any():
                size = float(np.linalg.norm(duals.final_state[part]))
                prices.append(Price(name, "at the end", size * scale, f"{cost_unit} per {unit}"))

    # --- Thrust limits ----------------------------------------------------------
    # At the control nodes and, for a polynomial control, on the coefficients
    # that confine it between them.
    lower, upper = problem.control_lower, problem.control_upper
    axes = "xyz" if m == 3 else [str(i + 1) for i in range(m)]
    times, values, component, magnitude = t, u, duals.control, duals.control_norm
    if (
        duals.between is not None
        and duals.between_map is not None
        and duals.control_between is not None
    ):
        mesh = solution.knot_times
        matrix = duals.between_map
        middle = (
            0.5 * (mesh[:-1] + mesh[1:])[:, None] + 0.5 * np.diff(mesh)[:, None] * duals.between
        )
        inside = np.vstack([matrix @ solution.control_nodes(k)[1] for k in range(mesh.size - 1)])
        order = np.argsort(np.concatenate([t, middle.ravel()]), kind="stable")
        times = np.concatenate([t, middle.ravel()])[order]
        values = np.vstack([u, inside])[order]
        component = np.vstack([duals.control, duals.control_between])[order]
        if magnitude is not None and duals.control_norm_between is not None:
            magnitude = np.concatenate([magnitude, duals.control_norm_between])[order]
    what, scale, unit = "Thrust limit", per_mms2, "mm/s^2"
    if solution.impulses is not None and duals.impulse is not None:
        # The control is a velocity change at the mesh points; its bounds limit each burn.
        times, values, component, magnitude = (
            solution.knot_times,
            solution.impulses,
            duals.impulse,
            None,
        )
        what, scale, unit = "Burn limit", per_ms, "m/s"
    slack_u = np.where(component > 0.0, upper - values, values - lower)
    limits = [(f"{what}, {axes[i]} axis", component[:, i], slack_u[:, i]) for i in range(m)]
    if magnitude is not None and problem.control_norm_max is not None:
        slack_norm = problem.control_norm_max - np.linalg.norm(values, axis=1)
        limits.append((f"{what}, magnitude", magnitude, slack_norm))
    for name, multipliers, slack in limits:
        products.append(_product(multipliers, slack))
        reached = _reached(multipliers, slack)
        prices.append(
            Price(
                name,
                _when(problem, times, reached, multipliers),
                float(np.abs(multipliers[reached]).sum()) * scale,
                f"{cost_unit} per {unit}",
            )
        )

    # --- Flight time and the departure window -----------------------------------
    shortest, longest = (bound - problem.t0 for bound in problem.tf_bounds)
    ranges = [("flight", duals.flight_time, float(t[-1] - t[0]), shortest, longest)]
    clock = getattr(problem.model, "independent_unit", None)
    span_unit = "day"
    if clock is not None:
        # The flight is measured in the model's own independent variable.
        span_unit, per_day = clock[0], factor * clock[1]
    if problem.departure_window is not None:
        ranges.append(
            ("departure", duals.departure, solution.departure_phase, *problem.departure_window)
        )
    for what, multiplier, value, low, high in ranges:
        distance = high - value if multiplier > 0.0 else value - low
        products.append(abs(multiplier) * distance)
        on_limit = abs(multiplier) > distance
        size = abs(multiplier) * per_day if on_limit else 0.0
        unit = f"{cost_unit} per {span_unit}"
        if low == high:
            better = "longer" if multiplier > 0.0 else "shorter"
            prices.append(Price(f"Flight time (fixed; {better} is cheaper)", "yes", size, unit))
            continue
        names = (
            ("Shortest flight", "Longest flight")
            if what == "flight"
            else ("Earliest departure", "Latest departure")
        )
        for name, side in zip(names, (multiplier < 0.0, multiplier > 0.0), strict=True):
            on = bool(on_limit and side)
            prices.append(Price(name, "yes" if on else "no", size if on else 0.0, unit))

    return prices, max(products)


def pontryagin_report(
    solution: Solution,
    *,
    costate_tol: float = 1e-6,
    hamiltonian_tol: float = 1e-2,
    control_tol: float = 1e-2,
    transversality_tol: float = 1e-6,
    complementarity_tol: float = 1e-6,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> PontryaginReport:
    """Check a solution against Pontryagin's necessary conditions and price its limits.

    Parameters
    ----------
    solution : Solution
        A converged solution that carries its multipliers (``solution.duals``).
    costate_tol : float
        Largest acceptable mismatch between the solver's costates and the costate
        equation integrated across one mesh interval, as a fraction of the largest
        costate of the same kind (position or velocity).
    hamiltonian_tol : float
        Largest acceptable drift of the Hamiltonian, and distance from its
        expected value, as a fraction of the largest terms that make it up.
    control_tol : float
        Largest acceptable gap between the Hamiltonian at the solver's control and
        its minimum over the allowed controls, on the same scale.
    transversality_tol : float
        Largest acceptable mismatch in the end conditions on the costate, as a
        fraction of the largest costate.
    complementarity_tol : float
        Largest acceptable product of a multiplier and the distance from its
        limit, nondimensional.
    rtol, atol : float
        Integrator tolerances for the costate equation.

    Returns
    -------
    PontryaginReport
        ``print`` it for the tables; ``passed`` is the overall verdict.

    Raises
    ------
    ValueError
        If the solution carries no multipliers, or the model's dynamics are not
        linear in the control.

    Notes
    -----
    A control that is linear between nodes cannot switch instantly, so across a
    thrust switch the solver's control is not the one the thrust law asks for, and
    the Hamiltonian steps by an amount proportional to the width of that mesh
    interval. Tighten ``switch_resolution`` in
    :func:`orbitect.optimize.refine.solve` to shrink it.
    """
    duals = solution.duals
    if duals is None:
        raise ValueError("the solution carries no multipliers; solve it with orbitect's solvers")
    problem = solution.problem
    model = problem.model
    n, m = model.state_dim, model.control_dim
    half = position_dim(model)
    t, x, u = solution.t, solution.x, solution.u
    N = t.size - 1

    # The dynamics must be linear in the control and, for a model that carries
    # mass, in the thrust it pays for.
    ts, xs, us = (ca.SX.sym(name, size) for name, size in (("t", 1), ("x", n), ("u", m)))
    carries_mass = getattr(model, "effort", None) is not None
    inputs = [ts, xs, us, ca.SX.sym("paid")] if carries_mass else [ts, xs, us]
    rate = dynamics_function(model)(*inputs)
    driven = ca.vertcat(*inputs[2:])
    bend: ca.Function | None = None
    by_control = ca.jacobian(rate, driven)
    if ca.depends_on(by_control, driven):
        # A square of the control is covered where it is the same in every
        # direction, as in a running cost carried as a state: the Hamiltonian
        # is then a parabola in the control, as it is for the energy cost.
        costate = ca.SX.sym("costate", n)
        curvature = ca.hessian(ca.dot(costate, rate), driven)[0]
        quadratic = not ca.depends_on(curvature, driven)
        if carries_mass or solution.impulses is not None or not quadratic:
            raise ValueError(
                "the Pontryagin report needs dynamics that are linear in the control, "
                "or that add to that only a square of the control"
            )
        bend = ca.Function("bend", [ts, xs, costate], [curvature])
    by_time = ca.jacobian(rate, ts)
    time_rate = ca.Function("ft", inputs, [by_time]) if by_time.nnz() else None
    path_gradients = [_gradient(constraint, n) for constraint in problem.path]
    terminal_gradients = [_gradient(constraint, n) for constraint in problem.terminal]

    # --- Costate equation -------------------------------------------------------
    # For burns that act in an instant the primer vector is also checked
    # between nodes, where nothing holds it down.
    mismatch, lam, accumulated, lam_between = _fly_costates(
        solution,
        duals,
        path_gradients,
        time_rate,
        rtol,
        atol,
        inside=_PRIMER_SAMPLES if solution.impulses is not None else 0,
    )
    both = np.abs(np.vstack([duals.costate_before, duals.costate_after])).max(axis=0)
    # Costates are compared with others of their kind: positions, velocities and,
    # if the state has one, the mass.
    # A kind that is all but zero, such as the position costates of a problem
    # that does not care where it ends, is compared with a thousandth of the
    # largest costate instead of with its own rounding error.
    floor = _SMALL_COSTATE * float(both.max()) if both.max() > 0.0 else 1.0
    # Anything after the velocities (a mass, a constant, a total, a clock) is a
    # kind of its own.
    kind = np.ones(n)
    groups = [slice(0, half), slice(half, 2 * half)]
    for group in (*groups, *(slice(j, j + 1) for j in range(2 * half, n))):
        if both[group].size:
            kind[group] = max(float(both[group].max()), floor)
    names = getattr(model, "state_names", ())
    if len(names) > 2 * half:
        # A constant or a total: its costate is the running sum of the other
        # costates times how much the dynamics lean on it, and for a constant
        # the solver chose that sum comes back to zero. Its error is compared
        # with the size of what is summed, not with the near-zero result.
        own = mass_index(model)
        leaning = np.array(
            [
                np.abs(lam[k][:, None] * model.jacobians(float(t[k]), x[k], u[k])[0]).sum(axis=0)
                for k in range(N + 1)
            ]
        )
        summed = 0.5 * np.diff(t) @ (leaning[:-1] + leaning[1:])
        for j in range(2 * half, n):
            if j != own:
                kind[j] = max(kind[j], float(summed[j]))
    costate_error = float((np.abs(mismatch) / kind).max())

    # --- Hamiltonian ------------------------------------------------------------
    rates = _node_rates(solution)
    running = _running_cost(problem.cost, u)
    hamiltonian = running + np.sum(lam * rates, axis=1)
    terms = np.abs(running) + np.sum(np.abs(lam * rates), axis=1)
    size = float(terms.max()) if terms.max() > 0.0 else 1.0
    # With a time-dependent model the Hamiltonian changes at a known rate; take
    # that out before asking whether it is constant.
    steady = hamiltonian - accumulated
    fuel_cost = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
    expected = -duals.flight_time - duals.linked_time
    expected -= problem.time_tiebreak if fuel_cost else 0.0
    if problem.cost is Cost.END and problem.end_cost is not None:
        expected -= problem.end_cost.time_price
    jumps = solution.jumps
    if jumps is None:
        hamiltonian_drift = float(steady.max() - steady.min()) / size
        hamiltonian_offset = abs(float(hamiltonian[-1]) - expected) / size
    else:
        # Burns that act in an instant: there is no running cost, and the
        # Hamiltonian is the costate times the coasting rate. It has a value on
        # arrival at each mesh point and another after the burn there. The two
        # agree when the burn is timed where the primer vector peaks. A burn at
        # the very start has nothing before it to agree with. Report the value
        # each interval starts with, and at the end the value on arrival.
        knots = solution.knot_index
        after = hamiltonian.copy()
        for k, node in enumerate(knots[:-1]):
            after[node] = lam[node] @ model.rhs(float(t[node]), x[node] + jumps[k], u[node])
        both_sides = np.concatenate([steady[1:], after - accumulated])
        hamiltonian_drift = float(both_sides.max() - both_sides.min()) / size
        # Stretching the flight stretches every interval in proportion, so the
        # price of flight time balances the intervals' values weighted by length.
        level = float(np.diff(solution.mesh) @ (after - accumulated)[knots[:-1]])
        hamiltonian_offset = abs(level + float(accumulated[-1]) - expected) / size
        hamiltonian = after

    # --- Thrust law -------------------------------------------------------------
    paid_weight = np.zeros(N + 1)
    if jumps is not None and solution.impulses is not None:
        # The primer vector is minus the switching function. No burn pays for
        # itself while its length, measured the way the cost measures a burn,
        # stays within one; a burn is along it where the length is one.
        burns = solution.impulses
        kick = np.asarray(model.kick_matrix)  # type: ignore[attr-defined]
        switching = lam @ kick
        if problem.cost is Cost.DELTA_V:
            reach = np.linalg.norm(switching, axis=1)
            reach_between = np.linalg.norm(lam_between @ kick, axis=1)
            charged = np.linalg.norm(burns, axis=1)
        else:
            reach = np.abs(switching).max(axis=1)
            reach_between = np.abs(lam_between @ kick).max(axis=1)
            charged = np.abs(burns).sum(axis=1)
        control_gap = np.maximum(reach - 1.0, 0.0)
        total = float(charged.sum())
        if total > 0.0:
            at_burns = switching[solution.knot_index]
            control_gap[solution.knot_index] += (
                charged + np.sum(at_burns * burns, axis=1)
            ) / total
        gap = max(float(control_gap.max()), float(reach_between.max(initial=0.0)) - 1.0)
    elif carries_mass:
        # The thrust acts through 1 / m, and the mass costate pulls on the thrust
        # paid for.
        pieces = [model.effort_jacobians(float(t[k]), x[k]) for k in range(N + 1)]  # type: ignore[attr-defined]
        switching = np.array([B.T @ lam[k] for k, (B, _) in enumerate(pieces)])
        paid_weight = np.array([e @ lam[k] for k, (_, e) in enumerate(pieces)])
        if solution.paid is not None:
            spent = solution.paid
        elif model.effort == "energy":  # type: ignore[attr-defined]
            spent = 0.5 * np.sum(u * u, axis=1)
        else:
            spent = np.zeros(N + 1)
    else:
        # The pull on the control where there is none; with dynamics linear in
        # the control that is the pull everywhere.
        at_rest = np.zeros(m) if bend is not None else None
        switching = np.array(
            [
                model.jacobians(float(t[k]), x[k], u[k] if at_rest is None else at_rest)[1].T
                @ lam[k]
                for k in range(N + 1)
            ]
        )
        spent = np.zeros(N + 1)
    bend_weight: NDArray[np.float64] | None = None
    if bend is not None:
        curvatures = np.array([np.array(bend(t[k], x[k], lam[k])) for k in range(N + 1)])
        bend_weight = np.einsum("kii->k", curvatures) / m
        uneven = np.abs(curvatures - bend_weight[:, None, None] * np.eye(m)).max()
        if uneven > 1e-9 * max(1.0, float(np.abs(curvatures).max())) or bend_weight.min() < 0.0:
            raise ValueError(
                "the Pontryagin report covers a square of the control in the dynamics "
                "only where it weighs every direction alike and bends the Hamiltonian upward"
            )
    if jumps is None:
        at_control = running + np.sum(switching * u, axis=1) + paid_weight * spent
        if bend_weight is not None:
            at_control = at_control + 0.5 * bend_weight * np.sum(u * u, axis=1)
        control_gap = at_control - _minimum_over_controls(
            problem, switching, paid_weight, bend_weight
        )
        gap = float(control_gap.max()) / size

    # --- Transversality ---------------------------------------------------------
    end_condition = duals.final_state.copy()
    for gradient, multiplier in zip(terminal_gradients, duals.terminal, strict=True):
        end_condition += multiplier * _evaluate(gradient, solution.end_state)
    for gradient, multipliers in zip(path_gradients, duals.path, strict=True):
        end_condition += multipliers[-1] * _evaluate(gradient, x[-1])
    if problem.cost is Cost.END and problem.end_cost is not None:
        # The cost itself pulls on the final state.
        slope = _gradient(Constraint("end cost", problem.end_cost.function), n)
        end_condition += _evaluate(slope, solution.end_state)
    if duals.linked_end is not None:
        end_condition += duals.linked_end
    transversality = float((np.abs(duals.costate_before[-1] - end_condition) / kind).max())

    def row(name: str, value: float, limit: float) -> Check:
        return Check(name, f"<= {limit:.0e}", value, value <= limit)

    checks = [
        row("Costate equation: largest mismatch over an interval", costate_error, costate_tol),
        row("Hamiltonian: drift over the flight", hamiltonian_drift, hamiltonian_tol),
        row(
            "Hamiltonian: distance from the price of flight time",
            hamiltonian_offset,
            hamiltonian_tol,
        ),
        row("Thrust law: largest gap to the best allowed control", gap, control_tol),
        row("Transversality: costate at the end", transversality, transversality_tol),
    ]
    if problem.start_free.any() and duals.start is not None:
        # A value the solver chose at the start is worth nothing more or less
        # at the margin, unless it sits on a bound or a path constraint.
        start_condition = -duals.start
        for gradient, multipliers in zip(path_gradients, duals.path, strict=True):
            start_condition -= multipliers[0] * _evaluate(gradient, x[0])
        gap_at_start = np.abs(duals.costate_after[0] - start_condition) / kind
        chosen = float(gap_at_start[problem.start_free].max())
        checks.append(
            row("Transversality: values chosen at the start", chosen, transversality_tol)
        )
    if problem.departure_window is not None:
        # Sliding the start along the unpowered path changes the cost at the rate
        # costate . (unpowered state rate), plus what a time-dependent model adds
        # over the flight. That must balance the window's multiplier.
        before = duals.costate_before[0]
        coast = model.rhs(float(t[0]), x[0], np.zeros(m))
        slide = float(before @ coast) + float(accumulated[-1]) + duals.departure
        slide_size = float(np.sum(np.abs(before * coast)))
        departure = abs(slide) / (slide_size if slide_size > 0.0 else 1.0)
        checks.append(row("Transversality: point of departure", departure, transversality_tol))

    prices, complementarity = _prices(solution, duals, path_gradients, terminal_gradients)
    checks.append(
        row(
            "Complementarity: largest price times distance from its limit",
            complementarity,
            complementarity_tol,
        )
    )
    return PontryaginReport(
        checks=tuple(checks),
        prices=tuple(prices),
        t=t,
        costate=lam,
        hamiltonian=hamiltonian,
        hamiltonian_expected=expected,
        hamiltonian_size=size,
        switching=switching,
        control_gap=control_gap,
    )
