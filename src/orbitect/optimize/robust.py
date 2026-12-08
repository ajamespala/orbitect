r"""Robust optimal control by scenarios: one thrust plan that works in every case.

An optimal trajectory meets its goal with nothing to spare, so the first thing
that goes wrong breaks it. A robust plan is asked to work across a set of
cases :math:`s = 1, \dots, S` (an engine a little strong or weak, a pointing
error, a late start, an outage). All cases fly the same commanded control
:math:`u(t)`; each has its own trajectory and must meet every limit:

.. math::

    \min_{u,\ t_f}\ \rho\bigl(J_1, \dots, J_S\bigr) \quad \text{subject to} \quad
    \dot x_s = f_s(t, x_s, u), \quad g(x_s(t)) \ge 0, \quad
    h(x_s(t_f)) \ge 0 \quad \text{for every } s,

where :math:`\rho` is what the user chooses to minimize: the cost as planned,
the average over the cases, the average with its spread, or the bad tail.

The set of cases that matter is not known in advance, and carrying hundreds of
them is slow. So the cases are found: solve for the few in hand, fly the plan
through the propagator in many more, add the one that breaks it worst, and
solve again, until none of those flown breaks the plan. The answer comes with
a certificate: every case of a stated test set, flown through the propagator,
with a pass or a fail on each limit.

The plan is open loop: nothing is corrected in flight. That is the hardest
version of the question and the right first one, because it prices what
navigation and guidance would otherwise have to buy back.

References: G. C. Calafiore and M. C. Campi, "The scenario approach to robust
control design", IEEE Transactions on Automatic Control 51 (2006), for
designing against sampled cases; A. Mutapcic and S. Boyd, "Cutting-set methods
for robust convex optimization with pessimizing oracles", Optimization Methods
and Software 24 (2009), for adding the worst case found and solving again.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.scenarios import Case, Cases
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.guess import burn_coast_guess
from orbitect.optimize.problem import Constraint, Cost, EndCost, Problem
from orbitect.optimize.refine import solve
from orbitect.propagate import PropagationError
from orbitect.propagate.controlled import propagate_pieces

__all__ = [
    "OBJECTIVES",
    "CaseFlight",
    "Certificate",
    "RobustResult",
    "Uncertainty",
    "certify",
    "fly_case",
    "robust_problem",
    "solve_robust",
    "tightened",
]

OBJECTIVES = ("nominal", "average", "spread", "worst")
"""What a robust solve can minimize; see :func:`robust_problem`."""


@dataclass(frozen=True)
class Uncertainty:
    """How far a flight may stray from its plan, in nondimensional units.

    Each entry is the size of one kind of error; zero leaves that kind out.

    Parameters
    ----------
    thrust : float
        Thrust error as a fraction: 0.02 allows an engine 2 percent strong or
        weak for the whole flight.
    pointing : float
        Pointing error in radians, about any axis, for the whole flight.
    delay : float
        Latest start of the plan, in nondimensional time after the planned one.
    outage : float
        Length of one stretch with the engine out, in nondimensional time. It
        may begin at any time while the plan is thrusting.
    """

    thrust: float = 0.0
    pointing: float = 0.0
    delay: float = 0.0
    outage: float = 0.0

    def __post_init__(self) -> None:
        for name in ("thrust", "pointing", "delay", "outage"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative, got {value!r}")
        if self.thrust >= 1.0:
            raise ValueError("a thrust error of 100 percent or more leaves no engine")

    @classmethod
    def from_units(
        cls,
        *,
        thrust_percent: float = 0.0,
        pointing_deg: float = 0.0,
        delay_hours: float = 0.0,
        outage_hours: float = 0.0,
        scales: Any = None,
    ) -> Uncertainty:
        """Build from engineering units: percent, degrees and hours.

        ``scales`` are the problem's unit scales; the Earth-Moon system's by default.
        """
        from orbitect.core.systems import EARTH_MOON

        system = EARTH_MOON if scales is None else scales
        hour = float(units.days_to_nd(1.0 / 24.0, system))
        return cls(
            thrust=thrust_percent / 100.0,
            pointing=math.radians(pointing_deg),
            delay=delay_hours * hour,
            outage=outage_hours * hour,
        )

    def scaled(self, factor: float) -> Uncertainty:
        """Return the same spread with every error ``factor`` times as large."""
        return Uncertainty(
            factor * self.thrust, factor * self.pointing, factor * self.delay, factor * self.outage
        )

    def corners(self, burning: tuple[float, float], control_dim: int = 3) -> list[Case]:
        """Return the extreme cases: each error at its largest, one at a time and in pairs.

        Parameters
        ----------
        burning : tuple of float
            First and last time at which the plan thrusts. Outages are laid
            across it half a length apart, so that no stretch of the burn is
            left without one; at most sixteen, spread evenly, on a long burn.
        control_dim : int
            Components of the control; a pointing error needs three.
        """
        cases: list[Case] = []
        if self.thrust > 0.0:
            cases += [
                Case("Thrust high", thrust=1.0 + self.thrust),
                Case("Thrust low", thrust=1.0 - self.thrust),
            ]
        if self.pointing > 0.0 and control_dim == 3:
            for axis, label in enumerate("xyz"):
                for sign, word in ((1.0, "+"), (-1.0, "-")):
                    turn = [0.0, 0.0, 0.0]
                    turn[axis] = sign * self.pointing
                    cases.append(Case(f"Pointing off about {word}{label}", pointing=tuple(turn)))
        if self.delay > 0.0:
            cases.append(Case("Late start", delay=self.delay))
            if self.thrust > 0.0:
                cases += [
                    Case("Late start, thrust high", thrust=1.0 + self.thrust, delay=self.delay),
                    Case("Late start, thrust low", thrust=1.0 - self.thrust, delay=self.delay),
                ]
        if self.outage > 0.0:
            first, last = burning
            latest = max(first, last - self.outage)
            count = int(min(16, max(2, math.ceil(2.0 * (latest - first) / self.outage) + 1)))
            for index, begin in enumerate(np.linspace(first, latest, count)):
                name = f"Engine out, {index + 1} of {count}"
                cases.append(Case(name, outage=(float(begin), self.outage)))
        return cases

    def sample(
        self,
        rng: np.random.Generator,
        count: int,
        burning: tuple[float, float],
        control_dim: int = 3,
        label: str = "Sample",
    ) -> list[Case]:
        """Draw cases at random: every error at once, each evenly within its size.

        The thrust error is drawn evenly between its limits, the pointing
        error evenly over the cap of directions it allows, the delay evenly
        up to its largest, and an outage of the full length begins evenly
        within the stretch where the plan thrusts, in half the cases.
        """
        cases = []
        first, last = burning
        for index in range(count):
            thrust = 1.0 + self.thrust * float(rng.uniform(-1.0, 1.0))
            pointing: tuple[float, ...] = ()
            if self.pointing > 0.0 and control_dim == 3:
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                angle = self.pointing * math.sqrt(float(rng.uniform(0.0, 1.0)))
                pointing = tuple(float(v) for v in angle * axis)
            delay = self.delay * float(rng.uniform(0.0, 1.0))
            outage = None
            if self.outage > 0.0 and rng.uniform() < 0.5:
                latest = max(first, last - self.outage)
                outage = (float(rng.uniform(first, latest)), self.outage)
            cases.append(Case(f"{label} {index + 1}", thrust, pointing, delay, outage))
        return cases


# --- The stacked problem ----------------------------------------------------------------


def _drawn_in(constraint: Constraint, margin: float) -> Constraint:
    """Return a constraint with its limits drawn in by ``margin``, in its function's units.

    Its margin is still measured from the limits as given, so a report on the
    tightened problem reads as one on the problem itself.
    """
    if margin == 0.0:
        return constraint
    own = constraint.margin_function
    lower, upper = constraint.lower, constraint.upper

    def from_given(x: NDArray[np.float64]) -> NDArray[np.float64]:
        if own is not None:
            return np.asarray(own(x))
        g = np.asarray(constraint.value(x))
        return np.asarray(np.minimum(g - lower, upper - g))

    return Constraint(
        name=constraint.name,
        function=constraint.function,
        lower=lower + margin if math.isfinite(lower) else lower,
        upper=upper - margin if math.isfinite(upper) else upper,
        margin_function=from_given,
        margin_unit=constraint.margin_unit,
        tolerance=constraint.tolerance,
    )


def tightened(problem: Problem, margins: dict[str, float] | None) -> Problem:
    """Return a problem with some limits drawn in.

    Parameters
    ----------
    problem : Problem
        The problem as planned.
    margins : dict, optional
        For each path or terminal constraint to tighten, by name: how far to
        draw its limits in, in the units of the constraint's own function
        (a squared distance for a keepout sphere).

    Returns
    -------
    Problem
        The same problem with those limits tightened. A limit that is an
        equality cannot be drawn in and is left alone.
    """
    if not margins:
        return problem

    def each(constraint: Constraint) -> Constraint:
        room = float(margins.get(constraint.name, 0.0))
        if constraint.lower == constraint.upper:
            return constraint
        return _drawn_in(constraint, room)

    return problem.replace(
        path=tuple(each(c) for c in problem.path),
        terminal=tuple(each(c) for c in problem.terminal),
    )


def _lifted_constraint(constraint: Constraint, stack: Cases, index: int) -> Constraint:
    """One case's copy of a constraint, as a constraint on the stacked state."""
    columns = stack.columns(index)

    def margin(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(constraint.margin(x[..., columns]))

    return Constraint(
        name=f"{constraint.name} ({stack.cases[index].name})",
        function=stack.lifted(constraint.function, index),
        lower=constraint.lower,
        upper=constraint.upper,
        margin_function=margin,
        margin_unit=constraint.margin_unit,
        tolerance=constraint.tolerance,
    )


def robust_problem(
    problem: Problem,
    cases: Sequence[Case],
    *,
    objective: str = "nominal",
    spread_weight: float = 1.0,
    sharpness: float = 200.0,
    ramp: float = 0.1,
    margins: dict[str, float] | None = None,
) -> Problem:
    r"""Pose a problem for several cases at once, all flying one commanded control.

    Parameters
    ----------
    problem : Problem
        The problem as planned. Its goal must be a region (terminal
        constraints), not a fixed final state: one plan cannot bring every
        case to the same point.
    cases : sequence of Case
        The cases to hold the plan to. The first is taken as the plan itself.
    objective : {"nominal", "average", "spread", "worst"}
        What to minimize. ``"nominal"``: the problem's own cost of the
        commanded control, which is the propellant as planned. The others
        need a vehicle that carries its mass, because only then do the cases
        spend differently, and they minimize a function of each case's
        propellant :math:`p_s` (as a fraction of the initial mass):
        ``"average"``, :math:`\bar p`; ``"spread"``, the average plus
        ``spread_weight`` standard deviations; ``"worst"``, a smooth maximum,
        :math:`\tfrac1\beta \log \sum_s e^{\beta p_s} - \tfrac1\beta \log S`
        with :math:`\beta` the ``sharpness``, which leans on the dearest
        cases: the bad tail.
    spread_weight : float
        Standard deviations added to the average under ``"spread"``.
    sharpness : float
        :math:`\beta` under ``"worst"``. Larger is closer to the true maximum
        and harder to solve.
    ramp : float
        Share of an outage's length over which the engine goes out and comes
        back; see :class:`orbitect.models.scenarios.Cases`.
    margins : dict, optional
        Limits to draw in for every case, as for :func:`tightened`.

    Returns
    -------
    Problem
        On the stacked model, with every path and terminal constraint once
        per case, named after the case.

    Raises
    ------
    ValueError
        If the problem fixes its final state, frees its start, or the
        objective needs a mass the model does not carry.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, got {objective!r}")
    if problem.xf is not None:
        raise ValueError(
            "one plan cannot bring every case to the same final state: "
            "state the goal as terminal constraints, a region to reach"
        )
    if problem.departure_window is not None or problem.start_free.any():
        raise ValueError("robust problems start from a fixed state: no window, no free start")
    stack = Cases(problem.model, tuple(cases), ramp)
    starts = np.array([problem.start_state(case.delay) for case in stack.cases])
    problem = tightened(problem, margins)
    count = stack.count
    cost, end_cost = problem.cost, problem.end_cost
    if objective != "nominal":
        mass = getattr(problem.model, "mass_index", None)
        if mass is None:
            raise ValueError(
                f"the {objective!r} objective compares what each case spends, which needs "
                "a vehicle that carries its mass; without one every case spends the "
                "commanded amount times its thrust factor, and 'nominal' ranks plans the same"
            )
        where = [int(stack.columns(index)[int(mass)]) for index in range(count)]
        full = [float(starts[index, int(mass)]) for index in range(count)]

        def spent(x: Sequence[Any]) -> list[Any]:
            return [full[index] - x[where[index]] for index in range(count)]

        def average(x: Sequence[Any]) -> Any:
            return sum(spent(x)) / count

        def with_spread(x: Sequence[Any]) -> Any:
            each = spent(x)
            mean = sum(each) / count
            variance = sum((p - mean) * (p - mean) for p in each) / count
            return mean + spread_weight * (variance + 1e-16) ** 0.5

        def worst(x: Sequence[Any]) -> Any:
            import casadi as ca

            each = spent(x)
            if isinstance(each[0], ca.SX | ca.MX):
                return ca.logsumexp(ca.vertcat(*[sharpness * p for p in each])) / sharpness - (
                    math.log(count) / sharpness
                )
            values = np.array([float(p) for p in each])
            top = float(values.max())
            total = float(np.sum(np.exp(sharpness * (values - top))))
            return top + (math.log(total) - math.log(count)) / sharpness

        function, name = {
            "average": (average, "Propellant, average over the cases"),
            "spread": (with_spread, "Propellant, average and spread over the cases"),
            "worst": (worst, "Propellant, dearest cases"),
        }[objective]
        price = problem.time_tiebreak if end_cost is None else end_cost.time_price
        cost = Cost.END
        end_cost = EndCost(name, function, "of initial mass", 1.0, price)
    elif end_cost is not None:
        end_cost = EndCost(
            end_cost.name,
            stack.lifted(end_cost.function, 0),
            end_cost.unit,
            end_cost.factor,
            end_cost.time_price,
        )
    return Problem(
        model=stack,
        x0=stack.stack(starts),
        cost=cost,
        control_lower=problem.control_lower,
        control_upper=problem.control_upper,
        tf_bounds=problem.tf_bounds,
        path=tuple(
            _lifted_constraint(constraint, stack, index)
            for index in range(count)
            for constraint in problem.path
        ),
        terminal=tuple(
            _lifted_constraint(constraint, stack, index)
            for index in range(count)
            for constraint in problem.terminal
        ),
        t0=problem.t0,
        scales=problem.scales,
        control_norm_max=problem.control_norm_max,
        control_norm_min=problem.control_norm_min,
        time_tiebreak=problem.time_tiebreak,
        end_cost=end_cost,
    )


# --- Flying a plan in a case -------------------------------------------------------------


@dataclass(frozen=True)
class CaseFlight:
    """A plan flown through the propagator in one case.

    Attributes
    ----------
    case : Case
        The case flown.
    margins : dict
        For each of the problem's path and terminal constraints, by name: its
        smallest margin, in the constraint's unit. Along the flight for a
        path constraint, at the end for a terminal one. NaN if the flight
        broke down.
    violation : float
        The worst margin as a multiple of its constraint's tolerance, signed
        so that above one means a limit is broken; infinite if the flight
        broke down.
    shortfalls : dict
        For each constraint the flight breaks, by name: how far past its limit
        the constraint's own function is at the worst point, in that
        function's units. Drawing the limit in by this much would have held
        this flight.
    passed : bool
        Whether every limit holds to its tolerance.
    worst : str
        The constraint nearest to, or furthest past, its limit.
    end : numpy.ndarray
        The state at the end of the flight.
    propellant_fraction : float or None
        Share of the initial mass spent; None for a model without a mass.
    t, x : numpy.ndarray
        The flown path: times and states, nondimensional.
    """

    case: Case
    margins: dict[str, float]
    shortfalls: dict[str, float]
    violation: float
    passed: bool
    worst: str
    end: NDArray[np.float64]
    propellant_fraction: float | None
    t: NDArray[np.float64]
    x: NDArray[np.float64]

    def row(self) -> dict[str, Any]:
        """Return the flight as one plain dictionary, for a table or a front end."""
        case = self.case
        row: dict[str, Any] = {
            "case": case.name,
            "thrust_percent": 100.0 * (case.thrust - 1.0),
            "pointing_deg": math.degrees(float(np.linalg.norm(case.pointing)))
            if case.pointing
            else 0.0,
            "delay_nd": case.delay,
            "outage_start_nd": None if case.outage is None else case.outage[0],
            "outage_length_nd": None if case.outage is None else case.outage[1],
            "passed": self.passed,
            "violation": self.violation,
            "worst_limit": self.worst,
            "propellant_fraction": self.propellant_fraction,
        }
        row.update({f"margin: {name}": value for name, value in self.margins.items()})
        return row


def fly_case(
    problem: Problem,
    plan: Solution,
    case: Case,
    *,
    samples: int = 4,
    ramp: float = 0.1,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> CaseFlight:
    """Fly a plan's commanded control through the propagator in one case.

    Parameters
    ----------
    problem : Problem
        The problem as planned: its model, start and limits.
    plan : Solution
        Any solution whose control is the commanded one: the plan as solved
        for the nominal problem, or a robust solve's stacked answer.
    case : Case
        The case to fly.
    samples : int
        States looked at per mesh interval, for the path constraints.
    ramp : float
        As in :func:`robust_problem`; use the same value.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    CaseFlight
    """
    model = Cases(problem.model, (case,), ramp)
    start = problem.start_state(case.delay)
    pieces, paid = plan.flight_pieces()
    names = [c.name for c in (*problem.path, *problem.terminal)]
    try:
        t, x = propagate_pieces(
            model,
            start,
            plan.knot_times,
            pieces,
            paid=paid,
            samples=samples,
            rtol=rtol,
            atol=atol,
        )
    except PropagationError:
        return CaseFlight(
            case,
            dict.fromkeys(names, math.nan),
            {},
            math.inf,
            False,
            "the flight broke down",
            np.full(problem.model.state_dim, math.nan),
            None,
            np.zeros(0),
            np.zeros((0, problem.model.state_dim)),
        )
    margins: dict[str, float] = {}
    shortfalls: dict[str, float] = {}
    violation, worst = -math.inf, ""
    for constraint, where in (
        *((c, x) for c in problem.path),
        *((c, x[-1:]) for c in problem.terminal),
    ):
        margin = float(np.min(constraint.margin(where)))
        margins[constraint.name] = margin
        scale = constraint.tolerance if constraint.tolerance > 0.0 else 1e-12
        if -margin / scale > violation:
            violation, worst = -margin / scale, constraint.name
        if margin < -constraint.tolerance:
            values = np.asarray(constraint.value(where))
            short = max(
                float(constraint.lower - values.min()), float(values.max() - constraint.upper)
            )
            shortfalls[constraint.name] = max(short, 0.0)
    mass = getattr(problem.model, "mass_index", None)
    spent = None if mass is None else float(1.0 - x[-1, mass] / x[0, mass])
    return CaseFlight(
        case, margins, shortfalls, violation, violation <= 1.0, worst, x[-1], spent, t, x
    )


@dataclass(frozen=True)
class Certificate:
    """A plan flown in every case of a set, with a pass or fail on each.

    Attributes
    ----------
    flights : tuple of CaseFlight
        One per case, in the order given.
    """

    flights: tuple[CaseFlight, ...]

    @property
    def passed(self) -> bool:
        """Whether the plan keeps every limit in every case."""
        return all(flight.passed for flight in self.flights)

    @property
    def failures(self) -> tuple[CaseFlight, ...]:
        """The cases that break a limit."""
        return tuple(flight for flight in self.flights if not flight.passed)

    @property
    def worst(self) -> CaseFlight:
        """The case nearest to, or furthest past, a limit."""
        return max(self.flights, key=lambda flight: flight.violation)

    def rows(self) -> list[dict[str, Any]]:
        """Return one plain dictionary per case; see :meth:`CaseFlight.row`."""
        return [flight.row() for flight in self.flights]

    def summary(self) -> dict[str, Any]:
        """Return the headline numbers: cases flown, how many pass, the worst."""
        worst = self.worst
        spent = [f.propellant_fraction for f in self.flights if f.propellant_fraction is not None]
        return {
            "cases": len(self.flights),
            "passed": sum(flight.passed for flight in self.flights),
            "all_passed": self.passed,
            "worst_case": worst.case.name,
            "worst_limit": worst.worst,
            "worst_margin": worst.margins.get(worst.worst),
            "smallest_margins": {
                name: min(flight.margins[name] for flight in self.flights)
                for name in self.flights[0].margins
            },
            "propellant_fraction_average": float(np.mean(spent)) if spent else None,
            "propellant_fraction_most": float(np.max(spent)) if spent else None,
        }

    def __str__(self) -> str:
        summary = self.summary()
        lines = [
            f"{summary['passed']} of {summary['cases']} cases keep every limit"
            + ("" if self.passed else f"; the worst is {summary['worst_case']!r}"),
        ]
        for name, margin in summary["smallest_margins"].items():
            lines.append(f"  {name}: smallest margin {margin:.6g}")
        return "\n".join(lines)


def certify(
    problem: Problem,
    plan: Solution,
    cases: Sequence[Case],
    *,
    samples: int = 4,
    ramp: float = 0.1,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Certificate:
    """Fly a plan through the propagator in every case of a set.

    Parameters
    ----------
    problem : Problem
        The problem as planned.
    plan : Solution
        A solution whose control is the commanded one.
    cases : sequence of Case
        The cases to fly.
    samples, ramp
        As for :func:`fly_case`.
    max_seconds, progress
        A time limit, checked between flights, and progress reports. Cut
        short, the certificate holds the cases flown so far.

    Returns
    -------
    Certificate
    """
    watch = Watch(max_seconds, progress)
    flights: list[CaseFlight] = []
    for index, case in enumerate(cases):
        if watch.expired and flights:
            break
        flights.append(fly_case(problem, plan, case, samples=samples, ramp=ramp))
        state = "holds" if flights[-1].passed else f"breaks {flights[-1].worst}"
        watch.tell(index + 1, len(cases), f"{case.name}: {state}")
    return Certificate(tuple(flights))


# --- The robust solve ---------------------------------------------------------------------


def _burning(plan: Solution) -> tuple[float, float]:
    """First and last time at which a plan thrusts."""
    size = np.linalg.norm(plan.u, axis=1)
    on = np.flatnonzero(size > 1e-3 * float(size.max(initial=0.0)))
    if on.size == 0:
        return float(plan.t[0]), float(plan.t[-1])
    return float(plan.t[on[0]]), float(plan.t[on[-1]])


@dataclass(frozen=True)
class RobustResult:
    """A robust plan beside the plan it started from.

    Attributes
    ----------
    problem : Problem
        The problem as planned.
    uncertainty : Uncertainty
        The spread the plan was asked to survive.
    objective : str
        What was minimized.
    nominal : Solution
        The plan with nothing held in reserve: the problem's own optimum.
    plan : Solution
        The robust plan, as a solution of the problem as planned: the
        commanded control, and the path it flies when all goes as planned.
    stacked : Solution or None
        The answer of the solve for all the cases at once, which the
        feasibility and Pontryagin reports take as any solution; None if the
        plan came from drawing the limits in.
    method : str
        ``"cases"`` if the plan is the answer of the solve for all cases at
        once, ``"margins"`` if it is the plan found by drawing the limits in,
        ``"nominal"`` if the nominal plan already survives.
    cases : tuple of Case
        The cases the plan was solved for: the plan itself and the worst
        cases found.
    margins : dict
        How far each limit was drawn in for the plan, by constraint name, in
        the units of the constraint's own function. Empty if none was.
    rounds : tuple of dict
        One entry per solve: ``stage`` (``"margins"`` or ``"cases"``),
        ``cases``, ``cost``, ``converged``, ``worst_case``,
        ``worst_violation`` and ``time_s``.
    certificate : Certificate
        The robust plan flown in every case of the test set.
    nominal_certificate : Certificate
        The nominal plan flown in the same cases.
    complete : bool
        False if the rounds or the time ran out while a case still broke the
        plan.
    """

    problem: Problem
    uncertainty: Uncertainty
    objective: str
    nominal: Solution
    plan: Solution
    stacked: Solution | None
    method: str
    cases: tuple[Case, ...]
    margins: dict[str, float]
    rounds: tuple[dict[str, Any], ...]
    certificate: Certificate
    nominal_certificate: Certificate
    complete: bool

    @property
    def planned_cost(self) -> float:
        """The problem's own cost of the robust plan, flown as planned, nondimensional."""
        return float(self.plan.cost)

    @property
    def price(self) -> float:
        """What robustness costs: the robust plan's cost as planned less the nominal plan's."""
        return self.planned_cost - float(self.nominal.cost)

    @property
    def price_fraction(self) -> float:
        """The price as a fraction of the nominal plan's cost."""
        return self.price / abs(float(self.nominal.cost))

    @property
    def passed(self) -> bool:
        """Whether the robust plan keeps every limit in every case of the test set."""
        return self.complete and bool(self.plan.success) and self.certificate.passed

    def summary(self) -> dict[str, Any]:
        """Return the headline numbers of both plans, in engineering units."""
        plan = self.plan
        nominal = self.nominal
        own, both = self.certificate.summary(), self.nominal_certificate.summary()
        return {
            "objective": self.objective,
            "method": self.method,
            "passed": self.passed,
            "complete": self.complete,
            "cases_solved_for": len(self.cases),
            "limits_drawn_in": sorted(name for name, room in self.margins.items() if room > 0.0),
            "rounds": len(self.rounds),
            "nominal_delta_v_ms": nominal.delta_v_ms,
            "robust_delta_v_ms": plan.delta_v_ms,
            "nominal_flight_days": nominal.duration_days,
            "robust_flight_days": plan.duration_days,
            "nominal_propellant_fraction": nominal.propellant_fraction,
            "robust_propellant_fraction": plan.propellant_fraction,
            "price_percent": 100.0 * self.price_fraction,
            "test_cases": own["cases"],
            "robust_cases_passed": own["passed"],
            "nominal_cases_passed": both["passed"],
            "robust_worst_case": own["worst_case"],
            "robust_smallest_margins": own["smallest_margins"],
            "nominal_smallest_margins": both["smallest_margins"],
            "time_s": float(sum(entry["time_s"] for entry in self.rounds)),
        }

    def rows(self) -> list[dict[str, Any]]:
        """Return one dictionary per test case, with both plans' verdicts side by side."""
        rows = []
        for ours, theirs in zip(
            self.certificate.flights, self.nominal_certificate.flights, strict=True
        ):
            row = ours.row()
            row["nominal_passed"] = theirs.passed
            row["nominal_violation"] = theirs.violation
            rows.append(row)
        return rows

    def __str__(self) -> str:
        s = self.summary()
        verdict = "PASS" if self.passed else "FAIL"
        how = {
            "cases": f"solved for {s['cases_solved_for']} cases at once",
            "margins": "found by drawing the limits in",
            "nominal": "the nominal plan, which already survives",
        }[self.method]
        lines = [
            f"{verdict}: the robust plan keeps every limit in {s['robust_cases_passed']} of "
            f"{s['test_cases']} test cases; the nominal plan in {s['nominal_cases_passed']}.",
            f"Nominal plan: {s['nominal_delta_v_ms']:.2f} m/s "
            f"in {s['nominal_flight_days']:.1f} days.",
            f"Robust plan:  {s['robust_delta_v_ms']:.2f} m/s "
            f"in {s['robust_flight_days']:.1f} days "
            f"({s['price_percent']:+.2f}% in what was minimized as planned), {how}.",
            f"{s['rounds']} solves, {s['time_s']:.0f} s.",
        ]
        if not self.complete:
            lines.append("The rounds or the time ran out with a case still breaking the plan.")
        return "\n".join(lines)


def _own_cost(problem: Problem, stacked: Solution) -> float:
    """Return the planned problem's cost of a stacked answer's commanded control."""
    if problem.cost is Cost.TIME:
        return float(stacked.t[-1] - stacked.t[0])
    stack = stacked.problem.model
    assert isinstance(stack, Cases)
    if problem.cost is Cost.END:
        assert problem.end_cost is not None
        return float(problem.end_cost.value(stack.unstack(stacked.end_state)[0]))
    if problem.cost is Cost.CONTROL_ENERGY:
        return float(stacked.control_energy)
    if getattr(problem.model, "effort", None) is not None and stacked.paid is not None:
        # With a mass the fuel costs are the thrust paid for, as commanded: the
        # exhaust velocity times the propellant of the plan flown as planned.
        velocity = float(getattr(problem.model, "exhaust_velocity", math.nan))
        mass = int(getattr(problem.model, "mass_index", -1))
        first = stack.unstack(stacked.x[[0, -1]])[:, 0, mass]
        if math.isfinite(velocity):
            return float(velocity * (first[0] - first[1]))
    return float(stacked.control_l1 if problem.cost is Cost.L1_CONTROL else stacked.delta_v)


def _as_planned(problem: Problem, stacked: Solution) -> Solution:
    """Return a stacked answer as a solution of the problem as planned: its first case."""
    stack = stacked.problem.model
    assert isinstance(stack, Cases)
    return Solution(
        problem=problem,
        t=stacked.t,
        x=stack.unstack(stacked.x)[:, 0, :],
        u=stacked.u,
        cost=_own_cost(problem, stacked),
        success=stacked.success,
        status=stacked.status,
        iterations=stacked.iterations,
        knots=stacked.knots,
        closed=stacked.closed,
        paid=stacked.paid,
    )


def _differ(a: Case, b: Case, spread: Uncertainty) -> bool:
    """Whether two cases are different enough to both be worth holding a plan to."""
    if (a.outage is None) != (b.outage is None):
        return True
    if a.outage is not None and b.outage is not None:
        return abs(a.outage[0] - b.outage[0]) >= 0.5 * max(a.outage[1], b.outage[1])
    apart = 0.0
    if spread.thrust > 0.0:
        apart = max(apart, abs(a.thrust - b.thrust) / spread.thrust)
    if spread.delay > 0.0:
        apart = max(apart, abs(a.delay - b.delay) / spread.delay)
    if spread.pointing > 0.0:
        turn_a = np.array(a.pointing or (0.0, 0.0, 0.0))
        turn_b = np.array(b.pointing or (0.0, 0.0, 0.0))
        apart = max(apart, float(np.linalg.norm(turn_a - turn_b)) / spread.pointing)
    return apart >= 0.5


def _stacked_guess(problem: Problem, plan: Solution, cases: Sequence[Case], ramp: float) -> Guess:
    """Build a starting point for the stacked solve: the plan flown in each case."""
    stack = Cases(problem.model, tuple(cases), ramp)
    times = plan.knot_times
    flown = []
    for case in cases:
        flight = fly_case(problem, plan, case, samples=1, ramp=ramp)
        # A flight that broke down starts that case on the plan's own path.
        flown.append(flight.x if flight.x.shape[0] == times.size else plan.x[plan.knot_index])
    states = stack.stack(np.stack(flown, axis=1))
    return Guess(times, states, plan.u[plan.knot_index])


def solve_robust(
    problem: Problem,
    uncertainty: Uncertainty,
    guess: Guess | None = None,
    *,
    objective: str = "nominal",
    nominal: Solution | None = None,
    cases: Sequence[Case] = (),
    max_rounds: int = 6,
    max_cases: int = 6,
    add: int = 3,
    search: int = 48,
    test: int = 100,
    seed: int = 0,
    ramp: float = 0.1,
    spread_weight: float = 1.0,
    sharpness: float = 200.0,
    samples: int = 4,
    slack: float = 1.2,
    solve_settings: dict[str, Any] | None = None,
    solve_seconds: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> RobustResult:
    """Find one thrust plan that keeps every limit across a spread of errors.

    The problem is solved as planned, and the plan is flown in the extreme
    cases of the spread and in ``search`` random ones. Then, in two stages:

    1. **Margins.** While a case breaks a limit, that limit is drawn in by
       the shortfall of the worst case and the problem is solved again, as
       planned but with the tighter limits. These are ordinary solves of the
       one-case problem, and they end at a plan that survives, with more
       margin than it needs.
    2. **Cases.** The worst cases found on the way are then held together
       with the plan in one solve for all of them at once
       (:func:`robust_problem`), with the limits as given, started from the
       margin plan so that every case starts inside its limits. That removes
       the margin where no case needs it. The answer is flown again; a case
       that breaks it joins the others, up to ``max_cases``, and beyond that
       the limits of the stacked problem are drawn in by the shortfall.

    The cheaper of the two plans that survive is returned, with a
    certificate: it and the nominal plan flown in a test set of their own,
    the extreme cases and ``test`` fresh random ones.

    Parameters
    ----------
    problem : Problem
        The problem as planned; see :func:`robust_problem` for what it may hold.
    uncertainty : Uncertainty
        The spread of errors to survive.
    guess : Guess, optional
        Starting point for the nominal solve. Defaults to
        :func:`orbitect.optimize.guess.burn_coast_guess`.
    objective : {"nominal", "average", "spread", "worst"}
        What the solve for all cases minimizes; see :func:`robust_problem`.
    nominal : Solution, optional
        The nominal plan, if already solved.
    cases : sequence of Case
        Cases to hold the plan to in the second stage, besides those found.
    max_rounds : int
        Most solves in each stage.
    max_cases : int
        Most cases found and held in the solve for all cases at once. Zero
        skips that stage: the answer is then the margin plan.
    add : int
        Most cases added in a round: the worst that break the plan, as long
        as they differ from each other and from those already held.
    search : int
        Random cases flown each round to look for one that breaks the plan.
    test : int
        Random cases in the certificate's test set.
    seed : int
        Seed of every random draw; the same seed repeats the solve.
    ramp, spread_weight, sharpness
        As for :func:`robust_problem`.
    samples : int
        States looked at per mesh interval when a case is flown.
    slack : float
        A limit is drawn in by this many times the worst shortfall found, so
        that a few rounds are enough.
    solve_settings : dict, optional
        Settings for :func:`orbitect.optimize.refine.solve`, such as
        ``method`` or ``mesh_tol``.
    solve_seconds : float, optional
        Time limit on each solve.
    max_seconds : float, optional
        Wall-clock limit on the whole solve.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        each solve.

    Returns
    -------
    RobustResult
        Print it for both plans side by side; ``passed`` is the verdict of
        the certificate.

    Raises
    ------
    RuntimeError
        If the nominal problem does not solve.

    Notes
    -----
    The certificate is a sample, not a proof: it says that none of the cases
    flown breaks the plan. The extreme cases are always among them.
    """
    if max_rounds < 1 or add < 1 or max_cases < 0:
        raise ValueError("max_rounds and add must be at least 1, and max_cases not negative")
    if not slack >= 1.0:
        raise ValueError(f"slack must be at least 1, got {slack!r}")
    robust_problem(problem, [Case()], objective=objective)  # refuses what cannot be posed
    settings = dict(solve_settings or {})
    watch = Watch(max_seconds, progress)
    rng = np.random.default_rng(seed)
    m = problem.model.control_dim
    if nominal is None:
        first = burn_coast_guess(problem) if guess is None else guess
        nominal = solve(problem, first, max_seconds=watch.remaining, **settings)
    if not nominal.success:
        raise RuntimeError(f"the problem as planned did not solve: {nominal.status}")
    watch.tell(1, None, f"the plan as planned: {nominal.delta_v_ms:.2f} m/s")

    def limit() -> float | None:
        left = watch.remaining
        if left is None:
            return solve_seconds
        return left if solve_seconds is None else min(left, solve_seconds)

    def hunt(plan: Solution) -> list[CaseFlight]:
        """Fly the extreme cases and fresh random ones.

        Returns the flights that break the plan, worst first, or failing that
        the one that comes nearest to breaking it.
        """
        burning = _burning(plan)
        tried = uncertainty.corners(burning, m) + uncertainty.sample(
            rng, search, burning, m, "Found"
        )
        flights = sorted(
            (fly_case(problem, plan, case, samples=samples, ramp=ramp) for case in tried),
            key=lambda flight: -flight.violation,
        )
        broken = [flight for flight in flights if not flight.passed]
        return broken or flights[:1]

    def drawn_in(margins: dict[str, float], broken: Sequence[CaseFlight]) -> dict[str, float]:
        """Draw each broken limit in by the worst shortfall found, with some to spare."""
        grown = dict(margins)
        for flight in broken:
            for name, short in flight.shortfalls.items():
                grown[name] = max(grown.get(name, 0.0), margins.get(name, 0.0) + slack * short)
        return grown

    rounds: list[dict[str, Any]] = []

    def record(stage: str, count: int, answer: Solution, began: float) -> None:
        rounds.append(
            {
                "stage": stage,
                "cases": count,
                "cost": float(answer.cost),
                "converged": bool(answer.success),
                "worst_case": None,
                "worst_violation": None,
                "time_s": watch.elapsed - began,
            }
        )
        said = f"{answer.delta_v_ms:.2f} m/s" if answer.success else str(answer.status)
        what = "limits drawn in" if stage == "margins" else f"{count} cases at once"
        watch.tell(len(rounds) + 1, None, f"robust solve {len(rounds)}, {what}: {said}")

    def note(broken: Sequence[CaseFlight]) -> None:
        if rounds:
            rounds[-1]["worst_case"] = broken[0].case.name
            rounds[-1]["worst_violation"] = broken[0].violation

    pool: list[Case] = []

    def collect(broken: Sequence[CaseFlight], against: Sequence[Case], room: int) -> list[Case]:
        """Pick the worst broken cases that differ from each other and from those held."""
        taken: list[Case] = []
        for flight in broken:
            if flight.passed or len(taken) >= min(add, room):
                break
            others = [*taken, *(case for case in against if not case.nominal)]
            if all(_differ(flight.case, other, uncertainty) for other in others):
                taken.append(flight.case)
        return taken

    # --- Stage one: draw the limits in until the plan survives ---------------------
    plan = nominal
    margins: dict[str, float] = {}
    survives = False
    broken = hunt(plan)
    for _ in range(max_rounds):
        if broken[0].passed:
            survives = True
            break
        pool += collect(broken, pool, max_cases + len(cases) - len(pool))
        if watch.expired:
            break
        wider = drawn_in(margins, broken)
        answer = None
        # A limit drawn in all the way at once can be too far for the solver
        # to follow from the last plan; then go half the way, or a quarter.
        for share in (1.0, 0.5, 0.25):
            began = watch.elapsed
            names = set(margins) | set(wider)
            part = {
                name: margins.get(name, 0.0)
                + share * (wider.get(name, 0.0) - margins.get(name, 0.0))
                for name in names
            }
            try:
                trial = solve(
                    tightened(problem, part),
                    plan.as_guess(),
                    max_seconds=limit(),
                    **settings,
                )
            except ValueError:
                continue  # the start itself is inside a limit drawn in this far
            record("margins", 1, trial, began)
            if trial.success:
                answer, wider = trial, part
                break
            if watch.expired:
                break
        if answer is None:
            break
        margins = wider
        plan = _renamed(problem, answer)
        broken = hunt(plan)
        note(broken)
    else:
        survives = broken[0].passed
    margin_plan, margin_survives = plan, survives
    method = "nominal" if plan is nominal else "margins"

    # --- Stage two: hold the plan to the worst cases found, limits as given --------
    held: list[Case] = [Case(), *cases]
    for index, case in enumerate(pool[:max_cases]):
        held.append(
            Case(f"Worst case {index + 1}", case.thrust, case.pointing, case.delay, case.outage)
        )
    stacked: Solution | None = None
    best: Solution | None = None
    best_stacked: Solution | None = None
    kept_margins: dict[str, float] = {}
    if len(held) > 1 and not (plan is nominal and survives):
        current = plan
        extra: dict[str, float] = {}
        for _ in range(max_rounds):
            if watch.expired:
                break
            began = watch.elapsed
            posed = robust_problem(
                problem,
                held,
                objective=objective,
                spread_weight=spread_weight,
                sharpness=sharpness,
                ramp=ramp,
                margins=extra,
            )
            start = _stacked_guess(problem, current, held, ramp)
            answer = solve(posed, start, max_seconds=limit(), **settings)
            record("cases", len(held), answer, began)
            if not answer.success:
                break
            stacked = answer
            current = _as_planned(problem, answer)
            broken = hunt(current)
            note(broken)
            if broken[0].passed:
                best, best_stacked, kept_margins = current, answer, dict(extra)
                break
            new = collect(broken, held, max_cases + len(cases) + 1 - len(held))
            if new:
                for case in new:
                    name = f"Worst case {len(held)}"
                    held.append(Case(name, case.thrust, case.pointing, case.delay, case.outage))
            else:
                # No room, or nothing new: the cases keep coming, so the
                # limits of the stacked problem are drawn in instead.
                extra = drawn_in(extra, broken)

    complete = margin_survives
    final, final_margins = margin_plan, margins
    if best is not None and (not margin_survives or best.cost <= margin_plan.cost):
        final, final_margins, method, complete = best, kept_margins, "cases", True
        stacked = best_stacked
    else:
        stacked = None
        held = [Case()]

    tester = np.random.default_rng([seed, 1])
    burning = _burning(final)
    test_cases = [
        Case(),
        *uncertainty.corners(burning, m),
        *uncertainty.sample(tester, test, burning, m, "Test"),
    ]
    certificate = certify(problem, final, test_cases, samples=samples, ramp=ramp)
    nominal_certificate = certify(problem, nominal, test_cases, samples=samples, ramp=ramp)
    return RobustResult(
        problem=problem,
        uncertainty=uncertainty,
        objective=objective,
        nominal=nominal,
        plan=final,
        stacked=stacked,
        method=method,
        cases=tuple(held),
        margins=final_margins,
        rounds=tuple(rounds),
        certificate=certificate,
        nominal_certificate=nominal_certificate,
        complete=complete,
    )


def _renamed(problem: Problem, solution: Solution) -> Solution:
    """Return a solution of a tightened problem as one of the problem as planned."""
    from dataclasses import replace

    return replace(solution, problem=problem, duals=None)
