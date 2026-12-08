r"""How a trajectory optimization problem is posed.

A :class:`Problem` asks for the state history :math:`x(t)`, the control history
:math:`u(t)` and the final time :math:`t_f` that minimize a cost

.. math::

    J = \int_{t_0}^{t_f} F(u)\, dt \quad \text{or} \quad J = t_f - t_0

subject to

* the dynamics :math:`\dot x = f(t, x, u)` of a shared model,
* control bounds :math:`u_{lo} \le u \le u_{hi}` on each component and,
  optionally, :math:`|u| \le u_{max}` on the magnitude,
* path constraints :math:`g_{lo} \le g(x) \le g_{hi}` at every instant,
* a fixed initial state, and terminal constraints or a fixed final state.

The problem says nothing about how it is solved; transcriptions such as
:mod:`orbitect.optimize.collocation` take it from here. Everything is
nondimensional; ``scales`` names the units used to report results.

A :class:`Constraint` is written once, on scalar components, like the model's
equations. The solver evaluates it on symbols and the feasibility report on
numbers, so both check the same expression.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.bodies import Body
from orbitect.core.systems import EARTH_MOON, System, UnitScales
from orbitect.models.base import ControlledModel
from orbitect.models.thrust import OpenLoop
from orbitect.propagate.controlled import propagate_control
from orbitect.propagate.propagator import propagate

__all__ = [
    "Constraint",
    "Cost",
    "EndCost",
    "Problem",
    "outside_sphere",
    "state_limit",
    "surface_floors",
]


class Cost(Enum):
    """What a problem minimizes."""

    L1_CONTROL = "l1_control"
    r"""Per-axis control effort :math:`\int \sum_i |u_i|\, dt`.

    Propellant for a vehicle with a separate thruster on each axis. The optimal
    control is bang-off-bang: each axis is at a bound or at zero.
    """

    CONTROL_ENERGY = "control_energy"
    r"""Control energy :math:`\int \tfrac12 u \cdot u\, dt`. Smooth and well behaved."""

    DELTA_V = "delta_v"
    r"""Delta-v :math:`\int |u|\, dt`, with :math:`|u|` the Euclidean magnitude.

    Propellant for a vehicle with one engine that can be pointed in any direction.
    Unlike the per-axis cost it does not depend on how the axes are oriented. The
    optimal control is bang-off-bang in magnitude, with a freely turning direction.
    """

    TIME = "time"
    r"""Elapsed time :math:`t_f - t_0`."""

    END = "end"
    r"""A function of the final state, :math:`\phi(x(t_f))`; see :class:`EndCost`.

    With the vehicle's mass in the state it is the propellant itself, whatever
    the engine; with a total or a constant in the state (see
    :class:`orbitect.models.extended.Extended`) it is that total or constant.
    """

    @property
    def label(self) -> str:
        """Plain-language name of the cost, for results and menus."""
        return _COST_LABELS[self]


_COST_LABELS = {
    Cost.L1_CONTROL: "Per-axis thrust effort",
    Cost.CONTROL_ENERGY: "Thrust energy",
    Cost.DELTA_V: "Delta-v",
    Cost.TIME: "Flight time",
    Cost.END: "Value at the end",
}


@dataclass(frozen=True)
class EndCost:
    """What a problem with ``Cost.END`` minimizes: a function of the final state.

    Parameters
    ----------
    name : str
        Plain-language label, for example ``"Propellant"``.
    function : callable
        The function, written on the scalar state components with arithmetic
        only, like a :class:`Constraint`'s.
    unit : str
        Unit the cost is reported in.
    factor : float
        Multiplies the function's value to give the cost in ``unit``.
    time_price : float
        A small price on flight time, in the function's units per time unit,
        added to what the solver minimizes. A flight that ends in a coast, with
        its end condition already met, can coast on for nothing, and without a
        price the final time is arbitrary and the solver wanders. The reported
        cost leaves it out. It plays the part ``Problem.time_tiebreak`` plays
        for the fuel costs; zero, the default, turns it off.
    """

    name: str
    function: Callable[[Sequence[Any]], Any]
    unit: str = ""
    factor: float = 1.0
    time_price: float = 0.0

    def value(self, x: ArrayLike) -> float:
        """Evaluate the function on one state."""
        arr = np.asarray(x, dtype=np.float64)
        return float(self.function([arr[i] for i in range(arr.shape[0])]))

    def later(self) -> EndCost:
        """Return the same cost as counted at the end of a later phase.

        For a phase of a longer flight whose cost is a function of the state at
        the very end, such as the propellant of the whole flight: the earlier
        phases minimize this, which adds nothing but keeps the name, the unit
        and the factor, so that every phase's prices read in the same unit.
        """
        return replace(self, function=lambda x: 0.0 * x[0])


@dataclass(frozen=True)
class Constraint:
    """A bound ``lower <= g(x) <= upper`` on a function of the state.

    Parameters
    ----------
    name : str
        Plain-language label used in reports, for example ``"Lunar keepout"``.
    function : callable
        ``g``, written on the scalar state components with arithmetic and powers
        only, so it evaluates on floats, arrays and CasADi symbols alike.
    lower, upper : float
        Bounds on ``g``, nondimensional. Equal bounds make an equality.
    margin_function : callable, optional
        Maps states of shape (..., n) to how far inside the bounds they are, in
        ``margin_unit``; positive means satisfied. Defaults to the distance of ``g``
        from its nearest bound.
    margin_unit : str
        Unit of the margin, for reports.
    tolerance : float
        Largest violation, in the margin's unit, that still counts as satisfied
        when a flown trajectory is checked. A constraint that shapes the optimum is
        met with zero margin, so a check needs some allowance for integration error.
    """

    name: str
    function: Callable[[Sequence[Any]], Any]
    lower: float = 0.0
    upper: float = math.inf
    margin_function: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None
    margin_unit: str = ""
    tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not self.lower <= self.upper:
            raise ValueError(f"lower must not exceed upper, got {self.lower!r} > {self.upper!r}")
        if not self.tolerance >= 0.0:
            raise ValueError(f"tolerance must not be negative, got {self.tolerance!r}")

    def value(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``g`` on states of shape (..., n); returns shape (...)."""
        arr = np.asarray(x, dtype=np.float64)
        return np.asarray(self.function([arr[..., i] for i in range(arr.shape[-1])]))

    def margin(self, x: ArrayLike) -> NDArray[np.float64]:
        """How far inside the bounds states are; positive means satisfied."""
        arr = np.asarray(x, dtype=np.float64)
        if self.margin_function is not None:
            return np.asarray(self.margin_function(arr))
        g = self.value(arr)
        return np.asarray(np.minimum(g - self.lower, self.upper - g))


def outside_sphere(
    name: str,
    center: ArrayLike,
    radius: float,
    *,
    scales: UnitScales | None = None,
    tolerance: float = 1e-6,
) -> Constraint:
    r"""Build the constraint that the position stays at least ``radius`` from ``center``.

    Used along the path it is a keepout sphere; used at the end it is a minimum
    final distance. The solver sees the smooth form :math:`|r - c|^2 - R^2 \ge 0`.

    Parameters
    ----------
    name : str
        Label for reports.
    center : array_like, shape (3,)
        Center of the sphere, nondimensional, in the frame of the state.
    radius : float
        Radius, nondimensional.
    scales : UnitScales, optional
        If given, the margin is reported in km; otherwise in length units.
    tolerance : float
        Largest violation that still counts as satisfied when a flown trajectory
        is checked, in length units. The default is 0.39 km in the Earth-Moon system.

    Returns
    -------
    Constraint
        Its margin is the distance from the sphere's surface, positive outside.
    """
    c = np.asarray(center, dtype=np.float64)
    if c.shape != (3,):
        raise ValueError(f"center must have shape (3,), got {c.shape}")
    if not radius > 0.0:
        raise ValueError(f"radius must be positive, got {radius!r}")
    cx, cy, cz = (float(v) for v in c)

    def squared_clearance(x: Sequence[Any]) -> Any:
        dx, dy, dz = x[0] - cx, x[1] - cy, x[2] - cz
        return dx * dx + dy * dy + dz * dz - radius * radius

    factor = 1.0 if scales is None else scales.LU_km

    def clearance(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray((np.linalg.norm(x[..., :3] - c, axis=-1) - radius) * factor)

    return Constraint(
        name=name,
        function=squared_clearance,
        lower=0.0,
        margin_function=clearance,
        margin_unit="LU" if scales is None else "km",
        tolerance=tolerance * factor,
    )


def state_limit(
    model: Any,
    name: str,
    *,
    lower: float = -math.inf,
    upper: float = math.inf,
    tolerance: float = 1e-6,
) -> Constraint:
    """Build a limit on one named state of a model, such as a total or a constant.

    Used at the end of a flight it is a budget: a limit on engine-on time, on
    time spent inside a region, or on any other total the model adds up (see
    :class:`orbitect.models.extended.Extended`). Used along the path it holds
    at every instant.

    Parameters
    ----------
    model : Extended
        A model that names its states.
    name : str
        The state to limit.
    lower, upper : float
        Bounds on the state, nondimensional.
    tolerance : float
        Largest violation that still counts as satisfied when a flown trajectory
        is checked, nondimensional.

    Returns
    -------
    Constraint
        Named after the state. Its margin is the distance to the nearer bound,
        in the total's own unit if it has one.
    """
    index = model.index(name)
    total = next((t for t in getattr(model, "totals", ()) if t.name == name), None)
    factor = 1.0 if total is None else float(total.factor)
    unit = "" if total is None else str(total.unit)

    def margin(x: NDArray[np.float64]) -> NDArray[np.float64]:
        value = x[..., index]
        return np.asarray(np.minimum(value - lower, upper - value) * factor)

    return Constraint(
        name=name,
        function=lambda x: x[index],
        lower=lower,
        upper=upper,
        margin_function=margin,
        margin_unit=unit,
        tolerance=tolerance * factor,
    )


def surface_floors(system: System, primary: Body, secondary: Body) -> tuple[Constraint, ...]:
    """Build the constraints that keep a trajectory out of a system's two bodies.

    Use them as path constraints in any three-body problem. Besides ruling out an
    impact, they keep the solver away from the centers of the bodies, where the
    equations of motion are singular and a search can stall.

    Parameters
    ----------
    system : System
        The three-body system, which places the bodies on the rotating x-axis.
    primary, secondary : Body
        The larger and the smaller body; their radii set the floors.

    Returns
    -------
    tuple of Constraint
        One per body, named after it, larger body first. Margins are altitudes
        above the surface, in km.
    """
    return tuple(
        outside_sphere(
            f"{body.name} surface", [x, 0.0, 0.0], body.radius_km / system.LU_km, scales=system
        )
        for body, x in ((primary, system.x_primary), (secondary, system.x_secondary))
    )


def _read_only(value: ArrayLike, shape: tuple[int, ...], label: str) -> NDArray[np.float64]:
    arr = np.array(value, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{label} must have shape {shape}, got {arr.shape}")
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class Problem:
    """A single-phase optimal control problem, in nondimensional units.

    Parameters
    ----------
    model : ControlledModel
        The dynamics. The same object is used to check the answer.
    x0 : array_like, shape (n,)
        Fixed initial state.
    cost : Cost
        What to minimize. The choice is the user's: it should match how the
        vehicle spends propellant, or the question being asked.
    control_lower, control_upper : array_like, shape (m,)
        Bounds on each control component. For a model whose burns act in an
        instant the control is a velocity change, and these bound each burn.
    control_norm_max : float, optional
        Bound on the Euclidean magnitude of the control, for a single engine that
        can point anywhere. It applies together with the component bounds.
    control_norm_min : float, optional
        Lowest magnitude of the control, for an engine that cannot throttle
        down: with ``control_norm_max`` equal to it the engine is on at one
        thrust for the whole problem, and with both zero it is off. It needs
        ``control_norm_max`` and a single engine (the delta-v cost, or a model
        that pays for the thrust's magnitude).
    time_tiebreak : float
        A small price on flight time, in cost units per time unit, added to what
        the solver minimizes when the cost is the delta-v or the per-axis effort.
        Those trajectories end in a coast, and coasting on costs nothing, so
        without a price the final time is arbitrary and the solver wanders. With
        it, the flight ends as soon as the goal is reached. The reported cost
        leaves it out. The default lets the solver spend about 0.2 m/s to arrive
        a day sooner in the Earth-Moon system; zero turns it off.
    departure_window : tuple of float, optional
        Lets the trajectory start anywhere on the unpowered path through ``x0``
        instead of at ``x0`` itself: at any time between the two values, measured
        from ``x0`` (negative is before it). For a periodic orbit this frees the
        point of departure. Path constraints apply from the moment of departure,
        and ``tf_bounds`` then limit the flight time after it.
    tf_bounds : tuple of float
        Lowest and highest allowed final time. Equal values fix the final time.
    path : sequence of Constraint
        Constraints that hold at every instant.
    terminal : sequence of Constraint
        Constraints on the final state.
    xf : array_like, shape (n,), optional
        Fixed final state. Components set to NaN are free.
    t0 : float
        Initial time.
    scales : UnitScales
        Units used to report results in km, m/s and days. Defaults to Earth-Moon.
    start_lower, start_upper : array_like, shape (n,), optional
        Lets the solver choose components of the initial state: each component
        with a number in both arrays may start anywhere between the two, and a
        component with NaN in both starts at ``x0``. This is how a constant
        carried as a state is chosen, and how a clock state frees the date of
        departure; see :class:`orbitect.models.extended.Extended`.
    whole : sequence of int
        Indices of state components whose starting value must be a whole number,
        such as a number of engines. Each must be free to start within bounds.
        :func:`orbitect.optimize.whole.solve_whole` enforces it; the other
        solvers treat the value as real.
    end_cost : EndCost, optional
        What ``Cost.END`` minimizes. Required with that cost, and unused otherwise.
    """

    model: ControlledModel
    x0: NDArray[np.float64]
    cost: Cost
    control_lower: NDArray[np.float64]
    control_upper: NDArray[np.float64]
    tf_bounds: tuple[float, float]
    path: tuple[Constraint, ...] = ()
    terminal: tuple[Constraint, ...] = ()
    xf: NDArray[np.float64] | None = None
    t0: float = 0.0
    scales: UnitScales = EARTH_MOON
    control_norm_max: float | None = None
    departure_window: tuple[float, float] | None = None
    time_tiebreak: float = 1e-3
    start_lower: NDArray[np.float64] | None = None
    start_upper: NDArray[np.float64] | None = None
    whole: tuple[int, ...] = ()
    end_cost: EndCost | None = None
    control_norm_min: float | None = None

    def __post_init__(self) -> None:
        n, m = self.model.state_dim, self.model.control_dim
        x0 = _read_only(self.x0, (n,), "x0")
        lower = _read_only(self.control_lower, (m,), "control_lower")
        upper = _read_only(self.control_upper, (m,), "control_upper")
        if not (np.all(np.isfinite(x0)) and np.all(np.isfinite(lower) & np.isfinite(upper))):
            raise ValueError("x0 and the control bounds must be finite")
        if np.any(lower > upper):
            raise ValueError("control_lower must not exceed control_upper")
        if self.cost in (Cost.L1_CONTROL, Cost.DELTA_V) and np.any((lower > 0.0) | (upper < 0.0)):
            raise ValueError("the L1 and delta-v costs need control bounds that include zero")
        if self.control_norm_max is not None and not (
            math.isfinite(self.control_norm_max) and self.control_norm_max > 0.0
        ):
            raise ValueError(
                f"control_norm_max must be finite and positive, got {self.control_norm_max!r}"
            )
        if self.control_norm_min is not None:
            top = self.control_norm_max
            if top is None or not 0.0 <= self.control_norm_min <= top:
                raise ValueError(
                    "control_norm_min needs a control_norm_max at least as large, and "
                    f"must not be negative; got {self.control_norm_min!r} and {top!r}"
                )
        lo, hi = (float(v) for v in self.tf_bounds)
        if not self.t0 < lo <= hi < math.inf:
            raise ValueError(f"tf_bounds must satisfy t0 < low <= high < inf, got {(lo, hi)}")
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "control_lower", lower)
        object.__setattr__(self, "control_upper", upper)
        object.__setattr__(self, "tf_bounds", (lo, hi))
        object.__setattr__(self, "path", tuple(self.path))
        object.__setattr__(self, "terminal", tuple(self.terminal))
        if self.xf is not None:
            object.__setattr__(self, "xf", _read_only(self.xf, (n,), "xf"))
        if not (math.isfinite(self.time_tiebreak) and self.time_tiebreak >= 0.0):
            raise ValueError(
                f"time_tiebreak must be finite and not negative, got {self.time_tiebreak!r}"
            )
        if self.departure_window is not None:
            early, late = (float(v) for v in self.departure_window)
            if not (early <= 0.0 <= late and early < late):
                raise ValueError(
                    f"departure_window must satisfy low <= 0 <= high with low < high, "
                    f"got {(early, late)}"
                )
            object.__setattr__(self, "departure_window", (early, late))
        if (self.start_lower is None) != (self.start_upper is None):
            raise ValueError("give both start_lower and start_upper, or neither")
        if self.start_lower is not None and self.start_upper is not None:
            low = _read_only(self.start_lower, (n,), "start_lower")
            high = _read_only(self.start_upper, (n,), "start_upper")
            free = ~np.isnan(low)
            if np.any(free != ~np.isnan(high)):
                raise ValueError("start_lower and start_upper must be NaN in the same places")
            if np.any(low[free] > high[free]) or not np.all(np.isfinite(low[free] + high[free])):
                raise ValueError("start bounds must be finite, with lower not above upper")
            if np.any((x0[free] < low[free]) | (x0[free] > high[free])):
                raise ValueError("x0 must lie within the start bounds")
            object.__setattr__(self, "start_lower", low)
            object.__setattr__(self, "start_upper", high)
        whole = tuple(int(i) for i in self.whole)
        if any(not self.start_free[i] for i in whole):
            raise ValueError("every whole-number component needs start bounds")
        object.__setattr__(self, "whole", whole)
        if (self.cost is Cost.END) != (self.end_cost is not None):
            raise ValueError("end_cost goes with Cost.END, and only with it")
        for constraint in self.path:
            worst = float(constraint.margin(x0))
            if worst < 0.0:
                raise ValueError(
                    f"x0 violates the path constraint {constraint.name!r} "
                    f"(margin {worst:.3g} {constraint.margin_unit})".rstrip()
                )

    @property
    def start_free(self) -> NDArray[np.bool_]:
        """Which components of the initial state the solver may choose, shape (n,)."""
        if self.start_lower is None:
            return np.zeros(self.x0.shape[0], dtype=np.bool_)
        return np.asarray(~np.isnan(self.start_lower))

    def with_cost(self, cost: Cost) -> Problem:
        """Return the same problem with a different quantity to minimize.

        Everything else is kept: the vehicle's limits, the constraints and the
        start. Solving a problem under several costs shows what each choice trades
        away; :meth:`orbitect.optimize.collocation.Solution.measures` reports every
        measure for each answer, whichever one was minimized.
        """
        return self.replace(cost=cost)

    def replace(self, **changes: Any) -> Problem:
        """Return a copy of the problem with some settings changed.

        Any field can be given: ``problem.replace(tf_bounds=(low, high))`` changes
        the allowed flight time, ``problem.replace(time_tiebreak=0.0)`` removes the
        price on time. The copy is validated like a new problem.
        """
        return replace(self, **changes)

    def start_state(self, phase: float = 0.0) -> NDArray[np.float64]:
        """State on the unpowered path through ``x0``, ``phase`` time units from it.

        Computed with the propagator. Phase zero is ``x0`` itself.
        """
        if phase == 0.0:
            return np.array(self.x0)
        times = np.array([self.t0, self.t0 + phase])
        coast = np.zeros((2, self.model.control_dim))
        if phase < 0.0:
            # The propagator's control history runs forward in time, so fly the
            # unpowered model backward directly.
            flown = propagate(OpenLoop(self.model, lambda t: coast[0]), self.x0, tuple(times))
            return np.array(flown.x[-1])
        return np.array(propagate_control(self.model, self.x0, times, coast)[1][-1])
