r"""Poincaré sections: turning a flow into points on a surface.

Following whole trajectories is the hard way to compare them. A *section* is a
surface the flow crosses, and the idea is to record only the crossings. A
trajectory becomes a sequence of points, and a family of trajectories becomes a
curve.

The sections here are planes on which one coordinate holds a value, such as
:math:`x = 1 - \mu`, the plane through the smaller body at right angles to the
line between the two. In the planar CR3BP at a fixed Jacobi constant :math:`C`
a crossing of that plane is fully described by two numbers,
:math:`(y, v_y)`: :math:`x` is fixed by the plane and :math:`v_x` follows from

.. math::

    v_x = \pm\sqrt{2\,\Omega(x, y) - C - v_y^2},

with the sign fixed by the direction of the crossing. The tube of trajectories
leaving a periodic orbit therefore cuts the section in a closed curve.
:func:`cut_manifold` computes that curve.

A crossing's sensitivity to where the trajectory started is the state
transition matrix with the crossing's own timing taken out. A change in the
start moves the crossing in time as well as in place, and the part of the
motion along the flow has to be removed so that the result stays on the plane:

.. math::

    \frac{\partial P}{\partial x_0}
    = \left( I - \frac{f\, n^{\mathsf T}}{n \cdot f} \right) \Phi(t_c, 0),

with :math:`f` the rate of change of the state at the crossing and :math:`n`
the plane's normal. :func:`first_crossing` returns it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.base import Model
from orbitect.orbits.manifolds import Manifold, Region
from orbitect.propagate.propagator import PropagationError, propagate

__all__ = ["Crossing", "Cut", "Section", "crossings", "cut_manifold", "first_crossing"]

_AXES = {"x": 0, "y": 1, "z": 2, "vx": 3, "vy": 4, "vz": 5}


@dataclass(frozen=True)
class Section:
    """A plane on which one state component holds a value.

    Attributes
    ----------
    axis : str or int
        The component: ``"x"``, ``"y"``, ``"z"``, ``"vx"``, ``"vy"``, ``"vz"``
        or its index in the state.
    value : float
        The value it holds on the plane, nondimensional.
    direction : int
        +1 to count crossings with the component rising in time, -1 falling,
        0 both. The sense is that of time running forward, whichever way a
        trajectory is flown.
    keep : callable, optional
        ``keep(state)`` returns False for crossings to ignore, such as those on
        one half of the plane.
    name : str
        Label for reports.
    """

    axis: str | int
    value: float
    direction: int = 0
    keep: Callable[[NDArray[np.float64]], bool] | None = None
    name: str = "section"

    def __post_init__(self) -> None:
        if isinstance(self.axis, str) and self.axis not in _AXES:
            raise ValueError(f"unknown axis {self.axis!r}; choose from {sorted(_AXES)}")
        if self.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0 or 1")

    @property
    def index(self) -> int:
        """Index of the section's component in the state."""
        return _AXES[self.axis] if isinstance(self.axis, str) else int(self.axis)

    def offset(self, state: ArrayLike) -> float:
        """How far a state is from the plane, along the section's component."""
        return float(np.asarray(state, dtype=np.float64)[..., self.index] - self.value)


@dataclass(frozen=True)
class Crossing:
    """One crossing of a section.

    Attributes
    ----------
    time : float
        Time of the crossing from the start of the flight, nondimensional.
        Negative for a flight flown backward.
    state : numpy.ndarray
        State at the crossing, shape (d,).
    sensitivity : numpy.ndarray or None
        Derivative of the crossing's state with respect to the starting state,
        shape (d, d), with the crossing held on the plane. None unless asked for.
    """

    time: float
    state: NDArray[np.float64]
    sensitivity: NDArray[np.float64] | None = None


def _event(section: Section, backward: bool) -> Callable[[float, NDArray[np.float64]], float]:
    index, value = section.index, section.value

    def gap(t: float, x: NDArray[np.float64]) -> float:
        return float(x[index] - value)

    # A rise in forward time is a fall along a flight flown backward.
    gap.direction = -section.direction if backward else section.direction  # type: ignore[attr-defined]
    return gap


def crossings(
    model: Model,
    start: ArrayLike,
    section: Section,
    duration: float,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-13,
) -> list[Crossing]:
    """Find every crossing of a section along one unpowered flight.

    Parameters
    ----------
    model : Model
        Dynamics to fly.
    start : array_like
        Starting state, nondimensional.
    section : Section
        The plane to watch.
    duration : float
        Length of the flight, nondimensional time. Negative flies backward.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    list of Crossing
        In the order they are reached. A flight that starts on the plane does
        not count its own start.
    """
    state = np.asarray(start, dtype=np.float64)
    flown = propagate(
        model,
        state,
        (0.0, duration),
        events=[_event(section, duration < 0.0)],
        rtol=rtol,
        atol=atol,
    )
    found = []
    for time, at in zip(flown.t_events[0], flown.x_events[0], strict=True):
        if abs(time) <= 1e-9 * max(1.0, abs(duration)):
            continue
        if section.keep is not None and not section.keep(at):
            continue
        found.append(Crossing(float(time), np.array(at)))
    return found


def first_crossing(
    model: Model,
    start: ArrayLike,
    section: Section,
    duration: float,
    *,
    crossing: int = 1,
    stay_in: Sequence[Region] = (),
    sensitivity: bool = False,
    rtol: float = 1e-12,
    atol: float = 1e-13,
) -> Crossing | None:
    """Fly to a chosen crossing of a section.

    Parameters
    ----------
    model : Model
        Dynamics to fly.
    start : array_like
        Starting state, nondimensional.
    section : Section
        The plane to reach.
    duration : float
        Longest flight, nondimensional time. Negative flies backward.
    crossing : int
        Which crossing to stop at, counting from 1, among those the section
        counts and keeps.
    stay_in : sequence of Region
        Regions the flight must stay inside on the way.
    sensitivity : bool
        Also return the derivative of the crossing with respect to the start.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    Crossing or None
        None if the flight ends, breaks down or leaves a region before it gets
        there.
    """
    if crossing < 1:
        raise ValueError("crossing must be at least 1")
    state = np.asarray(start, dtype=np.float64)
    try:
        passes = crossings(model, state, section, duration, rtol=rtol, atol=atol)
    except PropagationError:
        return None
    if len(passes) < crossing:
        return None
    time = passes[crossing - 1].time
    # Fly again to exactly that time, with the state transition matrix if asked.
    try:
        flown = propagate(model, state, (0.0, time), stm=sensitivity, rtol=rtol, atol=atol)
    except PropagationError:
        return None
    if stay_in and any(float(np.min(region.margin(flown.x))) < 0.0 for region in stay_in):
        return None
    at = flown.x[-1].copy()
    at[section.index] = section.value
    if not sensitivity:
        return Crossing(time, at)
    assert flown.stm is not None
    rate = model.rhs(time, at)
    normal = np.zeros(at.size)
    normal[section.index] = 1.0
    project = np.eye(at.size) - np.outer(rate, normal) / rate[section.index]
    return Crossing(time, at, project @ flown.stm[-1])


@dataclass(frozen=True)
class Cut:
    """Where a manifold's trajectories cross a section.

    Attributes
    ----------
    section : Section
        The plane.
    phases : numpy.ndarray
        Phase of the orbit each trajectory left from or arrives at, shape (m,).
    sides : numpy.ndarray
        Side of the orbit each was stepped off, +1 or -1, shape (m,).
    states : numpy.ndarray
        State of each at its crossing, shape (m, d).
    times : numpy.ndarray
        Time from its start to the crossing, shape (m,). Negative for a stable
        manifold, which is flown backward.
    system : UnitScales
        Unit scales, for reporting.
    """

    section: Section
    phases: NDArray[np.float64]
    sides: NDArray[np.int64]
    states: NDArray[np.float64]
    times: NDArray[np.float64]
    system: UnitScales = EARTH_MOON

    def __len__(self) -> int:
        return int(self.times.size)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per crossing, for a table or a front end."""
        return [
            {
                "phase_days": float(units.time_to_days(self.phases[k], self.system)),
                "side": int(self.sides[k]),
                "flight_days": float(units.time_to_days(abs(self.times[k]), self.system)),
                "state": [float(v) for v in self.states[k]],
            }
            for k in range(len(self))
        ]


def cut_manifold(
    model: Model,
    tube: Manifold,
    section: Section,
    duration: float,
    *,
    crossing: int = 1,
    side: int | None = None,
    stay_in: Sequence[Region] = (),
    rtol: float = 1e-12,
    atol: float = 1e-13,
) -> Cut:
    """Cut a manifold with a section.

    Each of the manifold's starts is flown to its chosen crossing of the plane:
    forward for an unstable manifold and backward for a stable one. Starts that
    do not get there are left out.

    Parameters
    ----------
    model : Model
        Dynamics the manifold belongs to.
    tube : Manifold
        The manifold; only its starts are used.
    section : Section
        The plane to cut with.
    duration : float
        Longest flight to the plane, nondimensional time, positive.
    crossing : int
        Which crossing to take, counting from 1.
    side : int, optional
        Use only the starts stepped off this side of the orbit, +1 or -1.
    stay_in : sequence of Region
        Regions a flight must stay inside on the way.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    Cut
        In the order of the manifold's starts, which run round the orbit. In the
        planar problem the points trace a closed curve.
    """
    if not duration > 0.0:
        raise ValueError("duration must be positive")
    span = duration if tube.kind == "unstable" else -duration
    phases, sides, states, times = [], [], [], []
    for k in range(len(tube)):
        if side is not None and tube.sides[k] != side:
            continue
        found = first_crossing(
            model,
            tube.starts[k],
            section,
            span,
            crossing=crossing,
            stay_in=stay_in,
            rtol=rtol,
            atol=atol,
        )
        if found is None:
            continue
        phases.append(tube.phases[k])
        sides.append(tube.sides[k])
        states.append(found.state)
        times.append(found.time)
    size = tube.starts.shape[1]
    return Cut(
        section,
        np.array(phases),
        np.array(sides, dtype=np.int64),
        np.array(states).reshape(-1, size),
        np.array(times),
        tube.system,
    )
