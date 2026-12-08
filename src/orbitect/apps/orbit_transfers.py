r"""Transfers from one periodic orbit to another, as a trade of delta-v against time.

Given two orbits of a three-body system, :func:`design_transfer` looks for ways
from the first to the second and lays them out by flight time: delta-v in m/s,
days and, for a given vehicle, propellant in kg. Where to leave the first orbit
and where to arrive on the second are part of the search.

**Direct routes: two burns.** Leave the first orbit at a point with one burn,
coast, and match the second orbit's velocity with another on arrival. For a
departure point :math:`x_a(\tau_a)`, an arrival point :math:`x_b(\tau_b)` and a
flight time :math:`T`, the coast is the solution of a two-point boundary value
problem: find the velocity :math:`v_0` after the first burn such that

.. math::

    r(T;\, r_a, v_0) = r_b .

It is Lambert's problem with three-body dynamics, and it is solved by Newton's
method with the state transition matrix, :math:`\delta v_0 = -\Phi_{rv}^{-1}
(r(T) - r_b)`, started from the two-body Lambert solution about the smaller
body. The cost is :math:`|v_0 - v_a| + |v_b - v(T)|`. A scan over
:math:`(\tau_a, \tau_b, T)` maps it, the three-body version of a porkchop
plot, and its best cell for each flight time seeds the optimizer.

**Refinement.** Each seed becomes an optimal control problem with burns that
act in an instant: least delta-v for that flight time, with the departure
point free along the first orbit (the problem's departure window) and the
arrival point free along the second (a constant the solver chooses, the
arrival phase, with the end state held on the orbit at that phase). The solver
may add a burn in between if that is cheaper. The answer is checked by the
feasibility and the Pontryagin reports like any other.

**Low-energy routes: manifolds.** An unstable orbit has trajectories that
leave it for nothing, and another has trajectories that arrive for nothing.
Where the two sets cross on a Poincaré section the transfer costs only the
mismatch there, and between orbits of one Jacobi constant in the plane it can
cost nothing at all (:mod:`orbitect.orbits.connections`). These take longer,
and they exist only where the orbits are unstable enough to have manifolds
worth riding. A nearly stable orbit, such as a near-rectilinear halo, has
none; for it the low-energy end of the trade is simply the cheapest long
coast the scan finds.

Pitfalls. Every answer is a local optimum near its seed, and the scan's grid
decides which seeds exist. A two-burn arc that the two-body guess cannot reach
is missing from the map, not ruled out. The arrival orbit is held as a table,
so the end state is on it to the table's accuracy, which is reported.

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body
Problem and Space Mission Design* (2011), chapters 4 and 5.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.bodies import MOON
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.cr3bp import CR3BP
from orbitect.models.extended import Extended
from orbitect.models.tables import Table1D
from orbitect.models.thrust import (
    AccelerationControl,
    ImpulsiveControl,
    ThrustWithMass,
    exhaust_velocity,
    propellant_mass,
)
from orbitect.optimize.collocation import Guess, Solution, SolverError
from orbitect.optimize.multishoot import shooting_mesh, solve_shooting
from orbitect.optimize.problem import Constraint, Cost, Problem, outside_sphere
from orbitect.optimize.refine import solve
from orbitect.orbits.catalog import PeriodicOrbit
from orbitect.orbits.connections import Connection, find_connections
from orbitect.orbits.kepler import KeplerError, lambert
from orbitect.orbits.manifolds import SphereRegion, manifold
from orbitect.orbits.poincare import Section
from orbitect.orbits.stability import floquet
from orbitect.propagate.propagator import PropagationError, propagate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

__all__ = [
    "CircularOrbit",
    "OrbitTransferTrade",
    "TransferOption",
    "TwoBurn",
    "TwoBurnScan",
    "descent_seeds",
    "design_transfer",
    "manifold_seeds",
    "optimize_descent",
    "orbit_tables",
    "refine_two_burn",
    "scan_two_burn",
    "two_burn_arc",
]


@dataclass(frozen=True)
class TwoBurn:
    """A coast between a point of one orbit and a point of another, with a burn at each end.

    Nondimensional, in the rotating frame.

    Attributes
    ----------
    departure, arrival : float
        Where on each orbit: time along it from its stored state.
    flight_time : float
        Length of the coast.
    start, end : numpy.ndarray
        State just after the first burn and just before the second, shape (6,).
    burns : numpy.ndarray
        The two velocity changes, shape (2, 3).
    closest_km : float
        Closest approach to the smaller body's center along the coast, in km.
    """

    departure: float
    arrival: float
    flight_time: float
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    burns: NDArray[np.float64]
    closest_km: float

    @property
    def delta_v(self) -> float:
        """Sum of the two burns' sizes, nondimensional."""
        return float(np.linalg.norm(self.burns, axis=1).sum())


def _along(model: CR3BP, orbit: PeriodicOrbit, times: NDArray[np.float64]) -> NDArray[np.float64]:
    """States of an orbit at times along it, each within one period of its stored state."""
    wrapped = np.mod(times, orbit.period)
    grid, where = np.unique(np.concatenate([[0.0], wrapped]), return_inverse=True)
    if grid.size == 1:
        return np.tile(orbit.x0, (times.size, 1))
    flown = propagate(model, orbit.x0, (0.0, float(grid[-1])), t_eval=grid)
    return np.asarray(flown.x[where[1:]])


def two_burn_arc(
    model: CR3BP,
    start: NDArray[np.float64],
    end_position: NDArray[np.float64],
    flight_time: float,
    velocity: NDArray[np.float64],
    *,
    tol: float = 1e-9,
    max_iterations: int = 12,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> NDArray[np.float64] | None:
    """Find the coast from a position to another in a given time, by Newton's method.

    Parameters
    ----------
    model : CR3BP
        The dynamics.
    start : numpy.ndarray, shape (6,)
        The departure point; only its position is used.
    end_position : numpy.ndarray, shape (3,)
        Where the coast must end.
    flight_time : float
        Length of the coast.
    velocity : numpy.ndarray, shape (3,)
        First guess of the velocity at the start of the coast.
    tol : float
        Largest acceptable miss at the end, nondimensional length; the default
        is 0.4 m in the Earth-Moon system.
    max_iterations : int
        Newton steps allowed. The iteration also stops once the miss has
        grown three steps in a row.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    numpy.ndarray or None
        The velocity at the start of the coast, or None if the iteration did
        not converge or the coast could not be flown.
    """
    v0 = np.array(velocity, dtype=np.float64)
    worse, last = 0, math.inf
    for _ in range(max_iterations):
        try:
            flown = propagate(
                model, [*start[:3], *v0], (0.0, flight_time), stm=True, rtol=rtol, atol=atol
            )
        except PropagationError:
            return None
        assert flown.stm is not None
        miss = flown.x[-1, :3] - end_position
        size = float(np.linalg.norm(miss))
        if size < tol:
            return v0
        worse = worse + 1 if size > last else 0
        if worse >= 3:
            return None
        last = size
        try:
            step = np.linalg.solve(flown.stm[-1][:3, 3:], -miss)
        except np.linalg.LinAlgError:
            return None
        # A step is held to the size of the velocity itself, or to a tenth of a
        # velocity unit for one that is nearly at rest.
        reach = max(float(np.linalg.norm(v0)), 0.1)
        length = float(np.linalg.norm(step))
        v0 = v0 + step * min(1.0, reach / length) if length > 0.0 else v0
    return None


@dataclass(frozen=True)
class TwoBurnScan:
    """The cheapest two-burn coast found for each cell of a grid of flight times and points.

    Attributes
    ----------
    flight_times : numpy.ndarray
        Flight times, shape (f,), nondimensional.
    departures, arrivals : numpy.ndarray
        Points of the two orbits, as times along each, shapes (a,) and (b,).
    delta_v : numpy.ndarray
        Sum of the two burns, shape (f, a, b); NaN where no coast was found.
    arcs : dict
        The coast behind each finite cell, by its indices.
    complete : bool
        False if a time limit ended the scan early.
    """

    flight_times: NDArray[np.float64]
    departures: NDArray[np.float64]
    arrivals: NDArray[np.float64]
    delta_v: NDArray[np.float64]
    arcs: dict[tuple[int, int, int], TwoBurn] = field(repr=False)
    complete: bool = True

    def best(self, flight: int | None = None) -> TwoBurn | None:
        """Return the cheapest coast of one flight time, or of all; None if there is none."""
        layer = self.delta_v if flight is None else self.delta_v[flight : flight + 1]
        if not np.any(np.isfinite(layer)):
            return None
        index = np.unravel_index(int(np.nanargmin(layer)), layer.shape)
        first = int(index[0]) if flight is None else flight
        return self.arcs[(first, int(index[1]), int(index[2]))]

    def rows(self, system: System = EARTH_MOON) -> list[dict[str, Any]]:
        """One plain dictionary per coast found, in days and m/s.

        Returns
        -------
        list of dict
            ``flight_days``, ``departure_days`` and ``arrival_days`` (time
            along each orbit), ``delta_v_ms``, ``first_burn_ms``,
            ``second_burn_ms`` and ``closest_km``.
        """
        to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))
        to_days = float(units.time_to_days(1.0, system))
        rows = []
        for key in sorted(self.arcs):
            arc = self.arcs[key]
            first, second = (float(np.linalg.norm(burn)) for burn in arc.burns)
            rows.append(
                {
                    "flight_days": arc.flight_time * to_days,
                    "departure_days": arc.departure * to_days,
                    "arrival_days": arc.arrival * to_days,
                    "delta_v_ms": arc.delta_v * to_ms,
                    "first_burn_ms": first * to_ms,
                    "second_burn_ms": second * to_ms,
                    "closest_km": arc.closest_km,
                }
            )
        return rows


def scan_two_burn(
    model: CR3BP,
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit,
    flight_times: NDArray[np.float64] | list[float],
    *,
    points: int = 12,
    floor_km: float | None = None,
    system: System = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> TwoBurnScan:
    """Map the delta-v of two-burn coasts between two orbits.

    For every flight time, departure point and arrival point the coast is
    sought from the two-body Lambert solutions about the smaller body, both
    ways round, and from the answers already found for the neighboring arrival
    point. The cheapest that converges is kept.

    Parameters
    ----------
    model : CR3BP
        The dynamics both orbits are periodic in.
    departure, arrival : PeriodicOrbit
        The orbit to leave and the orbit to reach.
    flight_times : array_like
        Flight times to try, nondimensional.
    points : int
        Evenly spaced points tried on each orbit.
    floor_km : float, optional
        Coasts that come closer than this to the smaller body's center are
        dropped. By default nothing is dropped.
    system : System
        Units, for distances in km.
    max_seconds : float, optional
        Wall-clock limit; the clock is checked after each departure point.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each
        departure point.

    Returns
    -------
    TwoBurnScan
    """
    flights = np.atleast_1d(np.asarray(flight_times, dtype=np.float64))
    leave = np.linspace(0.0, departure.period, points, endpoint=False)
    reach = np.linspace(0.0, arrival.period, points, endpoint=False)
    from_states, to_states = _along(model, departure, leave), _along(model, arrival, reach)
    body = np.array([1.0 - model.mu, 0.0, 0.0])
    spin = np.array([0.0, 0.0, 1.0])
    cost = np.full((flights.size, points, points), np.nan)
    arcs: dict[tuple[int, int, int], TwoBurn] = {}
    watch = Watch(max_seconds, progress)
    complete = True
    total = flights.size * points
    for f, span in enumerate(flights):
        turn = np.array(
            [
                [math.cos(span), -math.sin(span), 0.0],
                [math.sin(span), math.cos(span), 0.0],
                [0, 0, 1],
            ]
        )
        for a in range(points):
            if watch.expired:
                complete = False
                break
            start = from_states[a]
            previous: NDArray[np.float64] | None = None
            for b in range(points):
                end = to_states[b]
                guesses = [] if previous is None else [previous]
                # Two-body guesses about the smaller body, in a frame that does
                # not turn: the arrival point has turned with the frame by then.
                for way in (True, False):
                    try:
                        out, _ = lambert(
                            start[:3] - body,
                            turn @ (end[:3] - body),
                            float(span),
                            model.mu,
                            prograde=way,
                        )
                    except (KeplerError, ValueError):
                        continue
                    guesses.append(out - np.cross(spin, start[:3] - body))
                found: TwoBurn | None = None
                for guess in guesses:
                    v0 = two_burn_arc(model, start, end[:3], float(span), guess)
                    if v0 is None:
                        continue
                    grid = np.linspace(0.0, float(span), 80)
                    flown = propagate(model, [*start[:3], *v0], (0.0, float(span)), t_eval=grid)
                    closest = float(np.linalg.norm(flown.x[:, :3] - body, axis=1).min())
                    closest_km = closest * system.LU_km
                    if floor_km is not None and closest_km < floor_km:
                        continue
                    burns = np.array([v0 - start[3:], end[3:] - flown.x[-1, 3:]])
                    arc = TwoBurn(
                        float(leave[a]),
                        float(reach[b]),
                        float(span),
                        flown.x[0],
                        flown.x[-1],
                        burns,
                        closest_km,
                    )
                    if found is None or arc.delta_v < found.delta_v:
                        found = arc
                if found is not None:
                    cost[f, a, b] = found.delta_v
                    arcs[(f, a, b)] = found
                    previous = found.start[3:]
            watch.tell(f * points + a + 1, total, f"flight time {f + 1} of {flights.size}")
        if not complete:
            break
    return TwoBurnScan(flights, leave, reach, cost, arcs, complete)


def manifold_seeds(
    model: CR3BP,
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit,
    *,
    duration: float,
    starts: int = 24,
    offset_km: float = 200.0,
    near_km: float = 5000.0,
    keep: int = 4,
    floor_km: float | None = None,
    system: System = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> list[TwoBurn]:
    """Find coasts that leave the first orbit along its unstable manifold and pass the second.

    The first orbit's unstable manifold is a surface of trajectories that
    leave it for almost nothing. The second orbit is a closed curve. A surface
    and a curve in space generally meet at isolated points, and each is a
    transfer with one real burn, on arrival. This samples the manifold, notes
    where its trajectories pass within ``near_km`` of the second orbit, and
    returns the passes with the smallest velocity mismatch, as seeds for
    :func:`refine_two_burn`, which closes the remaining gap.

    Parameters
    ----------
    model : CR3BP
        The dynamics.
    departure, arrival : PeriodicOrbit
        The orbit to leave, which must be unstable, and the orbit to reach.
    duration : float
        Longest flight along the manifold, nondimensional.
    starts : int
        Points around the first orbit to leave from; both sides are flown.
    offset_km : float
        Size of the step off the orbit that starts each trajectory. A larger
        step leaves sooner and stands for a larger first burn.
    near_km : float
        How close a pass must come to the second orbit to count.
    keep : int
        Most seeds to return.
    floor_km : float, optional
        Passes whose coast comes closer than this to the smaller body's center
        are dropped.
    system : System
        Units, for distances in km.
    max_seconds, progress
        Time limit and progress reports, passed to the manifold's flights.

    Returns
    -------
    list of TwoBurn
        Cheapest first. Each starts beside the first orbit, not on it, and
        ends near the second, not on it; refinement makes both exact.

    Raises
    ------
    ValueError
        If the first orbit has no growing direction to leave along.
    """
    body = np.array([1.0 - model.mu, 0.0, 0.0])
    # A trajectory that would strike the smaller body ends there: past that
    # point it is no route, and the integrator would grind toward the center.
    floor = (MOON.radius_km if floor_km is None else floor_km) / system.LU_km
    tube = manifold(
        model,
        departure.x0,
        departure.period,
        kind="unstable",
        duration=duration,
        starts=starts,
        offset_km=offset_km,
        stay_in=[SphereRegion("Above the surface", body, floor)],
        system=system,
        max_seconds=max_seconds,
        progress=progress,
    )
    along = np.linspace(0.0, arrival.period, 1500, endpoint=False)
    target = _along(model, arrival, along)
    seeds: list[TwoBurn] = []
    for phase, start, flight in zip(tube.phases, tube.starts, tube.trajectories, strict=True):
        # As far as the manifold's own flight went, sampled evenly.
        span = float(abs(flight.t[-1] - flight.t[0]))
        grid = np.linspace(0.0, span, max(50, round(1200 * span / duration)))
        try:
            flown = propagate(model, start, (0.0, span), t_eval=grid, rtol=1e-10, atol=1e-12)
        except PropagationError:
            continue
        gaps = np.linalg.norm(flown.x[:, None, :3] - target[None, :, :3], axis=2)
        nearest = gaps.argmin(axis=1)
        closest = gaps[np.arange(grid.size), nearest]
        radius = np.linalg.norm(flown.x[:, :3] - body, axis=1) * system.LU_km
        (on_orbit,) = _along(model, departure, np.array([float(phase)]))
        # Each dip of the distance below the limit is one pass.
        for k in range(1, grid.size - 1):
            if not (closest[k] <= closest[k - 1] and closest[k] < closest[k + 1]):
                continue
            if closest[k] * system.LU_km > near_km:
                continue
            lowest = float(radius[: k + 1].min())
            if floor_km is not None and lowest < floor_km:
                continue
            burns = np.array([start[3:6] - on_orbit[3:], target[nearest[k], 3:] - flown.x[k, 3:6]])
            seeds.append(
                TwoBurn(
                    float(phase),
                    float(along[nearest[k]]),
                    float(grid[k]),
                    np.array(start[:6]),
                    flown.x[k, :6].copy(),
                    burns,
                    lowest,
                )
            )
    seeds.sort(key=lambda seed: seed.delta_v)
    return seeds[:keep]


@dataclass(frozen=True)
class CircularOrbit:
    """A circular orbit about the smaller body, as a place to arrive.

    Any plane and any point of the orbit will do: arriving means being at the
    radius, moving across it, at circular speed about the body.

    Parameters
    ----------
    radius_km : float
        Radius from the body's center, in km.
    name : str
        Plain-language label.
    """

    radius_km: float
    name: str = "Circular orbit"

    def conditions(self, model: CR3BP, system: System) -> tuple[Constraint, ...]:
        """Return the three end conditions that put a state on the orbit.

        Written in the rotating frame: the distance from the body, no speed
        along the radius, and circular speed in a frame that does not turn,
        where the velocity is the rotating one plus the frame's turning.
        """
        center = 1.0 - model.mu
        radius = self.radius_km / system.LU_km
        speed2 = model.mu / radius
        to_km = float(units.length_to_km(1.0, system))
        to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))

        def offset(x: Any) -> tuple[Any, Any, Any]:
            return x[0] - center, x[1], x[2]

        def still(x: Any) -> tuple[Any, Any, Any]:
            dx, dy, _ = offset(x)
            return x[3] - dy, x[4] + dx, x[5]

        def distance(x: Any) -> Any:
            dx, dy, dz = offset(x)
            return dx * dx + dy * dy + dz * dz - radius * radius

        def climb(x: Any) -> Any:
            dx, dy, dz = offset(x)
            return dx * x[3] + dy * x[4] + dz * x[5]

        def pace(x: Any) -> Any:
            vx, vy, vz = still(x)
            return vx * vx + vy * vy + vz * vz - speed2

        def altitude_gap(x: NDArray[np.float64]) -> NDArray[np.float64]:
            gap = np.sqrt(np.asarray(distance(np.moveaxis(x, -1, 0))) + radius**2) - radius
            return np.asarray(-np.abs(gap) * to_km)

        def climb_rate(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return np.asarray(-np.abs(np.asarray(climb(np.moveaxis(x, -1, 0)))) / radius * to_ms)

        def pace_gap(x: NDArray[np.float64]) -> NDArray[np.float64]:
            fast = np.sqrt(np.asarray(pace(np.moveaxis(x, -1, 0))) + speed2)
            return np.asarray(-np.abs(fast - math.sqrt(speed2)) * to_ms)

        return (
            Constraint(f"{self.name}: radius", distance, 0.0, 0.0, altitude_gap, "km", 1e-3),
            Constraint(f"{self.name}: no climb", climb, 0.0, 0.0, climb_rate, "m/s", 1e-3),
            Constraint(f"{self.name}: circular speed", pace, 0.0, 0.0, pace_gap, "m/s", 1e-3),
        )


def descent_seeds(
    model: CR3BP,
    departure: PeriodicOrbit,
    target: CircularOrbit,
    *,
    points: int = 12,
    max_burn_ms: float = 300.0,
    system: System = EARTH_MOON,
) -> list[TwoBurn]:
    """Find two-burn descents from an orbit to a circular orbit about the smaller body.

    From each of ``points`` places on the orbit, a burn along or against the
    velocity is sized so that the next closest pass of the body is at the
    target radius; a second burn there circularizes. The first burn is found
    by bisection on its size, the coast flown by the propagator.

    Parameters
    ----------
    model : CR3BP
        The dynamics.
    departure : PeriodicOrbit
        The orbit to leave.
    target : CircularOrbit
        The orbit to reach.
    points : int
        Places on the orbit to try leaving from.
    max_burn_ms : float
        Largest first burn to consider, in m/s.
    system : System
        Units.

    Returns
    -------
    list of TwoBurn
        One per place that has such a burn, in order round the orbit. Each
        one's ``arrival`` is zero: a circular orbit has no marked point.
    """
    from scipy.optimize import brentq

    body = np.array([1.0 - model.mu, 0.0, 0.0])
    radius = target.radius_km / system.LU_km
    reach = max_burn_ms / (1e3 * float(units.velocity_to_kms(1.0, system)))
    leave = np.linspace(0.0, departure.period, points, endpoint=False)
    states = _along(model, departure, leave)

    def closest(t: float, x: NDArray[np.float64]) -> float:
        return float((x[:3] - body) @ x[3:6])

    closest.terminal = True  # type: ignore[attr-defined]
    closest.direction = 1  # type: ignore[attr-defined]

    def pass_of(
        state: NDArray[np.float64], push: float
    ) -> tuple[float, NDArray[np.float64]] | None:
        along = state[3:] / np.linalg.norm(state[3:])
        start = np.concatenate([state[:3], state[3:] + push * along])
        try:
            flown = propagate(model, start, (0.0, 1.5 * departure.period), events=[closest])
        except PropagationError:
            return None
        if not flown.t_events or not len(flown.t_events[0]):
            return None
        return float(flown.t[-1]), flown.x[-1]

    seeds = []
    for when, state in zip(leave, states, strict=True):

        def miss(push: float, state: NDArray[np.float64] = state) -> float:
            found = pass_of(state, push)
            if found is None:
                return -radius
            return float(np.linalg.norm(found[1][:3] - body)) - radius

        grid = np.linspace(-reach, reach, 25)
        values = [miss(push) for push in grid]
        # The smallest burn whose pass crosses the target radius.
        brackets = [
            (grid[i], grid[i + 1])
            for i in range(grid.size - 1)
            if values[i] * values[i + 1] < 0.0 and min(values[i], values[i + 1]) > -0.9 * radius
        ]
        if not brackets:
            continue
        low, high = min(brackets, key=lambda pair: min(abs(pair[0]), abs(pair[1])))
        push = float(brentq(miss, low, high, xtol=1e-12))
        found = pass_of(state, push)
        if found is None:
            continue
        span, end = found
        along = state[3:] / np.linalg.norm(state[3:])
        offset = end[:3] - body
        still = end[3:] + np.cross([0.0, 0.0, 1.0], offset)
        circular = math.sqrt(model.mu / radius) * still / np.linalg.norm(still)
        burns = np.array([push * along, circular - still])
        start = np.concatenate([state[:3], state[3:] + push * along])
        seeds.append(TwoBurn(float(when), 0.0, span, start, end, burns, radius * system.LU_km))
    return seeds


def optimize_descent(
    model: CR3BP,
    departure: PeriodicOrbit,
    target: CircularOrbit,
    seed: TwoBurn,
    *,
    system: System = EARTH_MOON,
    max_iterations: int = 60,
) -> TwoBurn:
    """Make a two-burn descent a local optimum over where to leave and how to burn.

    The unknowns are the departure point and the three components of the
    first burn. The coast is flown by the propagator to its next closest pass
    of the body, which must be at the target radius; the second burn there
    makes the orbit circular, in whatever plane the pass lies. The sum of the
    two burns is minimized (sequential quadratic programming, with derivatives
    by finite differences of the flown coast).

    This is shooting with a fixed number of burns, not collocation: a coast
    that ends in a fast pass close to the body is exactly what collocation
    with instant burns handles worst. The result is a flown trajectory by
    construction. It has no costates, so the Pontryagin report does not apply.

    Parameters
    ----------
    model, departure, target
        The dynamics and the two orbits.
    seed : TwoBurn
        A descent from :func:`descent_seeds`.
    system : System
        Units.
    max_iterations : int
        Iterations allowed.

    Returns
    -------
    TwoBurn
        The optimized descent, or the seed itself if nothing cheaper was found.
    """
    from scipy.optimize import minimize

    body = np.array([1.0 - model.mu, 0.0, 0.0])
    radius = target.radius_km / system.LU_km
    circular = math.sqrt(model.mu / radius)

    def closest(t: float, x: NDArray[np.float64]) -> float:
        return float((x[:3] - body) @ x[3:6])

    closest.terminal = True  # type: ignore[attr-defined]
    closest.direction = 1  # type: ignore[attr-defined]

    def fly(z: NDArray[np.float64]) -> TwoBurn | None:
        (state,) = _along(model, departure, np.array([float(z[0])]))
        start = np.concatenate([state[:3], state[3:] + z[1:4]])
        try:
            flown = propagate(model, start, (0.0, 1.5 * departure.period), events=[closest])
        except PropagationError:
            return None
        if not flown.t_events or not len(flown.t_events[0]):
            return None
        end = flown.x[-1]
        still = end[3:] + np.cross([0.0, 0.0, 1.0], end[:3] - body)
        burns = np.array([z[1:4], circular * still / np.linalg.norm(still) - still])
        reach = float(np.linalg.norm(end[:3] - body)) * system.LU_km
        return TwoBurn(float(z[0]), 0.0, float(flown.t[-1]), start, end, burns, reach)

    def cost(z: NDArray[np.float64]) -> float:
        arc = fly(z)
        return 10.0 if arc is None else arc.delta_v

    def miss(z: NDArray[np.float64]) -> float:
        arc = fly(z)
        return 1.0 if arc is None else (arc.closest_km - target.radius_km) / target.radius_km

    first = np.concatenate([[seed.departure], seed.burns[0]])
    result = minimize(
        cost,
        first,
        method="SLSQP",
        constraints=[{"type": "eq", "fun": miss}],
        options={"maxiter": max_iterations, "ftol": 1e-12, "eps": 1e-7},
    )
    best = fly(np.asarray(result.x))
    on_target = best is not None and abs(best.closest_km - target.radius_km) < 1e-3
    if best is None or not on_target or best.delta_v >= seed.delta_v:
        return seed
    return best


def orbit_tables(model: CR3BP, orbit: PeriodicOrbit, *, refine: int = 4) -> list[Table1D]:
    """Tabulate an orbit's state against time along it, for use inside a solve.

    The grid follows the propagator's own steps, divided ``refine`` times, so it
    is dense where the orbit is fast. It runs from half a period before the
    stored state to a period and a half after it.

    Returns
    -------
    list of Table1D
        One table per state component; each evaluates on numbers and on the
        optimizer's symbols.
    """
    period = orbit.period
    back = propagate(model, orbit.x0, (0.0, -0.5 * period))
    ahead = propagate(model, orbit.x0, (0.0, 1.5 * period))
    knots = np.unique(np.concatenate([back.t, ahead.t]))
    pieces = [np.linspace(a, b, refine + 1) for a, b in itertools.pairwise(knots)]
    fine = np.unique(np.concatenate(pieces))
    before = propagate(model, orbit.x0, (0.0, float(fine[0])), t_eval=fine[fine <= 0.0][::-1])
    after = propagate(model, orbit.x0, (0.0, float(fine[-1])), t_eval=fine[fine >= 0.0])
    states = np.vstack([before.x[::-1][:-1], after.x])
    return [Table1D(fine, states[:, i]) for i in range(6)]


def _on_orbit(name: str, table: Table1D, index: int, factor: float, point: int = 6) -> Constraint:
    """Hold one state component on an orbit's table at the arrival point (state ``point``)."""

    def gap(x: Any) -> Any:
        return x[index] - table(x[point])

    def margin(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(-np.abs(x[..., index] - table(x[..., point])) * factor)

    return Constraint(
        name,
        gap,
        lower=0.0,
        upper=0.0,
        margin_function=margin,
        margin_unit="km" if index < 3 else "m/s",
        tolerance=1e-6 * factor,
    )


def transfer_problem(
    model: CR3BP,
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit | CircularOrbit,
    seed: TwoBurn,
    *,
    max_burn: float = 2.0,
    thrust_n: float | None = None,
    mass_kg: float = 1000.0,
    isp_s: float | None = None,
    flight_slack: float = 0.0,
    flight_bounds: tuple[float, float] | None = None,
    system: System = EARTH_MOON,
    floor_km: float | None = None,
    points: int = 81,
) -> tuple[Problem, Guess]:
    """Pose a transfer between two orbits with both ends free, starting from a coast.

    The departure point may slide half a period either way along the first
    orbit. On a periodic orbit the arrival point is a constant the solver
    chooses, half a period either way along the second; on a circular orbit
    any point at the radius and circular speed will do.

    Parameters
    ----------
    model : CR3BP
        The dynamics.
    departure : PeriodicOrbit
        The orbit to leave.
    arrival : PeriodicOrbit or CircularOrbit
        The orbit to reach.
    seed : TwoBurn
        The coast to start from: its ends, its flight time and its two burns.
    max_burn : float
        For instant burns: largest size of any one burn, nondimensional velocity.
    thrust_n : float, optional
        Thrust of one engine that can point anywhere, in N. Without it the
        burns act in an instant.
    mass_kg : float
        Vehicle mass at the start, in kg; used with ``thrust_n``.
    isp_s : float, optional
        Specific impulse of the engine, in s. With it the vehicle's mass is
        carried through the dynamics; without it the thrust acts on a
        constant mass.
    flight_slack : float
        How much longer or shorter than the seed the flight may be, as a
        fraction of the seed's flight time. Zero holds the flight time.
    flight_bounds : tuple of float, optional
        Shortest and longest flight, nondimensional, in place of
        ``flight_slack``: the way to let a flight grow longer where that is
        cheaper.
    system : System
        Units for the results.
    floor_km : float, optional
        Keep the flight at least this far from the smaller body's center.
    points : int
        Points of the starting guess along the seed's coast.

    Returns
    -------
    problem : Problem
        Least delta-v, which with a mass in the model is least propellant.
        On a periodic orbit its model carries the arrival point as a
        constant, ``"Arrival point"``, in time along the second orbit.
    guess : Guess
        The seed's coast with its two burns as instant ones; multiple
        shooting spreads them over the arcs an engine needs.
    """
    engine: Any
    start = [1.0] if thrust_n is not None and isp_s is not None else []
    if thrust_n is None:
        engine = ImpulsiveControl(model)
        reach = max_burn
    else:
        reach = float(units.accel_to_nd(1e-3 * thrust_n / mass_kg, system))
        if isp_s is None:
            engine = AccelerationControl(model)
        else:
            speed = float(units.velocity_to_nd(1e-3 * exhaust_velocity(isp_s), system))
            engine = ThrustWithMass(model, speed, "single")
    (leave,) = _along(model, departure, np.array([seed.departure]))
    to_km = float(units.length_to_km(1.0, system))
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))
    flying: Any = engine
    x0 = np.concatenate([leave, start])
    free: dict[str, Any] = {}
    constants: list[float] = []
    if isinstance(arrival, CircularOrbit):
        terminal = list(arrival.conditions(model, system))
    else:
        tables = orbit_tables(model, arrival)
        flying = Extended(model=engine, constants={"Arrival point": seed.arrival})
        point = flying.index("Arrival point")
        low, high = np.full(flying.state_dim, np.nan), np.full(flying.state_dim, np.nan)
        low[point] = seed.arrival - 0.5 * arrival.period
        high[point] = seed.arrival + 0.5 * arrival.period
        free = {"start_lower": low, "start_upper": high}
        x0 = flying.start(x0)
        constants = [seed.arrival]
        names = ("x", "y", "z", "vx", "vy", "vz")
        terminal = [
            _on_orbit(
                f"On the second orbit, {name}", tables[i], i, to_km if i < 3 else to_ms, point
            )
            for i, name in enumerate(names)
        ]
    path = []
    if floor_km is not None:
        path.append(
            outside_sphere(
                "Closest approach",
                [1.0 - model.mu, 0.0, 0.0],
                floor_km / system.LU_km,
                scales=system,
            )
        )
    half = 0.5 * departure.period
    problem = Problem(
        model=flying,
        x0=x0,
        cost=Cost.DELTA_V,
        control_lower=np.full(3, -reach),
        control_upper=np.full(3, reach),
        control_norm_max=None if thrust_n is None else reach,
        departure_window=(-half, half),
        tf_bounds=flight_bounds
        or ((1.0 - flight_slack) * seed.flight_time, (1.0 + flight_slack) * seed.flight_time),
        terminal=tuple(terminal),
        path=tuple(path),
        scales=system,
        **free,
    )
    grid = np.linspace(0.0, seed.flight_time, points)
    flown = propagate(model, seed.start, (0.0, seed.flight_time), t_eval=grid)
    tail = [np.full(grid.size, value) for value in (*start, *constants)]
    x = np.column_stack([flown.x, *tail])
    x[0, 3:6] = leave[3:]
    impulses = np.zeros((grid.size, 3))
    impulses[0], impulses[-1] = seed.burns
    return problem, Guess(grid, x, np.zeros((grid.size, 3)), 0.0, impulses)


def refine_two_burn(
    model: CR3BP,
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit | CircularOrbit,
    seed: TwoBurn,
    *,
    mesh: int = 30,
    method: str = "radau",
    max_burn: float = 2.0,
    system: System = EARTH_MOON,
    floor_km: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    start: Solution | None = None,
    burn_arcs: int = 4,
    **engine: Any,
) -> Solution:
    """Turn a two-burn coast into a local optimum over where to leave and arrive.

    Least delta-v for the seed's flight time, with instant burns or with an
    engine. The departure point may slide half a period either way along the
    first orbit and the arrival point half a period either way along the
    second.

    Parameters
    ----------
    model : CR3BP
        The dynamics.
    departure : PeriodicOrbit
        The orbit to leave.
    arrival : PeriodicOrbit or CircularOrbit
        The orbit to reach.
    seed : TwoBurn
        The coast to start from.
    mesh : int
        Starting mesh intervals of a collocation method.
    method : str
        A collocation transcription, or ``"shooting"`` for multiple shooting
        (:func:`orbitect.optimize.solve_shooting`), which is the one to use
        for a long coast, a close pass of the Moon, or an engine: it flies
        every arc with the propagator and may burn at any node.
    max_burn : float
        Largest size of any one burn, nondimensional velocity.
    system : System
        Units for the results.
    floor_km : float, optional
        Keep the flight at least this far from the smaller body's center.
    max_seconds : float, optional
        Wall-clock limit on the solve.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` as a shooting
        solve goes.
    start : Solution, optional
        An earlier answer for the same seed to start from in place of the
        seed's coast, such as the instant-burn optimum when an engine is
        given: each of its burns is spread over the arcs the engine needs.
    burn_arcs : int
        With an engine: arcs of held thrust for each burn of the starting
        point.
    **engine
        ``thrust_n``, ``mass_kg``, ``isp_s``, ``flight_slack`` and ``flight_bounds`` of
        :func:`transfer_problem`, for an engine in place of instant burns;
        with shooting only.

    Returns
    -------
    Solution
        On a periodic orbit its model carries the arrival point as a constant,
        ``"Arrival point"``, in time along the second orbit.
    """
    shooting = method == "shooting"
    if engine.get("thrust_n") is not None and not shooting:
        raise ValueError("an engine in place of instant burns is refined by shooting only")
    problem, guess = transfer_problem(
        model,
        departure,
        arrival,
        seed,
        max_burn=max_burn,
        system=system,
        floor_km=floor_km,
        points=max(81, 40 * math.ceil(seed.flight_time)) if shooting else 81,
        **engine,
    )
    if start is not None:
        x = start.x
        if x.shape[1] == problem.model.state_dim - 1:
            # The earlier answer carried no mass: it starts full.
            x = np.insert(x, 6, 1.0, axis=1)
        guess = Guess(
            start.t, x, np.zeros((start.t.size, 3)), start.departure_phase, start.impulses
        )
    if shooting:
        # A thrust is held over an arc, so a long burn that must turn needs several.
        arcs = 1 if engine.get("thrust_n") is None else burn_arcs
        watch = Watch(max_seconds, progress)
        mesh_fractions = shooting_mesh(problem, guess, burn_arcs=arcs)
        shot = solve_shooting(
            problem, guess, mesh_fractions, max_seconds=watch.remaining, progress=progress
        )
        if not shot.success and shot.status.startswith("feasible") and not watch.expired:
            # Close to settled: one more solve from where it stopped usually
            # balances what was left of the cost's gradient.
            shot = solve_shooting(
                problem,
                shot.as_guess(),
                mesh_fractions,
                max_seconds=watch.remaining,
                progress=progress,
            )
        return shot
    return solve(problem, guess, mesh=mesh, method=method, starts=1, max_seconds=max_seconds)


@dataclass(frozen=True)
class TransferOption:
    """One way from the first orbit to the second.

    Attributes
    ----------
    kind : str
        ``"direct"`` for a transfer found from a two-burn coast,
        ``"low-energy"`` for one that rides the orbits' manifolds, or
        ``"low-energy: not searched"`` where an orbit is stable and has no
        manifold to ride: a row with no delta-v that says why.
    name : str
        Plain-language label.
    delta_v_ms : float
        Total delta-v, in m/s.
    flight_days : float
        Flight time, in days.
    burns : int
        Number of burns.
    propellant_kg : float or None
        Propellant by the rocket equation for the vehicle given.
    flyable, optimal : bool or None
        Verdicts of the feasibility and the Pontryagin reports; for a
        low-energy route, ``flyable`` says the two legs meet at the section
        within the gap and the burn reported, and ``optimal`` is None.
    seed_delta_v_ms : float or None
        For a direct route, the delta-v of the scan's coast before refinement.
    note : str
        What to know about this option.
    solution : Solution or None
        The refined solution of a direct route.
    connection : Connection or None
        The manifold connection of a low-energy route.
    """

    kind: str
    name: str
    delta_v_ms: float
    flight_days: float
    burns: int
    propellant_kg: float | None = None
    flyable: bool | None = None
    optimal: bool | None = None
    seed_delta_v_ms: float | None = None
    note: str = ""
    solution: Solution | None = field(default=None, repr=False, compare=False)
    connection: Connection | None = field(default=None, repr=False, compare=False)

    def row(self) -> dict[str, Any]:
        """Return the option as a plain dictionary; keys end in their unit."""
        return {
            "kind": self.kind,
            "name": self.name,
            "delta_v_ms": self.delta_v_ms,
            "flight_days": self.flight_days,
            "burns": self.burns,
            "propellant_kg": self.propellant_kg,
            "flyable": self.flyable,
            "optimal": self.optimal,
            "seed_delta_v_ms": self.seed_delta_v_ms,
            "note": self.note,
        }


@dataclass(frozen=True)
class OrbitTransferTrade:
    """Every transfer found between two orbits, ordered by flight time.

    Attributes
    ----------
    options : tuple of TransferOption
        The options, fastest first.
    scan : TwoBurnScan or None
        The map of two-burn coasts the direct routes came from.
    complete : bool
        False if a time limit left part of the search undone.
    notes : tuple of str
        What the search left out and why, in plain words.
    """

    options: tuple[TransferOption, ...]
    scan: TwoBurnScan | None = field(default=None, repr=False)
    complete: bool = True
    notes: tuple[str, ...] = ()

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per option; see :meth:`TransferOption.row`."""
        return [option.row() for option in self.options]

    def of_kind(self, kind: str) -> tuple[TransferOption, ...]:
        """Return the options of one kind, ``"direct"`` or ``"low-energy"``."""
        return tuple(option for option in self.options if option.kind == kind)

    def cheapest(self, kind: str | None = None) -> TransferOption:
        """Return the option that spends the least delta-v, of one kind or of all."""
        found = tuple(option for option in self.options if math.isfinite(option.delta_v_ms))
        pool = found if kind is None else tuple(o for o in found if o.kind == kind)
        if not pool:
            raise ValueError(f"no {kind or ''} option was found".replace("  ", " "))
        return min(pool, key=lambda option: option.delta_v_ms)

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the trade.

        Returns
        -------
        dict
            ``complete``, ``options``, and for each kind found
            ``<kind>_delta_v_ms``, ``<kind>_flight_days`` and, with a vehicle,
            ``<kind>_propellant_kg`` of its cheapest option (kinds are
            ``direct`` and ``low_energy``); then ``all_checks_passed`` (None
            if nothing was checked) and ``notes``, what the search left out
            and why.
        """
        summary: dict[str, Any] = {"complete": self.complete, "options": len(self.options)}
        for kind in ("direct", "low-energy"):
            if not self.of_kind(kind):
                continue
            best = self.cheapest(kind)
            key = kind.replace("-", "_")
            summary[f"{key}_delta_v_ms"] = best.delta_v_ms
            summary[f"{key}_flight_days"] = best.flight_days
            if best.propellant_kg is not None:
                summary[f"{key}_propellant_kg"] = best.propellant_kg
        verdicts = [
            verdict
            for option in self.options
            for verdict in (option.flyable, option.optimal)
            if verdict is not None
        ]
        summary["all_checks_passed"] = all(verdicts) if verdicts else None
        summary["notes"] = list(self.notes)
        return summary


def design_transfer(
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit | CircularOrbit,
    *,
    flight_days: tuple[float, ...] = (3.0, 6.0, 10.0),
    system: System = EARTH_MOON,
    points: int = 12,
    refine: bool = True,
    section: Section | None = None,
    manifold_days: float = 30.0,
    mass_kg: float | None = None,
    isp_s: float = 320.0,
    method: str = "radau",
    thrust_n: float | None = None,
    floor_km: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> OrbitTransferTrade:
    """Find transfers between two periodic orbits and lay them out against flight time.

    Parameters
    ----------
    departure : PeriodicOrbit
        The orbit to leave, in the system's CR3BP.
    arrival : PeriodicOrbit or CircularOrbit
        The orbit to reach: another periodic orbit, or a circular orbit about
        the smaller body, such as a low lunar orbit. For a circular orbit the
        routes are two-burn descents, one from each of ``points`` places on the
        first orbit, each optimized by shooting; their flight times are what
        the dynamics give, and ``flight_days`` is not used.
    flight_days : tuple of float
        Flight times of the direct routes, in days: one option for each.
    system : System
        The three-body system.
    points : int
        Points tried on each orbit by the two-burn scan.
    refine : bool
        Refine each flight time's best coast into a local optimum over where to
        leave and where to arrive, and check it. Without this the options are
        the scan's coasts as found.
    section : Section, optional
        Look for low-energy routes along the orbits' manifolds, compared on
        this Poincaré section. Without one, none are sought.
    manifold_days : float
        Longest flight of either manifold leg to the section, in days.
    mass_kg : float, optional
        Vehicle mass at the start. With it every option gets its propellant.
    isp_s : float
        Specific impulse of the engine that makes the burns.
    method : str
        How each direct route is refined: a collocation transcription, checked
        by both reports, or ``"shooting"`` for multiple shooting, which is
        quicker on flights of a week and more, handles a close pass of the
        Moon and is what an engine needs. A shooting answer is flown and
        checked, but has no costates for the Pontryagin report.
    thrust_n : float, optional
        Thrust of one engine, in N. With it, ``mass_kg`` and
        ``method="shooting"``, every refined direct route is solved again
        with that engine and the vehicle's mass in the dynamics, starting from
        the instant-burn answer, and set beside it.
    floor_km : float, optional
        Keep every direct route at least this far from the smaller body's center.
    max_seconds : float, optional
        Wall-clock limit on the whole search; what was not reached is left out
        and ``complete`` is False.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` as the search
        goes: scan cells, then one per option.

    Returns
    -------
    OrbitTransferTrade
    """
    if thrust_n is not None and (mass_kg is None or method != "shooting"):
        raise ValueError('an engine needs the vehicle\'s mass_kg and method="shooting"')
    model = CR3BP(system.mu)
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))
    watch = Watch(max_seconds, progress)
    complete = True

    def with_engine(seed: TwoBurn, instant: Solution, name: str) -> TransferOption | None:
        """Solve a refined route again with the engine and the vehicle's mass."""
        if thrust_n is None or mass_kg is None or watch.expired:
            return None
        label = f"{name}, {thrust_n:g} N engine"
        try:
            flown = refine_two_burn(
                model,
                departure,
                arrival,
                seed,
                method="shooting",
                system=system,
                floor_km=floor_km,
                max_seconds=watch.remaining,
                start=instant,
                thrust_n=thrust_n,
                mass_kg=mass_kg,
                isp_s=isp_s,
            )
        except (SolverError, PropagationError, ValueError) as error:
            return TransferOption(
                "direct", label, math.nan, math.nan, 0, note=f"The engine's solve failed: {error}"
            )
        spent = flown.propellant_fraction
        if not flown.success or spent is None:
            return TransferOption(
                "direct",
                label,
                math.nan,
                math.nan,
                0,
                note=f"The engine's solve stopped with {flown.status}",
            )
        # What the rocket equation makes of the propellant: comparable with
        # the instant burns' delta-v, and above it by the engine's losses.
        equivalent = -exhaust_velocity(isp_s) * math.log(1.0 - spent)
        firing = np.linalg.norm(flown.u[:-1], axis=1) > 0.0
        stretches = int(np.count_nonzero(np.diff(np.concatenate([[False], firing])) > 0))
        return TransferOption(
            "direct",
            label,
            equivalent,
            flown.duration_days,
            stretches,
            float(spent * mass_kg),
            feasibility_report(flown).passed,
            None,
            instant.delta_v_ms,
            note=(
                "With the engine and the vehicle's mass in the dynamics, from the "
                "instant-burn answer; the delta-v is what the rocket equation makes "
                "of the propellant"
            ),
            solution=flown,
        )

    def propellant(delta_v_ms: float) -> float | None:
        if mass_kg is None:
            return None
        return float(propellant_mass(delta_v_ms, mass_kg, exhaust_velocity(isp_s)))

    options: list[TransferOption] = []
    if isinstance(arrival, CircularOrbit):
        seeds = descent_seeds(model, departure, arrival, points=points, system=system)
        for index, descent in enumerate(seeds):
            if watch.expired:
                complete = False
                break
            if refine and method == "shooting":
                shot = refine_two_burn(
                    model,
                    departure,
                    arrival,
                    descent,
                    method="shooting",
                    system=system,
                    max_seconds=watch.remaining,
                )
                if shot.success:
                    name = f"Descent, {shot.duration_days:.1f} days"
                    options.append(
                        TransferOption(
                            "direct",
                            name,
                            shot.delta_v_ms,
                            shot.duration_days,
                            len(shot.burns()),
                            propellant(shot.delta_v_ms),
                            feasibility_report(shot).passed,
                            None,
                            descent.delta_v * to_ms,
                            note="Optimized by multiple shooting over where to leave and arrive",
                            solution=shot,
                        )
                    )
                    engine_row = with_engine(descent, shot, name)
                    if engine_row is not None:
                        options.append(engine_row)
                    watch.tell(index + 1, len(seeds), name)
                    continue
            best = (
                optimize_descent(model, departure, arrival, descent, system=system)
                if refine
                else descent
            )
            delta_v_ms, days = (
                best.delta_v * to_ms,
                float(units.time_to_days(best.flight_time, system)),
            )
            # Flown again at tight tolerance: the pass must be at the target radius.
            flown = propagate(model, best.start, (0.0, best.flight_time), rtol=1e-12, atol=1e-13)
            body = np.array([1.0 - model.mu, 0.0, 0.0])
            reached = float(np.linalg.norm(flown.x[-1, :3] - body)) * system.LU_km
            options.append(
                TransferOption(
                    "direct",
                    f"Descent, {days:.1f} days",
                    delta_v_ms,
                    days,
                    2,
                    propellant(delta_v_ms),
                    flyable=abs(reached - arrival.radius_km) < 1.0,
                    seed_delta_v_ms=descent.delta_v * to_ms,
                    note=(
                        "Two burns, optimized by shooting over where to leave and how to burn"
                        if refine
                        else "Two burns, the first along the velocity"
                    ),
                )
            )
            watch.tell(index + 1, len(seeds), options[-1].name)
        # Several places can lead to one and the same optimum: keep it once.
        unique: list[TransferOption] = []
        for option in sorted(
            options, key=lambda option: (math.isnan(option.flight_days), option.flight_days)
        ):
            same = any(
                abs(option.delta_v_ms - other.delta_v_ms) < 0.05
                and abs(option.flight_days - other.flight_days) < 0.01
                for other in unique
            )
            if not same:
                unique.append(option)
        return OrbitTransferTrade(tuple(unique), None, complete)
    flights = np.array([float(units.days_to_nd(days, system)) for days in flight_days])
    scan = scan_two_burn(
        model,
        departure,
        arrival,
        flights,
        points=points,
        floor_km=floor_km,
        system=system,
        max_seconds=watch.remaining,
        progress=progress,
    )
    complete = complete and scan.complete
    for index, days in enumerate(flight_days):
        seed = scan.best(index)
        if seed is None:
            continue
        seed_ms = seed.delta_v * to_ms
        name = f"Direct, {days:g} days"
        if not refine or watch.expired:
            complete = complete and (not refine)
            options.append(
                TransferOption(
                    "direct",
                    name,
                    seed_ms,
                    days,
                    2,
                    propellant(seed_ms),
                    seed_delta_v_ms=seed_ms,
                    note="The scan's coast, not refined",
                )
            )
            continue
        solution: Solution | None = None
        try:
            solution = refine_two_burn(
                model,
                departure,
                arrival,
                seed,
                method=method,
                system=system,
                floor_km=floor_km,
                max_seconds=watch.remaining,
            )
            failure = "" if solution.success else f"the solver stopped with {solution.status}"
        except (SolverError, PropagationError) as error:
            failure = str(error)
        if solution is None or not solution.success:
            options.append(
                TransferOption(
                    "direct",
                    name,
                    seed_ms,
                    days,
                    2,
                    propellant(seed_ms),
                    seed_delta_v_ms=seed_ms,
                    note=f"The scan's coast; refinement failed: {failure}",
                )
            )
            continue
        delta_v_ms = solution.delta_v_ms
        options.append(
            TransferOption(
                "direct",
                name,
                delta_v_ms,
                solution.duration_days,
                len(solution.burns()),
                propellant(delta_v_ms),
                feasibility_report(solution).passed,
                None if method == "shooting" else pontryagin_report(solution).passed,
                seed_ms,
                note=(
                    "A local optimum of the shooting problem; it has no costates "
                    "for the Pontryagin report"
                    if method == "shooting"
                    else ""
                ),
                solution=solution,
            )
        )
        engine_row = with_engine(seed, solution, name)
        if engine_row is not None:
            options.append(engine_row)
        watch.tell(index + 1, len(flight_days), name)

    notes: list[str] = []
    stable = [orbit for orbit in (departure, arrival) if not _has_manifolds(model, orbit)]
    if section is not None and stable:
        names = " and ".join(orbit.name for orbit in stable)
        why = (
            f"not searched: {names} {'is' if len(stable) == 1 else 'are'} stable, "
            "with no manifold to leave or arrive along"
        )
        notes.append(f"Low-energy routes {why}.")
        options.append(
            TransferOption(
                "low-energy: not searched",
                "Along the manifolds",
                math.nan,
                math.nan,
                0,
                note=why[0].upper() + why[1:],
            )
        )
    elif section is not None and not watch.expired:
        found = find_connections(
            model,
            departure,
            arrival,
            section,
            duration=float(units.days_to_nd(manifold_days, system)),
        )
        for number, link in enumerate(sorted(found, key=lambda c: c.delta_v_ms), start=1):
            free = link.is_free()
            options.append(
                TransferOption(
                    "low-energy",
                    f"Along the manifolds, crossing {number}",
                    link.delta_v_ms,
                    link.flight_days,
                    0 if free else 1,
                    propellant(link.delta_v_ms),
                    flyable=bool(link.position_gap_km < 1.0),
                    note=(
                        "Free: the two manifolds meet"
                        if free
                        else f"A burn where the manifolds pass {link.position_gap_km:.3g} km apart"
                    ),
                    connection=link,
                )
            )
    elif section is not None:
        complete = False
    # Rows with no flight time, such as a search not made, go last.
    options.sort(key=lambda option: (math.isnan(option.flight_days), option.flight_days))
    return OrbitTransferTrade(tuple(options), scan, complete, tuple(notes))


def _has_manifolds(model: Any, orbit: PeriodicOrbit) -> bool:
    """Return True if the orbit has a single growing direction to leave or arrive along."""
    stability = floquet(
        model, np.asarray(orbit.x0, dtype=float), orbit.period, system=orbit.system
    )
    dominant = stability.dominant
    return dominant.unstable is not None and dominant.stable is not None
