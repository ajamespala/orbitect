r"""Problems in a dated model: carrying a rotating-frame problem into the ephemeris.

**The idea.** A problem posed in the CR3BP lives in the rotating frame, where
the Earth and the Moon stand still. In a dated model (:class:`EphemerisModel`)
the states are inertial and measured from a central body, and the other bodies
move along their tracks. Three things carry over, each with care:

*The dynamics.* The vehicle is the same (the same thrust limits and the same
engine) wrapped around the dated model instead of the CR3BP. Its thrust is a
vector along the dated model's inertial axes.

*The constraints.* A keepout sphere around the Moon is a fixed point in the
rotating frame and a moving one here, so it depends on time. A problem's
constraints are functions of the state, so the time is carried as a state, a
clock (:class:`~orbitect.models.extended.Extended` with ``clock=True``), and a
constraint reads it:

.. math::

    g(x) = |r - r_b(x_{clock})|^2 - R^2 \ge 0,

with :math:`r_b` the body's track, which evaluates on symbols. Since the
rotating-frame constraints cannot be rewritten automatically, the dated ones are
built here and handed over: :func:`outside_body` for keepouts and surfaces,
:func:`beyond_barycenter` for an end far from the Earth and the Moon.

*The start and the guess.* The start and every node of the CR3BP answer go
through :func:`~orbitect.orbits.transition.carry_into`: the rotating frame of
the real bodies at each node's date, and the pulsating clock. Each node's thrust
is turned onto the inertial axes and scaled by the frame's units. The CR3BP
answer is the seed; solves in the dated model are not started cold.

**Pitfalls.** The dated model covers only the span it was built for: build it
for the whole flight and its margin. Thrust limits per axis apply along the
dated model's inertial axes, not the rotating ones, so a per-axis vehicle is a
different vehicle here; prefer one engine and a limit on its size. A flight
time in the CR3BP is a lunar angle; in the dated model it is a time, and the
limits are carried with the clock's mapping.

Reference: Parker and Anderson, *Low-Energy Lunar Trajectory Design* (JPL
Deep Space Communications and Navigation Series, 2014), chapter 2, on moving
designs from the CR3BP into an ephemeris model.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.extended import Extended
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.problem import Constraint, Problem

__all__ = [
    "DepartureSweep",
    "SweepPoint",
    "beyond_barycenter",
    "carry_problem",
    "departure_sweep",
    "outside_body",
    "to_rotating_guess",
]


def _at(track: Any, t: Any) -> tuple[Any, Any, Any]:
    """Return a track's position at a time: a number, a symbol, or an array of times."""
    if track is None:
        if isinstance(t, np.ndarray) and t.ndim > 0:
            return (np.zeros(t.shape), np.zeros(t.shape), np.zeros(t.shape))
        return (0.0, 0.0, 0.0)
    if isinstance(t, np.ndarray) and t.ndim > 0:
        points = np.array([track.position(float(v)) for v in t.ravel()], dtype=float)
        return tuple(points[:, k].reshape(t.shape) for k in range(3))  # type: ignore[return-value]
    return track.position(t)  # type: ignore[no-any-return]


def outside_body(
    model: Any,
    body: str,
    radius_km: float,
    *,
    name: str | None = None,
    tolerance: float = 1e-6,
) -> Constraint:
    """Keep the vehicle at least ``radius_km`` from a body of a dated model.

    For a problem whose model is an ``Extended`` model with a clock, its last
    state: the constraint reads the time there.

    Parameters
    ----------
    model : EphemerisModel
        The dated model the body belongs to.
    body : str
        The body's name, such as ``"MOON"``.
    radius_km : float
        The smallest distance allowed, in km: a keepout sphere or a surface.
    name : str, optional
        Label for reports. Defaults to "<body> keepout".
    tolerance : float
        Allowed violation, nondimensional (reported in km, as the
        rotating-frame spheres are), when the flown flight is checked.

    Returns
    -------
    Constraint
    """
    radius = float(units.length_to_nd(radius_km, model.system))
    track = model.body(body).track

    def function(x: Sequence[Any]) -> Any:
        where = _at(track, x[-1])
        d = [x[k] - where[k] for k in range(3)]
        return d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - radius * radius

    def clearance(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # As the rotating-frame spheres report it: distance beyond the surface, km.
        where = np.stack(_at(track, x[..., -1]), axis=-1)
        gap = np.linalg.norm(x[..., :3] - where, axis=-1) - radius
        return np.asarray(gap * model.system.LU_km)

    return Constraint(
        name or f"{body.title()} keepout",
        function,
        margin_function=clearance,
        margin_unit="km",
        tolerance=tolerance * model.system.LU_km,
    )


def beyond_barycenter(
    model: Any,
    radius_km: float,
    *,
    primary: str = "EARTH",
    secondary: str = "MOON",
    name: str = "Distance from the Earth-Moon barycenter",
    tolerance: float = 1e-6,
) -> Constraint:
    """Require the vehicle to be at least ``radius_km`` from two bodies' barycenter.

    The dated form of the escape's end condition. The barycenter moves with the
    bodies' tracks and is read at the clock's time, the last state.

    Parameters
    ----------
    model : EphemerisModel
        The dated model.
    radius_km : float
        The smallest final distance, in km.
    primary, secondary : str
        The two bodies.
    name : str
        Label for reports.
    tolerance : float
        Allowed violation, nondimensional.

    Returns
    -------
    Constraint
    """
    radius = float(units.length_to_nd(radius_km, model.system))
    first, second = model.body(primary), model.body(secondary)
    share = second.gm / (first.gm + second.gm)

    def function(x: Sequence[Any]) -> Any:
        a, b = _at(first.track, x[-1]), _at(second.track, x[-1])
        center = [a[k] + share * (b[k] - a[k]) for k in range(3)]
        d = [x[k] - center[k] for k in range(3)]
        return d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - radius * radius

    def clearance(x: NDArray[np.float64]) -> NDArray[np.float64]:
        a = np.stack(_at(first.track, x[..., -1]), axis=-1)
        b = np.stack(_at(second.track, x[..., -1]), axis=-1)
        gap = np.linalg.norm(x[..., :3] - (a + share * (b - a)), axis=-1) - radius
        return np.asarray(gap * model.system.LU_km)

    return Constraint(
        name,
        function,
        margin_function=clearance,
        margin_unit="km",
        tolerance=tolerance * model.system.LU_km,
    )


def _ballistic_swap(controlled: Any, ballistic: Any) -> Any:
    """Wrap the same vehicle around another ballistic model."""
    if not hasattr(controlled, "model"):
        raise ValueError("the problem's model must be a vehicle around a ballistic model")
    if isinstance(controlled, Extended):
        raise ValueError(
            "carry the plain problem: its model is wrapped in a clock here, "
            "and constants or totals are not carried yet"
        )
    return dataclasses.replace(controlled, model=ballistic)


def carry_problem(
    problem: Problem,
    model: Any,
    seed: Solution | Guess,
    *,
    path: Sequence[Constraint] = (),
    terminal: Sequence[Constraint] = (),
    units_convention: str = "pulsating",
    primary: str = "EARTH",
    secondary: str = "MOON",
) -> tuple[Problem, Guess]:
    """Carry a rotating-frame problem and its answer into a dated model.

    Parameters
    ----------
    problem : Problem
        A problem whose model is a vehicle (such as ``AccelerationControl`` or
        ``ThrustWithMass``) around the CR3BP, in the rotating frame.
    model : EphemerisModel
        The dated model, built for the whole flight and its margin.
    seed : Solution or Guess
        The problem's answer in the CR3BP: the starting point of every solve
        in the dated model.
    path, terminal : sequence of Constraint
        The dated model's own constraints, built with :func:`outside_body` and
        :func:`beyond_barycenter` or written on the state and the clock (the
        last state). The rotating-frame ones are not carried.
    units_convention : {"pulsating", "fixed"}
        How the rotating frame is scaled at each date; see
        :func:`~orbitect.orbits.transition.carry_into`.
    primary, secondary : str
        The bodies whose rotating frame the problem is in.

    Returns
    -------
    problem : Problem
        The same vehicle, start, cost, limits and flight-time window, in the
        dated model with a clock as its last state. Its start is fixed,
        departure date included.
    guess : Guess
        The seed carried node by node.
    """
    from orbitect.orbits.transition import carry_into

    if problem.departure_window is not None:
        raise ValueError("a free departure point is not carried yet: fix the start first")
    if problem.xf is not None:
        raise ValueError(
            "a fixed final state is a rotating-frame condition: pass its dated form in terminal"
        )
    guess = seed.as_guess() if isinstance(seed, Solution) else seed
    vehicle = Extended(model=_ballistic_swap(problem.model, model), clock=True)
    n_inner = problem.model.state_dim
    times, states = carry_into(
        model,
        np.asarray(guess.t, dtype=float),
        np.asarray(guess.x, dtype=float)[:, :6],
        units=units_convention,
        primary=primary,
        secondary=secondary,
    )
    # Thrust: rotating-frame components onto the inertial axes, in the
    # dated model's units of acceleration.
    unit = model.system.LU_km / model.system.TU_s**2
    u = np.asarray(guess.u, dtype=float)
    carried_u = np.zeros_like(u)
    for k, t in enumerate(times):
        frame = model.synodic_frame(float(t), primary, secondary)
        length, _, time = frame._scales(units_convention)
        carried_u[k] = frame.rotation @ u[k] * (length / time**2) / unit
    x = np.column_stack(
        [states, np.asarray(guess.x, dtype=float)[:, 6:n_inner], np.asarray(times, dtype=float)]
    )
    start = x[0].copy()
    # The flight-time window maps through the clock as the seed's span does.
    stretch = float((times[-1] - times[0]) / (guess.t[-1] - guess.t[0]))
    low, high = problem.tf_bounds
    tf_bounds = (low * stretch, high * stretch if math.isfinite(high) else high)
    carried = problem.replace(
        model=vehicle,
        x0=start,
        path=tuple(path),
        terminal=tuple(terminal),
        tf_bounds=tf_bounds,
        scales=model.system,
    )
    return carried, Guess(np.asarray(times, dtype=float) - times[0], x, carried_u)


def to_rotating_guess(
    solution: Solution | Guess,
    model: Any,
    *,
    units_convention: str = "pulsating",
    primary: str = "EARTH",
    secondary: str = "MOON",
) -> Guess:
    """Bring a dated answer back to rotating coordinates, as a guess.

    The inverse of the carry in :func:`carry_problem`, node by node: each
    state through the rotating frame at its own date, the thrust turned back
    onto the rotating axes. Times are counted from the start of the flight
    in the dated model's clock, close to the CR3BP's for a flight of weeks.
    Carried to another date it seeds a neighbouring solve.

    Parameters
    ----------
    solution : Solution or Guess
        An answer of a problem made by :func:`carry_problem`, or its guess.
    model : EphemerisModel
        The dated model it was solved in.
    units_convention, primary, secondary
        As for :func:`carry_problem`.

    Returns
    -------
    Guess
        In the rotating frame, with the inner state (position, velocity and
        any mass) and no clock.
    """
    clock = np.asarray(solution.x[:, -1], dtype=float)
    inner = np.asarray(solution.x[:, :-1], dtype=float)
    unit = model.system.LU_km / model.system.TU_s**2
    states = np.empty_like(inner)
    thrust = np.empty_like(np.asarray(solution.u, dtype=float))
    for k, t in enumerate(clock):
        states[k, :6] = model.to_rotating(
            inner[k, :6], float(t), units=units_convention, primary=primary, secondary=secondary
        )
        states[k, 6:] = inner[k, 6:]
        frame = model.synodic_frame(float(t), primary, secondary)
        length, _, time = frame._scales(units_convention)
        thrust[k] = (
            frame.rotation.T @ np.asarray(solution.u[k], dtype=float) * unit / (length / time**2)
        )
    return Guess(clock - clock[0], states, thrust)


@dataclass(frozen=True)
class SweepPoint:
    """One departure date of a sweep.

    Attributes
    ----------
    date : str
        The departure date, UTC, as given.
    solution : Solution or None
        The answer in the dated model; None if the model could not be built.
    seeded_from : str
        Where the solve that is kept started: ``"neighbour"`` (the date
        before), ``"CR3BP"``, ``"later neighbour"`` for a date filled in
        afterwards from the date after it, with the dates stepped through on
        the way if there were any, or a neighbour's date "with the thrust
        eased" and the levels passed through.
    flown, optimal : bool or None
        The feasibility and Pontryagin reports' verdicts, for a converged answer.
    """

    date: str
    solution: Solution | None
    seeded_from: str
    flown: bool | None = None
    optimal: bool | None = None

    @property
    def converged(self) -> bool:
        """True if the solve converged."""
        return self.solution is not None and bool(self.solution.success)


@dataclass(frozen=True)
class DepartureSweep:
    """The same flight solved in the ephemeris for a range of departure dates.

    Attributes
    ----------
    points : list of SweepPoint
        One per date, in the order given.
    reference_delta_v_ms, reference_flight_days : float
        The CR3BP answer, for comparison.
    complete : bool
        False if a time limit cut the sweep short.
    """

    points: list[SweepPoint] = field(repr=False)
    reference_delta_v_ms: float
    reference_flight_days: float
    complete: bool = True

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per date.

        Returns
        -------
        list of dict
            ``date``, ``converged``, ``delta_v_ms``, ``flight_days``,
            ``change_ms`` (against the CR3BP answer), ``flown``, ``optimal``
            and ``seeded_from``; NaN for an answer not found.
        """
        rows = []
        for point in self.points:
            ok = point.converged and point.solution is not None
            dv = float(point.solution.delta_v_ms) if ok else math.nan  # type: ignore[union-attr]
            days = float(point.solution.duration_days) if ok else math.nan  # type: ignore[union-attr]
            rows.append(
                {
                    "date": point.date,
                    "converged": point.converged,
                    "delta_v_ms": dv,
                    "flight_days": days,
                    "change_ms": dv - self.reference_delta_v_ms,
                    "flown": point.flown,
                    "optimal": point.optimal,
                    "seeded_from": point.seeded_from,
                }
            )
        return rows

    def summary(self) -> dict[str, Any]:
        """Headline numbers.

        Returns
        -------
        dict
            ``dates``, ``converged``, ``cheapest_date``, ``cheapest_delta_v_ms``,
            ``dearest_delta_v_ms``, ``spread_ms`` (dearest minus cheapest),
            ``reference_delta_v_ms``, ``complete`` and ``check`` ("pass" if
            every date converged and passed both reports).
        """
        good = [row for row in self.rows() if row["converged"]]
        cheapest = min(good, key=lambda row: row["delta_v_ms"]) if good else None
        dearest = max(good, key=lambda row: row["delta_v_ms"]) if good else None
        passed = all(row["converged"] and row["flown"] and row["optimal"] for row in self.rows())
        return {
            "dates": len(self.points),
            "converged": len(good),
            "cheapest_date": cheapest["date"] if cheapest else None,
            "cheapest_delta_v_ms": cheapest["delta_v_ms"] if cheapest else math.nan,
            "dearest_delta_v_ms": dearest["delta_v_ms"] if dearest else math.nan,
            "spread_ms": (dearest["delta_v_ms"] - cheapest["delta_v_ms"])
            if cheapest and dearest
            else math.nan,
            "reference_delta_v_ms": self.reference_delta_v_ms,
            "complete": self.complete,
            "check": "pass" if passed and self.complete and self.points else "fail",
        }


def _days_before(date: str, days: int) -> str | None:
    """Return the ISO date a number of days before another, or None for a label."""
    try:
        return (datetime.date.fromisoformat(date) - datetime.timedelta(days=days)).isoformat()
    except ValueError:
        return None


def _days_between(early: str, late: str) -> int | None:
    try:
        return (datetime.date.fromisoformat(late) - datetime.date.fromisoformat(early)).days
    except ValueError:
        return None


def _walk_back(
    target: str,
    later: str,
    attempt: Callable[[str, str], bool],
    max_solves: int,
) -> tuple[bool, list[str]]:
    """Reach a date from a later one that converged, in steps that shrink where one fails.

    ``attempt(date, start)`` solves ``date`` from the answer at ``start`` and
    says whether it converged. The first step goes all the way. A step that
    fails is halved, down to one day; a step that works is repeated from
    where it landed.

    Returns
    -------
    reached : bool
        Whether the target converged.
    by_way_of : list of str
        The dates stepped through on the way, later first.
    """
    gap = _days_between(target, later)
    by_way_of: list[str] = []
    if gap is None or gap <= 0:
        # Labels, not dates: only the one step can be tried.
        return (attempt(target, later) if max_solves > 0 else False), by_way_of
    step, here, left, solves = gap, later, gap, 0
    while solves < max_solves:
        step = min(step, left)
        date = _days_before(here, step)
        assert date is not None
        solves += 1
        if attempt(date, here):
            left -= step
            if left == 0:
                return True, by_way_of
            by_way_of.append(date)
            here = date
        elif step == 1:
            break
        else:
            step = max(step // 2, 1)
    return False, by_way_of


def departure_sweep(
    problem: Problem,
    seed: Solution,
    dates: Sequence[str],
    build: Callable[[str], tuple[Any, Sequence[Constraint], Sequence[Constraint]]],
    *,
    units_convention: str = "pulsating",
    solve_seconds: float = 900.0,
    fill: int = 6,
    ease: Sequence[float] = (),
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> DepartureSweep:
    """Solve a rotating-frame problem in the ephemeris for each of several departure dates.

    Each date is carried and solved as :func:`carry_problem` does. The first
    starts from the CR3BP answer; each next one from its neighbour's answer,
    brought back to rotating coordinates (:func:`to_rotating_guess`) and
    carried to the new date. If that solve fails, the CR3BP answer is tried.

    A date that neither start reaches is then tried again from the other
    side: from the next later date that converged, and if that step is too
    long, through dates in between, the step halved wherever it fails, down to
    one day. Where the cost changes quickly with the date, a neighbour four
    days away is too far and one a day away is not.

    Parameters
    ----------
    problem : Problem
        The rotating-frame problem.
    seed : Solution
        Its CR3BP answer.
    dates : sequence of str
        Departure dates, UTC, in order, such as ``"2027-01-01"``.
    build : callable
        ``build(date)`` returns ``(model, path, terminal)``: the dated model
        for that date and its constraints (see :func:`outside_body` and
        :func:`beyond_barycenter`).
    units_convention : str
        As for :func:`carry_problem`.
    solve_seconds : float
        Time limit for each solve.
    fill : int
        Most further solves spent on each date that did not converge, working
        back from the next later date that did. Zero leaves such dates as
        they are. Stepping between dates needs ISO dates; with other labels
        only the one step from the later date is tried.
    ease : sequence of float
        For a date still not reached: thrust levels to pass through, as
        multiples of the problem's own, largest first, such as
        ``(1.4, 1.25, 1.13, 1.03)``. The date is solved with the strongest
        engine from its nearest converged neighbour, then with each weaker
        one from the last that converged, and at last as posed. A date at the
        edge of what the engine can do is reached this way where the steps in
        date are not; one beyond the edge is left not converged. Empty, the
        default, tries none: each level is a solve.
    max_seconds : float, optional
        Time limit for the whole sweep.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each date.

    Returns
    -------
    DepartureSweep
    """
    from orbitect.optimize.refine import solve
    from orbitect.verify.feasibility import feasibility_report
    from orbitect.verify.pontryagin import pontryagin_report

    watch = Watch(max_seconds, progress)
    points: list[SweepPoint] = []
    previous: tuple[Solution, Any] | None = None
    complete = True

    def limit() -> float:
        left = watch.remaining
        return solve_seconds if left is None else min(solve_seconds, left)

    def solve_from(
        date: str, starts: list[tuple[str, Solution | Guess]], posed: Problem = problem
    ) -> tuple[SweepPoint, Any]:
        """Solve one date from each start in turn until one converges, and check it."""
        model, path, terminal = build(date)
        kept: SweepPoint | None = None
        for origin, start in starts:
            dated, guess = carry_problem(
                posed,
                model,
                start,
                path=path,
                terminal=terminal,
                units_convention=units_convention,
            )
            answer = solve(dated, guess, max_seconds=limit())
            kept = SweepPoint(date, answer, origin)
            if answer.success or watch.expired:
                break
        assert kept is not None
        if kept.converged:
            assert kept.solution is not None
            kept = dataclasses.replace(
                kept,
                flown=feasibility_report(kept.solution).passed,
                optimal=pontryagin_report(kept.solution).passed,
            )
        return kept, model

    for k, date in enumerate(dates):
        if watch.expired:
            complete = False
            break
        starts: list[tuple[str, Solution | Guess]] = []
        if previous is not None:
            starts.append(
                ("neighbour", to_rotating_guess(*previous, units_convention=units_convention))
            )
        starts.append(("CR3BP", seed))
        kept, model = solve_from(date, starts)
        if kept.converged:
            assert kept.solution is not None
            previous = (kept.solution, model)
        points.append(kept)
        watch.tell(k + 1, len(dates), f"solved departing {date}")

    # Dates not reached from before are tried from after.
    solved: dict[str, tuple[Solution, Any]] = {}
    for k in range(len(points) - 1, -1, -1):
        point = points[k]
        if point.converged or fill <= 0 or watch.expired:
            continue
        later = next((p for p in points[k + 1 :] if p.converged), None)
        if later is None or later.solution is None:
            continue
        solved[later.date] = (later.solution, build(later.date)[0])
        reached: dict[str, SweepPoint] = {}

        def attempt(
            date: str,
            start: str,
            solved: dict[str, tuple[Solution, Any]] = solved,
            reached: dict[str, SweepPoint] = reached,
        ) -> bool:
            if watch.expired:
                return False
            guess = to_rotating_guess(*solved[start], units_convention=units_convention)
            found, model = solve_from(date, [("later neighbour", guess)])
            if found.converged and found.solution is not None:
                solved[date] = (found.solution, model)
                reached[date] = found
            return found.converged

        done, by_way_of = _walk_back(point.date, later.date, attempt, fill)
        if done:
            origin = "later neighbour"
            if by_way_of:
                origin += ", by way of " + " and ".join(by_way_of)
            points[k] = dataclasses.replace(reached[point.date], seeded_from=origin)
        watch.tell(len(dates), len(dates), f"tried {point.date} again from {later.date}")

    # Dates reached from neither side: a stronger engine first, then back down.
    levels = sorted((float(level) for level in ease if level > 1.0), reverse=True)
    for k, point in enumerate(points):
        if point.converged or not levels or watch.expired:
            continue
        near = sorted(
            (j for j, other in enumerate(points) if other.converged), key=lambda j: abs(j - k)
        )
        if not near:
            continue
        neighbour = points[near[0]]
        assert neighbour.solution is not None
        start: Solution | Guess = to_rotating_guess(
            neighbour.solution, build(neighbour.date)[0], units_convention=units_convention
        )
        passed_through: list[float] = []
        final: SweepPoint | None = None
        for level in (*levels, 1.0):
            if watch.expired:
                break
            eased = problem.replace(
                control_lower=problem.control_lower * level,
                control_upper=problem.control_upper * level,
                control_norm_max=None
                if problem.control_norm_max is None
                else problem.control_norm_max * level,
            )
            found, model = solve_from(point.date, [("eased", start)], eased)
            if not found.converged or found.solution is None:
                continue
            start = to_rotating_guess(found.solution, model, units_convention=units_convention)
            if level == 1.0:
                final = found
            else:
                passed_through.append(level)
        if final is not None:
            origin = f"{neighbour.date}, with the thrust eased from " + ", ".join(
                f"{level:g}" for level in passed_through
            )
            points[k] = dataclasses.replace(final, seeded_from=origin + " times its own")
        watch.tell(len(dates), len(dates), f"tried {point.date} with the thrust eased")
    return DepartureSweep(
        points, float(seed.delta_v_ms), float(seed.duration_days), complete and not watch.expired
    )
