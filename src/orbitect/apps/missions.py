"""Missions in plain terms: pick a start orbit and a destination, get a checked answer.

A :class:`Mission` holds what a person chooses: where the spacecraft starts, where
it should go, and what it is (mass, thrust, engine efficiency). :func:`fly` turns
that into an optimal control problem, solves it and checks the answer:

1. burn-then-coast shooting finds a first trajectory that gets there;
2. collocation with mesh refinement turns it into a local optimum;
3. the feasibility report flies the thrust history through the propagator and
   gives every constraint a pass or fail;
4. the Pontryagin report tests the answer against the conditions for a local
   optimum and prices every limit in the problem.

With ``free_departure`` a further solve, started from the first answer, lets the
trajectory leave from the best point on the orbit instead of its catalog state.

Two destinations are offered, both posed by
:func:`orbitect.verify.benchmarks.escape_problem` from any starting orbit:

``leave_earth_moon``
    End at least 1.5 million km from the Earth-Moon barycenter, in orbit around
    the Sun.
``leave_and_stay_out``
    The same, ending with a Jacobi constant above that of L2, so the spacecraft
    cannot coast back in. Solved in two stages: the plain departure first, then
    the sealed one starting from it.

The vehicle is mass-agnostic: thrust divided by mass is held as a constant limit
on the acceleration along each rotating-frame axis, and the cost is the per-axis
control effort. Propellant comes from the rocket equation afterward, applied to
the delta-v of the solution.

The same module prepares orbit families for a browser. :func:`browse_family`
takes one of the families in :func:`family_infos`, puts its members in order
along the family, and measures each: its path over one period, its stability and
its closest pass of the Moon. The result is a :class:`FamilyRibbon`, a set of
orbits to draw side by side and slide along. The members are the shipped samples
of JPL's catalog or, for the families the engine's atlas can build, computed from
the model alone. A computed family also carries its branch points, the members
at which other families leave it, and any of those families can be asked for in
turn.

For any one orbit, :func:`fly_tubes` flies the trajectories that leave it or
arrive at it without thrust, its invariant manifolds, and finds where on the
orbit a small burn does most.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.bodies import MOON
from orbitect.core.progress import ProgressUpdate, TimeLimitReachedError
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import Model
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import propellant_mass
from orbitect.optimize import (
    TIMED_OUT,
    Guess,
    GuessError,
    Solution,
    burn_coast_guess,
    coast_guess,
    solve,
)
from orbitect.optimize.problem import Problem
from orbitect.orbits.atlas import ATLAS_FAMILIES, compute_family
from orbitect.orbits.bifurcation import Bifurcation, branch_family, find_bifurcations
from orbitect.orbits.catalog import PeriodicOrbit, list_orbits, load_orbit
from orbitect.orbits.continuation import ContinuationError
from orbitect.orbits.family import Family, closest_approach
from orbitect.orbits.jpl import list_families, sample_family
from orbitect.orbits.manifolds import FloquetFrame, Manifold, floquet_frame, manifold
from orbitect.orbits.stability import Floquet, floquet
from orbitect.propagate.propagator import propagate
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import FeasibilityReport, feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

__all__ = [
    "DEFAULT_FAMILY",
    "DEFAULT_MEMBERS",
    "DESTINATIONS",
    "FAMILY_SOURCES",
    "MAX_DAYS_RANGE",
    "MAX_MEMBERS_RANGE",
    "MOON_RADIUS_KM",
    "TUBE_DAYS_RANGE",
    "TUBE_KINDS",
    "TUBE_STARTS_RANGE",
    "BranchPoint",
    "Destination",
    "FamilyInfo",
    "FamilyMember",
    "FamilyRibbon",
    "Mission",
    "MissionError",
    "MissionResult",
    "NoTrajectoryError",
    "Progress",
    "TimeLimitError",
    "Tubes",
    "Vehicle",
    "browse_family",
    "check_tubes",
    "family_infos",
    "fly",
    "fly_tubes",
    "moon_distance_km",
    "orbit_path",
    "start_label",
]

MOON_RADIUS_KM = MOON.radius_km
"""Mean radius of the Moon, in km. The smallest keep-out zone allowed."""

MAX_DAYS_RANGE = (2.0, 365.0)
"""Shortest and longest value accepted for a mission's longest flight, in days."""

# How far past the plain departure the sealed one is first guessed to end, in days.
_SEAL_COAST_DAYS = 6.0

_START_LABELS = {
    "halo_l2_southern": "L2 halo orbit",
    "nrho_9_2_l2_southern": "Gateway orbit (9:2 NRHO)",
    "nrho_4_1_l2_southern": "4:1 NRHO",
    "low_prograde_eastern": "Low lunar orbit",
    "distant_retrograde": "Distant retrograde orbit",
    "butterfly_northern": "Butterfly orbit",
    "lyapunov_l1": "L1 Lyapunov orbit",
    "long_period_l4": "L4 long-period orbit",
    "resonant_3_1": "3:1 resonant Earth orbit",
}


def start_label(name: str) -> str:
    """Short display name of a shipped orbit, for menus."""
    return _START_LABELS.get(name, name.replace("_", " ").capitalize())


def moon_distance_km(orbit: PeriodicOrbit) -> float:
    """Distance from the Moon's center to the orbit's starting state, in km."""
    moon = np.array([orbit.system.x_secondary, 0.0, 0.0])
    return float(units.length_to_km(np.linalg.norm(orbit.x0[:3] - moon), orbit.system))


class MissionError(ValueError):
    """A mission that cannot be posed or flown, with a reason fit to show a user.

    Attributes
    ----------
    code : str
        Short machine-readable reason, for example ``"start_in_keepout"``.
    message : str
        One or two plain sentences.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class NoTrajectoryError(MissionError):
    """The solver found no trajectory for a well-posed mission."""

    def __init__(self, detail: str = "") -> None:
        super().__init__(
            "no_trajectory",
            "No trajectory was found. Try a longer flight, more thrust or a smaller "
            "keep-out zone.",
        )
        self.detail = detail


class TimeLimitError(MissionError):
    """The solve ran past its time limit and was stopped."""

    def __init__(self, limit_s: float, what: str | None = None) -> None:
        message = (
            f"No trajectory was found within {limit_s:.0f} seconds, so the search was stopped."
            if what is None
            else f"{what} was not finished within {limit_s:.0f} seconds, so it was stopped."
        )
        super().__init__("time_limit", message)


@dataclass(frozen=True)
class Destination:
    """Somewhere a mission can end.

    Attributes
    ----------
    id : str
        Identifier used in requests.
    label : str
        Short display name.
    description : str
        One or two plain sentences.
    close_corridor : bool
        Whether the end state must also seal the L2 corridor.
    """

    id: str
    label: str
    description: str
    close_corridor: bool


DESTINATIONS: dict[str, Destination] = {
    d.id: d
    for d in (
        Destination(
            "leave_earth_moon",
            "Leave the Earth-Moon system",
            "Retire the spacecraft into orbit around the Sun, at least 1.5 million km "
            "from the Earth and the Moon.",
            close_corridor=False,
        ),
        Destination(
            "leave_and_stay_out",
            "Leave and stay out",
            "The same departure, with a final burn that seals the way back in, so the "
            "spacecraft cannot drift home. A later final burn is cheaper, so the answer "
            "depends on the longest flight allowed.",
            close_corridor=True,
        ),
    )
}
"""The destinations on offer, keyed by id."""


def _positive(label: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise MissionError("invalid_value", f"{label} must be a positive number.")


@dataclass(frozen=True)
class Vehicle:
    """The spacecraft, as far as a mass-agnostic solve needs to know it.

    Parameters
    ----------
    mass_kg : float
        Mass at the start, in kg.
    thrust_n : float
        Thrust available along each axis, in N.
    exhaust_velocity_ms : float
        Exhaust velocity (specific impulse times standard gravity), in m/s. Used
        only to convert delta-v to propellant.
    """

    mass_kg: float = 1000.0
    thrust_n: float = 1.0
    exhaust_velocity_ms: float = 3000.0

    def __post_init__(self) -> None:
        _positive("Spacecraft mass", self.mass_kg)
        _positive("Thrust", self.thrust_n)
        _positive("Exhaust velocity", self.exhaust_velocity_ms)

    @property
    def acceleration_ms2(self) -> float:
        """Thrust acceleration at the starting mass, in m/s^2."""
        return self.thrust_n / self.mass_kg


@dataclass(frozen=True)
class Mission:
    """What a person chooses: a start, a destination, a vehicle and two limits.

    Parameters
    ----------
    start : str
        Name of a shipped orbit; see :func:`orbitect.orbits.catalog.list_orbits`.
        The trajectory begins at the orbit's catalog state.
    destination : str
        A key of :data:`DESTINATIONS`.
    vehicle : Vehicle
        The spacecraft.
    keepout_km : float
        Radius of the keep-out zone around the Moon that the trajectory must stay
        outside, in km. At least the Moon's own radius.
    max_days : float
        Longest allowed flight, in days.
    free_departure : bool
        Let the solver choose where on the start orbit to leave from, instead of
        the catalog state. The choice is limited to the stretch of the orbit
        around that state that lies outside the keep-out zone.

    Raises
    ------
    MissionError
        If a choice is unknown or out of range, or the start is inside the
        keep-out zone.
    """

    start: str = "halo_l2_southern"
    destination: str = "leave_earth_moon"
    vehicle: Vehicle = field(default_factory=Vehicle)
    keepout_km: float = 62112.0
    max_days: float = 120.0
    free_departure: bool = False

    def __post_init__(self) -> None:
        if self.start not in list_orbits():
            raise MissionError("unknown_start", f"There is no start orbit named {self.start!r}.")
        if self.destination not in DESTINATIONS:
            raise MissionError(
                "unknown_destination", f"There is no destination named {self.destination!r}."
            )
        if not (math.isfinite(self.keepout_km) and self.keepout_km >= MOON_RADIUS_KM):
            raise MissionError(
                "invalid_value",
                f"The keep-out zone must be at least the Moon's radius, {MOON_RADIUS_KM:,.1f} km.",
            )
        low, high = MAX_DAYS_RANGE
        if not (math.isfinite(self.max_days) and low <= self.max_days <= high):
            raise MissionError(
                "invalid_value",
                f"The longest flight must be between {low:.0f} and {high:.0f} days.",
            )
        distance = moon_distance_km(load_orbit(self.start))
        if distance < self.keepout_km:
            raise MissionError(
                "start_in_keepout",
                f"This orbit starts {distance:,.0f} km from the Moon, inside the "
                f"{self.keepout_km:,.0f} km keep-out zone. Shrink the zone to leave from here.",
            )

    def problem(
        self, *, close_corridor: bool | None = None, free_departure: bool | None = None
    ) -> Problem:
        """Pose the mission as an optimal control problem.

        Parameters
        ----------
        close_corridor : bool, optional
            Override whether the end state must seal the L2 corridor. Defaults to
            what the destination asks for.
        free_departure : bool, optional
            Override whether the point of departure is free. Defaults to the
            mission's own setting.

        Returns
        -------
        Problem
            Earth-Moon CR3BP, rotating frame, nondimensional.
        """
        if close_corridor is None:
            close_corridor = DESTINATIONS[self.destination].close_corridor
        return escape_problem(
            orbit=self.start,
            a_max_ms2=self.vehicle.acceleration_ms2,
            keepout_km=self.keepout_km,
            max_days=self.max_days,
            close_corridor=close_corridor,
            free_departure=self.free_departure if free_departure is None else free_departure,
        )


@dataclass(frozen=True)
class Progress:
    """One update from a running solve or other long computation.

    Attributes
    ----------
    stage : str
        ``"guess"``, ``"optimize"`` or ``"verify"`` for a solve; ``"measure"``
        while a family's orbits are measured.
    message : str
        A plain sentence fragment saying what is happening.
    delta_v_ms : float or None
        Delta-v of the latest trajectory, in m/s, once there is one.
    nodes : int or None
        Mesh points in the latest trajectory.
    fraction : float or None
        Share of the work done so far, from 0 to 1, where that is known.
    """

    stage: str
    message: str
    delta_v_ms: float | None = None
    nodes: int | None = None
    fraction: float | None = None


@dataclass(frozen=True)
class MissionResult:
    """A solved and checked mission.

    Attributes
    ----------
    mission : Mission
        What was asked.
    solution : Solution
        The converged collocation solution.
    report : FeasibilityReport
        The flown trajectory and its checks: can it be flown?
    optimality : PontryaginReport or None
        The solution checked against Pontryagin's necessary conditions, with the
        price of every limit: is it a local optimum? None if that check could not
        be made.
    """

    mission: Mission
    solution: Solution
    report: FeasibilityReport
    optimality: PontryaginReport | None = None

    @property
    def delta_v_ms(self) -> float:
        """Delta-v (integral of the thrust acceleration's magnitude), in m/s."""
        return self.solution.delta_v_ms

    @property
    def propellant_kg(self) -> float:
        """Propellant from the rocket equation at the vehicle's starting mass, in kg."""
        vehicle = self.mission.vehicle
        return propellant_mass(self.delta_v_ms, vehicle.mass_kg, vehicle.exhaust_velocity_ms)

    @property
    def duration_days(self) -> float:
        """Flight time, in days."""
        return self.solution.duration_days

    @property
    def departure_days(self) -> float:
        """When the trajectory leaves the orbit, in days after the catalog state.

        Negative means earlier on the orbit. Zero unless the departure is free.
        """
        return self.solution.departure_phase_days

    @property
    def feasible(self) -> bool:
        """True if the solver converged and the flown trajectory passed every check."""
        return self.solution.success and self.report.passed

    @property
    def locally_optimal(self) -> bool | None:
        """True if Pontryagin's conditions are met; None if they were not checked."""
        return None if self.optimality is None else self.optimality.passed

    @property
    def passed(self) -> bool:
        """True if every report passed: it can be flown, and is a local optimum."""
        return self.feasible and self.locally_optimal is not False

    @property
    def verdict(self) -> str:
        """The outcome in plain words."""
        if not self.feasible:
            return "The trajectory did not pass its feasibility checks"
        if self.locally_optimal is None:
            return "The trajectory can be flown"
        if self.locally_optimal:
            return "The trajectory can be flown and is a local optimum"
        return "The trajectory can be flown, but is not shown to be a local optimum"


def _sealing_guess(departure: Solution, sealed: Problem) -> Guess:
    """Return a starting point for the sealed problem: the departure, coasted on a while."""
    extra = float(units.days_to_nd(_SEAL_COAST_DAYS, sealed.scales))
    target = min(departure.tf + extra, sealed.tf_bounds[1])
    # A departure that already uses the whole allowed flight has no room to coast
    # on, and is itself the starting point.
    if target - departure.tf <= 1e-6:
        return departure.as_guess()
    return coast_guess(departure, target)


def fly(
    mission: Mission,
    *,
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> MissionResult:
    """Solve a mission and check the answer.

    Parameters
    ----------
    mission : Mission
        What to solve.
    progress : callable, optional
        Called with a :class:`Progress` at the start of each stage and after each
        mesh refinement.
    time_limit_s : float, optional
        Give up once the solve has run this long, in seconds. The limit reaches
        down into the optimizer, which stops within a few seconds of it. The first
        search for a trajectory, by shooting, is not interrupted.

    Returns
    -------
    MissionResult
        The answer with its feasibility and Pontryagin reports. Check ``passed``.

    Raises
    ------
    NoTrajectoryError
        If shooting finds no first trajectory or the optimizer does not converge.
    TimeLimitError
        If the time limit runs out.
    """
    started = time.monotonic()

    def left() -> float | None:
        """Seconds left of the limit; raises once there are none."""
        if time_limit_s is None:
            return None
        seconds = time_limit_s - (time.monotonic() - started)
        if seconds <= 0.0:
            raise TimeLimitError(time_limit_s)
        return seconds

    def tell(update: Progress) -> None:
        left()
        if progress is not None:
            progress(update)

    def optimize(problem: Problem, guess: Guess, label: str) -> Solution:
        def refined(latest: Solution, error: float) -> None:
            nodes = int(latest.t.size)
            message = f"{label}: {latest.delta_v_ms:.1f} m/s on {nodes} points"
            tell(Progress("optimize", message, latest.delta_v_ms, nodes))

        solution = solve(problem, guess, max_seconds=left(), callback=refined)
        if solution.status == TIMED_OUT and time_limit_s is not None:
            raise TimeLimitError(time_limit_s)
        if not solution.success:
            raise NoTrajectoryError(f"the optimizer stopped with {solution.status}")
        return solution

    # Each stage is a harder problem started from the answer to the one before:
    # leave from the catalog state, then free the point of departure, then seal
    # the way back.
    tell(Progress("guess", "Looking for a first trajectory"))
    departure = mission.problem(close_corridor=False, free_departure=False)
    try:
        guess = burn_coast_guess(departure)
    except GuessError as error:
        raise NoTrajectoryError(str(error)) from error
    tell(Progress("optimize", "Optimizing the departure"))
    solution = optimize(departure, guess, "Optimizing the departure")
    if mission.free_departure:
        tell(Progress("optimize", "Choosing where on the orbit to leave from"))
        freed = mission.problem(close_corridor=False)
        solution = optimize(freed, solution.as_guess(), "Choosing where to leave")
    if DESTINATIONS[mission.destination].close_corridor:
        tell(Progress("optimize", "Adding the burn that seals the way back"))
        sealed = mission.problem(close_corridor=True)
        solution = optimize(sealed, _sealing_guess(solution, sealed), "Sealing the way back")
    tell(Progress("verify", "Flying it through the propagator to check"))
    report = feasibility_report(solution)
    tell(Progress("verify", "Checking it against the conditions for a local optimum"))
    try:
        optimality = pontryagin_report(solution)
    except ValueError:
        # No multipliers to work from: the answer stands on its feasibility alone.
        optimality = None
    return MissionResult(mission, solution, report, optimality)


# --- Orbit families, for a browser ----------------------------------------------------


@dataclass(frozen=True)
class FamilyInfo:
    """One family of periodic orbits, as a menu shows it.

    Attributes
    ----------
    id : str
        Identifier used in requests, such as ``"halo-l2-s"``.
    label : str
        Short display name.
    description : str
        One or two plain sentences.
    group : str
        Heading the family is listed under, such as ``"Around L2"``.
    family : str
        The engine's name for the family.
    libration_point : int or None
        Lagrange point the family belongs to, where it has one.
    branch : str or None
        The engine's branch label, where the family has one.
    members : int
        Number of shipped members.
    period_days : tuple of float
        Shortest and longest period among them, in days.
    computable : bool
        Whether the engine can also build the family from the model alone, which
        gives as many members as wanted and the family's branch points.
    """

    id: str
    label: str
    description: str
    group: str
    family: str
    libration_point: int | None
    branch: str | None
    members: int = 0
    period_days: tuple[float, float] = (0.0, 0.0)
    computable: bool = False


DEFAULT_FAMILY = "halo-l2-s"
"""The family a browser opens on: the southern L2 halos, which run into the NRHOs."""

FAMILY_SOURCES = ("catalog", "computed")
"""Where a family's members can come from: JPL's shipped samples, or the model alone."""

MAX_MEMBERS_RANGE = (5, 200)
"""Fewest and most orbits a computed family may be asked for."""

DEFAULT_MEMBERS = 60
"""How many orbits a computed family has unless asked otherwise."""

_POINT_PLACE = {
    1: "L1, between the Earth and the Moon",
    2: "L2, beyond the far side of the Moon",
    3: "L3, on the far side of the Earth from the Moon",
    4: "L4, 60 degrees ahead of the Moon on its orbit",
    5: "L5, 60 degrees behind the Moon on its orbit",
}
_HEMISPHERE = {"N": "northern", "S": "southern"}
_SIDE = {"N": "north", "S": "south"}
_MOON_GROUP = "Around the Moon"
_RESONANT_GROUP = "In step with the Moon"


def _family_info(family: str, point: int | None, branch: str | None) -> FamilyInfo:
    """Return the plain-language entry for one of the engine's families."""
    parts = [family, f"l{point}" if point else "", branch.lower() if branch else ""]
    identifier = "-".join(part for part in parts if part)
    place = _POINT_PLACE.get(point or 0, "")
    group = f"Around L{point}" if point in (1, 2, 3) else "Around L4 and L5"
    half = _HEMISPHERE.get(branch or "", "")
    side = _SIDE.get(branch or "", "")
    if family == "halo":
        label = f"L{point} halo orbits, {half}"
        text = (
            f"Three-dimensional loops around {place}, reaching furthest {side} of the "
            "plane of the Moon's orbit."
        )
        if point == 2:
            text += (
                " Toward the Moon they stretch into the near-rectilinear halo orbits "
                "(NRHOs), which pass close over one of its poles."
            )
    elif family == "lyapunov":
        label = f"L{point} Lyapunov orbits"
        text = f"Flat loops around {place}, in the plane of the Moon's orbit."
    elif family == "vertical":
        label = f"L{point} vertical orbits"
        text = (
            f"Figure-eight loops centered on {place}, swinging far above and below "
            "the plane of the Moon's orbit."
        )
    elif family == "axial":
        label = f"L{point} axial orbits"
        text = f"Tilted loops around {place}, between its flat orbits and its vertical ones."
    elif family == "longp":
        label = f"L{point} long-period orbits"
        text = f"Slow, wide loops around {place}. One lap takes three to four months."
    elif family == "short":
        label = f"L{point} short-period orbits"
        text = f"Loops around {place} that take about a month a lap."
    elif family == "butterfly":
        label, group = f"Butterfly orbits, {half}", _MOON_GROUP
        text = (
            "Figure-eight orbits with two wings that meet over the Moon. They branch "
            "off the L2 halo family where it comes closest to the Moon."
        )
    elif family == "dragonfly":
        label, group = f"Dragonfly orbits, {half}", _MOON_GROUP
        text = (
            "Three-dimensional orbits with several lobes that pass the Moon on both "
            f"sides, reaching furthest {side} of the plane of its orbit."
        )
    elif family == "dro":
        label, group = "Distant retrograde orbits", _MOON_GROUP
        text = (
            "Wide orbits around the Moon, flown against the direction the Moon moves. "
            "Most are stable: a small error in position or speed stays small."
        )
    elif family == "dpo":
        label, group = "Distant prograde orbits", _MOON_GROUP
        text = "Orbits around the Moon in the direction the Moon moves, out toward L1 and L2."
    elif family == "lpo":
        label = f"Low prograde orbits, {'eastern' if branch == 'E' else 'western'}"
        group = _MOON_GROUP
        text = "Orbits close around the Moon in the direction the Moon moves."
    elif family == "resonant" and branch is not None and len(branch) == 2:
        laps, months = int(branch[0]), int(branch[1])
        label, group = f"{laps}:{months} resonant orbits", _RESONANT_GROUP
        text = (
            f"Orbits around the Earth that make {laps} {'lap' if laps == 1 else 'laps'} "
            f"for every {months} of the Moon's, so the same pattern repeats."
        )
    else:
        label, group = identifier.replace("-", " ").capitalize(), "Other"
        text = ""
    computable = family in ATLAS_FAMILIES and (family != "halo" or point in (1, 2, 3))
    return FamilyInfo(identifier, label, text, group, family, point, branch, computable=computable)


@cache
def family_infos() -> dict[str, FamilyInfo]:
    """Return every family with shipped members, keyed by id, in menu order."""
    infos = {}
    for family, point, branch in list_families():
        sample = sample_family(family, libration_point=point, branch=branch)
        days = sample.period_days
        info = _family_info(family, point, branch)
        infos[info.id] = replace(
            info, members=len(sample), period_days=(float(days.min()), float(days.max()))
        )
    return infos


def orbit_path(
    model: Model, x0: NDArray[np.float64], period: float, *, points: int = 361
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return one period of an orbit, sampled evenly along its path.

    Even spacing in distance, not time, keeps a fast pass close to a body as
    smooth on screen as the slow far side.

    Parameters
    ----------
    model : Model
        Dynamics the orbit is periodic in.
    x0 : numpy.ndarray
        A state on the orbit, nondimensional, rotating frame.
    period : float
        The orbit's period, nondimensional time.
    points : int
        Number of samples; the first and last are one period apart.

    Returns
    -------
    t : numpy.ndarray
        Times of the samples, nondimensional, from 0 to the period, shape (points,).
    x : numpy.ndarray
        States at those times, shape (points, d).
    """
    if points < 2:
        raise ValueError(f"points must be at least 2, got {points}")
    span = (0.0, float(period))
    # Measure distance along the path on a fine grid, then pick the times at which
    # the spacecraft has covered equal shares of it.
    fine = np.linspace(*span, 40 * points)
    path = propagate(model, x0, span, t_eval=fine).x[:, :3]
    covered = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    times = np.interp(np.linspace(0.0, covered[-1], points), covered, fine)
    times[0], times[-1] = span
    flown = propagate(model, x0, span, t_eval=times)
    return flown.t, flown.x


@dataclass(frozen=True)
class FamilyMember:
    """One orbit of a family, measured for drawing.

    Attributes
    ----------
    orbit : PeriodicOrbit
        The orbit.
    arclength : float
        Distance along the family from its first member, nondimensional.
    stability : Floquet
        The orbit's linear stability.
    moon_closest_km : float
        Closest pass of the Moon's center over one period, in km.
    t : numpy.ndarray
        Times along one period, nondimensional, evenly spaced in distance along
        the path, shape (n,).
    x : numpy.ndarray
        States at those times, nondimensional, rotating frame, shape (n, 6).
    """

    orbit: PeriodicOrbit
    arclength: float
    stability: Floquet
    moon_closest_km: float
    t: NDArray[np.float64]
    x: NDArray[np.float64]


@dataclass(frozen=True)
class BranchPoint:
    """A member of a computed family at which its stability changes.

    Attributes
    ----------
    bifurcation : Bifurcation
        The engine's account: what kind it is, where along the family, and the
        orbit there.
    title : str
        The kind in two or three plain words, such as ``"Period doubling"``.
    branch_label : str or None
        Name of the family that leaves here, or None where none does (a fold).
    t : numpy.ndarray
        Times along one period of the orbit there, nondimensional, shape (n,).
    x : numpy.ndarray
        States at those times, nondimensional, rotating frame, shape (n, 6).
    """

    bifurcation: Bifurcation
    title: str
    branch_label: str | None
    t: NDArray[np.float64]
    x: NDArray[np.float64]


@dataclass(frozen=True)
class FamilyRibbon:
    """A family of orbits in order along the family, each measured for drawing.

    Attributes
    ----------
    info : FamilyInfo
        The family asked for, with its plain-language name. For a family that
        branches off another this is the family the walk began from; see
        ``branch``, ``label`` and ``description``.
    source : str
        Where the members come from: ``"catalog"`` for the shipped samples of
        JPL's catalog, ``"computed"`` for the model alone.
    members : tuple of FamilyMember
        The orbits, in order along the family.
    branch_points : tuple of BranchPoint
        Where the family's stability changes, in order along it. Empty for a
        catalog family.
    branch : tuple of int
        How this family was reached from ``info``: the index of the branch point
        taken at each step. Empty for the family itself.
    label, description : str
        Plain-language name and one or two sentences about this family.
    parent_arclength : float or None
        For a family that branches off another, where on its parent it leaves,
        as distance along the parent.
    max_members : int or None
        Most orbits asked for, for a computed family.
    """

    info: FamilyInfo
    source: str
    members: tuple[FamilyMember, ...]
    branch_points: tuple[BranchPoint, ...] = ()
    branch: tuple[int, ...] = ()
    label: str = ""
    description: str = ""
    parent_arclength: float | None = None
    max_members: int | None = None

    def __post_init__(self) -> None:
        if not self.label:
            object.__setattr__(self, "label", self.info.label)
            object.__setattr__(self, "description", self.info.description)

    def __len__(self) -> int:
        return len(self.members)

    def outside(self, radius_km: float) -> list[bool]:
        """Whether each member stays outside a sphere of this radius around the Moon."""
        return [member.moon_closest_km > radius_km for member in self.members]


def _along_family(points: NDArray[np.float64]) -> list[int]:
    """Return the order that visits the points as one continuous curve.

    The shipped members of a family come sorted by Jacobi constant. Where the
    Jacobi constant turns around along a family, that order hops between the two
    sides of the turn. A family is a curve, so its natural order is the shortest
    path through its members: built here by always stepping to the nearest member
    not yet visited, from every possible first member, then improved by reversing
    stretches while that shortens it.
    """
    count = len(points)
    if count < 3:
        return list(range(count))
    gaps = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)

    def length(order: list[int]) -> float:
        return float(sum(gaps[a, b] for a, b in pairwise(order)))

    best: list[int] = []
    for first in range(count):
        order, left = [first], set(range(count)) - {first}
        while left:
            nearest = min(left, key=lambda k: gaps[order[-1], k])
            order.append(nearest)
            left.remove(nearest)
        if not best or length(order) < length(best):
            best = order
    improved = True
    while improved:
        improved = False
        for i in range(count - 1):
            for j in range(i + 1, count):
                trial = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                if length(trial) < length(best) - 1e-12:
                    best, improved = trial, True
    return best


class _Watch:
    """Progress and a time limit for one long computation."""

    def __init__(
        self, progress: Callable[[Progress], None] | None, time_limit_s: float | None
    ) -> None:
        self._progress = progress
        self._limit = time_limit_s
        self._started = time.monotonic()

    def check(self) -> None:
        """Raise once the time limit has passed."""
        if self._limit is not None and time.monotonic() - self._started > self._limit:
            raise self.out_of_time()

    def out_of_time(self) -> TimeLimitError:
        """Return the error that says the limit ran out."""
        return TimeLimitError(self._limit or 0.0, "The work")

    @property
    def remaining(self) -> float | None:
        """Seconds left of the limit, for an engine call; None if there is no limit."""
        self.check()
        if self._limit is None:
            return None
        return max(1e-3, self._limit - (time.monotonic() - self._started))

    def tell(self, stage: str, message: str, fraction: float | None = None) -> None:
        """Check the time, then pass an update on."""
        self.check()
        if self._progress is not None:
            self._progress(Progress(stage, message, fraction=fraction))


def _measure(
    model: Model,
    orbit: PeriodicOrbit,
    arclength: float,
    points: int,
) -> FamilyMember:
    """Measure one orbit for drawing: its path, stability and closest pass of the Moon."""
    system = orbit.system
    moon = np.array([system.x_secondary, 0.0, 0.0])
    t, x = orbit_path(model, orbit.x0, orbit.period, points=points)
    nearest = closest_approach(model, orbit.x0, orbit.period, moon)
    return FamilyMember(
        orbit=orbit,
        arclength=arclength,
        stability=floquet(model, orbit.x0, orbit.period, directions=False),
        moon_closest_km=float(units.length_to_km(nearest, system)),
        t=t,
        x=x,
    )


def _catalog_ribbon(info: FamilyInfo, points: int, watch: _Watch) -> FamilyRibbon:
    """Order and measure the shipped members of a family."""
    sample = sample_family(info.family, libration_point=info.libration_point, branch=info.branch)
    order = _along_family(np.column_stack([sample.x0, sample.period]))
    model = CR3BP(sample.system.mu)

    members: list[FamilyMember] = []
    travelled = 0.0
    for count, index in enumerate(order):
        message = f"Measuring orbit {count + 1} of {len(order)}"
        watch.tell("measure", message, count / len(order))
        orbit = sample[index]
        if members:
            before = members[-1].orbit
            step = np.append(orbit.x0 - before.x0, orbit.period - before.period)
            travelled += float(np.linalg.norm(step))
        members.append(_measure(model, orbit, travelled, points))

    # Which end is the small one, and so the start.
    home: NDArray[np.float64] | None = None
    if info.libration_point is not None:
        home = model.lagrange_points()[info.libration_point - 1]
    elif info.group == _MOON_GROUP:
        home = np.array([sample.system.x_secondary, 0.0, 0.0])
    first, last = members[0], members[-1]
    if home is None:
        backward = first.orbit.jacobi < last.orbit.jacobi
    else:
        reach = [float(np.linalg.norm(m.x[:, :3] - home, axis=1).max()) for m in (first, last)]
        backward = reach[0] > reach[1]
    if backward:
        members = [replace(m, arclength=travelled - m.arclength) for m in reversed(members)]
    return FamilyRibbon(info, "catalog", tuple(members))


_BRANCH_TITLES = {
    "fold": "Turning point",
    "branch": "Branch point",
    "period_doubling": "Period doubling",
}

# Share of a computed family's progress bar given to following the family; finding
# its branch points and measuring its members take the rest.
_FOLLOW_SHARE, _BRANCH_SHARE = 0.55, 0.15

# Families already followed in this process, with their branch points, so that a
# family branching off one does not follow its parent again.
_Followed = tuple[Family, tuple[Bifurcation, ...]]
_FOLLOWED: dict[tuple[str, tuple[int, ...], int], _Followed] = {}


def _known_branch(info: FamilyInfo, found: Sequence[Bifurcation], index: int) -> FamilyInfo | None:
    """Return the shipped family that leaves ``info`` at one of its branch points, if named.

    Two are known by name: the halos leave a Lyapunov family at its first branch
    point, and the butterflies leave the L2 halos at their last period doubling.
    """
    kinds = [item.kind for item in found]
    infos = family_infos()
    if info.family == "lyapunov" and kinds[index] == "branch" and "branch" not in kinds[:index]:
        return infos.get(f"halo-l{info.libration_point}-n")
    doubling = kinds[index] == "period_doubling" and "period_doubling" not in kinds[index + 1 :]
    if info.family == "halo" and info.libration_point == 2 and doubling:
        return infos.get(f"butterfly-{(info.branch or '').lower()}")
    return None


def _follow(
    info: FamilyInfo, branch: tuple[int, ...], max_members: int, watch: _Watch
) -> _Followed:
    """Follow a family from the model, or the family reached from it by ``branch``."""
    key = (info.id, branch, max_members)
    if key in _FOLLOWED:
        return _FOLLOWED[key]
    seen = 0

    def member(update: ProgressUpdate) -> None:
        # The engine reports each orbit as it is found, on the family asked for
        # and on any family it has to follow first to reach it. The bar creeps
        # toward its share without knowing how many orbits there will be.
        nonlocal seen
        seen += 1
        share = _FOLLOW_SHARE * seen / (seen + 0.5 * max_members)
        watch.tell("follow", f"Following the family: orbit {update.done}", share)

    try:
        if not branch:
            watch.tell("follow", "Finding the first orbit of the family", 0.0)
            family = compute_family(
                info.family,
                libration_point=info.libration_point,
                branch=info.branch,
                max_members=max_members,
                max_seconds=watch.remaining,
                progress=member,
            )
        else:
            parent, found = _follow(info, branch[:-1], max_members, watch)
            index = branch[-1]
            if not 0 <= index < len(found):
                raise MissionError(
                    "unknown_branch", f"This family has no branch point number {index + 1}."
                )
            if found[index].direction is None:
                raise MissionError(
                    "no_branch", "No family leaves at a turning point; pick another branch point."
                )
            watch.tell("follow", "Stepping off onto the new family", 0.0)
            # The atlas's own conventions: north of the plane from a branch point,
            # and the side the butterflies are found on from a period doubling.
            offset = 1e-3 if found[index].kind == "branch" else -1e-3
            family = branch_family(
                parent,
                found[index],
                offset=offset,
                max_members=max_members,
                max_seconds=watch.remaining,
                progress=member,
            )
    except MissionError:
        raise
    except TimeLimitReachedError as late:
        raise watch.out_of_time() from late
    except (ContinuationError, ValueError) as error:
        raise MissionError(
            "no_family", f"The family could not be followed from the model: {error}."
        ) from error
    if not family.complete:
        # Half a family would put its branch points in the wrong places.
        raise watch.out_of_time()
    watch.tell("branch", "Finding where other families leave it", _FOLLOW_SHARE)
    _FOLLOWED[key] = family, tuple(find_bifurcations(family))
    return _FOLLOWED[key]


def _computed_ribbon(
    info: FamilyInfo, branch: tuple[int, ...], max_members: int, points: int, watch: _Watch
) -> FamilyRibbon:
    """Follow a family from the model, find its branch points and measure its members."""
    family, found = _follow(info, branch, max_members, watch)
    model, total = family.model, len(family)
    done = _FOLLOW_SHARE + _BRANCH_SHARE
    members = []
    for index in range(total):
        share = done + (1.0 - done) * index / total
        watch.tell("measure", f"Measuring orbit {index + 1} of {total}", share)
        members.append(_measure(model, family[index], float(family.arclength[index]), points))

    # Name the family that leaves at each branch point, where there is one.
    here = info
    for depth, index in enumerate(branch):
        known = _known_branch(here, _follow(info, branch[:depth], max_members, watch)[1], index)
        here = known if known is not None else replace(here, family="", id=here.id)
    branch_points = []
    for index, item in enumerate(found):
        leaving = _known_branch(here, found, index) if here.family else None
        if item.direction is None:
            label = None
        elif leaving is not None:
            label = leaving.label
        elif item.kind == "period_doubling":
            label = "A family of orbits that close after two laps"
        else:
            label = "A second family with the same period"
        t, x = orbit_path(model, np.asarray(item.orbit.x0), item.orbit.period, points=points)
        branch_points.append(BranchPoint(item, _BRANCH_TITLES[item.kind], label, t, x))

    label, description, leaves_at = info.label, info.description, None
    if branch:
        left = _follow(info, branch[:-1], max_members, watch)[1][branch[-1]]
        leaves_at = left.arclength
        days = left.orbit.period_days
        if here.family:
            label, description = here.label, here.description
        elif left.kind == "period_doubling":
            label = f"Two-lap orbits from the {days:.2f}-day orbit"
            description = (
                "Orbits that close after two laps instead of one. They leave their parent "
                f"family at its orbit of {days:.2f} days, where it doubles its period."
            )
        else:
            label = f"The family crossing at the {days:.2f}-day orbit"
            description = (
                "A second family with the same period, which crosses its parent family "
                f"at its orbit of {days:.2f} days."
            )
    return FamilyRibbon(
        info,
        "computed",
        tuple(members),
        tuple(branch_points),
        branch,
        label,
        description,
        leaves_at,
        max_members,
    )


def browse_family(
    family_id: str = DEFAULT_FAMILY,
    *,
    source: str = "catalog",
    branch: Sequence[int] = (),
    max_members: int = DEFAULT_MEMBERS,
    points: int = 181,
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> FamilyRibbon:
    """Prepare a family of orbits for drawing: order its members and measure each.

    With ``source="catalog"`` the members are the shipped samples of JPL's
    catalog. They are put in order along the family, which the samples
    themselves are not. The family starts at its small end: for a family around
    a libration point or the Moon, the member that strays least from it; for the
    resonant orbits, the one with the largest Jacobi constant. Distance along
    the family is measured between neighbors in their starting state and period,
    nondimensional.

    With ``source="computed"`` the family is followed from the model alone by
    :func:`orbitect.orbits.atlas.compute_family`, its branch points are found by
    :func:`orbitect.orbits.bifurcation.find_bifurcations`, and distance along
    the family is the engine's own. ``branch`` then asks for a family that
    leaves it instead.

    Parameters
    ----------
    family_id : str
        A key of :func:`family_infos`.
    source : {"catalog", "computed"}
        Where the members come from. Only the families marked ``computable``
        can be computed.
    branch : sequence of int
        For a computed family: follow the family that leaves at this branch
        point, counted from 0 along the family. More than one number goes on
        from that family's own branch points.
    max_members : int
        Most orbits of a computed family; within :data:`MAX_MEMBERS_RANGE`.
    points : int
        Samples along each orbit's path.
    progress : callable, optional
        Called with a :class:`Progress` as the work goes: for each orbit followed
        and each orbit measured.
    time_limit_s : float, optional
        Give up once this many seconds have passed.

    Returns
    -------
    FamilyRibbon

    Raises
    ------
    MissionError
        If there is no family with that id, the family cannot be computed, a
        setting is out of range, or there is no such branch point.
    TimeLimitError
        If the time limit runs out.
    """
    infos = family_infos()
    if family_id not in infos:
        raise MissionError("unknown_family", f"There is no orbit family named {family_id!r}.")
    info = infos[family_id]
    path = tuple(int(index) for index in branch)
    if source not in FAMILY_SOURCES:
        raise MissionError("invalid_value", f"A family comes from one of {FAMILY_SOURCES}.")
    watch = _Watch(progress, time_limit_s)
    if source == "catalog":
        if path:
            raise MissionError(
                "invalid_value", "Branch points belong to a family computed from the model."
            )
        return _catalog_ribbon(info, points, watch)
    if not info.computable:
        raise MissionError(
            "not_computable",
            f"The {info.label} can be shown from the catalog only: the engine does not "
            "yet build this family from the model.",
        )
    low, high = MAX_MEMBERS_RANGE
    if not low <= max_members <= high:
        raise MissionError("invalid_value", f"A family can have between {low} and {high} orbits.")
    return _computed_ribbon(info, path, max_members, points, watch)


# --- Leaving and arriving for free: an orbit's tubes -------------------------------------

TUBE_KINDS = ("unstable", "stable")
"""The two tubes of an orbit: trajectories that leave it, and trajectories that arrive."""

TUBE_DAYS_RANGE = (5.0, 365.0)
"""Shortest and longest value accepted for how long each trajectory of a tube is flown."""

TUBE_STARTS_RANGE = (4, 60)
"""Fewest and most points around an orbit that a tube may start from."""

_ESCAPE_KM = 1.5e6


@dataclass(frozen=True)
class Tubes:
    """The trajectories that leave an orbit, or arrive at it, without thrust.

    Attributes
    ----------
    orbit : PeriodicOrbit
        The orbit.
    kind : str
        ``"unstable"``: the trajectories leave the orbit and are flown forward.
        ``"stable"``: they arrive at it and are flown backward, so their times
        run from 0 down.
    days : float
        Longest flight of each trajectory, in days.
    escape_km : float
        Distance from the barycenter that counts as having left the Earth-Moon
        system, in km. A trajectory that reaches it has the outcome
        ``"reached"``.
    manifold : Manifold
        The engine's result: one trajectory for each start and side, with how
        each ended. No keep-out zone is applied, so the same tubes serve with
        and without one.
    moon_closest_km : numpy.ndarray
        Closest pass of the Moon's center along each trajectory, in km, shape
        (m,). A trajectory enters a keep-out zone exactly when this is not
        larger than the zone's radius.
    frame : FloquetFrame
        The orbit's best push: at each phase round the orbit, how much a small
        burn there starts the orbit's growing motion, and which way to point it.
    t, x : numpy.ndarray
        One period of the orbit, evenly spaced in distance, for drawing:
        nondimensional times, shape (n,), and states, shape (n, 6).
    """

    orbit: PeriodicOrbit
    kind: str
    days: float
    escape_km: float
    manifold: Manifold
    moon_closest_km: NDArray[np.float64]
    frame: FloquetFrame
    t: NDArray[np.float64]
    x: NDArray[np.float64]

    def outcomes(self, keepout_km: float | None = None) -> list[str]:
        """How each trajectory ends, with a keep-out zone around the Moon or without.

        Parameters
        ----------
        keepout_km : float, optional
            Radius of the zone, in km. None for no zone.

        Returns
        -------
        list of str
            ``"reached"`` (left the Earth-Moon system, or for a stable tube came
            from outside it), ``"timeout"`` (still near at the end of the
            flight), ``"keepout"`` (entered the zone), or the name of a surface
            it struck.
        """
        ended = list(self.manifold.outcomes)
        if keepout_km is None:
            return ended
        return [
            "keepout" if closest <= keepout_km else outcome
            for outcome, closest in zip(ended, self.moon_closest_km, strict=True)
        ]


def _in_range(label: str, value: float, low: float, high: float, unit: str) -> None:
    if not (math.isfinite(value) and low <= value <= high):
        span = f"between {low:g} and {high:g} {unit}".strip()
        raise MissionError("invalid_value", f"{label} must be {span}.")


def check_tubes(
    state: Sequence[float], period_days: float, *, kind: str, days: float, starts: int
) -> None:
    """Raise a :class:`MissionError` if a request for an orbit's tubes cannot be posed."""
    if kind not in TUBE_KINDS:
        raise MissionError("invalid_value", f"A tube is one of {TUBE_KINDS}.")
    _in_range("The flight of each trajectory", days, *TUBE_DAYS_RANGE, "days")
    _in_range("The number of starting points", starts, *TUBE_STARTS_RANGE, "")
    x0 = np.asarray(state, dtype=np.float64)
    if x0.shape != (6,) or not np.all(np.isfinite(x0)):
        raise MissionError("invalid_value", "An orbit's state is six finite numbers.")
    if not (math.isfinite(period_days) and period_days > 0.0):
        raise MissionError("invalid_value", "An orbit's period must be a positive number.")


def fly_tubes(
    state: Sequence[float],
    period_days: float,
    *,
    kind: str = "unstable",
    days: float = 120.0,
    starts: int = 24,
    name: str = "orbit",
    points: int = 181,
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> Tubes:
    """Fly the trajectories that leave a periodic orbit, or arrive at it, for free.

    The orbit's growing motion is found by
    :func:`orbitect.orbits.manifolds.floquet_frame`, which also gives the best
    place and direction for a small burn. :func:`orbitect.orbits.manifolds.manifold`
    then steps a little off the orbit at points around it, on both sides, and
    flies each start without thrust: forward for the trajectories that leave
    (``"unstable"``), backward for those that arrive (``"stable"``). A flight
    ends when it is 1.5 million km from the barycenter, the mission's own goal,
    when it strikes the Moon or the Earth, or when its time is up.

    Parameters
    ----------
    state : sequence of float
        A state on the orbit, ``[x, y, z, vx, vy, vz]``, nondimensional, rotating
        frame.
    period_days : float
        The orbit's period, in days.
    kind : {"unstable", "stable"}
        Leaving or arriving.
    days : float
        Longest flight of each trajectory, in days; within :data:`TUBE_DAYS_RANGE`.
    starts : int
        Points around the orbit to start from, each on both sides; within
        :data:`TUBE_STARTS_RANGE`.
    name : str
        A label for the orbit.
    points : int
        Samples along the orbit's own path, for drawing.
    progress : callable, optional
        Called with a :class:`Progress` after each trajectory is flown.
    time_limit_s : float, optional
        Give up once this many seconds have passed.

    Returns
    -------
    Tubes

    Raises
    ------
    MissionError
        If a setting is out of range, the state does not close on itself after
        one period, or the orbit is stable and so has no tubes.
    TimeLimitError
        If the time limit runs out.
    """
    check_tubes(state, period_days, kind=kind, days=days, starts=starts)
    x0 = np.asarray(state, dtype=np.float64)
    system = EARTH_MOON
    model = CR3BP(system.mu)
    period = float(units.days_to_nd(period_days, system))
    watch = _Watch(progress, time_limit_s)

    watch.tell("measure", "Checking the orbit and finding which way it grows", 0.0)
    t, x = orbit_path(model, x0, period, points=points)
    if float(np.linalg.norm(x[-1] - x0)) > 1e-4:
        raise MissionError(
            "not_periodic",
            "This state does not come back to itself after one period, so it is not a "
            "periodic orbit.",
        )
    try:
        frame = floquet_frame(model, x0, period, samples=120)
    except ValueError as stable:
        raise MissionError(
            "no_tubes",
            "Nothing leaves this orbit on its own: it is stable, or its growing motion "
            "spirals instead of heading one way. There are no tubes to draw.",
        ) from stable
    orbit = PeriodicOrbit(
        name=name,
        family="",
        system=system,
        x0=x0,
        period=period,
        jacobi=float(model.jacobi_constant(x0)),
        stability=frame.stability.stability_index,
    )
    # The mission's own goal and the surfaces of the bodies, with no keep-out
    # zone: the zone is applied afterward, from each trajectory's closest pass.
    posed = escape_problem(orbit=orbit, keepout_km=None, final_radius_km=_ESCAPE_KM)
    total = 2 * starts

    def flown(update: ProgressUpdate) -> None:
        share = 0.05 + 0.95 * (update.fraction or 0.0)
        watch.tell("fly", f"Flying trajectory {update.done} of {total}", share)

    tube = manifold(
        model,
        x0,
        period,
        kind=kind,  # type: ignore[arg-type]
        duration=float(units.days_to_nd(days, system)),
        starts=starts,
        stay_in=posed.path,
        reach=posed.terminal[:1],
        system=system,
        max_seconds=watch.remaining,
        progress=flown,
    )
    if not tube.complete:
        raise watch.out_of_time()
    moon = np.array([system.x_secondary, 0.0, 0.0])
    return Tubes(orbit, kind, days, _ESCAPE_KM, tube, tube.closest_approach_km(moon), frame, t, x)
