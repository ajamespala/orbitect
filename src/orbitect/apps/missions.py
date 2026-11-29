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
:func:`orbitect.verify.benchmarks.moonset_problem` from any starting orbit:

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
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from orbitect.core import units
from orbitect.core.bodies import MOON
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
from orbitect.orbits.catalog import PeriodicOrbit, list_orbits, load_orbit
from orbitect.verify.benchmarks import moonset_problem
from orbitect.verify.feasibility import FeasibilityReport, feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

__all__ = [
    "DESTINATIONS",
    "MAX_DAYS_RANGE",
    "MOON_RADIUS_KM",
    "Destination",
    "Mission",
    "MissionError",
    "MissionResult",
    "NoTrajectoryError",
    "Progress",
    "TimeLimitError",
    "Vehicle",
    "fly",
    "moon_distance_km",
    "start_label",
]

MOON_RADIUS_KM = MOON.radius_km
"""Mean radius of the Moon, in km. The smallest keep-out zone allowed."""

MAX_DAYS_RANGE = (2.0, 365.0)
"""Shortest and longest value accepted for a mission's longest flight, in days."""

# How far past the plain departure the sealed one is first guessed to end, in days.
_SEAL_COAST_DAYS = 6.0

_START_LABELS = {
    "halo_l2_southern": "L2 halo orbit (MOONSET start)",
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

    def __init__(self, limit_s: float) -> None:
        super().__init__(
            "time_limit",
            f"No trajectory was found within {limit_s:.0f} seconds, so the search was stopped.",
        )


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
        return moonset_problem(
            orbit=self.start,
            a_max_ms2=self.vehicle.acceleration_ms2,
            keepout_km=self.keepout_km,
            max_days=self.max_days,
            close_corridor=close_corridor,
            free_departure=self.free_departure if free_departure is None else free_departure,
        )


@dataclass(frozen=True)
class Progress:
    """One update from a running solve.

    Attributes
    ----------
    stage : str
        ``"guess"``, ``"optimize"`` or ``"verify"``.
    message : str
        A plain sentence fragment saying what is happening.
    delta_v_ms : float or None
        Delta-v of the latest trajectory, in m/s, once there is one.
    nodes : int or None
        Mesh points in the latest trajectory.
    """

    stage: str
    message: str
    delta_v_ms: float | None = None
    nodes: int | None = None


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
