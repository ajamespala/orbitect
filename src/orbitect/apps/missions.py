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

And for one trip, :func:`compare_routes` finds every kind of answer the engine
has, from a direct exit under thrust to a small burn that rides the orbit's
instability for months, each with the keep-out zone and without it: the trade
of delta-v and propellant against flight time.
"""

from __future__ import annotations

import importlib.util
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.apps.budget import (
    Leg,
    MissionBudget,
    mission_budget,
    nrho_mission,
    perilune_insertion_leg,
)
from orbitect.apps.circular import CanonicalUnits, CircularTrade, circular_transfer_trade
from orbitect.apps.disposal import DepartureTrade, plan_departure
from orbitect.apps.least_thrust import LeastThrust, least_thrust
from orbitect.apps.orbit_transfers import CircularOrbit, OrbitTransferTrade, design_transfer
from orbitect.apps.sizing import (
    SizingTrade,
    escape_sizing_problem,
    escape_sizing_seed,
    size_constant,
)
from orbitect.apps.stationkeeping import StationKeeping, carry_reference, station_keeping
from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.progress import ProgressUpdate, TimeLimitReachedError
from orbitect.core.synodic import mean_sun_phase_deg
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.core.time import Epoch
from orbitect.models.base import Model, SymbolicModel
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.ephemeris import EphemerisModel
from orbitect.models.equinoctial import EquinoctialThrust
from orbitect.models.extended import Extended, Total
from orbitect.models.gravity_field import lunar_field
from orbitect.models.lunar_orientation import lunar_gravity, rotating_lunar_gravity
from orbitect.models.perturbations import Perturbed, Shadow, SolarRadiationPressure
from orbitect.models.thrust import ThrustWithMass, propellant_mass
from orbitect.models.two_body import TwoBody
from orbitect.optimize import (
    TIMED_OUT,
    Aim,
    BurnCandidate,
    BurnScan,
    Guess,
    GuessError,
    IndirectError,
    ScanError,
    Solution,
    SolverError,
    burn_coast_guess,
    coast_guess,
    map_departures,
    scan_burns,
    solve,
    solve_indirect,
    state_limit,
)
from orbitect.optimize.dated import (
    DepartureSweep,
    beyond_barycenter,
    carry_problem,
    departure_sweep,
    outside_body,
)
from orbitect.optimize.multishoot import polish_by_shooting, shooting_mesh, solve_shooting
from orbitect.optimize.phases import PhasedSolution, Phases, solve_phases
from orbitect.optimize.problem import Constraint, Cost, EndCost, Problem
from orbitect.optimize.qlaw import qlaw
from orbitect.optimize.refine import UNFLOWN
from orbitect.optimize.robust import RobustResult, Uncertainty, solve_robust
from orbitect.optimize.switching import SwitchedSolution, solve_switching
from orbitect.optimize.whole import solve_whole
from orbitect.orbits.atlas import ATLAS_FAMILIES, compute_family
from orbitect.orbits.bifurcation import Bifurcation, branch_family, find_bifurcations
from orbitect.orbits.catalog import PeriodicOrbit, list_orbits, load_orbit
from orbitect.orbits.continuation import ContinuationError
from orbitect.orbits.family import Family, closest_approach
from orbitect.orbits.jpl import list_families, sample_family
from orbitect.orbits.maneuvers import bi_elliptic, edelbaum_profile, hohmann
from orbitect.orbits.manifolds import FloquetFrame, Manifold, floquet_frame, manifold
from orbitect.orbits.poincare import Section
from orbitect.orbits.porkchop import Porkchop, porkchop
from orbitect.orbits.stability import Floquet, floquet
from orbitect.propagate.propagator import PropagationError, propagate
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.coast import CoastReport, coast_from, coast_on
from orbitect.verify.feasibility import FeasibilityReport, feasibility_report
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

__all__ = [
    "CLOSURE_LIMIT_KM",
    "DEFAULT_FAMILY",
    "DEFAULT_MEMBERS",
    "DESTINATIONS",
    "EARTH_ORBITS",
    "ENGINES",
    "EPHEMERIS_EXTRA",
    "FAMILY_SOURCES",
    "MAX_DAYS_RANGE",
    "MAX_MEMBERS_RANGE",
    "MINIMIZE",
    "MOON_RADIUS_KM",
    "ROUTE_KINDS",
    "STOP_COUNT",
    "TUBE_DAYS_RANGE",
    "TUBE_KINDS",
    "TUBE_STARTS_RANGE",
    "BranchPoint",
    "Destination",
    "EarthTrade",
    "EarthTrip",
    "EphemerisCheck",
    "FamilyInfo",
    "FamilyMember",
    "FamilyRibbon",
    "Mission",
    "MissionError",
    "MissionResult",
    "MoonFieldCheck",
    "NoTrajectoryError",
    "Progress",
    "RealSystem",
    "RoutePoint",
    "RouteSeries",
    "RouteTrade",
    "Stop",
    "SunFlight",
    "TimeLimitError",
    "Tubes",
    "Vehicle",
    "browse_family",
    "check_flight_days",
    "check_tubes",
    "compare_routes",
    "earth_trade",
    "ephemeris_available",
    "ephemeris_check",
    "family_infos",
    "fly",
    "fly_tubes",
    "moon_distance_km",
    "orbit_path",
    "start_label",
    "stops_after",
]

MOON_RADIUS_KM = MOON.radius_km
"""Mean radius of the Moon, in km. The smallest keep-out zone allowed."""

MAX_DAYS_RANGE = (2.0, 365.0)

ENGINES: dict[str, tuple[str, str]] = {
    "thrusters": (
        "Thrusters on each axis",
        "Thrust up to the set value along each axis, for as long as it is needed.",
    ),
    "single": (
        "One engine that points anywhere",
        "Thrust limited in size, not along each axis, so the propellant follows the "
        "delta-v. It often needs the freedom to leave at the best point on the orbit.",
    ),
    "electric": (
        "Electric engine at constant power",
        "Runs at the set power and trades thrust against exhaust velocity: gentle, long "
        "burns, up to the set thrust. Its propellant follows the thrust energy, and the "
        "spacecraft gets lighter as it burns. Like one engine, it often needs the freedom "
        "to leave at the best point on the orbit.",
    ),
    "instant": (
        "Instant burns",
        "An engine that burns in an instant, as a chemical one nearly does: the least that "
        "leaving at once can cost.",
    ),
}
"""The kinds of engine a mission can use: an id, a label and a sentence."""

MINIMIZE: dict[str, tuple[str, str]] = {
    "propellant": ("Propellant", "The least delta-v, and so the least propellant."),
    "energy": (
        "Thrust energy",
        "The least energy put into thrusting: gentler, longer burns, for an engine whose "
        "cost is its power.",
    ),
    "time": ("Flight time", "The shortest flight the thrust allows, whatever the propellant."),
}
"""What a mission can minimize: an id, a label and a sentence."""

MODELS: dict[str, tuple[str, str]] = {
    "cr3bp": (
        "The Earth and the Moon",
        "The Earth and the Moon on circles about their center of mass: the model every "
        "other answer starts from. The date only labels the time axis.",
    ),
    "sun": (
        "With the Sun",
        "The same, with the Sun's pull, placed where it is on the departure date to within "
        "a few degrees. One more solve, started from the answer without it.",
    ),
}
"""The models a mission can be flown in: an id, a label and a sentence."""

DEFAULT_DEPARTURE_UTC = "2027-01-01T00:00:00"
"""The default departure date, UTC: the date at the orbit's marked start."""

_COSTS: dict[str, Cost | None] = {
    "propellant": None,
    "energy": Cost.CONTROL_ENERGY,
    "time": Cost.TIME,
}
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

    def __init__(self, detail: str = "", message: str | None = None) -> None:
        super().__init__(
            "no_trajectory",
            message
            or "No trajectory was found. Try a longer flight, more thrust or a smaller "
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


STANDARD_GRAVITY_MS2 = 9.80665

RELAXED_FLOOR = 0.8
"""With the band's floor relaxed, the range's floor as a share of what the thrust allows:
below it, so the thrust limit alone holds."""

"""Standard gravity, which turns an exhaust velocity into a specific impulse."""


@dataclass(frozen=True)
class Vehicle:
    """The spacecraft.

    Parameters
    ----------
    mass_kg : float
        Mass at the start, propellant included, in kg.
    thrust_n : float
        Thrust of each thruster, or of the one engine, in N.
    exhaust_velocity_ms : float
        Exhaust velocity (specific impulse times standard gravity), in m/s. Sets
        how much propellant the flight burns, and with the mass carried in the
        model, how fast the spacecraft gets lighter.
    propellant_on_board_kg : float
        Propellant in the tanks at the start, in kg, part of ``mass_kg``. When
        the mass is carried in the model the solver takes it as a limit and
        finds no flight that needs more; otherwise a flight that needs more
        fails its propellant check after the solve.
    power_w : float
        Electrical power of the electric engine, in W. Only the electric engine
        uses it: at constant power it trades thrust against exhaust velocity, and
        ``exhaust_velocity_ms`` plays no part.
    efficiency : float
        Share of the electrical power that reaches the jet, from 0 to 1 (no unit).
        Electric engine only.
    isp_min_s, isp_max_s : float
        The electric engine's band of specific impulse, in s: 1,500 to 3,000 s,
        a typical Hall thruster, by default. The lowest sets its largest thrust,
        2 eta P / (g0 Isp), which ``thrust_n`` can only lower. The
        solver cannot yet hold the highest, which is a smallest thrust while
        firing; each answer is checked against it instead.
    """

    mass_kg: float = 1000.0
    thrust_n: float = 1.0
    exhaust_velocity_ms: float = 3000.0
    propellant_on_board_kg: float = 200.0
    power_w: float = 3000.0
    efficiency: float = 0.6
    isp_min_s: float = 1500.0
    isp_max_s: float = 3000.0

    def __post_init__(self) -> None:
        _positive("Spacecraft mass", self.mass_kg)
        _positive("Thrust", self.thrust_n)
        _positive("Exhaust velocity", self.exhaust_velocity_ms)
        _positive("Propellant on board", self.propellant_on_board_kg)
        _positive("Electrical power", self.power_w)
        if not (math.isfinite(self.efficiency) and 0.0 < self.efficiency <= 1.0):
            raise MissionError(
                "invalid_value",
                "The share of power that reaches the jet must be above 0 and at most 1.",
            )
        _positive("Lowest specific impulse", self.isp_min_s)
        _positive("Highest specific impulse", self.isp_max_s)
        if self.isp_max_s < self.isp_min_s:
            raise MissionError(
                "invalid_value",
                "The highest specific impulse must be at least the lowest.",
            )
        if self.propellant_on_board_kg >= self.mass_kg:
            raise MissionError(
                "invalid_value", "The propellant on board must be less than the spacecraft's mass."
            )

    @property
    def specific_impulse_s(self) -> float:
        """The exhaust velocity as a specific impulse, in s (divided by 9.80665 m/s^2)."""
        return self.exhaust_velocity_ms / STANDARD_GRAVITY_MS2

    @property
    def acceleration_ms2(self) -> float:
        """Thrust acceleration at the starting mass, in m/s^2."""
        return self.thrust_n / self.mass_kg

    @property
    def thrust_floor_ms(self) -> float:
        """The lowest exhaust velocity the thrust alone allows, m/s: at full thrust."""
        return 2.0 * self.efficiency * self.power_w / self.thrust_n

    @property
    def band_floor_ms(self) -> float:
        """The band's lowest exhaust velocity, m/s: from its lowest specific impulse or thrust."""
        return max(self.isp_min_s * STANDARD_GRAVITY_MS2, self.thrust_floor_ms)

    def electric_thrust_n(self, isp_s: float) -> float:
        """Return the electric engine's thrust at a specific impulse, in N: 2 eta P / (g0 Isp)."""
        return 2.0 * self.efficiency * self.power_w / (STANDARD_GRAVITY_MS2 * isp_s)

    @property
    def electric_max_thrust_n(self) -> float:
        """The electric engine's largest thrust, in N: at the lowest Isp, below ``thrust_n``."""
        return min(self.thrust_n, self.electric_thrust_n(self.isp_min_s))

    @property
    def electric_min_thrust_n(self) -> float:
        """The electric engine's smallest thrust while firing, in N: at the highest Isp."""
        return self.electric_thrust_n(self.isp_max_s)


def _check_real_system(mission: Any) -> None:
    """Refuse, in plain words, a mission that cannot be solved again in the real solar system."""
    if not ephemeris_available():
        raise MissionError(
            "invalid_value",
            f"Solving in the real solar system needs the optional extra: {EPHEMERIS_EXTRA}.",
        )
    if mission.engine != "single":
        raise MissionError(
            "invalid_value",
            "Solving in the real solar system needs one engine that points anywhere: "
            "thrust limits on each axis would turn with the stars, not with the Moon.",
        )
    if DESTINATIONS[mission.destination].close_corridor or mission.free_departure:
        raise MissionError(
            "invalid_value",
            "Solving in the real solar system takes the plain escape from the marked start; "
            "sealing the way back and a free point of departure are not carried yet.",
        )
    if mission.model != "cr3bp":
        raise MissionError(
            "invalid_value",
            "Solving in the real solar system starts from the answer for the Earth and the Moon.",
        )


def _check_robust(mission: Any) -> None:
    """Refuse, in plain words, a spread of errors that cannot be planned for."""
    if mission.engine not in ("thrusters", "single") or mission.model != "cr3bp":
        raise MissionError(
            "invalid_value",
            "A robust plan is found for thrusters or one engine, "
            "with the Earth and the Moon alone.",
        )
    sizes = (
        mission.robust_thrust_pct,
        mission.robust_pointing_deg,
        mission.robust_delay_hours,
        mission.robust_outage_hours,
    )
    if not all(math.isfinite(v) and v >= 0.0 for v in sizes):
        raise MissionError("invalid_value", "Each error in the spread must be zero or more.")
    if not any(v > 0.0 for v in sizes):
        raise MissionError("invalid_value", "Give at least one error to plan for.")
    if mission.robust_thrust_pct > 20.0 or mission.robust_pointing_deg > 10.0:
        raise MissionError(
            "invalid_value",
            "Keep the thrust within 20 percent and the pointing within 10 degrees.",
        )


MOON_FIELD_DEGREES = (4, 8, 16)
"""Degrees of the Moon's measured gravity a mission can be solved again with."""


def _check_moon_field(mission: Any) -> None:
    """Refuse, in plain words, a mission that cannot be solved again with the Moon's field."""
    if mission.moon_field_degree not in MOON_FIELD_DEGREES:
        allowed = ", ".join(str(degree) for degree in MOON_FIELD_DEGREES)
        raise MissionError(
            "invalid_value", f"The Moon's measured gravity can be taken to degree {allowed}."
        )
    if mission.model != "cr3bp":
        raise MissionError(
            "invalid_value",
            "The Moon's measured gravity is added to the Earth and the Moon alone, not the Sun.",
        )
    if mission.hold_band:
        raise MissionError(
            "invalid_value",
            "The Moon's measured gravity is not added to a solve that holds the band yet.",
        )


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
    engine : str
        A key of :data:`ENGINES`: thrusters on each axis, one engine that points
        anywhere, an electric engine at constant power, or instant burns.
    track_mass : bool
        Carry the spacecraft's mass in the dynamics, so that thrust accelerates
        it more as propellant burns, and the propellant on board becomes a limit
        the solver keeps to. Thrusters or one engine, minimizing propellant or
        flight time: the fastest flight the tanks allow. The
        electric engine always carries the mass, whatever this says.
    cross_check : bool
        Solve the answer again by the indirect method and say whether the two
        agree, or why the method does not apply.
    minimize : str
        A key of :data:`MINIMIZE`. Thrusters only: instant burns always
        minimize the delta-v.
    model : str
        A key of :data:`MODELS`: the Earth and the Moon alone, or with the Sun.
    departure_utc : str
        The date at the orbit's marked start, UTC, as ``YYYY-MM-DDTHH:MM:SS``
        or ``YYYY-MM-DD``. With the Sun it places the Sun; it always labels the
        time axis.
    hold_band : bool
        The electric engine only: hold its exhaust velocity to the specific
        impulse band inside the solve, in one solve from the answer without it.
        Without it the band is checked after the solve. A few minutes.
    real_system : bool
        Solve the answer again in the real solar system at that date (JPL's
        DE440), side by side with the answer without it. Needs the optional
        ephemeris extra, one engine that points anywhere, the plain escape and
        a fixed point of departure. Minutes.
    moon_field_degree : int
        Solve the answer again with the Moon's measured gravity to this degree,
        one of :data:`MOON_FIELD_DEGREES`, side by side with the answer for a
        point-mass Moon; 0 leaves it out. The Earth and the Moon alone, without
        the band held. Under a minute at degree 4.
    on_off : bool
        One engine that cannot throttle: solve the answer again with the
        engine only on or off, beside the throttled answer, which is a lower
        bound on its cost. The Earth and the Moon alone. A minute or two.
    robust : bool
        Find one thrust plan that still arrives across a spread of errors
        (:func:`solve_robust`), beside the plan as solved: the thrust off by
        ``robust_thrust_pct`` percent, pointing off by ``robust_pointing_deg``
        degrees, a start up to ``robust_delay_hours`` late and an outage of
        ``robust_outage_hours``. Thrusters or one engine, the Earth and the
        Moon alone. About five minutes.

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
    engine: str = "thrusters"
    track_mass: bool = False
    minimize: str = "propellant"
    cross_check: bool = False
    model: str = "cr3bp"
    departure_utc: str = DEFAULT_DEPARTURE_UTC
    real_system: bool = False
    hold_band: bool = False
    moon_field_degree: int = 0
    on_off: bool = False
    robust: bool = False
    robust_thrust_pct: float = 1.0
    robust_pointing_deg: float = 0.5
    robust_delay_hours: float = 1.0
    robust_outage_hours: float = 0.0

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise MissionError("invalid_value", f"There is no model named {self.model!r}.")
        try:
            Epoch.from_utc(self.departure_utc)
        except ValueError as error:
            raise MissionError(
                "invalid_value",
                f"The departure date {self.departure_utc!r} is not a date. "
                "Write it as 2027-01-01 or 2027-01-01T06:30:00.",
            ) from error
        if self.engine not in ENGINES:
            raise MissionError("invalid_value", f"There is no engine named {self.engine!r}.")
        if self.minimize not in MINIMIZE:
            raise MissionError(
                "invalid_value", f"There is nothing named {self.minimize!r} to minimize."
            )
        if self.engine != "thrusters" and self.minimize != "propellant":
            raise MissionError(
                "invalid_value", "Only thrusters can minimize something other than propellant."
            )
        if (
            self.track_mass
            and self.engine != "electric"
            and (self.engine == "instant" or self.minimize == "energy")
        ):
            raise MissionError(
                "invalid_value",
                "The mass can be tracked for thrusters or one engine, minimizing propellant "
                "or flight time.",
            )
        if self.real_system:
            _check_real_system(self)
        if self.moon_field_degree:
            _check_moon_field(self)
        if self.robust:
            _check_robust(self)
        if self.on_off and (self.engine != "single" or self.model != "cr3bp"):
            raise MissionError(
                "invalid_value",
                "An engine that cannot throttle is solved for one engine that points "
                "anywhere, with the Earth and the Moon alone.",
            )
        if self.hold_band and self.engine != "electric":
            raise MissionError(
                "invalid_value", "Only the electric engine has a band of specific impulse to hold."
            )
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

    @property
    def epoch(self) -> Epoch:
        """The date at the orbit's marked start."""
        return Epoch.from_utc(self.departure_utc)

    @property
    def sun_angle_deg(self) -> float | None:
        """The Sun's angle in the rotating frame at the marked start, degrees; None without it."""
        return mean_sun_phase_deg(self.epoch) if self.model == "sun" else None

    def ballistic_model(self) -> SymbolicModel | None:
        """Return the model to fly in: None for the Earth and the Moon alone, else a BCR4BP."""
        if self.model != "sun":
            return None
        return BCR4BP.from_system(sun_phase_deg=float(mean_sun_phase_deg(self.epoch)))

    def field_model(self) -> SymbolicModel:
        """Return the Earth-Moon CR3BP with the Moon's measured gravity, held in its frame."""
        if not self.moon_field_degree:
            raise MissionError("invalid_value", "This mission leaves the Moon's field out.")
        return Perturbed(CR3BP(EARTH_MOON.mu), [rotating_lunar_gravity(self.moon_field_degree)])

    @property
    def carries_mass(self) -> bool:
        """True if the last solve carries the mass, and so keeps to the propellant on board."""
        return self.track_mass or self.engine == "electric"

    @property
    def varied(self) -> bool:
        """True if the last solve is posed differently from the stages that lead to it."""
        return self.engine != "thrusters" or self.minimize != "propellant"

    def problem(
        self,
        *,
        close_corridor: bool | None = None,
        free_departure: bool | None = None,
        variant: bool = True,
        tank: bool | None = None,
        sun: bool | None = None,
        ceiling_ms: float | None = None,
        floor: bool = True,
        moon_field: bool = False,
    ) -> Problem:
        """Pose the mission as an optimal control problem.

        ``ceiling_ms`` holds the electric engine's exhaust velocity between the
        band's floor and this ceiling inside the solve; the cost is then the
        propellant itself. With ``floor`` False the band's floor is relaxed to
        what the engine's thrust alone allows, for the rungs below it.

        Parameters
        ----------
        close_corridor : bool, optional
            Override whether the end state must seal the L2 corridor. Defaults to
            what the destination asks for.
        free_departure : bool, optional
            Override whether the point of departure is free. Defaults to the
            mission's own setting.
        variant : bool
            Pose the chosen engine and cost. False poses thrusters on each axis
            minimizing propellant, the stages that lead to it. The mass, when
            tracked, is carried either way; for the electric engine only by the
            variant.
        tank : bool, optional
            Make the propellant on board a limit the solver keeps to. Defaults
            to True whenever the problem carries the mass; it cannot be True
            when it does not.
        sun : bool, optional
            Fly in the mission's model, with the Sun when it asks for it.
            Defaults to ``variant``; False poses the Earth and the Moon alone,
            the stages that lead to it.
        moon_field : bool
            Give the Moon its measured gravity to ``moon_field_degree``, held in
            the rotating frame, in place of a point mass. Not with the Sun.

        Returns
        -------
        Problem
            Earth-Moon CR3BP, rotating frame, nondimensional.
        """
        if close_corridor is None:
            close_corridor = DESTINATIONS[self.destination].close_corridor
        vehicle = self.vehicle
        electric = variant and self.engine == "electric"
        mass = electric or (self.track_mass and self.engine != "electric")
        if tank is None:
            tank = mass
        if sun is None:
            sun = variant
        if tank and not mass:
            raise MissionError(
                "invalid_value", "The tanks can be a limit only when the mass is carried."
            )
        # With a ceiling the range's floor caps the thrust, so the thrust limit is
        # the engine's own: two limits on the same thrust would coincide.
        accel = (
            (vehicle.thrust_n if ceiling_ms is not None else vehicle.electric_max_thrust_n)
            / vehicle.mass_kg
            if electric
            else vehicle.acceleration_ms2
        )
        return escape_problem(
            orbit=self.start,
            a_max_ms2=accel,
            keepout_km=self.keepout_km,
            max_days=self.max_days,
            close_corridor=close_corridor,
            free_departure=self.free_departure if free_departure is None else free_departure,
            exhaust_velocity_ms=vehicle.exhaust_velocity_ms if mass and not electric else None,
            impulsive=variant and self.engine == "instant",
            single_thruster=variant and self.engine not in ("thrusters", "electric"),
            cost=_COSTS[self.minimize] if variant and not electric else None,
            power_w=vehicle.power_w if electric else None,
            efficiency=vehicle.efficiency,
            initial_mass_kg=vehicle.mass_kg,
            propellant_kg=vehicle.propellant_on_board_kg if tank else None,
            model=self.field_model() if moon_field else self.ballistic_model() if sun else None,
            exhaust_velocity_range_ms=None
            if ceiling_ms is None
            else (
                self.vehicle.band_floor_ms
                if floor
                else RELAXED_FLOOR * self.vehicle.thrust_floor_ms,
                ceiling_ms,
            ),
        )

    def band_ladder(self) -> tuple[tuple[float, bool], ...]:
        """Return the solves by which the band is held: (ceiling in m/s, floor applied).

        One solve at the band's top, started from the answer without a ceiling:
        the engine's ceiling now converges from far away. The band's floor
        applies when it is above what the thrust alone allows; otherwise it is
        relaxed below the thrust limit, so the limit alone holds.
        """
        top = self.vehicle.isp_max_s * STANDARD_GRAVITY_MS2
        return ((top, self.vehicle.band_floor_ms > 1.001 * self.vehicle.thrust_floor_ms),)

    def smooth_problem(self) -> Problem:
        """Pose the electric engine's flight without its mass: one engine, least thrust energy.

        At constant power the best path barely depends on the mass, so this is
        the electric engine's starting point. Rotating frame, nondimensional.
        """
        return escape_problem(
            orbit=self.start,
            a_max_ms2=self.vehicle.electric_max_thrust_n / self.vehicle.mass_kg,
            keepout_km=self.keepout_km,
            max_days=self.max_days,
            close_corridor=DESTINATIONS[self.destination].close_corridor,
            free_departure=self.free_departure,
            single_thruster=True,
            cost=Cost.CONTROL_ENERGY,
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


CROSS_CHECK_TOLERANCE = 1e-3
"""Largest relative difference in cost for the indirect method to agree with the direct one."""


@dataclass(frozen=True)
class CrossCheck:
    """The direct answer solved again by the indirect method, and whether the two agree.

    Attributes
    ----------
    ran : bool
        True if the indirect method applied and was run.
    agrees : bool
        True if it converged to the same cost, within :data:`CROSS_CHECK_TOLERANCE`.
    direct_cost, indirect_cost : float or None
        What was minimized, by each method, in the cost's own units.
    note : str
        The outcome in plain words, or why the method does not apply.
    """

    ran: bool
    agrees: bool
    direct_cost: float | None
    indirect_cost: float | None
    note: str


def cross_check(solution: Solution) -> CrossCheck:
    """Solve a direct answer again by the indirect method and compare the two.

    The indirect method integrates the state and its costates from one end and
    tightens a smoothed thrust law to the exact one. It does not cover a
    trajectory that reaches a path constraint, such as the keep-out zone, a free
    point of departure, or minimum time; then the reason is returned instead.
    """
    try:
        exact = solve_indirect(solution.problem, solution)
    except (IndirectError, ValueError) as failure:
        return CrossCheck(False, False, solution.cost, None, f"Not applicable: {failure}.")
    if not exact.success:
        return CrossCheck(
            True,
            False,
            solution.cost,
            None,
            f"The indirect method did not converge ({exact.status}).",
        )
    gap = abs(exact.cost - solution.cost) / max(abs(solution.cost), 1e-12)
    agrees = gap <= CROSS_CHECK_TOLERANCE
    said = "agrees" if agrees else "does not agree"
    return CrossCheck(
        True,
        agrees,
        solution.cost,
        exact.cost,
        f"The indirect method {said} with the direct one: the costs differ by "
        f"{100 * gap:.2g} percent.",
    )


COAST_YEARS = 10.0
"""How long the coast after the engine is off is flown, in years."""


@dataclass(frozen=True)
class Coast:
    """The flight coasting on after its last burn, in one model.

    Attributes
    ----------
    model : str
        A key of :data:`MODELS`: the model this coast was flown in.
    label : str
        Which model, in plain words, and whether it is the one the flight was
        solved in.
    report : CoastReport
        Whether it comes back, with its path: ``passed`` means it stays away.
    rotating_km : numpy.ndarray or None
        For a coast flown in a model whose states are not in the rotating frame,
        such as the ephemeris, its positions turned into the rotating frame of
        each date, in km, one per stored state. None when the report's own
        positions are rotating.
    """

    model: str
    label: str
    report: CoastReport
    rotating_km: NDArray[np.float64] | None = None


def coasts_after(mission: Mission, solution: Solution) -> tuple[Coast, ...]:
    """Coast a solved flight on for :data:`COAST_YEARS`, in its model and in the other.

    A flight solved without the Sun is also coasted with it, at the mission's
    date, and one solved with the Sun is also coasted without it: the same
    ending, two models. About half a second.
    """
    days = COAST_YEARS * 365.25
    return tuple(
        Coast(key, label, coast_on(solution, days, model=None if key == mission.model else model))
        for key, label, model in _coast_models(mission)
    )


STOP_COUNT = 4
"""How many points of a flight an early stop of the engine is tried from."""


@dataclass(frozen=True)
class Stop:
    """The engine stopped early: the flight coasted on from one of its own points.

    Attributes
    ----------
    day : float
        When the engine stops, in days after departure.
    distance_km : float
        How far the vehicle is from the center of the Earth and the Moon then, in km.
    coasts : tuple of Coast
        The coast from that point for :data:`COAST_YEARS`, in the model the
        flight was solved in and in the other, as :func:`coasts_after` pairs
        them: ``passed`` means it stays away.
    """

    day: float
    distance_km: float
    coasts: tuple[Coast, ...]


def _coast_models(mission: Mission) -> tuple[tuple[str, str, SymbolicModel], ...]:
    """Return the two models a coast is flown in: the solved one first, then the other."""
    sun = BCR4BP.from_system(sun_phase_deg=float(mean_sun_phase_deg(mission.epoch)))
    plain = CR3BP(EARTH_MOON.mu)
    other = "sun" if mission.model == "cr3bp" else "cr3bp"
    models: dict[str, SymbolicModel] = {"sun": sun, "cr3bp": plain}
    return (
        (mission.model, f"{MODELS[mission.model][0]}, as solved", models[mission.model]),
        (other, MODELS[other][0], models[other]),
    )


def stops_after(
    mission: Mission, solution: Solution, report: FeasibilityReport, count: int = STOP_COUNT
) -> tuple[Stop, ...]:
    """Coast a flight on from points before its end, as if the engine had stopped there.

    The points are spread evenly in time from where the flight first passes
    the L2 point's distance, which is where a coast's verdict starts to mean
    something, to just before its end. A flight that never passes it has none.
    Each point is coasted with :func:`orbitect.verify.coast.coast_from` from the
    flown state, in the model the flight was solved in and in the other. About
    0.3 s a coast.
    """
    problem = solution.problem
    scales = problem.scales
    radius = float(np.linalg.norm(CR3BP(EARTH_MOON.mu).lagrange_points()[1]))
    states = np.asarray(report.x, dtype=np.float64)
    distance = np.linalg.norm(states[:, :3], axis=1)
    # A little past the radius, so the first coast does not start on its edge.
    outside = np.flatnonzero(distance > 1.05 * radius)
    if outside.size == 0 or count < 1:
        return ()
    first, last = float(report.t[outside[0]]), float(report.t[-1])
    if not last > first:
        return ()
    duration = float(units.days_to_nd(COAST_YEARS * 365.25, scales))
    models = _coast_models(mission)
    stops: list[Stop] = []
    for when in np.linspace(first, last, count + 1)[:-1]:
        index = max(int(np.searchsorted(report.t, when)), int(outside[0]))
        if distance[index] <= radius:
            continue
        coasts = tuple(
            Coast(
                key,
                label,
                coast_from(
                    model,
                    float(report.t[index]),
                    states[index, :6],
                    duration,
                    return_radius=radius,
                    scales=scales,
                ),
            )
            for key, label, model in models
        )
        stops.append(
            Stop(
                day=float(units.time_to_days(report.t[index] - report.t[0], scales)),
                distance_km=float(units.length_to_km(distance[index], scales)),
                coasts=coasts,
            )
        )
    return tuple(stops)


EPHEMERIS_EXTRA = 'pip install "orbitect[ephemeris]"'
"""The install line for the optional extra that brings the full ephemeris."""

NEAR_MOON_KM = 10_000.0
"""A start orbit that passes closer than this to the Moon's center, in km, gets
the check with the Moon's measured gravity."""

MOON_FIELD_DAYS = 30.0
"""How long the start orbit is flown with the Moon's measured gravity, in days."""

MOON_FIELD_DEGREE = 20
"""Degree and order of the Moon's measured gravity field in that check."""

MOON_FIELD_SAMPLES = 4000
"""Points at which the two flights of that check are compared."""


def ephemeris_available() -> bool:
    """Return True if the optional ephemeris extra is installed: SPICE and JPL's DE440."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("spiceypy", "naif_de440", "naif_leapseconds")
    )


@dataclass(frozen=True)
class MoonFieldCheck:
    """The start orbit flown with the Moon's measured gravity, against a point-mass Moon.

    Attributes
    ----------
    passed : bool
        True if it stays above the Moon's surface.
    verdict : str
        The outcome in plain words.
    days : float
        How long it was flown, in days.
    field_degree : int
        Degree and order of the field.
    lowest_altitude_km : float
        Lowest height above the Moon's mean radius, in km, at the sampled points.
    drift_km : float
        Largest distance between the flight with the field and the same flight
        with the Moon as a point, in km: what the field adds.
    orientation : str
        Which model of the Moon's turning placed the field, in words, with its error.
    field : str
        The field's name, such as GRGM1200A.
    """

    passed: bool
    verdict: str
    days: float
    field_degree: int
    lowest_altitude_km: float
    drift_km: float
    orientation: str
    field: str = "GRGM1200A"


@dataclass(frozen=True)
class EphemerisCheck:
    """A solved answer flown again in the full ephemeris: the bodies where they are on the date.

    The engine cannot yet pose the escape in the ephemeris model, so this is a
    flight of the answer, not a solve in that model.

    Attributes
    ----------
    coast : Coast
        The coast after the last burn for :data:`COAST_YEARS` in the ephemeris,
        with its path turned into the rotating frame at each date.
    moon_field : MoonFieldCheck or None
        The start orbit with the Moon's measured gravity, for a start that passes
        within :data:`NEAR_MOON_KM` of the Moon; None for any other.
    """

    coast: Coast
    moon_field: MoonFieldCheck | None = None


def ephemeris_coast(mission: Mission, solution: Solution) -> Coast:
    """Coast a solved flight on from its last burn in the full ephemeris.

    The last state, in the rotating frame, is placed at its date with
    :meth:`EphemerisModel.from_rotating` (the frame of the Earth and the Moon on
    that date, scaled by their distance then) and coasted with
    :func:`orbitect.verify.coast.coast_from`. A return is judged by the L2
    point's distance from the Earth's center. About 3 s for ten years.
    """
    scales = solution.problem.scales
    days = COAST_YEARS * 365.25
    end = float(solution.t[-1])
    span = float(units.time_to_days(end, scales)) + days + 1.0
    model = EphemerisModel.from_spice(mission.epoch, span)
    start = model.from_rotating(np.asarray(solution.x[-1], dtype=np.float64)[:6], end)
    radius = float(np.linalg.norm(CR3BP(EARTH_MOON.mu).lagrange_points()[1]))
    report = coast_from(
        model,
        end,
        start,
        float(units.days_to_nd(days, scales)),
        return_radius=radius,
        scales=scales,
    )
    # Drawn in the rotating frame of each date, as the other coasts are.
    rotating = np.array(
        [model.to_rotating(x, t)[:3] for t, x in zip(report.t, report.x, strict=True)]
    )
    return Coast(
        "ephemeris",
        "Full ephemeris",
        report,
        np.asarray(units.length_to_km(rotating, scales), dtype=np.float64),
    )


def moon_field_check(mission: Mission) -> MoonFieldCheck | None:
    """Fly the start orbit with the Moon's measured gravity, if it passes near the Moon.

    The orbit is placed at the mission's date in the full ephemeris and flown
    for :data:`MOON_FIELD_DAYS` twice: with the Moon's field to degree
    :data:`MOON_FIELD_DEGREE` (oriented by the IAU rotation model, offline) and
    with the Moon as a point. Returns None for a start that never comes within
    :data:`NEAR_MOON_KM` of the Moon. Under a second.
    """
    orbit = load_orbit(mission.start)
    scales = orbit.system
    moon = np.array([orbit.system.x_secondary, 0.0, 0.0])
    closest = float(
        units.length_to_km(
            closest_approach(CR3BP(EARTH_MOON.mu), orbit.x0, orbit.period, moon), scales
        )
    )
    if closest > NEAR_MOON_KM:
        return None
    days = MOON_FIELD_DAYS
    model = EphemerisModel.from_spice(mission.epoch, days + 1.0)
    term = lunar_gravity(model, days + 1.0, degree=MOON_FIELD_DEGREE, orientation="iau")
    start = model.from_rotating(np.asarray(orbit.x0, dtype=np.float64), 0.0)
    span = (0.0, float(units.days_to_nd(days, scales)))
    times = np.linspace(*span, MOON_FIELD_SAMPLES)
    settings: dict[str, Any] = {"t_eval": times, "rtol": 1e-11, "atol": 1e-13}
    with_field = propagate(Perturbed(model, [term], compiled=True), start, span, **settings)
    as_point = propagate(model, start, span, **settings)
    moon_at = np.array([model.body_state("MOON", t)[:3] for t in with_field.t])
    height = (
        np.asarray(
            units.length_to_km(np.linalg.norm(with_field.x[:, :3] - moon_at, axis=1), scales)
        )
        - MOON_RADIUS_KM
    )
    count = min(len(with_field.t), len(as_point.t))
    drift = float(
        units.length_to_km(
            np.max(np.linalg.norm(with_field.x[:count, :3] - as_point.x[:count, :3], axis=1)),
            scales,
        )
    )
    flown = float(units.time_to_days(with_field.t[-1], scales))
    lowest = float(np.min(height))
    if lowest > 0.0 and flown >= days - 1e-6:
        passed = True
        verdict = (
            f"Stays above the surface for {days:.0f} days, {lowest:,.0f} km at its lowest. "
            f"The Moon's measured gravity moves it up to {drift:,.0f} km from a flight "
            "with the Moon as a point"
        )
    else:
        passed = False
        below = np.flatnonzero(height <= 0.0)
        when = float(units.time_to_days(with_field.t[below[0]], scales)) if below.size else flown
        verdict = f"Hits the Moon on day {when:.1f}, with its measured gravity"
    return MoonFieldCheck(
        passed=passed,
        verdict=verdict,
        days=days,
        field_degree=MOON_FIELD_DEGREE,
        lowest_altitude_km=lowest,
        drift_km=drift,
        orientation="the IAU rotation model, offline, within about 100 m at the surface "
        "of the Moon's true orientation",
        field=str(lunar_field(MOON_FIELD_DEGREE).summary()["name"]),
    )


def ephemeris_check(mission: Mission, solution: Solution) -> EphemerisCheck | None:
    """Fly a solved answer again in the full ephemeris; None without the optional extra."""
    if not ephemeris_available():
        return None
    return EphemerisCheck(ephemeris_coast(mission, solution), moon_field_check(mission))


EARTH_FLOOR_KM = 6478.0
"""Closest a flight in the real solar system may pass the Earth's center, km: 100 km up."""


@dataclass(frozen=True)
class RealSystem:
    """The answer solved again in the real solar system, on its date.

    Attributes
    ----------
    found : bool
        True if the solve in the dated model settled.
    note : str
        What was done, or why it failed, in plain words.
    solution : Solution or None
        The dated solution: inertial states along J2000 axes with a clock.
    report, optimality : FeasibilityReport or None, PontryaginReport or None
        Its two checks.
    rotating_km : numpy.ndarray or None
        Its nodes turned into the rotating frame of each date, km, for drawing.
    t_days : numpy.ndarray or None
        Days from departure of those nodes.
    """

    found: bool
    note: str
    solution: Solution | None = None
    report: FeasibilityReport | None = None
    optimality: PontryaginReport | None = None
    rotating_km: NDArray[np.float64] | None = None
    t_days: NDArray[np.float64] | None = None


def solve_in_real_system(
    mission: Mission, answer: Solution, optimize: Callable[..., Solution]
) -> RealSystem:
    """Carry the answer to its date in DE440 with :func:`carry_problem` and solve it again.

    The keep-out zone moves with the Moon, the Earth keeps a floor of 100 km,
    and the end is the same distance from the moving barycenter. Started from
    the answer without the real system; five to seven minutes for the escape.
    """
    problem = answer.problem
    scales = problem.scales
    span = float(units.time_to_days(answer.t[-1], scales)) * 1.5 + 2.0
    model = EphemerisModel.from_spice(mission.epoch, max(span, mission.max_days + 2.0))
    target_km = float(units.length_to_km(math.sqrt(-problem.terminal[0].value(np.zeros(6)))))
    try:
        dated, start = carry_problem(
            problem,
            model,
            answer,
            path=(
                outside_body(model, "MOON", mission.keepout_km),
                outside_body(model, "EARTH", EARTH_FLOOR_KM),
            ),
            terminal=(beyond_barycenter(model, target_km),),
        )
        solution = optimize(dated, start, "Solving it again in the real solar system")
    except (NoTrajectoryError, ValueError) as error:
        return RealSystem(
            False,
            f"Not solved in the real solar system: {getattr(error, 'detail', None) or error}.",
        )
    report = feasibility_report(solution)
    try:
        optimality = pontryagin_report(solution)
    except ValueError:
        optimality = None
    clock = np.asarray(solution.x, dtype=np.float64)[:, -1]
    rotating = np.array(
        [
            model.to_rotating(np.asarray(x, dtype=np.float64)[:6], float(t))[:3]
            for x, t in zip(solution.x, clock, strict=True)
        ]
    )
    days = np.asarray(units.time_to_days(solution.t - solution.t[0], scales))
    return RealSystem(
        True,
        "Solved again with the Earth, the Moon and the Sun where JPL's DE440 puts them on "
        "the date, started from the answer without them.",
        solution,
        report,
        optimality,
        np.asarray(units.length_to_km(rotating, scales), dtype=np.float64),
        days,
    )


@dataclass(frozen=True)
class RobustPlan:
    """One thrust plan that survives a spread of errors, beside the plan as solved.

    Attributes
    ----------
    result : RobustResult or None
        The engine's answer, with both plans' certificates.
    note : str
        What was done, or why it failed, in plain words.
    """

    result: RobustResult | None
    note: str


def solve_robust_plan(
    mission: Mission, answer: Solution, left: Callable[[], float | None]
) -> RobustPlan:
    """Find a plan that survives the mission's spread of errors with :func:`solve_robust`.

    Started from the answer as solved. Only the first stage runs: the limits
    are drawn in by the worst shortfall found, with a fifth to spare, until
    every case flown keeps them; the second stage, every worst case in one
    solve, did not improve on it for the escape and can take a quarter of an
    hour. Both plans are then flown in 112 test cases. About five minutes.
    """
    spread = Uncertainty.from_units(
        thrust_percent=mission.robust_thrust_pct,
        pointing_deg=mission.robust_pointing_deg,
        delay_hours=mission.robust_delay_hours,
        outage_hours=mission.robust_outage_hours,
    )
    try:
        result = solve_robust(
            answer.problem, spread, nominal=answer, seed=0, max_cases=0, max_seconds=left()
        )
    except (ValueError, RuntimeError) as error:
        return RobustPlan(None, f"No robust plan was found: {error}.")
    if result.plan is None or not result.passed:
        return RobustPlan(
            result,
            "No plan was found that survives every test case: the spread may be more than "
            "a plan that cannot react can absorb.",
        )
    return RobustPlan(
        result,
        "Found by drawing the limits in by the worst shortfall seen, with a fifth to spare, "
        "until every case flown kept them; then both plans were flown in the test cases.",
    )


@dataclass(frozen=True)
class OnOff:
    """The answer solved again for an engine that is only on or off.

    Attributes
    ----------
    result : SwitchedSolution or None
        The engine's answer: the throttled bound and the switched flight.
    note : str
        What was done, or why it failed, in plain words.
    feasible, optimal : bool or None
        The switched flight's phased feasibility and Pontryagin reports.
    """

    result: SwitchedSolution | None
    note: str
    feasible: bool | None = None
    optimal: bool | None = None


def solve_on_off(mission: Mission, answer: Solution, left: Callable[[], float | None]) -> OnOff:
    """Solve the answer again with :func:`solve_switching`, the engine only on or off.

    The throttled problem is solved again from the answer, its throttle rounded
    to on or off, and the switching times chosen by solving each stretch as a
    phase. A minute and a half for the escape at 1.41 N.
    """
    problem = mission.problem(sun=False, tank=mission.carries_mass)
    try:
        switched = solve_switching(
            problem, answer.as_guess(), levels=(0.0, 1.0), max_seconds=left()
        )
    except ValueError as error:
        return OnOff(None, f"Not solved on or off: {error}.")
    if not switched.success or switched.switched is None:
        return OnOff(
            switched,
            "The engine on or off did not converge in the time allowed; the throttled "
            "answer above is the lower bound it would approach.",
        )
    feasible = bool(phased_feasibility_report(switched.switched).passed)
    try:
        optimal: bool | None = bool(phased_pontryagin_report(switched.switched).passed)
    except ValueError:
        optimal = None
    return OnOff(
        switched,
        "Solved again with the engine only on or off: the throttled answer rounded to "
        "on or off, then the moments of switching chosen by the solver.",
        feasible,
        optimal,
    )


@dataclass(frozen=True)
class MoonField:
    """The answer solved again with the Moon's measured gravity, beside the point-mass Moon.

    Attributes
    ----------
    degree : int
        Degree and order of the field.
    found : bool
        True if the solve with the field settled.
    note : str
        What was done, or why it failed, in plain words.
    solution : Solution or None
        The solution with the field, rotating frame, nondimensional.
    report, optimality : FeasibilityReport or None, PontryaginReport or None
        Its two checks.
    lowest_km : float or None
        Its lowest height above the Moon's mean radius at the solved points, km.
    point_lowest_km : float
        The same for the answer with a point-mass Moon, km.
    """

    degree: int
    found: bool
    note: str
    point_lowest_km: float
    solution: Solution | None = None
    report: FeasibilityReport | None = None
    optimality: PontryaginReport | None = None
    lowest_km: float | None = None


def lowest_over_moon_km(solution: Solution) -> float:
    """Return the lowest height of a rotating-frame solution above the Moon's mean radius, km."""
    scales = solution.problem.scales
    moon = np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])
    reach = np.linalg.norm(np.asarray(solution.x, dtype=np.float64)[:, :3] - moon, axis=1)
    return float(units.length_to_km(float(np.min(reach)), scales)) - MOON_RADIUS_KM


def solve_with_moon_field(
    mission: Mission, answer: Solution, optimize: Callable[..., Solution]
) -> MoonField:
    """Solve the answer again with the Moon's measured gravity, started from the answer.

    The field is :func:`~orbitect.models.lunar_orientation.rotating_lunar_gravity`
    to ``mission.moon_field_degree``: the Moon's axes held fixed in the rotating
    frame, without its librations, so it is for design. 33 s for the escape at
    degree 4, 92 s at degree 8.
    """
    degree = mission.moon_field_degree
    point = lowest_over_moon_km(answer)
    problem = mission.problem(sun=False, tank=mission.carries_mass, moon_field=True)
    how = {"mesh": 30, "method": "radau"} if mission.engine == "instant" else {}
    try:
        label = "Adding the Moon's measured gravity"
        solution = optimize(problem, answer.as_guess(), label, **how)
    except NoTrajectoryError as error:
        return MoonField(
            degree,
            False,
            "Not solved with the Moon's measured gravity: "
            f"{getattr(error, 'detail', None) or error}.",
            point,
        )
    report = feasibility_report(solution)
    try:
        optimality = pontryagin_report(solution)
    except ValueError:
        optimality = None
    return MoonField(
        degree,
        True,
        f"Solved again with the Moon's measured gravity (GRGM1200A to degree {degree}), "
        "its axes held in the rotating frame, started from the answer with a point-mass Moon.",
        point,
        solution,
        report,
        optimality,
        lowest_over_moon_km(solution),
    )


@dataclass(frozen=True)
class BandHold:
    """The electric engine held to its band inside the solve, step by step.

    Attributes
    ----------
    top_ms : float
        The band's top, the last ceiling wanted, m/s.
    steps : tuple of tuple
        Each rung tried: its ceiling in m/s, whether it converged, its
        propellant in kg if it did, and whether the band's floor applied. The
        ladder stops at the first that does not converge.
    reached_ms : float or None
        The highest ceiling that converged; None if none did.
    note : str
        What the answer shown holds to, in plain words.
    held : bool
        True if the whole band, floor and top, was held inside the solve.
    """

    top_ms: float
    steps: tuple[tuple[float, bool, float | None, bool], ...]
    reached_ms: float | None
    note: str
    held: bool = False


def _hold_band(
    mission: Mission,
    solution: Solution,
    optimize: Callable[..., Solution],
    tell: Callable[[Progress], None],
    tank: bool,
) -> tuple[Solution, BandHold]:
    """Hold the band inside the solve, started from the answer without a ceiling.

    A solve that does not converge is said, and the answer without the band is
    kept and shown as such, never a silent fallback.
    """
    rungs = mission.band_ladder()
    top = rungs[-1][0]
    steps: list[tuple[float, bool, float | None, bool]] = []
    reached: float | None = None
    floored = False
    mass = mission.vehicle.mass_kg
    for ceiling, with_floor in rungs:
        label = f"Holding the exhaust velocity to {ceiling:,.0f} m/s" + (
            ", with the band's floor" if with_floor else ", the band's floor relaxed"
        )
        tell(Progress("optimize", label))
        try:
            capped = mission.problem(sun=False, tank=tank, ceiling_ms=ceiling, floor=with_floor)
            held = optimize(capped, solution.as_guess(), label)
        except NoTrajectoryError:
            steps.append((ceiling, False, None, with_floor))
            break
        fraction = held.summary().get("propellant_fraction")
        steps.append(
            (ceiling, True, None if fraction is None else float(fraction) * mass, with_floor)
        )
        solution, reached, floored = held, ceiling, with_floor
    whole = rungs[-1][1] == floored and reached is not None and reached >= 0.999 * top
    if reached is None:
        note = (
            f"Did not converge with the band held up to {top:,.0f} m/s. The answer shown "
            "holds to no ceiling: its band is checked after the solve."
        )
    elif whole:
        note = f"Held to the band inside the solve, up to {top:,.0f} m/s."
    else:
        failed = steps[-1][0] if not steps[-1][1] else top
        relaxed = "" if floored else " with the band's floor relaxed"
        note = (
            f"Did not converge at {failed:,.0f} m/s"
            + (" with the band's floor" if steps[-1][3] and not steps[-1][1] else "")
            + f". The answer shown is the last that did, held to {reached:,.0f} m/s{relaxed}, "
            f"short of the whole band up to {top:,.0f} m/s."
        )
    return solution, BandHold(top, tuple(steps), reached, note, whole)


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
    cross_check : CrossCheck or None
        The indirect method's second opinion, when it was asked for.
    coasts : tuple of Coast
        The flight coasting on after its last burn, in its own model and in the
        other: does it stay away?
    stops : tuple of Stop
        The flight coasted on from points before its end, as if the engine had
        stopped there: how much of the thrust leaving needs.
    ephemeris : EphemerisCheck or None
        The answer flown again in the full ephemeris; None without the
        optional extra.
    real_system : RealSystem or None
        The answer solved again in the real solar system, when asked for.
    band : BandHold or None
        The electric engine held to its band inside the solve, when asked for.
    moon_field : MoonField or None
        The answer solved again with the Moon's measured gravity, when asked for.
    on_off : OnOff or None
        The answer solved again with the engine only on or off, when asked for.
    robust : RobustPlan or None
        A plan that survives the spread of errors, when asked for.
    baseline : Baseline or None
        The low-energy baseline beside the answer: the smallest single burn
        that reaches the goal by coasting, with every limit in force. None with
        the Sun, the electric engine, or where it could not be posed.
    """

    mission: Mission
    solution: Solution
    report: FeasibilityReport
    optimality: PontryaginReport | None = None
    cross_check: CrossCheck | None = None
    coasts: tuple[Coast, ...] = ()
    stops: tuple[Stop, ...] = ()
    ephemeris: EphemerisCheck | None = None
    real_system: RealSystem | None = None
    band: BandHold | None = None
    moon_field: MoonField | None = None
    on_off: OnOff | None = None
    robust: RobustPlan | None = None
    baseline: Any = None

    @property
    def delta_v_ms(self) -> float:
        """Delta-v (integral of the thrust acceleration's magnitude), in m/s."""
        return self.solution.delta_v_ms

    @property
    def propellant_kg(self) -> float:
        """Propellant, in kg.

        Burned in the dynamics when the mass is tracked. Otherwise from the
        rocket equation at the vehicle's starting mass, applied to what the
        vehicle spends propellant on: the per-axis effort for a thruster on each
        axis, which burns on each axis it fires, and the delta-v for one engine
        that points anywhere or for instant burns.
        """
        vehicle = self.mission.vehicle
        fraction = self.solution.summary().get("propellant_fraction")
        if fraction is not None:
            return float(fraction) * vehicle.mass_kg
        return propellant_mass(self.spent_ms, vehicle.mass_kg, vehicle.exhaust_velocity_ms)

    @property
    def propellant_left_kg(self) -> float:
        """Propellant still in the tanks at arrival, in kg; negative if there was too little."""
        return self.mission.vehicle.propellant_on_board_kg - self.propellant_kg

    @property
    def effective_exhaust_velocity_ms(self) -> float | None:
        """Delta-v over the log of the mass ratio, in m/s; None unless the mass is carried.

        For the electric engine, whose exhaust velocity changes with its thrust,
        this is the one fixed exhaust velocity that would burn the same propellant.
        """
        fraction = self.solution.summary().get("propellant_fraction")
        if fraction is None or not 0.0 < float(fraction) < 1.0:
            return None
        return self.delta_v_ms / -math.log1p(-float(fraction))

    @property
    def thrust_n(self) -> NDArray[np.float64]:
        """Thrust at each of the solver's nodes, in N.

        A model that carries the mass takes thrust per unit of initial mass, so
        this is exact for it; for one that does not, it is at the starting mass.
        """
        to_ms2 = 1e3 * float(units.accel_to_kms2(1.0, self.solution.problem.scales))
        size = np.linalg.norm(self.solution.u, axis=1) * to_ms2
        return np.asarray(size * self.mission.vehicle.mass_kg)

    @property
    def isp_range_s(self) -> tuple[float, float] | None:
        """Lowest and highest specific impulse the electric engine fires at, in s.

        Over the nodes where it pushes with more than 2 percent of its largest
        thrust. None for any other engine, or if it never fires.
        """
        vehicle = self.mission.vehicle
        if self.mission.engine != "electric":
            return None
        thrust = self.thrust_n
        firing = thrust[thrust > 0.02 * vehicle.electric_max_thrust_n]
        if firing.size == 0:
            return None
        jet_w = vehicle.efficiency * vehicle.power_w
        isp = 2.0 * jet_w / (STANDARD_GRAVITY_MS2 * firing)
        return float(isp.min()), float(isp.max())

    @property
    def isp_in_band(self) -> bool:
        """True unless the electric engine fires outside its band of specific impulse.

        Within 1 percent. The lowest is enforced by the solver as the largest
        thrust; the highest, a smallest thrust while firing, is checked here.
        """
        used = self.isp_range_s
        if used is None:
            return True
        vehicle = self.mission.vehicle
        return 0.99 * vehicle.isp_min_s <= used[0] and used[1] <= 1.01 * vehicle.isp_max_s

    @property
    def enough_propellant(self) -> bool:
        """True if the flight needs no more propellant than is on board.

        Within a millionth of the spacecraft's mass, the tolerance the solver
        keeps to the tanks with: a flight that uses them up exactly passes.
        """
        return self.propellant_left_kg >= -1e-6 * self.mission.vehicle.mass_kg

    @property
    def spent_ms(self) -> float:
        """What the vehicle spends propellant on, in m/s: per-axis effort or delta-v."""
        problem = self.solution.problem
        if problem.control_norm_max is not None or problem.cost is Cost.DELTA_V:
            return self.delta_v_ms
        return float(self.solution.summary()["per_axis_effort_ms"])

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
        """True if every check passed.

        It can be flown, it is a local optimum, the propellant on board is enough,
        and an electric engine stays within its band of specific impulse.
        """
        return (
            self.feasible
            and self.locally_optimal is not False
            and self.enough_propellant
            and self.isp_in_band
        )

    @property
    def verdict(self) -> str:
        """The outcome in plain words."""
        if not self.feasible:
            return "The trajectory did not pass its feasibility checks"
        if not self.enough_propellant:
            return (
                f"The flight needs {self.propellant_kg:,.1f} kg of propellant, more than the "
                f"{self.mission.vehicle.propellant_on_board_kg:,.1f} kg on board"
            )
        if not self.isp_in_band and self.isp_range_s is not None:
            vehicle = self.mission.vehicle
            return (
                f"The engine would fire at up to {self.isp_range_s[1]:,.0f} s specific impulse, "
                f"pushing less than its {vehicle.electric_min_thrust_n:.3g} N at "
                f"{vehicle.isp_max_s:,.0f} s; it cannot throttle that low"
            )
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


LEAST_THRUST_DAYS = 50.0
"""Longest flight the least thrust is found for, days: the level is set in the first week."""

LEAST_THRUST_SECONDS = 240.0
"""Longest a failed electric solve spends finding the least thrust, seconds."""


def least_thrust_for(
    mission: Mission, seed: Solution, max_seconds: float | None = None
) -> LeastThrust | None:
    """Find the least thrust that flies the mission's escape, with :func:`least_thrust`.

    Posed for one engine that points anywhere, without the vehicle's mass (with
    it the question goes wrong: burning propellant only to grow lighter), from
    a converged flight of the same escape. The point of departure is left free
    and the flight held to :data:`LEAST_THRUST_DAYS`: a free start can only
    lower the thrust needed, so the answer is a true lower bound for the
    mission's own start, and the level is set in the first week, so a longer
    flight does not buy it down. Half a minute for the escape from the
    reference halo. Returns None where it does not converge or cannot be posed.
    """
    vehicle = mission.vehicle
    # The level is searched up to twice the problem's own, so pose it at the
    # larger of the two thrusts: the electric engine's may be under half the need.
    problem = escape_problem(
        orbit=mission.start,
        a_max_ms2=max(vehicle.thrust_n, vehicle.electric_max_thrust_n) / vehicle.mass_kg,
        keepout_km=mission.keepout_km,
        max_days=min(mission.max_days, LEAST_THRUST_DAYS),
        close_corridor=DESTINATIONS[mission.destination].close_corridor,
        free_departure=True,
        single_thruster=True,
    )
    limit = LEAST_THRUST_SECONDS if max_seconds is None else min(max_seconds, LEAST_THRUST_SECONDS)
    try:
        found = least_thrust(problem, seed.as_guess(), max_seconds=limit)
    except (ValueError, RuntimeError, TimeLimitReachedError):
        return None
    return found if found.solution.success else None


class LeastThrustError(NoTrajectoryError):
    """No trajectory for the electric engine, with the least thrust the escape needs."""

    def __init__(
        self, detail: str, message: str, least: LeastThrust | None, mass_kg: float
    ) -> None:
        super().__init__(detail, message)
        self.least = least
        self.mass_kg = mass_kg
        self.own_thrust_n: float | None = None


def _electric_failed(
    mission: Mission, error: NoTrajectoryError, least: LeastThrust | None = None
) -> NoTrajectoryError:
    """Say how hard the electric engine can push, what the escape needs, and what to try."""
    vehicle = mission.vehicle
    message = (
        f"No trajectory was found for this electric engine: at {vehicle.power_w:,.0f} W it "
        f"pushes at most {vehicle.electric_max_thrust_n:.3g} N "
        f"(at {vehicle.isp_min_s:,.0f} s specific impulse)."
    )
    numbers = None if least is None else least.summary(mass_kg=vehicle.mass_kg)
    if numbers is not None and numbers["least_thrust_n"] > vehicle.electric_max_thrust_n:
        message += (
            f" This escape needs at least {numbers['least_thrust_n']:.2f} N "
            f"(yours: {vehicle.electric_max_thrust_n:.3g} N), flat out for the first "
            f"{numbers['full_throttle_days']:.1f} days, however long the flight is allowed. "
            "A smaller keep-out zone or a lighter spacecraft lowers it; so does more power."
        )
    else:
        message += " Try leaving at the best point on the orbit, a longer flight or more power."
    failed = LeastThrustError(error.detail, message, least, vehicle.mass_kg)
    failed.own_thrust_n = vehicle.electric_max_thrust_n
    return failed


_POLISH_SECONDS = 300.0
"""Longest the shooting polish of an answer that misses only its end may take, s."""


def _misses_only_its_end(report: Any) -> bool:
    """Return whether a feasibility report fails only on margins at the end.

    Those are the terminal constraints, checked at the flown end state: the
    rows named "...: margin at the end". An answer that fails only there flies
    and keeps every limit along the way; what it misses is where it ends.
    """
    failing = [check for check in report.checks if not check.passed]
    return bool(failing) and all("margin at the end" in check.name for check in failing)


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

    def optimize(problem: Problem, guess: Guess, label: str, **how: Any) -> Solution:
        def refined(latest: Solution, error: float) -> None:
            nodes = int(latest.t.size)
            message = f"{label}: {latest.delta_v_ms:.1f} m/s on {nodes} points"
            tell(Progress("optimize", message, latest.delta_v_ms, nodes))

        solution = solve(problem, guess, max_seconds=left(), callback=refined, **how)
        if solution.status == TIMED_OUT and time_limit_s is not None:
            raise TimeLimitError(time_limit_s)
        if not solution.success:
            if solution.status == UNFLOWN:
                raise NoTrajectoryError(
                    solution.refinement or f"the optimizer stopped with {solution.status}",
                    "No trajectory that flies was found from this start: the optimizer's "
                    "answer passes where the dynamics cannot take it, such as through a "
                    "body between two of its points. The route search tries other starts.",
                )
            raise NoTrajectoryError(f"the optimizer stopped with {solution.status}")
        return solution

    # Each stage is a harder problem started from the answer to the one before:
    # leave from the catalog state, then free the point of departure, then seal
    # the way back, then the chosen engine or cost. Only the last keeps to the
    # tanks: an early stage may need more than the chosen engine will.
    sealing = DESTINATIONS[mission.destination].close_corridor
    stages = ["departure", *(["freed"] if mission.free_departure else [])]
    stages += [*(["sealed"] if sealing else []), *(["varied"] if mission.varied else [])]
    stages += ["sun"] if mission.model == "sun" else []

    def tanked(stage: str) -> bool:
        return stage == stages[-1] and mission.carries_mass

    def tanks_failed(error: NoTrajectoryError, stage: str) -> NoTrajectoryError:
        if not tanked(stage):
            return error
        on_board = mission.vehicle.propellant_on_board_kg
        return NoTrajectoryError(
            error.detail,
            f"No trajectory was found within the {on_board:,.1f} kg of propellant on "
            "board. Try more propellant, a longer flight or leaving at the best point "
            "on the orbit.",
        )

    tell(Progress("guess", "Looking for a first trajectory"))
    departure = mission.problem(
        close_corridor=False, free_departure=False, variant=False, tank=tanked("departure")
    )
    try:
        # The first guess only needs to get out; the tanks are the optimizer's to keep to.
        guess = burn_coast_guess(
            mission.problem(close_corridor=False, free_departure=False, variant=False, tank=False)
        )
    except GuessError as error:
        raise NoTrajectoryError(str(error)) from error
    tell(Progress("optimize", "Optimizing the departure"))
    try:
        solution = optimize(departure, guess, "Optimizing the departure")
        if mission.free_departure:
            tell(Progress("optimize", "Choosing where on the orbit to leave from"))
            freed = mission.problem(close_corridor=False, variant=False, tank=tanked("freed"))
            solution = optimize(freed, solution.as_guess(), "Choosing where to leave")
        if sealing:
            tell(Progress("optimize", "Adding the burn that seals the way back"))
            sealed = mission.problem(close_corridor=True, variant=False, tank=tanked("sealed"))
            solution = optimize(sealed, _sealing_guess(solution, sealed), "Sealing the way back")
    except NoTrajectoryError as error:
        raise tanks_failed(error, stages[-1]) from error
    if mission.varied:
        # The chosen engine or cost, started from the answer for thrusters.
        label = {
            "instant": "Turning it into instant burns",
            "single": "Turning it into one engine",
            "electric": "Turning it into the electric engine",
        }.get(mission.engine, f"Minimizing {MINIMIZE[mission.minimize][0].lower()}")
        how = {"mesh": 30, "method": "radau"} if mission.engine == "instant" else {}
        start = solution.as_guess()
        if mission.engine == "electric":
            # At constant power the best path barely depends on the mass: find it
            # for one engine without the mass, then let the spacecraft get lighter.
            tell(Progress("optimize", "Smoothing the thrust for the electric engine"))
            try:
                smooth = optimize(mission.smooth_problem(), start, "Smoothing the thrust")
            except NoTrajectoryError as error:
                tell(Progress("verify", "Finding the least thrust this escape needs"))
                least = least_thrust_for(mission, solution, left())
                raise _electric_failed(mission, error, least) from error
            start = Guess(smooth.t, np.column_stack([smooth.x, np.ones(smooth.t.size)]), smooth.u)
        tell(Progress("optimize", label))
        try:
            final = mission.problem(sun=False, tank=tanked("varied"))
            solution = optimize(final, start, label, **how)
        except NoTrajectoryError as error:
            failed = tanks_failed(error, "varied")
            if failed is error and mission.engine == "electric":
                tell(Progress("verify", "Finding the least thrust this escape needs"))
                failed = _electric_failed(
                    mission, error, least_thrust_for(mission, solution, left())
                )
            raise failed from error
    band = None
    if mission.hold_band:
        solution, band = _hold_band(mission, solution, optimize, tell, tanked("varied"))
    if mission.model == "sun":
        # The answer without the Sun starts the solve with it.
        tell(Progress("optimize", "Adding the Sun"))
        how = {"mesh": 30, "method": "radau"} if mission.engine == "instant" else {}
        try:
            solution = optimize(
                mission.problem(tank=tanked("sun")), solution.as_guess(), "Adding the Sun", **how
            )
        except NoTrajectoryError as error:
            failed = tanks_failed(error, "sun")
            if failed is error:
                failed = NoTrajectoryError(
                    error.detail,
                    "A trajectory was found without the Sun, but not with it. Try another "
                    "departure date, a longer flight or the Earth and the Moon alone.",
                )
            raise failed from error
    tell(Progress("verify", "Flying it through the propagator to check"))
    report = feasibility_report(solution)
    if _misses_only_its_end(report):
        # Accurate on every interval, yet over a long, unstable flight the small
        # gap grows into a miss at the end. Shooting flies every arc by
        # construction: solve it again that way and keep it if it passes.
        tell(Progress("optimize", "Polishing it by shooting, so it flies to its end"))
        try:
            seconds = left()
            limit = _POLISH_SECONDS if seconds is None else min(seconds, _POLISH_SECONDS)
            polished = polish_by_shooting(solution, max_seconds=limit)
            polished_report = feasibility_report(polished)
        except (PropagationError, SolverError, ValueError):
            polished_report = None
        if polished_report is not None and polished_report.passed:
            solution, report = polished, polished_report
    tell(Progress("verify", "Checking it against the conditions for a local optimum"))
    try:
        optimality = pontryagin_report(solution)
    except ValueError:
        # No multipliers to work from: the answer stands on its feasibility alone.
        optimality = None
    checked = None
    if mission.cross_check:
        tell(Progress("verify", "Solving it again by the indirect method, to compare"))
        checked = cross_check(solution)
    tell(Progress("verify", "Coasting on for ten years, with the Sun and without"))
    coasts = coasts_after(mission, solution)
    tell(Progress("verify", "Stopping the engine early, to see what leaving needs"))
    stops = stops_after(mission, solution, report)
    dated = None
    if ephemeris_available():
        tell(Progress("verify", "Flying it again in the full ephemeris"))
        dated = ephemeris_check(mission, solution)
    real = None
    if mission.real_system:
        tell(Progress("optimize", "Solving it again in the real solar system"))
        real = solve_in_real_system(mission, solution, optimize)
    lumpy = None
    if mission.moon_field_degree:
        tell(Progress("optimize", "Solving it again with the Moon's measured gravity"))
        lumpy = solve_with_moon_field(mission, solution, optimize)
    switched = None
    if mission.on_off:
        tell(Progress("optimize", "Solving it again with the engine only on or off"))
        switched = solve_on_off(mission, solution, left)
    sturdy = None
    if mission.robust:
        tell(Progress("optimize", "Finding a plan that survives the spread of errors"))
        sturdy = solve_robust_plan(mission, solution, left)
    cheapest = None
    if mission.model == "cr3bp" and mission.engine != "electric":
        tell(Progress("verify", "Looking for the smallest burn that gets there by coasting"))
        cheapest = baseline_for(solution)
    return MissionResult(
        mission,
        solution,
        report,
        optimality,
        checked,
        coasts,
        stops,
        dated,
        real,
        band,
        lumpy,
        switched,
        sturdy,
        baseline=cheapest,
    )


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
    closure_km : float
        How far the orbit ends from where it began after one period, flown in
        the model, in km: its own check that it is periodic.
    """

    orbit: PeriodicOrbit
    arclength: float
    stability: Floquet
    moon_closest_km: float
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    closure_km: float = 0.0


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


CLOSURE_LIMIT_KM = 1.0
"""Largest gap between where an orbit begins and where it is one period later, in
km, for it to pass as periodic."""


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
        closure_km=float(units.length_to_km(np.linalg.norm(x[-1, :3] - x[0, :3]), system)),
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


def family_orbits(
    family_id: str,
    *,
    branch: Sequence[int] = (),
    max_members: int = DEFAULT_MEMBERS,
    arclength_nd: float | None = None,
    period_days: float | None = None,
    points: int = 181,
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> list[FamilyMember]:
    """Return orbits of a computed family between the members the walk found.

    The family is followed from the model as for :func:`browse_family` (and
    remembered, so a second call is quick). Then either the orbit at a point of
    the slider, ``arclength_nd`` (``family.member``), or every orbit of the
    family with a period of ``period_days`` (``family.at``), each measured for
    drawing.

    Raises
    ------
    MissionError
        If the family cannot be computed, both or neither of ``arclength_nd`` and
        ``period_days`` is given, a value is out of the family's range, or the
        time limit runs out.
    """
    infos = family_infos()
    if family_id not in infos or not infos[family_id].computable:
        raise MissionError("not_computable", f"There is no computed family named {family_id!r}.")
    if (arclength_nd is None) == (period_days is None):
        raise MissionError(
            "invalid_value", "Ask for one orbit by its place along the family, or by its period."
        )
    watch = _Watch(progress, time_limit_s)
    watch.tell("follow", "Following the family", 0.0)
    family, _ = _follow(infos[family_id], tuple(branch), max_members, watch)
    total = float(family.arclength[-1])
    if arclength_nd is not None:
        if not (math.isfinite(arclength_nd) and 0.0 <= arclength_nd <= total):
            raise MissionError(
                "invalid_value", f"A place along this family is between 0 and {total:.4g}."
            )
        watch.tell("measure", "Finding the orbit at this place along the family", 0.5)
        places = [float(arclength_nd)]
        orbits = [family.member(arclength_nd)]
    else:
        assert period_days is not None
        if not (math.isfinite(period_days) and period_days > 0.0):
            raise MissionError("invalid_value", "A period must be a positive number of days.")
        watch.tell("measure", f"Finding the orbits with a period of {period_days:g} days", 0.5)
        orbits = family.at(period_days=period_days)
        if not orbits:
            raise MissionError(
                "no_orbit", f"No orbit of this family has a period of {period_days:g} days."
            )
        places = [_place_along(family, orbit) for orbit in orbits]
    model = family.model
    return [
        _measure(model, orbit, place, points) for orbit, place in zip(orbits, places, strict=True)
    ]


def _place_along(family: Family, orbit: PeriodicOrbit) -> float:
    """Return where along a family an orbit of it lies: the arclength of its nearest member."""
    gaps = np.linalg.norm(np.asarray(family.x0) - orbit.x0, axis=1)
    return float(family.arclength[int(np.argmin(gaps))])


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


# --- Every way to make one trip: the trade of delta-v against flight time ---------------

ROUTE_KINDS = ("direct", "instant", "scanned", "shooting", "aimed")

SHOOTING_GROWTH = 1000.0
"""Default for the most one shooting arc may multiply a change at its start."""

SHOOTING_GROWTH_RANGE = (10.0, 1e6)
"""Smallest and largest growth over one shooting arc a trade accepts."""
"""The kinds of answer a trade compares, from the most thrust to the least."""

_ROUTES = {
    "direct": (
        "Direct, thrusting",
        "Leave at once under the spacecraft's own thrust, with the thrust plan optimized. "
        "Checked by flying it and against the conditions for a local optimum.",
    ),
    "instant": (
        "Direct, one instant burn",
        "The same, for an engine strong enough to burn in an instant: the least that "
        "leaving at once can cost, whatever the engine.",
    ),
    "scanned": (
        "A small burn, then a long coast",
        "One small burn, found by trying many and shrinking the ones that arrive, then "
        "weeks of coasting while the orbit's own instability carries the spacecraft "
        "away. Flown to check it; not optimized.",
    ),
    "shooting": (
        "A small burn, optimized",
        "The scanned burn for the shortest limit, made as small as it can be by multiple "
        "shooting: the flight cut into arcs short enough for the solver to trust. Flown "
        "to check it, with its own first-order measure of optimality (zero at a local "
        "optimum).",
    ),
    "aimed": (
        "A small burn, aimed",
        "The same kind of route, with the burn worked out from the orbit's unstable "
        "manifold instead of searched for. Flown to check it; not optimized.",
    ),
}

# The scan's grid of burn sizes, in m/s, and the points round the orbit it tries.
_SCAN_MS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
_SCAN_WAITS = 16
# Longest the multiple-shooting refinement may run, in seconds, and the size of its
# first-order measure below which the answer counts as a local optimum.
_SHOOTING_SECONDS = 300.0
_OPTIMALITY_TOLERANCE = 1e-3
# Trials for each step of shrinking a scanned burn.
_SHRINK_TRIALS = 24
# With the zone gone a direct solve needs a gentler start than the answer with
# it: the zone is shrunk to these fractions of its radius in turn, then removed.
_ZONE_STEPS = (0.65, 0.13)
# Longest any one solve of a trade may run, in seconds.
_SOLVE_SECONDS = 150.0
# The instant-burn solves run from several starts each, and may take longer.
_INSTANT_SECONDS = 300.0


@dataclass(frozen=True)
class SunFlight:
    """A burn aimed without the Sun, flown again with it.

    Attributes
    ----------
    passed : bool
        True if it still arrives within the same limit on flight time.
    flight_days : float
        Days to arrival if it arrives, else to where the flight was stopped.
    verdict : str
        What happened, in plain words.
    """

    passed: bool
    flight_days: float
    verdict: str


@dataclass(frozen=True)
class RoutePoint:
    """One way to make the trip: what it costs, how long it takes, and whether it checks out.

    Attributes
    ----------
    flight_days : float
        Flight time, in days.
    delta_v_ms : float
        Delta-v, in m/s.
    propellant_kg : float
        Propellant from the rocket equation for the mission's vehicle, in kg.
    passed : bool
        True if every check made on it passed.
    verdict : str
        What was checked, and the outcome, in plain words.
    detail : str
        How the trip is flown, in a sentence.
    limit_days : float or None
        The flight time that was allowed when this point was looked for, where
        the point answers such a limit.
    arc_starts_days : tuple of float or None
        For an answer by multiple shooting, when each of its arcs starts, in days
        after departure, the first at zero. None for every other kind.
    with_sun : SunFlight or None
        For an aimed burn, the same burn at the same time flown with the Sun at
        the trip's date. None for every other kind.
    """

    flight_days: float
    delta_v_ms: float
    propellant_kg: float
    passed: bool
    verdict: str
    detail: str
    limit_days: float | None = None
    arc_starts_days: tuple[float, ...] | None = None
    with_sun: SunFlight | None = None


@dataclass(frozen=True)
class RouteSeries:
    """One kind of answer, with the keep-out zone or without it.

    Attributes
    ----------
    kind : str
        One of :data:`ROUTE_KINDS`.
    zone : bool
        Whether the keep-out zone around the Moon was in force.
    label, description : str
        The kind in plain words.
    points : tuple of RoutePoint
        The answers found, by flight time. Empty if there are none.
    note : str
        Why there are no answers, or a caution about the ones there are. Empty
        if there is nothing to add.
    seconds : float
        How long the series took to compute.
    """

    kind: str
    zone: bool
    label: str
    description: str
    points: tuple[RoutePoint, ...]
    note: str = ""
    seconds: float = 0.0


@dataclass(frozen=True)
class RouteTrade:
    """Every kind of answer for one trip, each with the keep-out zone and without.

    Attributes
    ----------
    mission : Mission
        The start, the destination, the vehicle and the zone's radius.
    flight_days : tuple of float
        The limits on flight time the low-energy routes were looked for at.
    series : tuple of RouteSeries
        Two for each kind in :data:`ROUTE_KINDS`: with the zone, then without.
    shooting_growth : float
        The most one shooting arc was allowed to multiply a change at its start.
    """

    mission: Mission
    flight_days: tuple[float, ...]
    series: tuple[RouteSeries, ...]
    shooting_growth: float = SHOOTING_GROWTH

    @property
    def kinds(self) -> tuple[str, ...]:
        """The kinds of answer that were looked for, in the order of :data:`ROUTE_KINDS`."""
        return tuple(kind for kind in ROUTE_KINDS if any(s.kind == kind for s in self.series))

    def cheapest(self, zone: bool) -> RoutePoint | None:
        """Return the checked answer with the least delta-v, with the zone or without."""
        passing = [
            point
            for series in self.series
            if series.zone == zone
            for point in series.points
            if point.passed
        ]
        return min(passing, key=lambda point: point.delta_v_ms, default=None)


def _solved_point(mission: Mission, solution: Solution, detail: str) -> RoutePoint:
    """Check an optimized answer with both reports and return it as a point."""
    report = feasibility_report(solution)
    try:
        optimality: PontryaginReport | None = pontryagin_report(solution)
    except ValueError:
        optimality = None
    checked = MissionResult(mission, solution, report, optimality)
    return RoutePoint(
        flight_days=checked.duration_days,
        delta_v_ms=checked.delta_v_ms,
        propellant_kg=checked.propellant_kg,
        passed=checked.passed,
        verdict=checked.verdict,
        detail=detail,
    )


def _zone_margin_km(solution: Solution) -> float | None:
    """Return how far outside the keep-out zone a flown answer stays, in km; None with no zone."""
    for row in feasibility_report(solution).rows():
        if str(row["name"]).startswith("Lunar keepout"):
            return float(row["value"])
    return None


def _burn_points(
    mission: Mission,
    scan: BurnScan,
    found: Sequence[BurnCandidate],
    limits: Sequence[float],
    with_sun: Sequence[SunFlight] | None = None,
) -> tuple[RoutePoint, ...]:
    """Return a scan's burns, one for each limit on flight time, as points."""
    vehicle = mission.vehicle
    points: dict[tuple[float, float], RoutePoint] = {}
    suns = [None] * len(found) if with_sun is None else list(with_sun)
    for row, limit, sun in zip(scan.rows(found), limits, suns, strict=True):
        delta_v, days = float(row["delta_v_ms"]), float(row["flight_days"])  # type: ignore[arg-type]
        minutes = 60.0 * float(row["burn_hours"])  # type: ignore[arg-type]
        arrived = row["outcome"] == "reached"
        key = (round(delta_v, 9), round(days, 6))
        # A longer limit can return the same burn; it is one answer.
        points.setdefault(
            key,
            RoutePoint(
                flight_days=days,
                delta_v_ms=delta_v,
                propellant_kg=propellant_mass(
                    delta_v, vehicle.mass_kg, vehicle.exhaust_velocity_ms
                ),
                passed=arrived,
                verdict=(
                    "Flown through the propagator: it arrives. Not optimized"
                    if arrived
                    else "Flown through the propagator: it does not arrive"
                ),
                detail=(
                    f"One burn of {minutes:,.1f} minutes on day "
                    f"{float(row['burn_start_days']):.1f}, then a coast"  # type: ignore[arg-type]
                ),
                limit_days=limit,
                with_sun=sun,
            ),
        )
    return tuple(sorted(points.values(), key=lambda point: point.flight_days))


def _sun_flight(
    candidate: BurnCandidate,
    limit_days: float,
    scales: UnitScales,
    idle: BurnCandidate | None = None,
) -> SunFlight:
    """Return an aimed burn flown with the Sun, as a plain pass or fail.

    ``idle`` is the same start flown with the Sun and no burn. When it arrives
    too, the verdict says so: the Sun, not the burn, carries the vehicle away.
    """
    days = float(units.time_to_days(candidate.flight_time, scales))
    if candidate.reached:
        verdict = f"With the Sun it arrives, in {days:.1f} days"
        if idle is not None and idle.reached:
            alone = float(units.time_to_days(idle.flight_time, scales))
            verdict += (
                f", but so does the orbit with no burn at all, in {alone:.1f} days: "
                "the Sun, not the burn, decides this route"
            )
        return SunFlight(True, days, verdict)
    broken = f"With the Sun it breaks a limit on day {days:.1f}: {candidate.outcome}"
    why = {
        "timeout": f"With the Sun it does not arrive within {limit_days:g} days",
        "failed": "With the Sun the flight could not be followed to the end",
    }.get(candidate.outcome, broken)
    return SunFlight(False, days, why)


def check_flight_days(flight_days: Sequence[float]) -> tuple[float, ...]:
    """Return a trade's limits on flight time in order, or raise if one is out of range."""
    limits = tuple(sorted(float(days) for days in flight_days))
    low, high = MAX_DAYS_RANGE
    if not limits or not all(math.isfinite(d) and low <= d <= high for d in limits):
        raise MissionError(
            "invalid_value",
            f"Each limit on flight time must be between {low:.0f} and {high:.0f} days.",
        )
    return limits


def check_shooting_growth(growth: float) -> float:
    """Return a shooting arc's growth limit if a trade accepts it.

    Raises
    ------
    MissionError
        If it is outside :data:`SHOOTING_GROWTH_RANGE`.
    """
    low, high = SHOOTING_GROWTH_RANGE
    if not (math.isfinite(growth) and low <= growth <= high):
        raise MissionError(
            "invalid_value",
            f"The growth over one shooting arc must be between {low:,.0f} and {high:,.0f}.",
        )
    return growth


def compare_routes(
    mission: Mission | None = None,
    *,
    flight_days: Sequence[float] = (60.0, 80.0, 100.0, 120.0, 150.0),
    kinds: Sequence[str] = ROUTE_KINDS,
    zones: Sequence[bool] = (True, False),
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
    shooting_growth: float = SHOOTING_GROWTH,
) -> RouteTrade:
    """Find every kind of answer for one trip, each with the keep-out zone and without.

    Four kinds, from the most thrust to the least:

    ``direct``
        Leave at once under continuous thrust, optimized by collocation and
        checked by both reports. Without the zone the solve is started from the
        answer with it, with the zone shrunk first and then removed.
    ``instant``
        The same with one engine whose burns act in an instant: the floor for
        leaving at once.
    ``scanned``
        One small burn and a long coast, found by :func:`orbitect.optimize.scan_burns`
        and shrunk for each limit on flight time by ``BurnScan.trade``.
    ``aimed``
        The same kind of route with the burn computed from the orbit's unstable
        manifold by :func:`orbitect.optimize.map_departures`.

    A kind that has no answer, or whose search fails or runs out of time, still
    has its series, with the reason in its ``note``.

    Parameters
    ----------
    mission : Mission, optional
        The trip: start orbit, destination, vehicle and the zone's radius.
        Defaults to the reference escape.
    flight_days : sequence of float
        Limits on flight time for the two low-energy kinds, in days. The longest
        is also how long their coasts may last.
    kinds : sequence of str
        Which kinds of answer to look for; any of :data:`ROUTE_KINDS`.
    zones : sequence of bool
        True for the answers with the keep-out zone, False for those without.
        Both by default. The answers without it start from those with it, so
        asking for them alone finds fewer.
    progress : callable, optional
        Called with a :class:`Progress` as each series starts and as its search
        goes.
    time_limit_s : float, optional
        Stop looking once this many seconds have passed. Series not reached by
        then say so in their notes.
    shooting_growth : float
        For the ``shooting`` kind: the most one arc may multiply a change at its
        start (no unit), which sets where :func:`orbitect.optimize.shooting_mesh`
        cuts the flight. Smaller means more, shorter arcs. Between
        :data:`SHOOTING_GROWTH_RANGE`.

    Returns
    -------
    RouteTrade

    Raises
    ------
    MissionError
        If a limit on flight time is out of range, or a kind is not one of
        :data:`ROUTE_KINDS`.
    """
    mission = Mission() if mission is None else mission
    limits = check_flight_days(flight_days)
    check_shooting_growth(shooting_growth)
    kinds = (
        tuple(kind for kind in ROUTE_KINDS if kind in kinds)
        if set(kinds) <= set(ROUTE_KINDS)
        else ()
    )
    if not kinds or not zones:
        raise MissionError(
            "invalid_value",
            f"A trade compares one or more of {ROUTE_KINDS}, with or without the zone.",
        )
    orbit = load_orbit(mission.start)
    scales = orbit.system
    # Aimed burns are flown again with the Sun, placed by the trip's date.
    sun_model = BCR4BP.from_system(sun_phase_deg=float(mean_sun_phase_deg(mission.epoch)))
    day = float(units.days_to_nd(1.0, scales))
    meters_per_second = float(units.velocity_to_nd(1e-3, scales))
    began = time.monotonic()
    total = len(kinds) * len(zones)
    series: list[RouteSeries] = []

    def left() -> float | None:
        if time_limit_s is None:
            return None
        return time_limit_s - (time.monotonic() - began)

    def capped(seconds: float) -> float:
        remaining = left()
        return seconds if remaining is None else max(1.0, min(seconds, remaining))

    said = "Starting"

    def tell(message: str, within: float = 0.0) -> None:
        nonlocal said
        said = message
        if progress is not None:
            progress(Progress("trade", message, fraction=(len(series) + within) / total))

    def refined(_: Solution, __: float) -> None:
        # Called by a solve after each mesh refinement. Saying the same thing
        # again lets whoever is listening stop the trade between refinements.
        if progress is not None:
            progress(Progress("trade", said, fraction=len(series) / total))

    def posed(zone: bool, **settings: Any) -> Problem:
        return escape_problem(
            orbit=mission.start,
            a_max_ms2=mission.vehicle.acceleration_ms2,
            keepout_km=mission.keepout_km if zone else None,
            close_corridor=DESTINATIONS[mission.destination].close_corridor,
            **settings,
        )

    def add(
        kind: str, zone: bool, started: float, points: Sequence[RoutePoint], note: str
    ) -> None:
        if kind not in kinds:
            return
        label, description = _ROUTES[kind]
        elapsed = time.monotonic() - started
        series.append(RouteSeries(kind, zone, label, description, tuple(points), note, elapsed))

    def out_of_time() -> bool:
        remaining = left()
        return remaining is not None and remaining <= 0.0

    def unzoned(
        seed: Solution,
        settings: dict[str, Any],
        how: dict[str, Any],
        steps: Sequence[float],
        seconds: float,
        finish: bool,
    ) -> tuple[Solution, str]:
        """Solve without the zone, starting from an answer with it.

        The zone is shrunk step by step, each solve starting from the one
        before, and then removed. If the solve without it does not settle, or
        ``finish`` is False, a stepped answer that stays clear of its smaller
        zone stands in: the zone does not shape that flight, so it obeys every
        rule of the trip without one. The note says when that is the case.
        """
        last, radius = seed, mission.keepout_km
        for fraction in steps:
            smaller = max(MOON_RADIUS_KM, fraction * mission.keepout_km)
            shrunk = escape_problem(
                orbit=mission.start,
                a_max_ms2=mission.vehicle.acceleration_ms2,
                keepout_km=smaller,
                close_corridor=DESTINATIONS[mission.destination].close_corridor,
                **settings,
            )
            step = solve(
                shrunk, last.as_guess(), max_seconds=capped(seconds), callback=refined, **how
            )
            if step.success:
                last, radius = step, smaller
        margin = None if last is seed else _zone_margin_km(last)
        clear = margin is not None and margin > 1.0
        if finish or not clear:
            answer = solve(
                posed(False, **settings),
                last.as_guess(),
                max_seconds=capped(seconds),
                callback=refined,
                **how,
            )
            if answer.success or not clear:
                return answer, ""
        return last, (
            f"Found with the zone shrunk to {radius:,.0f} km. The flight stays "
            f"{margin:,.0f} km outside that, so the zone does not shape it: the same "
            "flight obeys every rule of the trip with no zone at all."
        )

    late = "Not looked for: the time allowed ran out first."
    where = {True: "with the keep-out zone", False: "without the keep-out zone"}

    # --- Direct, thrusting: with the zone, then without, started from the first.
    direct: dict[bool, Solution | None] = {True: None, False: None}
    for zone in zones if {"direct", "instant"} & set(kinds) else ():
        started = time.monotonic()
        if "direct" in kinds:
            tell(f"Direct exit {where[zone]}")
        if out_of_time():
            add("direct", zone, started, [], late)
            continue
        note = ""
        try:
            problem = posed(zone, max_days=mission.max_days)
            before = direct[True]
            if zone or before is None:
                guess = burn_coast_guess(problem)
                answer = solve(
                    problem, guess, max_seconds=capped(_SOLVE_SECONDS), callback=refined
                )
            else:
                answer, note = unzoned(
                    before, {"max_days": mission.max_days}, {}, _ZONE_STEPS, _SOLVE_SECONDS, True
                )
            if answer.success:
                direct[zone] = answer
                thrust = mission.vehicle.thrust_n
                detail = f"Thrusting at up to {thrust:g} N on each axis, then coasting"
                add("direct", zone, started, [_solved_point(mission, answer, detail)], note)
                continue
            note = f"The optimizer did not settle on an answer ({answer.status})."
        except (GuessError, SolverError, ValueError) as failure:
            note = f"No answer of this kind was found: {failure}."
        add("direct", zone, started, [], note)

    # --- Direct, one instant burn. With the zone it starts from the thrusting
    # answer; without, from its own answer with the zone, shrinking the zone first.
    instant: Solution | None = None
    for zone in zones if "instant" in kinds else ():
        started = time.monotonic()
        tell(f"Instant burn {where[zone]}")
        seed = direct[True] if zone else instant
        if out_of_time():
            add("instant", zone, started, [], late)
            continue
        if seed is None:
            add("instant", zone, started, [], "Needs the answer with the zone to start from.")
            continue
        note = ""
        try:
            settings: dict[str, Any] = {
                "max_days": mission.max_days,
                "impulsive": True,
                "single_thruster": True,
            }
            how: dict[str, Any] = {"mesh": 30, "method": "radau"}
            if zone:
                answer = solve(
                    posed(zone, **settings),
                    seed.as_guess(),
                    max_seconds=capped(_INSTANT_SECONDS),
                    callback=refined,
                    **how,
                )
            else:
                answer, note = unzoned(
                    seed, settings, how, _ZONE_STEPS[:1], _INSTANT_SECONDS, False
                )
            if answer.success:
                if zone:
                    instant = answer
                burns = answer.summary().get("burns", [])
                sizes = ", ".join(
                    f"{burn['size_ms']:.1f} m/s on day {burn['t_days']:.1f}" for burn in burns
                )
                count = "One burn" if len(burns) == 1 else f"{len(burns)} burns"
                point = _solved_point(mission, answer, f"{count}: {sizes}")
                add("instant", zone, started, [point], note)
                continue
            note = f"The optimizer did not settle on an answer ({answer.status})."
        except (SolverError, ValueError) as failure:
            note = f"No answer of this kind was found: {failure}."
        add("instant", zone, started, [], note)

    # --- A small burn, then a long coast: scanned, then shrunk for each limit.
    seeds: dict[bool, tuple[Problem, BurnScan, BurnCandidate, float]] = {}
    growth = floquet(CR3BP(scales.mu), orbit.x0, orbit.period, directions=False).growth
    shrink = 1.0 / growth if growth > 1.05 else 0.7
    for zone in zones if "scanned" in kinds else ():
        started = time.monotonic()
        tell(f"Small burns {where[zone]}")
        if out_of_time():
            add("scanned", zone, started, [], late)
            continue
        note = ""
        points: tuple[RoutePoint, ...] = ()
        try:
            problem = posed(zone, max_days=limits[-1])

            def scanned(update: ProgressUpdate, zone: bool = zone) -> None:
                tell(
                    f"Small burns {where[zone]}: {update.done} flown",
                    0.5 * (update.fraction or 0.0),
                )

            scan = scan_burns(
                problem,
                delta_vs=np.array(_SCAN_MS) * meters_per_second,
                waits=np.linspace(0.0, orbit.period, _SCAN_WAITS, endpoint=False),
                max_seconds=left(),
                progress=scanned,
            )
            arrivals = scan.arrivals()
            if arrivals:
                reachable = [d for d in limits if any(c.flight_time <= d * day for c in arrivals)]
                tell(f"Shrinking the burns that arrive {where[zone]}", 0.5)
                found = scan.trade(
                    np.array(reachable) * day, shrink=shrink, max_trials=_SHRINK_TRIALS
                )
                points = _burn_points(mission, scan, found, reachable)
                seeds[zone] = (problem, scan, found[0], reachable[0])
                note = (
                    f"{len(arrivals)} of {len(scan.candidates)} burns tried arrive. The search "
                    "is local: each point is a burn that works, not the least that could."
                )
            else:
                ended = Counter(candidate.outcome for candidate in scan.candidates)
                most, share = ended.most_common(1)[0]
                note = (
                    f"None of the {len(scan.candidates)} burns tried arrives: {share} ended "
                    f"as '{most}'."
                )
            if not scan.complete:
                note += " The scan stopped at the time allowed, before trying every burn."
        except (ScanError, ValueError) as failure:
            note = f"No answer of this kind was found: {failure}."
        add("scanned", zone, started, points, note)

    # --- The scanned burn for the shortest limit, optimized by multiple shooting.
    for zone in zones if "shooting" in kinds else ():
        started = time.monotonic()
        tell(f"Optimizing a small burn {where[zone]}")
        if out_of_time():
            add("shooting", zone, started, [], late)
            continue
        if zone not in seeds:
            reason = (
                "Needs a scanned burn to start from; ask for the scanned kind too."
                if "scanned" not in kinds
                else "No scanned burn arrives to start from."
            )
            add("shooting", zone, started, [], reason)
            continue
        _, scan, candidate, limit = seeds[zone]
        note = ""
        points = ()
        try:
            burns = posed(zone, max_days=limit, impulsive=True, single_thruster=True)
            start = scan.guess(candidate)
            mesh = shooting_mesh(burns, start, growth=shooting_growth)
            optimized = solve_shooting(
                burns.replace(time_tiebreak=0.0),
                start,
                mesh=mesh,
                max_seconds=capped(_SHOOTING_SECONDS),
            )
            report = feasibility_report(optimized, samples=200)
            measure = float(optimized.summary()["optimality"])
            optimal = measure < _OPTIMALITY_TOLERANCE
            passed = report.passed and optimal
            if passed:
                verdict = "The trajectory can be flown and is a local optimum"
            elif report.passed:
                verdict = "The trajectory can be flown, but is not shown to be a local optimum"
            else:
                verdict = "The trajectory did not pass its feasibility checks"
            days = float(optimized.summary()["flight_days"])
            delta_v = optimized.delta_v_ms
            points = (
                RoutePoint(
                    flight_days=days,
                    delta_v_ms=delta_v,
                    propellant_kg=propellant_mass(
                        delta_v, mission.vehicle.mass_kg, mission.vehicle.exhaust_velocity_ms
                    ),
                    passed=passed,
                    verdict=verdict,
                    detail=(
                        f"Optimized by multiple shooting on {optimized.summary()['arcs']} arcs; "
                        f"first-order measure {measure:.1e} (zero at a local optimum)"
                    ),
                    limit_days=limit,
                    arc_starts_days=tuple(float(f) * days for f in mesh[:-1]),
                ),
            )
            note = (
                f"The {limit:g}-day scanned burn, optimized. Shooting has no costates, so "
                "its own first-order measure stands in for Pontryagin's report."
            )
        except (SolverError, ValueError) as failure:
            note = f"Multiple shooting found no answer: {failure}."
        add("shooting", zone, started, points, note)

    # --- A small burn, aimed by the orbit's unstable manifold.
    for zone in zones if "aimed" in kinds else ():
        started = time.monotonic()
        tell(f"Aimed burns {where[zone]}")
        if out_of_time():
            add("aimed", zone, started, [], late)
            continue
        note = ""
        points = ()
        try:
            problem = posed(zone, max_days=limits[-1])
            departures = map_departures(problem, orbit.period, max_seconds=left())
            # The theory aims small burns only: the longer limits.
            aims = [d for d in limits if departures.aims(d * day)]
            if aims:
                # As DepartureMap.trade: the smallest aim that arrives in time.
                kept: list[tuple[float, Aim, BurnCandidate]] = []
                for limit in aims:
                    for aim in departures.aims(limit * day)[:8]:
                        candidate = departures.fly(aim, limit * day)
                        if candidate.reached:
                            kept.append((limit, aim, candidate))
                            break
                # Each kept burn flown again with the Sun, at the trip's date.
                tell(f"Aimed burns {where[zone]}, flown again with the Sun")
                sunny = posed(zone, max_days=limits[-1], model=sun_model)
                # The baseline: no burn at all, which the Sun alone may carry away.
                idle = None
                if kept:
                    _, first_aim, _ = kept[0]
                    idle = departures.fly(
                        replace(first_aim, delta_v=1e-12), limits[-1] * day, problem=sunny
                    )
                suns = [
                    _sun_flight(
                        departures.fly(aim, limit * day, problem=sunny), limit, scales, idle
                    )
                    for limit, aim, _ in kept
                ]
                found = [candidate for _, _, candidate in kept]
                flown = BurnScan(problem, tuple(found), limits[-1] * day)
                points = _burn_points(mission, flown, found, [limit for limit, _, _ in kept], suns)
            arrive = int(np.count_nonzero(departures.reached))
            note = (
                f"{arrive} of {departures.reached.size} trajectories that leave the orbit "
                "arrive. Burns are aimed only where the theory holds, for long flights."
            )
            if not aims:
                note = (
                    f"{arrive} of {departures.reached.size} trajectories that leave the orbit "
                    "arrive, so there is no burn to aim."
                    if arrive == 0
                    else note + " None of the limits on flight time is long enough."
                )
        except (ScanError, ValueError) as failure:
            note = f"No answer of this kind was found: {failure}."
        add("aimed", zone, started, points, note)

    tell("Done", 0.0)
    order = {kind: index for index, kind in enumerate(ROUTE_KINDS)}
    series.sort(key=lambda item: (order[item.kind], not item.zone))
    return RouteTrade(mission, limits, tuple(series), shooting_growth)


# --- Between Earth orbits, for an Earth-centered page --------------------------------

EARTH_ORBITS: dict[str, tuple[str, float]] = {
    "leo": ("Low Earth orbit, 400 km up", 400.0),
    "meo": ("Navigation satellites' orbit, 20,200 km up", 20_200.0),
    "geo": ("Geostationary orbit, 35,786 km up", 35_786.0),
}
"""Circular orbits a person can pick by name: a label and the altitude in km."""

EARTH_ALTITUDE_RANGE = (160.0, 400_000.0)
"""Lowest and highest circular orbit the Earth page takes, altitude in km."""

EARTH_ACCELERATIONS_MS2 = (1e-4, 1e-3, 1e-2)
"""Thrust accelerations of the low-thrust options, m/s^2: an electric engine
on a heavy satellite, a light one, and a strong one."""

PORKCHOP_CELLS = 48
"""Cells along each axis of the porkchop plot."""

SPIRAL_POINTS = 1200
"""Most points of a drawn spiral."""


@dataclass(frozen=True)
class EarthTrip:
    """A transfer between two circular orbits around the Earth, in one plane.

    Attributes
    ----------
    from_altitude_km, to_altitude_km : float
        Heights of the two orbits above the Earth's equatorial radius, in km.
        The second is the higher.
    mass_kg : float
        The vehicle's mass at the start, in kg.
    chemical_isp_s, electric_isp_s : float
        Specific impulse of the engine for burns and of the electric engine, s.
    lead_deg : float
        How far ahead of the vehicle, in degrees, a target on the second orbit
        is at the start; it sets the porkchop plot.

    Raises
    ------
    MissionError
        If a value is out of range.
    """

    from_altitude_km: float = 400.0
    to_altitude_km: float = 35_786.0
    mass_kg: float = 1000.0
    chemical_isp_s: float = 320.0
    electric_isp_s: float = 1800.0
    lead_deg: float = 0.0

    def __post_init__(self) -> None:
        low, high = EARTH_ALTITUDE_RANGE
        for value in (self.from_altitude_km, self.to_altitude_km):
            if not (math.isfinite(value) and low <= value <= high):
                raise MissionError(
                    "invalid_value",
                    f"Each orbit's height must be between {low:,.0f} and {high:,.0f} km.",
                )
        if not self.to_altitude_km > self.from_altitude_km:
            raise MissionError("invalid_value", "The second orbit must be higher than the first.")
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0.0):
            raise MissionError("invalid_value", "The mass must be positive.")
        for isp in (self.chemical_isp_s, self.electric_isp_s):
            if not (math.isfinite(isp) and 50.0 <= isp <= 20_000.0):
                raise MissionError(
                    "invalid_value", "Each specific impulse must be between 50 and 20,000 s."
                )
        if not math.isfinite(self.lead_deg):
            raise MissionError("invalid_value", "The target's lead must be a number of degrees.")

    @property
    def r1_km(self) -> float:
        """Radius of the first orbit, km."""
        return EARTH.radius_km + self.from_altitude_km

    @property
    def r2_km(self) -> float:
        """Radius of the second orbit, km."""
        return EARTH.radius_km + self.to_altitude_km


@dataclass(frozen=True)
class EarthPath:
    """One option drawn in the orbit plane, Earth-centered and inertial, in km."""

    name: str
    position_km: NDArray[np.float64]
    revolutions: float


QLAW_ACCELERATION_MS2 = 1e-2
"""Thrust acceleration of the Q-law preview, m/s^2: the strongest spiral's."""


@dataclass(frozen=True)
class EarthPreview:
    """A quick low-thrust flight by the Q-law, a feedback law: a preview, not an optimum.

    Attributes
    ----------
    acceleration_ms2 : float
        Its thrust acceleration, m/s^2.
    summary : dict
        The flight's ``summary()`` in m/s and days.
    position_km : numpy.ndarray
        Its path in the orbit plane, Earth-centered and inertial, km.
    """

    acceleration_ms2: float
    summary: dict[str, Any]
    position_km: NDArray[np.float64]


@dataclass(frozen=True)
class EarthTrade:
    """Every way between two circular Earth orbits, drawn, with a porkchop plot.

    Attributes
    ----------
    trip : EarthTrip
    trade : CircularTrade
        The engine's trade: closed forms, and solves with their checks if asked.
    paths : tuple of EarthPath
        Each closed-form option drawn in the orbit plane.
    porkchop : Porkchop
        Two-burn transfers to a target on the second orbit, by departure time
        and flight time, in km, km/s and seconds.
    preview : EarthPreview or None
        The Q-law's flight at :data:`QLAW_ACCELERATION_MS2`, None if it failed.
    burns : dict
        Each closed-form transfer's ``summary()`` by option name (Hohmann and
        bi-elliptic): its burns in m/s.
    """

    trip: EarthTrip
    trade: CircularTrade
    paths: tuple[EarthPath, ...]
    porkchop: Porkchop
    preview: EarthPreview | None = None
    burns: dict[str, dict[str, Any]] = field(default_factory=dict)


def _conic(r_a: float, r_b: float, start: float, points: int = 181) -> NDArray[np.float64]:
    """Half an ellipse from radius ``r_a`` at angle ``start`` to ``r_b`` half a turn on, km."""
    a = 0.5 * (r_a + r_b)
    e = (r_b - r_a) / (r_b + r_a)
    theta = np.linspace(0.0, math.pi, points)
    r = a * (1.0 - e * e) / (1.0 + e * np.cos(theta))
    return np.column_stack([r * np.cos(theta + start), r * np.sin(theta + start)])


def _spiral(trip: EarthTrip, acceleration_ms2: float) -> EarthPath:
    """Edelbaum's spiral drawn from its radius history, the angle from the circular rate."""
    mu = EARTH.mu_km3s2
    acceleration = acceleration_ms2 * 1e-3
    fine = edelbaum_profile(trip.r1_km, trip.r2_km, mu, acceleration, points=20_001)
    t, r = fine["t"], fine["radius"]
    rate = np.sqrt(mu / r**3)
    angle = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    keep = np.unique(np.linspace(0, t.size - 1, SPIRAL_POINTS).astype(int))
    position = np.column_stack([r[keep] * np.cos(angle[keep]), r[keep] * np.sin(angle[keep])])
    name = f"Spiral at {acceleration_ms2 * 1e3:g} mm/s^2"
    return EarthPath(name, position, float(angle[-1] / (2.0 * math.pi)))


def earth_trade(
    trip: EarthTrip | None = None,
    *,
    solve_options: bool = False,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> EarthTrade:
    """Lay out every way between two circular Earth orbits, drawn, with a porkchop plot.

    Without ``solve_options`` the trade is the closed forms alone and takes a
    fraction of a second, porkchop included. With it each option is also solved
    and checked by :func:`orbitect.apps.circular.circular_transfer_trade`: a few
    minutes, within ``max_seconds``.
    """
    trip = EarthTrip() if trip is None else trip
    tell = progress or (lambda update: None)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message))

    tell(Progress("guess", "Working out the closed forms"))
    trade = circular_transfer_trade(
        trip.r1_km,
        trip.r2_km,
        accelerations_ms2=EARTH_ACCELERATIONS_MS2,
        mass_kg=trip.mass_kg,
        chemical_isp_s=trip.chemical_isp_s,
        electric_isp_s=trip.electric_isp_s,
        solve_options=solve_options,
        max_seconds=max_seconds,
        progress=relay if solve_options else None,
    )
    far = 2.0 * trip.r2_km
    paths = [
        EarthPath("Hohmann", _conic(trip.r1_km, trip.r2_km, 0.0), 0.5),
        EarthPath(
            "Bi-elliptic",
            np.vstack([_conic(trip.r1_km, far, 0.0), _conic(far, trip.r2_km, math.pi)[1:]]),
            1.0,
        ),
    ]
    paths += [
        _spiral(trip, acceleration) for acceleration in sorted(EARTH_ACCELERATIONS_MS2)[::-1]
    ]
    # Named as the trade names its options, which come in the same order.
    paths = [
        replace(path, name=option.name) for path, option in zip(paths, trade.options, strict=True)
    ]
    # The porkchop: to a target on the second orbit, `lead_deg` ahead at the start.
    mu = EARTH.mu_km3s2
    v1, v2 = math.sqrt(mu / trip.r1_km), math.sqrt(mu / trip.r2_km)
    lead = math.radians(trip.lead_deg)
    start = (np.array([trip.r1_km, 0.0, 0.0]), np.array([0.0, v1, 0.0]))
    target = (
        trip.r2_km * np.array([math.cos(lead), math.sin(lead), 0.0]),
        v2 * np.array([-math.sin(lead), math.cos(lead), 0.0]),
    )
    n1, n2 = v1 / trip.r1_km, v2 / trip.r2_km
    synodic = 2.0 * math.pi / (n1 - n2)
    half = hohmann(trip.r1_km, trip.r2_km, mu).duration
    tell(Progress("verify", "Mapping two-burn transfers to a target on the second orbit"))
    chart = porkchop(
        start,
        target,
        mu,
        np.linspace(0.0, synodic, PORKCHOP_CELLS),
        np.linspace(0.3 * half, 2.0 * half, PORKCHOP_CELLS),
        directions="prograde",
    )
    # The burns of each closed-form transfer, in m/s.
    burns = {
        trade.options[0].name: hohmann(trip.r1_km, trip.r2_km, mu).summary(1e3, 1.0 / 86400.0),
        trade.options[1].name: bi_elliptic(trip.r1_km, trip.r2_km, far, mu).summary(
            1e3, 1.0 / 86400.0
        ),
    }
    tell(Progress("verify", "Flying a quick preview by the Q-law"))
    return EarthTrade(trip, trade, tuple(paths), chart, _qlaw_preview(trip), burns)


def _qlaw_preview(trip: EarthTrip) -> EarthPreview | None:
    """Fly the Q-law from the first orbit to the second, in the first's canonical units."""
    scales = CanonicalUnits(EARTH, trip.r1_km)
    model = EquinoctialThrust(1.0, "time")
    _, start = model.start([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    thrust = QLAW_ACCELERATION_MS2 * 1e-3 / scales.AU_kms2
    try:
        flight = qlaw(
            model,
            start,
            thrust=thrust,
            semi_major_axis=trip.r2_km / trip.r1_km,
            eccentricity=0.0,
        )
    except (ValueError, RuntimeError):
        return None
    summary = flight.summary(velocity_ms=1e3 * scales.VU_kms, time_days=scales.TU_s / 86400.0)
    position = np.asarray(model.cartesian(flight.t, flight.x), dtype=np.float64)[:, :2]
    keep = np.unique(
        np.linspace(0, len(position) - 1, min(len(position), SPIRAL_POINTS)).astype(int)
    )
    return EarthPreview(QLAW_ACCELERATION_MS2, summary, position[keep] * scales.LU_km)


# --- Bigger problems: one climb, four questions ----------------------------------

QUESTIONS: dict[str, tuple[str, str]] = {
    "choose": (
        "Let the solver choose the exhaust velocity",
        "An electric engine at fixed power trades thrust against exhaust velocity. The "
        "solver picks the one that spends least propellant on the climb.",
    ),
    "budget": (
        "With a limit on engine-on time",
        "The same, with the engine allowed to run for only part of the time the free "
        "answer runs it. Shown beside the free answer, so the price of the limit is visible.",
    ),
    "whole": (
        "Only whole exhaust velocities",
        "The same choice from a few fixed engines only, 7.9 or 15.8 km/s, found by "
        "branch and bound: what whole numbers cost.",
    ),
    "phases": (
        "A chemical burn, a coast, then an electric burn",
        "Two engines on one tank, flown as three phases joined end to end. The solver "
        "chooses when each phase ends.",
    ),
}
"""The questions the problems page asks of one climb: a label and a sentence each."""

CLIMB_POWER_RANGE = (0.05, 1.0)
"""Smallest and largest jet power per unit of initial mass, canonical units."""

CLIMB_POWERS: dict[str, tuple[str, float]] = {
    "lower": ("Lower", 0.1),
    "standard": ("Standard", 0.2),
    "higher": ("Higher", 0.35),
}
"""The engine powers a person can pick: a word and the power in canonical units."""


def climb_power_wkg(power: float) -> float:
    """Return a climb's jet power per kilogram of initial mass, W/kg.

    The canonical unit of power per mass is the Earth's circular speed at its
    surface squared over its time unit: about 77 kW/kg. The climb is a short
    one, under half an hour, so its powers are far above any engine flown.
    """
    return power * (EARTH.VU_kms * 1e3) ** 2 / EARTH.TU_s


CLIMB_BUDGET_RANGE = (0.5, 1.0)
"""Smallest and largest engine-on budget, as a share of the free answer's."""

_RADIUS, _WIDER, _TURN = 1.1, 1.2, 0.5 * math.pi
_SPEED = 1.0 / math.sqrt(_RADIUS)
_DURATION = 1.15 * _TURN * _RADIUS / _SPEED
_ON = "Engine-on time"
_EXHAUST = "Exhaust velocity"


@dataclass(frozen=True)
class Climb:
    """One question about a climb between two circular Earth orbits, in the orbit plane.

    The climb is from 1.1 Earth radii (638 km up) to one a fifth wider (2,040 km
    up) in a little over a quarter turn, 0.47 hours.

    Attributes
    ----------
    question : str
        A key of :data:`QUESTIONS`.
    power : float
        Jet power per unit of initial mass, canonical units (Earth radius and
        the time that makes its gravitational parameter one).
    budget_share : float
        For ``"budget"``: the engine-on time allowed, as a share of the free answer's.
    mass_kg : float
        The vehicle's mass at the start, kg, to state propellant in kg.
    """

    question: str = "choose"
    power: float = 0.2
    budget_share: float = 0.8
    mass_kg: float = 1000.0

    def __post_init__(self) -> None:
        if self.question not in QUESTIONS:
            raise MissionError("invalid_value", f"There is no question named {self.question!r}.")
        low, high = CLIMB_POWER_RANGE
        if not (math.isfinite(self.power) and low <= self.power <= high):
            raise MissionError("invalid_value", f"The power must be between {low} and {high}.")
        low, high = CLIMB_BUDGET_RANGE
        if not (math.isfinite(self.budget_share) and low <= self.budget_share <= high):
            raise MissionError(
                "invalid_value",
                f"The limit must be between {low:.0%} and {high:.0%} of the free answer's time.",
            )
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0.0):
            raise MissionError("invalid_value", "The mass must be positive.")


@dataclass(frozen=True)
class ClimbPiece:
    """One solved flight or phase of a climb, in the units a person reads."""

    name: str
    t_hours: NDArray[np.float64]
    position_km: NDArray[np.float64]
    throttle: NDArray[np.float64]


@dataclass(frozen=True)
class ClimbAnswer:
    """One answer to a climb question, with its checks.

    Attributes
    ----------
    label : str
        Which answer, in words: ``"Free"``, ``"With the limit"`` and so on.
    exhaust_kms : float or None
        The exhaust velocity chosen or used, km/s; None for the phased flight.
    propellant_fraction : float
        Propellant spent, as a share of the initial mass.
    engine_on_hours : float or None
        How long the electric engine runs, hours.
    flight_hours : float
        The flight's length, hours.
    flyable, optimal : bool
        The feasibility and Pontryagin reports' verdicts.
    pieces : tuple of ClimbPiece
        The flight drawn: one piece, or one per phase.
    prices : tuple of dict
        Each limit's price from the Pontryagin report, as its rows give them.
    """

    label: str
    exhaust_kms: float | None
    propellant_fraction: float
    engine_on_hours: float | None
    flight_hours: float
    flyable: bool
    optimal: bool
    pieces: tuple[ClimbPiece, ...]
    prices: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ClimbResult:
    """A climb question's answers, with what the question's extra solves found.

    ``whole`` holds the branch-and-bound rows for ``"whole"`` and ``rounding``
    what whole numbers cost (from ``whole.summary()``); ``phases`` each phase's
    name, hours and the two reports' verdicts for it (from ``phased.summary()``
    and each report's ``summary()``) for ``"phases"``.
    """

    climb: Climb
    answers: tuple[ClimbAnswer, ...]
    whole: tuple[dict[str, Any], ...] = ()
    phases: tuple[dict[str, Any], ...] = ()
    note: str = ""
    rounding: dict[str, Any] | None = None


def _sizing(power: float) -> tuple[Any, Problem, Guess]:
    """Return the problems page's climb with the exhaust velocity left to the solver."""
    vehicle = Extended(
        build=lambda c: ThrustWithMass(TwoBody(1.0), c[_EXHAUST]),
        constants={_EXHAUST: 2.0},
        control_factor=lambda c: 2.0 * power / c[_EXHAUST],
        totals=(
            Total(
                _ON,
                lambda t, x, u, paid, c: paid * c[_EXHAUST] / (2.0 * power),
                unit="h",
                factor=EARTH.TU_s / 3600.0,
            ),
        ),
    )
    n = vehicle.state_dim
    low, high = np.full(n, np.nan), np.full(n, np.nan)
    chosen = vehicle.index(_EXHAUST)
    low[chosen], high[chosen] = 0.5, 6.0
    end = np.full(n, np.nan)
    end[:6] = [0.0, _WIDER * _RADIUS, 0.0, -_SPEED / math.sqrt(_WIDER), 0.0, 0.0]
    problem = Problem(
        model=vehicle,
        x0=vehicle.start([_RADIUS, 0.0, 0.0, 0.0, _SPEED, 0.0, 1.0]),
        cost=Cost.END,
        end_cost=EndCost("Propellant", lambda x: -x[6], "of the initial mass"),
        control_lower=np.full(3, -1.0),
        control_upper=np.full(3, 1.0),
        control_norm_max=1.0,
        tf_bounds=(_DURATION, _DURATION),
        xf=end,
        start_lower=low,
        start_upper=high,
        scales=EARTH,
    )
    t = np.linspace(0.0, _DURATION, 31)
    angle = _TURN * t / _DURATION
    r = _RADIUS * (1.0 + (_WIDER - 1.0) * t / _DURATION)
    x = np.tile(problem.x0, (t.size, 1))
    x[:, 0], x[:, 1] = r * np.cos(angle), r * np.sin(angle)
    x[:, 3], x[:, 4] = -np.sin(angle) / np.sqrt(r), np.cos(angle) / np.sqrt(r)
    guess = Guess(t, x, 0.3 * np.column_stack([-np.sin(angle), np.cos(angle), 0.0 * t]))
    return vehicle, problem, guess


def _piece(name: str, solution: Solution, start_hours: float = 0.0) -> ClimbPiece:
    """Return a solution drawn in km and hours, with its throttle at each node."""
    hours = (solution.t - solution.t[0]) * EARTH.TU_s / 3600.0 + start_hours
    position = np.asarray(solution.x[:, :2], dtype=np.float64) * EARTH.radius_km
    throttle = np.linalg.norm(np.asarray(solution.u, dtype=np.float64), axis=1)
    return ClimbPiece(name, hours, position, throttle)


def _answer(label: str, vehicle: Any, solution: Solution, **extra: Any) -> ClimbAnswer:
    """Check one answer and read it in km/s, hours and shares of the mass."""
    flown = feasibility_report(solution)
    optimality = pontryagin_report(solution)
    exhaust = float(solution.x[0, vehicle.index(_EXHAUST)]) * EARTH.VU_kms
    on = float(solution.end_state[vehicle.index(_ON)]) * EARTH.TU_s / 3600.0
    return ClimbAnswer(
        label=label,
        exhaust_kms=exhaust,
        propellant_fraction=float(1.0 - solution.end_state[6]),
        engine_on_hours=on,
        flight_hours=float(solution.t[-1] - solution.t[0]) * EARTH.TU_s / 3600.0,
        flyable=bool(flown.passed),
        optimal=bool(optimality.passed),
        pieces=(_piece(label, solution),),
        prices=tuple(optimality.price_rows()),
        **extra,
    )


def solve_climb(
    climb: Climb | None = None, progress: Callable[[Progress], None] | None = None
) -> ClimbResult:
    """Answer one question about the problems page's climb, with both reports on each answer.

    About 1 to 10 s, by question.
    """
    climb = Climb() if climb is None else climb
    tell = progress or (lambda update: None)
    vehicle, problem, guess = _sizing(climb.power)
    tell(Progress("optimize", "Solving the climb with the exhaust velocity free"))
    free = solve(problem, guess, mesh=30)
    if not free.success:
        raise NoTrajectoryError("The climb could not be solved at this power.")
    answers = [_answer("Free choice", vehicle, free)]
    if climb.question == "choose":
        return ClimbResult(climb, tuple(answers))
    if climb.question == "budget":
        budget = climb.budget_share * float(free.end_state[vehicle.index(_ON)])
        tell(Progress("optimize", "Solving it again within the limit on engine-on time"))
        limited = solve(
            problem.replace(terminal=(state_limit(vehicle, _ON, upper=budget),)),
            guess,
            mesh=30,
        )
        answers.append(_answer("With the limit", vehicle, limited))
        return ClimbResult(climb, tuple(answers))
    if climb.question == "whole":
        chosen = vehicle.index(_EXHAUST)
        low = np.array(problem.start_lower, dtype=np.float64)
        high = np.array(problem.start_upper, dtype=np.float64)
        low[chosen], high[chosen] = 1.0, 2.0
        tell(Progress("optimize", "Trying whole exhaust velocities by branch and bound"))
        search = solve_whole(
            problem.replace(whole=(chosen,), start_lower=low, start_upper=high), guess, 30
        )
        if search.solution is None:
            raise NoTrajectoryError("No whole exhaust velocity in range gives a climb.")
        answers.append(_answer("Whole numbers only", vehicle, search.solution))
        # One row per problem branch and bound solved: the range of exhaust
        # velocity it allowed, its propellant (the cost is minus the final mass)
        # and whether its answer was kept.
        rows = tuple(
            {
                "lowest_kms": float(row["bounds"][0][0]) * EARTH.VU_kms,
                "highest_kms": float(row["bounds"][0][1]) * EARTH.VU_kms,
                "propellant_fraction": None
                if row.get("cost") is None
                else 1.0 + float(row["cost"]),
                "kept": str(row["kept"]),
            }
            for row in search.rows()
        )
        found = search.summary()
        rounding = {
            "exhaust_velocity_kms": [float(v) * EARTH.VU_kms for v in found["values"]],
            "rounding_fraction": float(found["rounding_cost"]),
            "problems_solved": int(found["problems_solved"]),
        }
        return ClimbResult(climb, tuple(answers), whole=rows, rounding=rounding)
    # A chemical burn, a coast and an electric burn on one tank.
    tell(Progress("optimize", "Solving the three phases together"))
    staged, names = _phased()
    summary = staged.summary()
    flown = phased_feasibility_report(staged)
    optimality = phased_pontryagin_report(staged)
    # Every phase's nodes on one time axis, from the flight's own rows.
    nodes: list[dict[str, Any]] = staged.rows()
    push = np.array([np.linalg.norm(row["acceleration_ms2"]) for row in nodes])
    strongest = float(push.max()) if push.size and push.max() > 0.0 else 1.0
    pieces = []
    for name in names:
        mine = [i for i, row in enumerate(nodes) if row["phase"] == name]
        pieces.append(
            ClimbPiece(
                name,
                np.array([24.0 * float(nodes[i]["t_days"]) for i in mine]),
                np.array([nodes[i]["position_km"][:2] for i in mine], dtype=np.float64),
                push[mine] / strongest,
            )
        )
    start = float(pieces[-1].t_hours[-1])
    phased = ClimbAnswer(
        label="Three phases",
        exhaust_kms=None,
        propellant_fraction=float(summary["propellant_fraction"]),
        engine_on_hours=None,
        flight_hours=start,
        flyable=bool(flown.passed),
        optimal=bool(optimality.passed),
        pieces=tuple(pieces),
    )
    flown_by_phase = {item["name"]: item for item in flown.summary()["phases"]}
    optimal_by_phase = {item["name"]: item for item in optimality.summary()["phases"]}
    phases = tuple(
        {
            "name": phase["name"],
            "hours": 24.0 * float(phase["flight_days"]),
            "flyable": bool(flown_by_phase.get(phase["name"], {}).get("passed")),
            "optimal": bool(optimal_by_phase.get(phase["name"], {}).get("passed")),
        }
        for phase in summary["phases"]
    )
    return ClimbResult(climb, (phased,), phases=phases, note=QUESTIONS["phases"][1])


def _phased() -> tuple[PhasedSolution, tuple[str, ...]]:
    """Solve the problems page's climb as a chemical burn, a coast and an electric burn."""
    end = [0.0, _WIDER * _RADIUS, 0.0, -_SPEED / math.sqrt(_WIDER), 0.0, 0.0]
    propellant = EndCost("Propellant", lambda x: -x[6], "of the initial mass")

    def phase(
        begin: float, finish: float, exhaust: float, limit: float, last: bool = False
    ) -> tuple[Problem, Guess]:
        s = np.linspace(begin, finish, 13)
        turn, radius = _TURN * s, _RADIUS * (1.0 + (_WIDER - 1.0) * s)
        path = np.column_stack(
            [
                radius * np.cos(turn),
                radius * np.sin(turn),
                0.0 * s,
                -np.sin(turn) / np.sqrt(radius),
                np.cos(turn) / np.sqrt(radius),
                0.0 * s,
                np.ones(s.size),
            ]
        )
        along = np.column_stack([-np.sin(turn), np.cos(turn), 0.0 * s])
        problem = Problem(
            model=ThrustWithMass(TwoBody(1.0), exhaust),
            x0=path[0],
            cost=Cost.END,
            end_cost=propellant if last else propellant.later(),
            control_lower=np.full(3, -limit),
            control_upper=np.full(3, limit),
            control_norm_max=limit if limit > 0.0 else None,
            tf_bounds=(0.02 * _DURATION, _DURATION),
            xf=np.append(end, np.nan) if last else None,
            scales=EARTH,
        )
        return problem, Guess(s * _DURATION, path, 0.5 * limit * along)

    names = ("Chemical burn", "Coast", "Electric burn")
    parts = [
        phase(0.0, 0.2, exhaust=0.4, limit=0.6),
        phase(0.2, 0.3, exhaust=0.4, limit=0.0),
        phase(0.3, 1.0, exhaust=2.5, limit=0.12, last=True),
    ]
    flight = Phases(
        tuple(problem for problem, _ in parts), names=names, total_time=(_DURATION, _DURATION)
    )
    return solve_phases(flight, [start for _, start in parts], 10), names


# --- Between orbits: the transfer designer -------------------------------------------

LOW_LUNAR = "low_lunar"
"""The name a person picks for a circular orbit about the Moon as a destination."""

LOW_LUNAR_ALTITUDE_RANGE = (20.0, 5000.0)
"""Lowest and highest low lunar orbit the designer takes, altitude in km."""

TRANSFER_DAYS_RANGE = (0.5, 60.0)
"""Shortest and longest direct flight the designer takes, days."""

TRANSFER_POINTS = 8
"""Points tried on each orbit by the two-burn scan: about 0.7 s a cell."""

ROUTE_POINTS = 240
"""Most points of a drawn route."""


@dataclass(frozen=True)
class OrbitPair:
    """A transfer to design: from one shipped orbit to another, or to a low lunar orbit.

    Attributes
    ----------
    departure : str
        A shipped orbit's name.
    arrival : str
        A shipped orbit's name, or :data:`LOW_LUNAR` for a circular orbit about the Moon.
    low_lunar_altitude_km : float
        Height of that circular orbit above the Moon's mean radius, km.
    flight_days : tuple of float
        Flight times of the direct routes, days.
    mass_kg, isp_s : float
        The vehicle, for propellant.
    """

    departure: str = "halo_l2_southern"
    arrival: str = "butterfly_northern"
    low_lunar_altitude_km: float = 100.0
    flight_days: tuple[float, ...] = (3.0, 6.0, 10.0)
    mass_kg: float = 1000.0
    isp_s: float = 320.0

    def __post_init__(self) -> None:
        shipped = list_orbits()
        if self.departure not in shipped:
            raise MissionError("unknown_start", f"There is no orbit named {self.departure!r}.")
        if self.arrival != LOW_LUNAR and self.arrival not in shipped:
            raise MissionError("unknown_destination", f"There is no orbit named {self.arrival!r}.")
        if self.arrival == self.departure:
            raise MissionError("invalid_value", "Pick two different orbits.")
        low, high = LOW_LUNAR_ALTITUDE_RANGE
        if not (
            math.isfinite(self.low_lunar_altitude_km) and low <= self.low_lunar_altitude_km <= high
        ):
            raise MissionError(
                "invalid_value", f"The low lunar orbit must be {low:.0f} to {high:,.0f} km up."
            )
        low, high = TRANSFER_DAYS_RANGE
        if not self.flight_days or not all(
            math.isfinite(d) and low <= d <= high for d in self.flight_days
        ):
            raise MissionError(
                "invalid_value", f"Each flight time must be {low} to {high:.0f} days."
            )
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0.0):
            raise MissionError("invalid_value", "The mass must be positive.")
        if not (math.isfinite(self.isp_s) and 50.0 <= self.isp_s <= 20_000.0):
            raise MissionError("invalid_value", "The specific impulse must be 50 to 20,000 s.")

    def arrival_target(self) -> PeriodicOrbit | CircularOrbit:
        """Return the destination as the engine takes it."""
        if self.arrival == LOW_LUNAR:
            return CircularOrbit(
                MOON_RADIUS_KM + self.low_lunar_altitude_km,
                f"Low lunar orbit, {self.low_lunar_altitude_km:,.0f} km up",
            )
        return load_orbit(self.arrival)

    def arrival_label(self) -> str:
        """Return the destination in words."""
        if self.arrival == LOW_LUNAR:
            return f"Low lunar orbit, {self.low_lunar_altitude_km:,.0f} km up"
        return start_label(self.arrival)


@dataclass(frozen=True)
class DesignedTransfer:
    """The transfer designer's answer: every route found, each with its path.

    Attributes
    ----------
    pair : OrbitPair
    trade : OrbitTransferTrade
        The engine's options, fastest first.
    paths : tuple of NDArray or None
        Each option's flown path, rotating frame, nondimensional positions,
        in the order of ``trade.options``; None where it could not be drawn.
    section : str
        Where low-energy routes were sought, in words, or why they were not.
    """

    pair: OrbitPair
    trade: OrbitTransferTrade
    paths: tuple[NDArray[np.float64] | None, ...]
    section: str


def _section_between(departure: PeriodicOrbit, arrival: PeriodicOrbit) -> Section | None:
    """Return the plane through the Moon, when the two orbits lie on either side of it.

    A stable orbit has no manifold to leave or arrive along; the engine then
    skips the search and says so in the trade's notes.
    """
    moon = departure.system.x_secondary
    a, b = departure.x0[0] - moon, arrival.x0[0] - moon
    if a * b >= 0.0:
        return None
    from_near = a < 0.0
    sign = -1.0 if from_near else 1.0
    return Section(
        "x",
        moon,
        direction=1 if from_near else -1,
        keep=lambda s: bool(sign * s[1] > 0.0),
        name="the plane through the Moon",
    )


def design_orbit_transfer(
    pair: OrbitPair | None = None,
    *,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> DesignedTransfer:
    """Find the routes between two orbits by :func:`design_transfer`, and draw each.

    Direct routes for each flight time, refined and checked by both reports;
    for orbits on either side of the Moon, low-energy routes along their
    manifolds too. Minutes, within ``max_seconds``.
    """
    pair = OrbitPair() if pair is None else pair
    tell = progress or (lambda update: None)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message))

    departure = load_orbit(pair.departure)
    arrival = pair.arrival_target()
    section = None if isinstance(arrival, CircularOrbit) else _section_between(departure, arrival)
    trade = design_transfer(
        departure,
        arrival,
        flight_days=pair.flight_days,
        points=TRANSFER_POINTS,
        section=section,
        mass_kg=pair.mass_kg,
        isp_s=pair.isp_s,
        max_seconds=max_seconds,
        progress=relay,
    )
    # Where low-energy routes were sought, or why not: the engine's own notes first.
    if trade.notes:
        said = " ".join(trade.notes)
    elif section is not None:
        said = (
            "Sought on the plane through the Moon: the two orbits' marked points lie on "
            "either side of it."
        )
    elif isinstance(arrival, CircularOrbit):
        said = "Not sought: a low lunar orbit is reached by a descent, not along a manifold."
    else:
        said = (
            "Not sought: routes along the manifolds are looked for between orbits whose "
            "marked points lie on either side of the Moon."
        )
    model = CR3BP(EARTH_MOON.mu)
    paths: list[NDArray[np.float64] | None] = []
    for option in trade.options:
        try:
            if option.solution is not None:
                flown = feasibility_report(option.solution)
                paths.append(np.asarray(flown.x[:, :3], dtype=np.float64))
            elif option.connection is not None:
                paths.append(np.asarray(option.connection.fly(model).x[:, :3], dtype=np.float64))
            else:
                paths.append(None)
        except (ValueError, RuntimeError):
            paths.append(None)
    return DesignedTransfer(pair, trade, tuple(paths), said)


# --- When to leave: a month of departure dates in the real solar system ---------------

SWEEP_DATES = tuple(f"2027-01-{day:02d}" for day in range(1, 30, 4))
"""The departure dates swept by default: every four days across a synodic month."""

SWEEP_MISSION = Mission(engine="single", max_days=50.0, vehicle=Vehicle(thrust_n=2**0.5))
"""The flight swept by default: the one-engine escape the fidelity page sweeps."""


@dataclass(frozen=True)
class Sweep:
    """The same escape solved in the real solar system for each of several departure dates.

    Attributes
    ----------
    mission : Mission
        The flight, solved first without the real system as the reference.
    reference : Solution
        That answer.
    sweep : DepartureSweep
        One point per date, from :func:`orbitect.optimize.dated.departure_sweep`.
    """

    mission: Mission
    reference: Solution
    sweep: DepartureSweep


def sweep_departures(
    mission: Mission | None = None,
    dates: Sequence[str] = SWEEP_DATES,
    *,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> Sweep:
    """Solve an escape in DE440 for each departure date, seeded date to date.

    About an hour for the default eight dates: each date takes six to twenty
    minutes. A date that does not converge is kept, and said so.
    """
    mission = SWEEP_MISSION if mission is None else mission
    _check_real_system(mission)
    tell = progress or (lambda update: None)
    answer = fly(replace(mission, real_system=False)).solution
    problem = answer.problem
    span = float(units.time_to_days(answer.t[-1], problem.scales)) * 1.5 + 2.0
    target_km = float(units.length_to_km(math.sqrt(-problem.terminal[0].value(np.zeros(6)))))

    def build(date: str) -> tuple[Any, tuple[Constraint, ...], tuple[Constraint, ...]]:
        model = EphemerisModel.from_spice(Epoch.from_utc(date), max(span, mission.max_days + 2.0))
        path = (
            outside_body(model, "MOON", mission.keepout_km),
            outside_body(model, "EARTH", EARTH_FLOOR_KM),
        )
        return model, path, (beyond_barycenter(model, target_km),)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message, fraction=update.fraction))

    swept = departure_sweep(
        problem, answer, list(dates), build, max_seconds=max_seconds, progress=relay
    )
    return Sweep(mission, answer, swept)


# --- Sizing an engine for the reference escape -------------------------------------

SIZING_LEVELS_MS = (2700.0, 3300.0, 4000.0)
"""Exhaust velocities tried first when sizing the escape's engine, m/s."""

SIZING_RANGE_MS = (2000.0, 6000.0)
"""The widest range of exhaust velocity the sizing may choose from, m/s."""


def size_escape_engine(
    levels_ms: Sequence[float] = SIZING_LEVELS_MS,
    *,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> SizingTrade:
    """Choose the exhaust velocity for the least propellant on the reference escape.

    The engine has fixed jet power, so its thrust falls as its exhaust
    velocity rises. :func:`orbitect.apps.sizing.size_constant` solves at fixed
    levels, then with the exhaust velocity free in a bracket about the best,
    then 3% either side to confirm. About a minute.
    """
    low, high = SIZING_RANGE_MS
    levels = sorted(float(v) for v in levels_ms)
    if len(levels) < 2 or not all(math.isfinite(v) and low <= v <= high for v in levels):
        raise MissionError(
            "invalid_value",
            f"Give two or more exhaust velocities between {low:,.0f} and {high:,.0f} m/s.",
        )
    tell = progress or (lambda update: None)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message, fraction=update.fraction))

    to_nd = float(units.velocity_to_nd(1e-3))
    problem = escape_sizing_problem(exhaust_velocity_range_ms=SIZING_RANGE_MS)
    return size_constant(
        problem,
        "Exhaust velocity",
        [v * to_nd for v in levels],
        escape_sizing_seed(problem),
        unit="m/s",
        factor=1.0 / to_nd,
        initial_mass_kg=1000.0,
        max_seconds=max_seconds,
        progress=relay,
    )


# --- Leaving for good: the departure and disposal planner ---------------------------


@dataclass(frozen=True)
class DisposalPlan:
    """Every way out of the Earth-Moon system from one orbit, each ending judged.

    Attributes
    ----------
    trade : DepartureTrade
        The engine's options and their verdicts.
    paths : tuple of NDArray or None
        Each option's flown path, rotating frame, nondimensional; None where
        there is none to draw.
    """

    trade: DepartureTrade
    paths: tuple[NDArray[np.float64] | None, ...]


def plan_disposal(
    orbit: str = "halo_l2_southern",
    *,
    keepout_km: float | None = 62112.0,
    mass_kg: float = 1000.0,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> DisposalPlan:
    """Plan the departure and disposal from an orbit with :func:`plan_departure`.

    The direct exit for each default engine, the low-energy way out beside them,
    and every ending coasted ten years with the real Sun at eight angles and
    measured against the Sun-Earth gateway. A few minutes.
    """
    if orbit not in list_orbits():
        raise MissionError("unknown_start", f"There is no orbit named {orbit!r}.")
    if keepout_km is not None and not (math.isfinite(keepout_km) and keepout_km >= MOON_RADIUS_KM):
        raise MissionError(
            "invalid_value",
            f"The keep-out zone must be at least the Moon's radius, {MOON_RADIUS_KM:,.1f} km.",
        )
    if not (math.isfinite(mass_kg) and mass_kg > 0.0):
        raise MissionError("invalid_value", "The mass must be positive.")
    tell = progress or (lambda update: None)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message, fraction=update.fraction))

    trade = plan_departure(
        orbit=orbit,
        keepout_km=keepout_km,
        mass_kg=mass_kg,
        max_seconds=max_seconds,
        progress=relay,
    )
    paths: list[NDArray[np.float64] | None] = []
    for option in trade.options:
        solution = option.solution
        if isinstance(solution, Solution) and option.found:
            try:
                paths.append(np.asarray(feasibility_report(solution).x[:, :3], dtype=np.float64))
            except (ValueError, RuntimeError):
                paths.append(None)
        else:
            paths.append(None)
    return DisposalPlan(trade, tuple(paths))


# --- Station-keeping and the mission budget, for a browser ---------------------------


KEEPING_ORBITS = {
    "nrho_9_2_l2_southern": "The Gateway's orbit (9:2 near-rectilinear halo)",
    "halo_l2_southern": "The reference L2 halo",
}
"""Orbits station-keeping is offered on, with their labels: those the engine's results cover."""

KEEPING_TRIALS = 10
"""Monte Carlo trials a station-keeping run takes by default: about four minutes."""

KEEPING_REVOLUTIONS = 12
"""Revolutions each trial flies by default."""

DRIFT_EXTRA_REVOLUTIONS = 2
"""Revolutions the uncontrolled flight is drawn past the median count until lost."""


@dataclass(frozen=True)
class KeepingRun:
    """Station-keeping on one orbit, with the uncontrolled orbit drawn leaving.

    Attributes
    ----------
    orbit : str
        The orbit's name.
    result : StationKeeping
        The engine's Monte Carlo.
    settings : dict
        What was asked: trials, revolutions, the errors and the vehicle.
    reference_km : numpy.ndarray
        One revolution of the orbit, rotating frame, km.
    drift_km : numpy.ndarray
        The same start with a navigation error of ``nav_position_km`` along x
        and no burns, rotating frame, km.
    drift_days : float
        How long that flight is drawn, in days.
    """

    orbit: str
    result: StationKeeping
    settings: dict[str, Any]
    reference_km: NDArray[np.float64]
    drift_km: NDArray[np.float64]
    drift_days: float
    sun_phase_deg: float | None = None
    carried: dict[str, Any] | None = None
    carried_km: NDArray[np.float64] | None = None


SUN_CARRY_EXTRA = 12
"""Revolutions the orbit is carried past those flown: each burn aims six and a half on."""


def keep_station(
    orbit: str = "nrho_9_2_l2_southern",
    *,
    trials: int = KEEPING_TRIALS,
    revolutions: int = KEEPING_REVOLUTIONS,
    nav_position_km: float = 1.0,
    nav_velocity_ms: float = 0.01,
    execution_pct: float = 1.5,
    mass_kg: float = 1000.0,
    exhaust_velocity_ms: float = 3000.0,
    sun_phase_deg: float | None = None,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> KeepingRun:
    """Fly station-keeping on an orbit with :func:`station_keeping`, and its drift without it.

    A burn at each apolune aims for a square crossing of the x-z plane six and
    a half revolutions on; each trial draws new navigation and execution
    errors. About 2 s a trial-revolution: four minutes for the defaults. With
    ``sun_phase_deg`` the flights are in the bicircular model with the Sun at
    that angle, and the orbit is first carried into it
    (:func:`carry_reference`), a minute and a half more.
    """
    if orbit not in KEEPING_ORBITS:
        names = ", ".join(KEEPING_ORBITS)
        raise MissionError("unknown_start", f"Station-keeping is offered on {names}.")
    if not (1 <= trials <= 50 and 1 <= revolutions <= 40):
        raise MissionError("invalid_value", "Give 1 to 50 trials of 1 to 40 revolutions each.")
    for value, what in (
        (nav_position_km, "navigation error in position"),
        (nav_velocity_ms, "navigation error in velocity"),
        (execution_pct, "error in each burn"),
    ):
        if not (math.isfinite(value) and value >= 0.0):
            raise MissionError("invalid_value", f"The {what} must not be negative.")
    if not (mass_kg > 0.0 and exhaust_velocity_ms > 0.0):
        raise MissionError("invalid_value", "The mass and exhaust velocity must be positive.")
    if sun_phase_deg is not None and not math.isfinite(sun_phase_deg):
        raise MissionError("invalid_value", "The Sun's angle must be a number of degrees.")
    tell = progress or (lambda update: None)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message, fraction=update.fraction))

    truth: Any = None
    carried = None
    if sun_phase_deg is not None:
        truth = BCR4BP.from_system(sun_phase_deg=sun_phase_deg % 360.0)
        tell(Progress("optimize", "Carrying the orbit into the model with the Sun"))
        try:
            carried = carry_reference(
                orbit,
                truth,
                revolutions + SUN_CARRY_EXTRA,
                max_seconds=max_seconds,
                progress=relay,
            )
        except ValueError as error:
            raise MissionError(
                "no_family",
                f"The orbit could not be carried into the model with the Sun: {error}.",
            ) from error
        if not carried.converged:
            raise MissionError(
                "no_family", "The orbit could not be carried into the model with the Sun."
            )
    result = station_keeping(
        orbit,
        model=truth,
        reference=carried,
        trials=trials,
        revolutions=revolutions,
        nav_position_km=nav_position_km,
        nav_velocity_ms=nav_velocity_ms,
        execution_fraction=execution_pct / 100.0,
        mass_kg=mass_kg,
        exhaust_velocity_ms=exhaust_velocity_ms,
        max_seconds=max_seconds,
        progress=relay,
    )
    reference = load_orbit(orbit)
    scales = reference.system
    model = truth if truth is not None else CR3BP(EARTH_MOON.mu)
    period = float(reference.period)
    x0 = np.asarray(reference.x0 if carried is None else carried.states[0], dtype=np.float64)
    one = propagate(
        model, x0, (0.0, period), t_eval=np.linspace(0.0, period, 241), rtol=1e-12, atol=1e-12
    )
    summary = result.summary()
    lost = summary["uncontrolled_median_revolutions"]
    revs = (float(lost) if math.isfinite(lost) else revolutions) + DRIFT_EXTRA_REVOLUTIONS
    nudged = x0.copy()
    nudged[0] += float(units.length_to_nd(max(nav_position_km, 0.001), scales))
    span = revs * period
    drift = propagate(
        model,
        nudged,
        (0.0, span),
        t_eval=np.linspace(0.0, span, int(240 * revs)),
        rtol=1e-12,
        atol=1e-12,
    )
    settings = {
        "trials": trials,
        "revolutions": revolutions,
        "nav_position_km": nav_position_km,
        "nav_velocity_ms": nav_velocity_ms,
        "execution_pct": execution_pct,
        "mass_kg": mass_kg,
        "exhaust_velocity_ms": exhaust_velocity_ms,
        "sun_phase_deg": sun_phase_deg,
    }
    chain = None
    if carried is not None:
        nodes = np.asarray(carried.trajectory.x, dtype=np.float64)[:, :3]
        chain = np.asarray(units.length_to_km(nodes[:: max(1, len(nodes) // 2000)], scales))
    return KeepingRun(
        orbit,
        result,
        settings,
        np.asarray(units.length_to_km(one.x[:, :3], scales), dtype=np.float64),
        np.asarray(units.length_to_km(drift.x[:, :3], scales), dtype=np.float64),
        float(units.time_to_days(drift.t[-1], scales)),
        sun_phase_deg,
        None if carried is None else carried.summary(),
        chain,
    )


def insertion_leg(orbit: str, v_infinity_kms: float) -> Leg:
    """Return the arrival burn at an orbit's perilune from :func:`perilune_insertion_leg`."""
    if orbit not in list_orbits():
        raise MissionError("unknown_start", f"There is no orbit named {orbit!r}.")
    if not (math.isfinite(v_infinity_kms) and 0.0 <= v_infinity_kms <= 3.0):
        raise MissionError("invalid_value", "The arrival speed must be between 0 and 3 km/s.")
    return perilune_insertion_leg(orbit, v_infinity_kms)


def budget(
    legs: Sequence[Leg],
    *,
    mass_kg: float = 1000.0,
    exhaust_velocity_ms: float = 3000.0,
    propellant_kg: float | None = None,
) -> MissionBudget:
    """Build a mission budget with :func:`mission_budget`, refusing bad input in plain words."""
    try:
        return mission_budget(
            legs,
            mass_kg=mass_kg,
            exhaust_velocity_ms=exhaust_velocity_ms,
            propellant_kg=propellant_kg,
        )
    except ValueError as error:
        raise MissionError("invalid_value", _plain_budget_error(str(error))) from error


def _plain_budget_error(message: str) -> str:
    """Turn the engine's budget refusals into a sentence for a person."""
    plain = {
        "give at least one leg": "Add at least one leg.",
        "mass_kg and exhaust_velocity_ms must be positive": (
            "The mass and exhaust velocity must be positive."
        ),
        "propellant_kg must be positive and less than mass_kg": (
            "The propellant on board must be more than nothing and less than the whole mass."
        ),
    }
    return plain.get(message, message[:1].upper() + message[1:] + ".")


def make_leg(
    name: str,
    delta_v_ms: float,
    *,
    margin_pct: float = 0.0,
    exhaust_velocity_ms: float | None = None,
    source: str = "given",
    check: str | None = None,
    note: str = "",
) -> Leg:
    """Return a :class:`Leg`, refusing bad input in plain words."""
    try:
        return Leg(
            name or "Leg",
            delta_v_ms,
            exhaust_velocity_ms,
            margin_pct / 100.0,
            source,
            check,
            note,
        )
    except ValueError as error:
        text = str(error).replace(
            "delta_v_ms must be finite and not negative", "delta-v must be a number, not negative"
        )
        text = text.replace(
            "exhaust_velocity_ms must be positive", "exhaust velocity must be positive"
        )
        raise MissionError("invalid_value", text[:1].upper() + text[1:] + ".") from error


@dataclass(frozen=True)
class GatewayMission:
    """The mission on the Gateway's orbit: arrive, stay, leave, and its station-keeping.

    Attributes
    ----------
    budget : MissionBudget
        The three legs and their totals.
    keeping : KeepingRun
        The station-keeping run its middle leg comes from.
    settings : dict
        Arrival speed, years, percentile and the vehicle.
    """

    budget: MissionBudget
    keeping: KeepingRun
    settings: dict[str, Any]


def gateway_mission(
    *,
    v_infinity_kms: float = 0.9,
    years: float = 1.0,
    percentile: str = "p95",
    keeping: KeepingRun | None = None,
    mass_kg: float = 1000.0,
    exhaust_velocity_ms: float = 3000.0,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> GatewayMission:
    """Build the Gateway-orbit mission with :func:`nrho_mission`: minutes with station-keeping.

    Station-keeping runs first (:func:`keep_station`) unless given; the disposal
    is the cheapest exit that stays away at every Sun angle for ten years.
    """
    if not (math.isfinite(years) and 0.0 < years <= 30.0):
        raise MissionError("invalid_value", "The years on station must be between 0 and 30.")
    if percentile not in ("mean", "p95"):
        raise MissionError("invalid_value", "Choose the mean or the 95th percentile.")
    tell = progress or (lambda update: None)
    if keeping is None:
        keeping = keep_station(
            "nrho_9_2_l2_southern",
            mass_kg=mass_kg,
            exhaust_velocity_ms=exhaust_velocity_ms,
            max_seconds=max_seconds,
            progress=progress,
        )
    tell(Progress("optimize", "Finding the arrival and the cheapest exit that stays gone"))
    insertion_leg("nrho_9_2_l2_southern", v_infinity_kms)  # refuses bad speeds plainly
    plan = nrho_mission(
        v_infinity_kms=v_infinity_kms,
        years=years,
        station_keeping=keeping.result,
        percentile=percentile,
        mass_kg=mass_kg,
        exhaust_velocity_ms=exhaust_velocity_ms,
    )
    settings = {
        "v_infinity_kms": v_infinity_kms,
        "years": years,
        "percentile": percentile,
        "mass_kg": mass_kg,
        "exhaust_velocity_ms": exhaust_velocity_ms,
    }
    return GatewayMission(plan, keeping, settings)


# --- Global search and the low-energy baseline, for a browser -------------------------


SEARCH_STARTS = 8
"""Random single-burn starts a route search solves from."""

SEARCH_HOPS = 4
"""Most local solves a route search spends hopping from the cheapest answer."""

SEARCH_SOLVE_SECONDS = 150.0
"""Time limit on each local solve of a route search, seconds."""

SEARCH_LONGER_SOLVE_SECONDS = 300.0
"""The same, when a longer search is asked for: about twice the worst-case search time."""

BASELINE_SECONDS = 60.0
"""Longest the low-energy baseline under a solve may take, seconds."""


def baseline_for(answer: Solution) -> Any:
    """Return the low-energy baseline for a solved problem, or None if it cannot be posed.

    :func:`~orbitect.optimize.search.low_energy_baseline`: the smallest single
    burn, along or against the velocity, that reaches the goal by coasting,
    with every limit in force. 10 to 30 s.
    """
    from orbitect.optimize.search import low_energy_baseline

    try:
        return low_energy_baseline(answer.problem, max_seconds=BASELINE_SECONDS)
    except (ValueError, RuntimeError, TimeLimitReachedError):
        return None


def search_routes(
    mission: Mission,
    *,
    longer: bool = False,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> Any:
    """Solve the mission, then search for a cheaper route with :func:`global_search`.

    Multi-start from :data:`SEARCH_STARTS` random single burns, then hops from
    the cheapest answer, each solve held to :data:`SEARCH_SOLVE_SECONDS`, or
    :data:`SEARCH_LONGER_SOLVE_SECONDS` when ``longer``. With a
    keep-out zone the seeds are flown without it and the solver puts it back,
    since no single burn survives the zone. Half an hour or so.
    """
    from orbitect.optimize.search import global_search

    if mission.model != "cr3bp" or mission.engine == "electric":
        raise MissionError(
            "invalid_value",
            "A route search is made for thrusters, one engine or instant burns, with the "
            "Earth and the Moon alone.",
        )
    tell = progress or (lambda update: None)
    answer = fly(mission, progress=progress, time_limit_s=max_seconds).solution
    seeds = replace(mission, keepout_km=MOON_RADIUS_KM).problem(sun=False)

    def relay(update: ProgressUpdate) -> None:
        tell(Progress("optimize", update.message, fraction=update.fraction))

    tell(Progress("optimize", "Searching for a cheaper route from random starts"))
    return global_search(
        answer.problem,
        local=answer,
        starts=SEARCH_STARTS,
        hops=SEARCH_HOPS,
        seed=0,
        seed_problem=seeds,
        solve_seconds=SEARCH_LONGER_SOLVE_SECONDS if longer else SEARCH_SOLVE_SECONDS,
        max_seconds=max_seconds,
        progress=relay,
    )


# --- Learned warm starts, for a browser ---------------------------------------------


LEARN_EXTRA = 'pip install "orbitect[learn]"'
"""The install line for the optional extra the neural network needs."""

LEARN_THRUST_MMS2 = (0.9, 1.5)
"""Thrust acceleration range of the escape family the shipped examples cover, mm/s^2."""

LEARN_KEEPOUT_KM = (54000.0, 64000.0)
"""Keep-out radius range of the same family, km."""

LEARN_EXAMPLES = 40
"""Examples solved for the shipped dataset."""


def learn_available() -> bool:
    """Return True if the optional extra the neural network needs, JAX, is installed."""
    return importlib.util.find_spec("jax") is not None


def escape_family() -> Any:
    """Return the reference escape with the thrust and the keep-out radius varied."""
    from orbitect.optimize.learn import ProblemFamily

    def build(values: Any) -> Problem:
        return escape_problem(a_max_ms2=float(values[0]) * 1e-3, keepout_km=float(values[1]))

    return ProblemFamily(
        ("Thrust acceleration, mm/s^2", "Keep-out radius, km"),
        np.array([LEARN_THRUST_MMS2[0], LEARN_KEEPOUT_KM[0]]),
        np.array([LEARN_THRUST_MMS2[1], LEARN_KEEPOUT_KM[1]]),
        build,
    )


@dataclass(frozen=True)
class LearnedFind:
    """A trajectory found from learned starts, with every proposal and its checks.

    Attributes
    ----------
    thrust_mms2, keepout_km : float
        The problem asked for.
    solution : Solution or None
        The best answer that converged and flies; None if none did.
    candidates : list of dict
        One per proposal: ``start``, ``converged``, ``flies``, ``optimal``,
        ``cost``, ``time_s``, ``status``.
    network : bool
        True if the neural network was among the proposers.
    """

    thrust_mms2: float
    keepout_km: float
    solution: Solution | None
    candidates: list[dict[str, Any]]
    network: bool


def find_from_learned(
    thrust_mms2: float, keepout_km: float, dataset_path: Any, *, cold: bool = True
) -> LearnedFind:
    """Find the escape for a new thrust and keep-out radius from learned starts.

    The shipped examples (:data:`LEARN_EXAMPLES` solved and checked escapes)
    propose starts by the nearest example and by an interpolant, and by a
    neural network where JAX is installed; with ``cold`` the usual first guess
    is tried too, for comparison. Each is refined by the optimizer and checked
    by both reports, and the cheapest that flies is the answer
    (:func:`~orbitect.optimize.learn.find_trajectory`). Ten seconds a proposal.
    """
    from orbitect.optimize.learn import (
        Dataset,
        Interpolant,
        NeuralWarmStart,
        find_trajectory,
        nearest_start,
    )

    low, high = LEARN_THRUST_MMS2
    near, far = LEARN_KEEPOUT_KM
    if not (math.isfinite(thrust_mms2) and low <= thrust_mms2 <= high):
        raise MissionError(
            "invalid_value",
            f"The learned examples cover a thrust of {low:g} to {high:g} mm/s^2 on each axis.",
        )
    if not (math.isfinite(keepout_km) and near <= keepout_km <= far):
        raise MissionError(
            "invalid_value",
            f"The learned examples cover a keep-out zone of {near:,.0f} to {far:,.0f} km.",
        )
    family = escape_family()
    data = Dataset.load(family, dataset_path)
    proposers: dict[str, Any] = {"nearest": nearest_start(data), "interpolant": Interpolant(data)}
    network = learn_available()
    if network:
        proposers["network"] = NeuralWarmStart.fit(data)
    solution, candidates = find_trajectory(family, [thrust_mms2, keepout_km], proposers, cold=cold)
    return LearnedFind(thrust_mms2, keepout_km, solution, candidates, network)


# --- An orbit carried into the real system, for a browser ----------------------------


CARRY_MODELS = {
    "sun": "With the Sun",
    "ephemeris": "The real solar system (JPL's DE440)",
}
"""Models an orbit can be carried into, with their labels."""

CARRY_REVOLUTIONS = 6
"""Revolutions carried by default: seconds with the Sun, ten seconds or so in the ephemeris."""


@dataclass(frozen=True)
class CarriedOrbit:
    """A periodic orbit carried into a model with the Sun or the real solar system.

    Attributes
    ----------
    model : str
        A key of :data:`CARRY_MODELS`.
    refined : RefinedTrajectory
        The engine's answer: the chain of nodes made continuous in that model.
    original_km : numpy.ndarray
        The orbit's revolutions in the Earth-Moon model, rotating frame, km.
    carried_km : numpy.ndarray
        The carried trajectory, rotating frame (of each date, in the
        ephemeris), km.
    departure_utc : str
        The date at the first node.
    """

    model: str
    refined: Any
    original_km: NDArray[np.float64]
    carried_km: NDArray[np.float64]
    departure_utc: str


def carry_orbit(
    state_nd: Sequence[float],
    period_days: float,
    *,
    model: str = "sun",
    departure_utc: str = DEFAULT_DEPARTURE_UTC,
    revolutions: int = CARRY_REVOLUTIONS,
    max_seconds: float | None = None,
    progress: Callable[[Progress], None] | None = None,
) -> CarriedOrbit:
    """Carry a periodic orbit into a model with the Sun, or into the ephemeris.

    The orbit is laid down as a chain of revolutions, three nodes each
    (:func:`~orbitect.orbits.transition.stack_revolutions`), and the chain is
    made continuous in the new model while staying as close to the orbit as
    continuity allows. With the Sun, its mass is raised in two steps
    (:func:`~orbitect.orbits.transition.continue_through`); into the
    ephemeris the chain is placed on its dates in pulsating units
    (:func:`~orbitect.orbits.transition.carry_into`) and grown a stretch at a
    time (:func:`~orbitect.orbits.transition.refine_in_stages`). Seconds.
    """
    from orbitect.orbits.transition import (
        carry_into,
        continue_through,
        refine_in_stages,
        stack_revolutions,
    )

    if model not in CARRY_MODELS:
        raise MissionError("invalid_value", f"There is no model named {model!r} to carry into.")
    if not 1 <= revolutions <= 40:
        raise MissionError("invalid_value", "Carry 1 to 40 revolutions.")
    if not (math.isfinite(period_days) and period_days > 0.0):
        raise MissionError(
            "invalid_value", "The orbit's period must be a positive number of days."
        )
    if model == "ephemeris" and not ephemeris_available():
        raise MissionError(
            "invalid_value",
            "Carrying an orbit into the real solar system needs the optional extra: "
            f"{EPHEMERIS_EXTRA}.",
        )
    try:
        epoch = Epoch.from_utc(departure_utc)
    except ValueError as error:
        raise MissionError("invalid_value", f"{departure_utc!r} is not a date.") from error
    tell = progress or (lambda update: None)
    scales = EARTH_MOON
    x0 = np.asarray(state_nd, dtype=np.float64)
    period = float(units.days_to_nd(period_days, scales))
    cr3bp = CR3BP(EARTH_MOON.mu)
    times, chain = stack_revolutions(cr3bp, x0, period, revolutions)
    span = (0.0, float(times[-1]))
    original = propagate(
        cr3bp, x0, span, t_eval=np.linspace(*span, 120 * revolutions), rtol=1e-12, atol=1e-12
    )
    tell(Progress("optimize", f"Carrying {revolutions} revolutions into the new model"))
    try:
        if model == "sun":
            phase = float(mean_sun_phase_deg(epoch))
            steps = [BCR4BP.from_system(sun_phase_deg=phase, sun_scale=s) for s in (0.5, 1.0)]
            refined = continue_through(steps, times, chain, max_seconds=max_seconds)[-1]
            flown = refined.fly()
            carried = np.asarray(flown.x)[:, :3]
        else:
            days = float(units.time_to_days(times[-1], scales)) + 5.0
            dated = EphemerisModel.from_spice(epoch, days)
            dates, placed = carry_into(dated, times, chain)
            refined = refine_in_stages(dated, dates, placed, max_seconds=max_seconds)
            flown = refined.fly()
            carried = np.array(
                [
                    dated.to_rotating(np.asarray(x, dtype=np.float64)[:6], float(t))[:3]
                    for x, t in zip(flown.x, flown.t, strict=True)
                ]
            )
    except (ValueError, RuntimeError) as error:
        raise MissionError(
            "no_family", f"The orbit could not be carried into the new model: {error}."
        ) from error
    return CarriedOrbit(
        model,
        refined,
        np.asarray(units.length_to_km(np.asarray(original.x)[:, :3], scales), dtype=np.float64),
        np.asarray(units.length_to_km(carried, scales), dtype=np.float64),
        departure_utc,
    )


# --- Sunlight along a flight, for a browser -------------------------------------------


SHADOW_BELOW = 0.5
"""Sunlight fraction below which a point of the flight counts as in shadow."""


def sunlight_along(mission: Mission, t: NDArray[np.float64], x: NDArray[np.float64]) -> Any:
    """Return the fraction of sunlight, 0 to 1, at each point of a rotating-frame flight.

    The Sun is placed by the mission's date (the bicircular model's Sun, as in
    the solve with the Sun), and the Earth and the Moon cast shadows
    (:class:`~orbitect.models.perturbations.SolarRadiationPressure` and its
    ``sunlight``). ``t`` is nondimensional time from the marked start.
    """
    model = mission.ballistic_model() or BCR4BP.from_system(
        sun_phase_deg=float(mean_sun_phase_deg(mission.epoch))
    )
    lu = EARTH_MOON.LU_km
    moon = (1.0 - EARTH_MOON.mu, 0.0, 0.0)
    earth = (-EARTH_MOON.mu, 0.0, 0.0)
    light = SolarRadiationPressure(
        model.sun_components,  # type: ignore[attr-defined]
        area_to_mass_m2kg=0.0,
        shadows=[
            Shadow(MOON.radius_km / lu, lambda _t: moon),
            Shadow(EARTH.radius_km / lu, lambda _t: earth),
        ],
    )
    return np.array(
        [
            float(light.sunlight(float(ti), [float(v) for v in xi]))
            for ti, xi in zip(t, x, strict=True)
        ]
    )
