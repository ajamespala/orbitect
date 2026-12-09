"""The web API: pose a mission or pick a family, run the work in the background, fetch the answer.

Endpoints, all JSON:

``GET /api/health``
    Is the server up, and which version.
``GET /api/options``
    What can be chosen and how to draw the system (``orbitect.options/1``).
``GET /api/orbits/{name}``
    One period of a start orbit (``orbitect.orbit/1``).
``GET /api/families``
    The families of orbits that can be browsed (``orbitect.families/1``).
``POST /api/jobs``
    Queue a piece of work. The body gives its ``kind`` and a ``request``:
    ``"solve"`` with a mission, ``"family"`` with a family's id, ``"manifold"``
    with an orbit's state and period, or ``"trade"`` with a mission and limits
    on flight time. Anything left out takes its
    default. Answers 202 with a job.
``GET /api/jobs/{id}``
    The job: ``queued``, ``running`` with the latest progress, ``done`` with a
    result (``orbitect.solve/1``, ``orbitect.family/1``,
    ``orbitect.manifold/1`` or ``orbitect.trade/1``), or ``failed`` with a
    reason in plain words.
``DELETE /api/jobs/{id}``
    Set a job aside. One that is waiting never runs; one that is running stops
    at its next step and ends as ``failed`` with the code ``cancelled``.
``POST /api/solves``, ``GET /api/solves/{id}``
    The same queue for solves alone: the body is the mission itself.

Everything else is the viewer's static files. Errors come back as
``{"error": {"code", "message"}}``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from orbitect import __version__
from orbitect.apps.documents import (
    budget_document,
    earth_document,
    families_document,
    hill_document,
    leg_document,
    options_document,
    orbit_document,
    start_comparison_document,
)
from orbitect.apps.hill import HILL_SAMPLES, hill_region
from orbitect.apps.missions import (
    CLIMB_POWERS,
    DEFAULT_FAMILY,
    DEFAULT_MEMBERS,
    KEEPING_ORBITS,
    KEEPING_REVOLUTIONS,
    KEEPING_TRIALS,
    LEARN_KEEPOUT_KM,
    LEARN_THRUST_MMS2,
    MOON_RADIUS_KM,
    SHOOTING_GROWTH,
    SIZING_LEVELS_MS,
    SIZING_RANGE_MS,
    Climb,
    EarthTrip,
    Mission,
    MissionError,
    OrbitPair,
    RouteTrade,
    Tubes,
    Vehicle,
    browse_family,
    budget,
    compare_routes,
    earth_trade,
    fly,
    fly_tubes,
    insertion_leg,
    learn_available,
    make_leg,
)
from orbitect.apps.transfers import FreeTransfers, find_free_transfers
from orbitect.apps.web import STATIC_DIR
from orbitect.apps.web.demo import PRECOMPUTED_DIR
from orbitect.apps.web.jobs import (
    Browser,
    JobQueue,
    QueueFullError,
    Solver,
    Task,
    carry_task,
    design_task,
    disposal_task,
    earth_task,
    family_task,
    gateway_task,
    keeping_task,
    learned_task,
    manifold_task,
    member_task,
    problem_task,
    search_task,
    sizing_task,
    solve_task,
    sweep_task,
    trade_task,
    transfers_task,
)
from orbitect.orbits.catalog import list_orbits

__all__ = ["STATIC_DIR", "FamilyRequest", "SolveRequest", "create_app"]

_DEFAULT = Mission()


class VehicleRequest(BaseModel):
    """The spacecraft. Every field is optional and defaults to the reference vehicle."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mass_kg: float = Field(default=_DEFAULT.vehicle.mass_kg, description="Mass at the start, kg.")
    thrust_n: float = Field(default=_DEFAULT.vehicle.thrust_n, description="Thrust per axis, N.")
    exhaust_velocity_ms: float = Field(
        default=_DEFAULT.vehicle.exhaust_velocity_ms,
        description="Exhaust velocity, m/s: specific impulse times 9.80665 m/s^2.",
    )
    propellant_on_board_kg: float = Field(
        default=_DEFAULT.vehicle.propellant_on_board_kg,
        description=(
            "Propellant in the tanks at the start, kg, part of the mass. A limit the "
            "solver keeps to whenever the mass is carried."
        ),
    )
    power_w: float = Field(
        default=_DEFAULT.vehicle.power_w,
        description="Electrical power of the electric engine, W. Electric engine only.",
    )
    efficiency: float = Field(
        default=_DEFAULT.vehicle.efficiency,
        description="Share of the electrical power that reaches the jet, 0 to 1. Electric only.",
    )
    isp_min_s: float = Field(
        default=_DEFAULT.vehicle.isp_min_s,
        description="Lowest specific impulse of the electric engine, s. Sets its largest thrust.",
    )
    isp_max_s: float = Field(
        default=_DEFAULT.vehicle.isp_max_s,
        description="Highest specific impulse of the electric engine, s. Each answer is checked.",
    )


class OptionsRequest(BaseModel):
    """Limits on the trajectory."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    keepout_km: float = Field(
        default=_DEFAULT.keepout_km, description="Radius of the keep-out zone around the Moon, km."
    )
    max_days: float = Field(default=_DEFAULT.max_days, description="Longest allowed flight, days.")
    free_departure: bool = Field(
        default=_DEFAULT.free_departure,
        description="Let the solver choose where on the start orbit to leave from.",
    )
    engine: Literal["thrusters", "single", "electric", "instant"] = Field(
        default="thrusters",
        description=(
            "Thrusters on each axis, one engine that points anywhere, an electric engine "
            "at constant power, or instant burns."
        ),
    )
    track_mass: bool = Field(
        default=False,
        description=(
            "Carry the mass in the dynamics as propellant burns, which makes the propellant "
            "on board a limit. Not for instant burns or thrust energy; always on for the "
            "electric engine."
        ),
    )
    cross_check: bool = Field(
        default=False,
        description="Solve the answer again by the indirect method and compare the two.",
    )
    minimize: Literal["propellant", "energy", "time"] = Field(
        default="propellant", description="What to minimize. Thrusters only."
    )
    model: Literal["cr3bp", "sun"] = Field(
        default="cr3bp",
        description="Fly in the Earth-Moon model alone, or with the Sun.",
    )
    departure_utc: str = Field(
        default=_DEFAULT.departure_utc,
        description="The date at the orbit's marked start, UTC, e.g. 2027-01-01T06:30:00.",
    )
    hold_band: bool = Field(
        default=False,
        description=(
            "The electric engine only: hold its exhaust velocity to the band inside the "
            "solve, in one solve from the answer without it. A few minutes."
        ),
    )
    real_system: bool = Field(
        default=False,
        description=(
            "Solve the answer again in the real solar system at that date (JPL's DE440). "
            "Needs the ephemeris extra and one engine that points anywhere. Minutes."
        ),
    )
    robust: bool = Field(
        default=False,
        description=(
            "Find one thrust plan that survives the spread of errors below, beside the plan "
            "as solved. Thrusters or one engine. About five minutes."
        ),
    )
    robust_thrust_pct: float = Field(
        default=1.0, ge=0.0, le=20.0, description="Thrust off by up to this, percent."
    )
    robust_pointing_deg: float = Field(
        default=0.5, ge=0.0, le=10.0, description="Pointing off by up to this, degrees."
    )
    robust_delay_hours: float = Field(
        default=1.0, ge=0.0, description="A start up to this late, hours."
    )
    robust_outage_hours: float = Field(
        default=0.0,
        ge=0.0,
        description="An engine outage this long, anywhere in the burn, hours.",
    )
    on_off: bool = Field(
        default=False,
        description=(
            "One engine that cannot throttle: solve the answer again with the engine only "
            "on or off, beside the throttled answer. A minute or two."
        ),
    )
    moon_field_degree: Literal[0, 4, 8, 16] = Field(
        default=0,
        description=(
            "Solve the answer again with the Moon's measured gravity to this degree, beside "
            "the point-mass Moon; 0 leaves it out. Under a minute at degree 4."
        ),
    )


class SolveRequest(BaseModel):
    """A mission to solve."""

    model_config = ConfigDict(extra="forbid")

    start: str = Field(default=_DEFAULT.start, description="A start orbit id from /api/options.")
    destination: str = Field(
        default=_DEFAULT.destination, description="A destination id from /api/options."
    )
    vehicle: VehicleRequest = VehicleRequest()
    options: OptionsRequest = OptionsRequest()

    def mission(self) -> Mission:
        """Build the mission, raising :class:`MissionError` if it cannot be posed."""
        return Mission(
            start=self.start,
            destination=self.destination,
            vehicle=Vehicle(**self.vehicle.model_dump()),
            **self.options.model_dump(),
        )


class FamilyRequest(BaseModel):
    """A family of orbits to measure for browsing."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default=DEFAULT_FAMILY, description="A family id from /api/families.")
    source: Literal["catalog", "computed"] = Field(
        default="catalog",
        description="Where the members come from: the shipped catalog samples, or the "
        "model alone, which also finds the family's branch points.",
    )
    branch: list[Annotated[int, Field(ge=0)]] = Field(
        default_factory=list,
        max_length=4,
        description="For a computed family: the branch points to leave by, in turn, each "
        "counted from 0 along its family.",
    )
    max_members: int | None = Field(
        default=None, description="Most orbits of a computed family. Defaults to 60."
    )


class SolveJob(BaseModel):
    """A solve, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["solve"]
    request: SolveRequest = SolveRequest()


class FamilyJob(BaseModel):
    """A family of orbits, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["family"]
    request: FamilyRequest = FamilyRequest()


class ManifoldRequest(BaseModel):
    """An orbit whose tubes to fly: the trajectories that leave it or arrive at it."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    state_nd: list[float] = Field(
        min_length=6,
        max_length=6,
        description="A state on the orbit, nondimensional, rotating frame: x, y, z, vx, vy, vz.",
    )
    period_days: float = Field(description="The orbit's period, days.")
    kind: Literal["unstable", "stable"] = Field(
        default="unstable", description="Trajectories that leave the orbit, or that arrive."
    )
    days: float = Field(default=120.0, description="Longest flight of each trajectory, days.")
    starts: int = Field(default=24, description="Points around the orbit to start from.")
    name: str = Field(default="orbit", max_length=80, description="A label for the orbit.")


class ManifoldJob(BaseModel):
    """An orbit's tubes, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["manifold"]
    request: ManifoldRequest


class TransfersRequest(BaseModel):
    """An orbit whose free transfers to the other side of the Moon to look for."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    state_nd: list[float] = Field(
        min_length=6,
        max_length=6,
        description="A state on the orbit, nondimensional, rotating frame: x, y, z, vx, vy, vz.",
    )
    period_days: float = Field(description="The orbit's period, days.")
    family: str = Field(
        description="Its family: lyapunov-l1, lyapunov-l2, or a northern or southern halo "
        "family around L1 or L2."
    )
    days: float = Field(default=30.0, description="Longest flight of either leg, days.")
    samples: int = Field(default=60, description="Points round each orbit its tube is cut from.")
    member: int | None = Field(default=None, ge=0, description="Its place in its family.")
    source: Literal["catalog", "computed"] = Field(
        default="catalog", description="Where its family came from."
    )


class MemberRequest(BaseModel):
    """Orbits of a computed family between the members its walk found."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    family: FamilyRequest = Field(description="The computed family, as a family job asks for it.")
    arclength_nd: float | None = Field(
        default=None, description="A place along the family, as the slider holds it."
    )
    period_days: float | None = Field(
        default=None, description="Or a period: every orbit of the family that has it, days."
    )


class MemberJob(BaseModel):
    """Orbits between a family's members, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["member"]
    request: MemberRequest


class TransfersJob(BaseModel):
    """An orbit's free transfers, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["transfers"]
    request: TransfersRequest


RouteKind = Literal["direct", "instant", "scanned", "shooting", "aimed"]
_ALL_KINDS: tuple[RouteKind, ...] = ("direct", "instant", "scanned", "shooting", "aimed")


class TradeRequest(SolveRequest):
    """A trip whose every kind of answer to compare: a mission, and limits on flight time."""

    flight_days: list[float] = Field(
        default_factory=lambda: [60.0, 80.0, 100.0, 120.0, 150.0],
        min_length=1,
        max_length=8,
        description="Limits on flight time for the low-energy routes, days.",
    )
    kinds: list[RouteKind] = Field(
        default_factory=lambda: list(_ALL_KINDS),
        min_length=1,
        description="Which kinds of answer to look for.",
    )
    shooting_growth: float = Field(
        default=SHOOTING_GROWTH,
        description=(
            "The most one multiple-shooting arc may multiply a change at its start. "
            "Smaller cuts the flight into more, shorter arcs."
        ),
    )


class TradeJob(BaseModel):
    """A trip's trade of delta-v against flight time, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["trade"]
    request: TradeRequest = TradeRequest()


class EarthRequest(BaseModel):
    """A transfer between two circular Earth orbits; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    from_altitude_km: float = Field(default=400.0, description="Height of the first orbit, km.")
    to_altitude_km: float = Field(default=35_786.0, description="Height of the second orbit, km.")
    mass_kg: float = Field(default=1000.0, description="The vehicle's mass at the start, kg.")
    chemical_isp_s: float = Field(default=320.0, description="Specific impulse for burns, s.")
    electric_isp_s: float = Field(default=1800.0, description="Electric engine's, s.")
    lead_deg: float = Field(default=0.0, description="A target's lead on the second orbit, deg.")

    def trip(self) -> EarthTrip:
        return EarthTrip(**self.model_dump())


class EarthJob(BaseModel):
    """Every option of an Earth-orbit trade solved and checked, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["earth"]
    request: EarthRequest = EarthRequest()


class ProblemRequest(BaseModel):
    """One question about the problems page's climb; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    question: Literal["choose", "budget", "whole", "phases"] = "choose"
    power: Literal["lower", "standard", "higher"] = Field(
        default="standard", description="The engine's power, in words."
    )
    budget_share: float = Field(
        default=0.8, description="Engine-on time allowed, as a share of the free answer's."
    )
    mass_kg: float = Field(default=1000.0, description="The vehicle's mass at the start, kg.")

    def climb(self) -> Climb:
        return Climb(
            question=self.question,
            power=CLIMB_POWERS[self.power][1],
            budget_share=self.budget_share,
            mass_kg=self.mass_kg,
        )


class ProblemJob(BaseModel):
    """A question about a climb, answered and checked, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["problem"]
    request: ProblemRequest = ProblemRequest()


class DesignRequest(BaseModel):
    """A transfer between two orbits to design; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    departure: str = Field(default="halo_l2_southern", description="A shipped orbit's name.")
    arrival: str = Field(
        default="butterfly_northern",
        description='A shipped orbit\'s name, or "low_lunar" for a circular orbit about the Moon.',
    )
    low_lunar_altitude_km: float = Field(default=100.0, description="That orbit's height, km.")
    flight_days: list[float] = Field(
        default_factory=lambda: [3.0, 6.0, 10.0],
        min_length=1,
        max_length=5,
        description="Flight times of the direct routes, days.",
    )
    mass_kg: float = Field(default=1000.0, description="The vehicle's mass, kg.")
    isp_s: float = Field(default=320.0, description="Specific impulse of the burns, s.")

    def pair(self) -> OrbitPair:
        asked = self.model_dump()
        asked["flight_days"] = tuple(asked["flight_days"])
        return OrbitPair(**asked)


class DesignJob(BaseModel):
    """A transfer between two orbits, designed and checked, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["design"]
    request: DesignRequest = DesignRequest()


class SweepJob(BaseModel):
    """A month of departure dates in the real solar system, for one escape, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["sweep"]
    request: SolveRequest = SolveRequest()


class SizingRequest(BaseModel):
    """The exhaust velocities to try first when sizing the escape's engine."""

    model_config = ConfigDict(extra="forbid")

    levels_ms: list[float] = Field(
        default_factory=lambda: list(SIZING_LEVELS_MS),
        min_length=2,
        max_length=6,
        description="Exhaust velocities tried first, m/s, between 2,000 and 6,000.",
    )


class SizingJob(BaseModel):
    """The reference escape's engine sized for the least propellant, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["sizing"]
    request: SizingRequest = SizingRequest()


class DisposalRequest(BaseModel):
    """An orbit to leave for good; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    orbit: str = Field(default="halo_l2_southern", description="A shipped orbit's name.")
    keepout_km: float | None = Field(
        default=62112.0, description="Keep-out zone around the Moon, km; null for none."
    )
    mass_kg: float = Field(default=1000.0, description="The vehicle's mass, kg.")


class DisposalJob(BaseModel):
    """Every way out from an orbit, each ending judged, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["disposal"]
    request: DisposalRequest = DisposalRequest()


class KeepingRequest(BaseModel):
    """Station-keeping on an orbit; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    orbit: str = Field(
        default="nrho_9_2_l2_southern", description="nrho_9_2_l2_southern or halo_l2_southern."
    )
    trials: int = Field(default=KEEPING_TRIALS, ge=1, le=50, description="Monte Carlo trials.")
    revolutions: int = Field(
        default=KEEPING_REVOLUTIONS, ge=1, le=40, description="Revolutions each trial flies."
    )
    nav_position_km: float = Field(
        default=1.0, ge=0.0, description="Navigation error in position, km, one sigma per axis."
    )
    nav_velocity_ms: float = Field(
        default=0.01, ge=0.0, description="Navigation error in velocity, m/s, one sigma per axis."
    )
    execution_pct: float = Field(
        default=1.5, ge=0.0, description="Error in each burn, percent of its size, one sigma."
    )
    mass_kg: float = Field(default=1000.0, gt=0.0, description="The vehicle's mass, kg.")
    exhaust_velocity_ms: float = Field(
        default=3000.0, gt=0.0, description="The engine's exhaust velocity, m/s."
    )
    sun_phase_deg: float | None = Field(
        default=None,
        description=(
            "Fly with the Sun at this angle in degrees, the orbit carried into that model "
            "first; null for the Earth and the Moon alone."
        ),
    )


class KeepingJob(BaseModel):
    """Station-keeping on an orbit as a Monte Carlo, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["keeping"]
    request: KeepingRequest = KeepingRequest()


class GatewayRequest(BaseModel):
    """The Gateway-orbit mission; anything left out takes its default."""

    model_config = ConfigDict(extra="forbid")

    v_infinity_kms: float = Field(
        default=0.9, ge=0.0, le=3.0, description="Arrival speed relative to the Moon, km/s."
    )
    years: float = Field(default=1.0, gt=0.0, le=30.0, description="Years on station.")
    percentile: Literal["mean", "p95"] = Field(
        default="p95", description="Station-keeping at the mean or the 95th percentile."
    )
    mass_kg: float = Field(default=1000.0, gt=0.0, description="The vehicle's mass, kg.")
    exhaust_velocity_ms: float = Field(
        default=3000.0, gt=0.0, description="The engine's exhaust velocity, m/s."
    )


class GatewayJob(BaseModel):
    """The Gateway-orbit mission budgeted, station-keeping first, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["gateway"]
    request: GatewayRequest = GatewayRequest()


class LegRequest(BaseModel):
    """One leg of a mission budget."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="Leg", max_length=120, description="A plain label.")
    delta_v_ms: float = Field(description="Delta-v before any margin, m/s.")
    margin_pct: float = Field(default=0.0, ge=0.0, description="Margin on the delta-v, percent.")
    exhaust_velocity_ms: float | None = Field(
        default=None, description="This leg's exhaust velocity, m/s; null for the vehicle's."
    )
    source: str = Field(default="given", max_length=200, description="Where the number came from.")
    check: Literal["pass", "fail"] | None = Field(
        default=None, description="The leg's own verdict, from the app that made it."
    )
    note: str = Field(default="", max_length=400, description="What to know about the leg.")


class BudgetRequest(BaseModel):
    """A mission's legs and vehicle, to budget."""

    model_config = ConfigDict(extra="forbid")

    legs: list[LegRequest] = Field(max_length=30, description="The legs in the order flown.")
    mass_kg: float = Field(default=1000.0, description="The vehicle's mass at the start, kg.")
    exhaust_velocity_ms: float = Field(
        default=3000.0, description="Exhaust velocity for legs that name none, m/s."
    )
    propellant_kg: float | None = Field(
        default=None, description="Propellant on board, kg, to check against; null for none."
    )


class SearchJob(BaseModel):
    """A mission solved, then searched for a cheaper route, as a job: half an hour."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["search"]
    request: SolveRequest = SolveRequest()
    longer: bool = Field(
        default=False,
        description="Give each solve 300 s instead of 150 s, for starts that ran out of time.",
    )


class LearnedRequest(BaseModel):
    """The escape with a thrust and keep-out radius the learned examples cover."""

    model_config = ConfigDict(extra="forbid")

    thrust_mms2: float = Field(default=1.2, description="Thrust on each axis, mm/s^2, 0.9 to 1.5.")
    keepout_km: float = Field(
        default=60000.0, description="Keep-out radius, km, 54,000 to 64,000."
    )


class LearnedJob(BaseModel):
    """The escape found from learned starts, as a job."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["learned"]
    request: LearnedRequest = LearnedRequest()


class CarryRequest(BaseModel):
    """A periodic orbit to carry into a model with the Sun, or the real solar system."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    state_nd: list[float] = Field(
        min_length=6,
        max_length=6,
        description="A state on the orbit, nondimensional, rotating frame.",
    )
    period_days: float = Field(description="The orbit's period, days.")
    model: Literal["sun", "ephemeris"] = Field(
        default="sun", description="With the Sun, or the real solar system (DE440)."
    )
    departure_utc: str = Field(
        default="2027-01-01T00:00:00", description="The date at the first node, UTC."
    )
    revolutions: int = Field(default=6, ge=1, le=40, description="Revolutions to carry.")
    name: str = Field(default="orbit", max_length=80, description="A label for the orbit.")


class CarryJob(BaseModel):
    """An orbit carried into another model, as a job: seconds."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["carry"]
    request: CarryRequest


JobRequest = Annotated[
    SolveJob
    | FamilyJob
    | ManifoldJob
    | TradeJob
    | TransfersJob
    | MemberJob
    | EarthJob
    | ProblemJob
    | DesignJob
    | SweepJob
    | SizingJob
    | DisposalJob
    | KeepingJob
    | GatewayJob
    | SearchJob
    | CarryJob
    | LearnedJob,
    Field(discriminator="kind"),
]


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def create_app(
    *,
    solver: Solver = fly,
    browser: Browser = browse_family,
    flier: Callable[..., Tubes] = fly_tubes,
    comparer: Callable[..., RouteTrade] = compare_routes,
    finder: Callable[..., FreeTransfers] = find_free_transfers,
    time_limit_s: float = 180.0,
    static_dir: Path | None = STATIC_DIR,
) -> FastAPI:
    """Build the web application.

    Parameters
    ----------
    solver : Solver
        What solves a mission. Tests pass a stand-in; the default is the real one.
    browser : Browser
        What measures a family of orbits. Tests pass a stand-in.
    flier : callable
        What flies an orbit's tubes. Tests pass a stand-in.
    finder : callable
        What finds an orbit's free transfers. Tests pass a stand-in.
    comparer : callable
        What compares every route for a trip. Tests pass a stand-in.
    time_limit_s : float
        Longest one job may run, in seconds.
    static_dir : Path or None
        Folder with the viewer's files, served at ``/``. None serves the API only.

    Returns
    -------
    fastapi.FastAPI
        The application. Each one owns its own job queue.
    """
    queue = JobQueue(time_limit_s=time_limit_s)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        queue.close()

    app = FastAPI(
        title="Orbitect",
        version=__version__,
        summary="Pose a mission or pick a family of orbits, run the work, fetch the answer.",
        lifespan=lifespan,
    )

    @app.exception_handler(MissionError)
    async def mission_error(_: Request, error: MissionError) -> JSONResponse:
        return _error(422, error.code, error.message)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'][1:]) or 'body'}: {item['msg']}"
            for item in error.errors()
        )
        return _error(422, "invalid_request", f"The request could not be read. {problems}.")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/options")
    def options() -> dict[str, Any]:
        return options_document()

    @app.get("/api/orbits/{name}", response_model=None)
    def orbit(name: str) -> dict[str, Any] | JSONResponse:
        try:
            return orbit_document(name)
        except KeyError:
            return _error(404, "unknown_orbit", f"There is no orbit named {name!r}.")

    @app.get("/api/families")
    def families() -> dict[str, Any]:
        return families_document()

    def start(task: Task) -> dict[str, Any] | JSONResponse:
        try:
            job = queue.submit(task)
        except QueueFullError:
            return _error(429, "busy", "Too much work is waiting. Try again in a minute.")
        return queue.document(job)

    def look_up(job_id: str, what: str = "job") -> dict[str, Any] | JSONResponse:
        job = queue.get(job_id)
        if job is None:
            return _error(404, f"unknown_{what}", f"There is no {what} with that id.")
        return queue.document(job)

    @app.post("/api/jobs", status_code=202, response_model=None)
    def start_job(body: JobRequest) -> dict[str, Any] | JSONResponse:
        if isinstance(body, TradeJob):
            trip = body.request
            task = trade_task(
                trip.mission(),
                trip.flight_days,
                comparer,
                kinds=trip.kinds,
                shooting_growth=trip.shooting_growth,
            )
            return start(task)
        if isinstance(body, CarryJob):
            return start(carry_task(body.request.model_dump()))
        if isinstance(body, SearchJob):
            return start(search_task(body.request.mission(), longer=body.longer))

        if isinstance(body, LearnedJob):
            learning = body.request
            dataset = PRECOMPUTED_DIR / "learn" / "escape.npz"
            if not dataset.exists():
                return _error(404, "not_shipped", "This installation has no learned examples.")
            low, high = LEARN_THRUST_MMS2
            near, far = LEARN_KEEPOUT_KM
            if not (low <= learning.thrust_mms2 <= high and near <= learning.keepout_km <= far):
                raise MissionError(
                    "invalid_value",
                    f"The learned examples cover a thrust of {low:g} to {high:g} mm/s^2 and a "
                    f"keep-out zone of {near:,.0f} to {far:,.0f} km.",
                )
            return start(learned_task(learning.thrust_mms2, learning.keepout_km, dataset))
        if isinstance(body, KeepingJob):
            keeping = body.request
            if keeping.orbit not in KEEPING_ORBITS:
                names = ", ".join(KEEPING_ORBITS)
                raise MissionError("unknown_start", f"Station-keeping is offered on {names}.")
            return start(keeping_task(keeping.model_dump()))
        if isinstance(body, GatewayJob):
            return start(gateway_task(body.request.model_dump()))
        if isinstance(body, DisposalJob):
            leaving = body.request
            if leaving.orbit not in list_orbits():
                raise MissionError("unknown_start", f"There is no orbit named {leaving.orbit!r}.")
            if leaving.keepout_km is not None and leaving.keepout_km < MOON_RADIUS_KM:
                raise MissionError(
                    "invalid_value",
                    "The keep-out zone must be at least the Moon's radius, "
                    f"{MOON_RADIUS_KM:,.1f} km.",
                )
            if not leaving.mass_kg > 0.0:
                raise MissionError("invalid_value", "The mass must be positive.")
            return start(disposal_task(leaving.orbit, leaving.keepout_km, leaving.mass_kg))
        if isinstance(body, SizingJob):
            levels = body.request.levels_ms
            low, high = SIZING_RANGE_MS
            if not all(low <= v <= high for v in levels):
                raise MissionError(
                    "invalid_value",
                    f"Give two or more exhaust velocities between {low:,.0f} and {high:,.0f} m/s.",
                )
            return start(sizing_task(levels))
        if isinstance(body, SweepJob):
            return start(sweep_task(body.request.mission()))
        if isinstance(body, DesignJob):
            return start(design_task(body.request.pair()))
        if isinstance(body, ProblemJob):
            return start(problem_task(body.request.climb()))
        if isinstance(body, EarthJob):
            return start(earth_task(body.request.trip()))
        if isinstance(body, MemberJob):
            wanted_member = body.request
            if wanted_member.family.source != "computed":
                raise MissionError(
                    "invalid_value",
                    "Orbits between the members come from a family computed from the model.",
                )
            return start(
                member_task(
                    wanted_member.family.id,
                    branch=wanted_member.family.branch,
                    max_members=wanted_member.family.max_members or DEFAULT_MEMBERS,
                    arclength_nd=wanted_member.arclength_nd,
                    period_days=wanted_member.period_days,
                )
            )
        if isinstance(body, TransfersJob):
            pair = body.request
            return start(
                transfers_task(
                    pair.state_nd,
                    pair.period_days,
                    pair.family,
                    days=pair.days,
                    samples=pair.samples,
                    member=pair.member,
                    source=pair.source,
                    finder=finder,
                )
            )
        if isinstance(body, ManifoldJob):
            wanted = body.request
            return start(
                manifold_task(
                    wanted.state_nd,
                    wanted.period_days,
                    kind=wanted.kind,
                    days=wanted.days,
                    starts=wanted.starts,
                    name=wanted.name,
                    flier=flier,
                )
            )
        if isinstance(body, FamilyJob):
            asked = body.request
            return start(
                family_task(
                    asked.id,
                    browser,
                    source=asked.source,
                    branch=asked.branch,
                    max_members=asked.max_members or DEFAULT_MEMBERS,
                )
            )
        return start(solve_task(body.request.mission(), solver))

    @app.post("/api/budget")
    def mission_budget_now(body: BudgetRequest) -> dict[str, Any]:
        # The rocket equation leg by leg: instant, so answered at once.
        legs = [
            make_leg(
                leg.name,
                leg.delta_v_ms,
                margin_pct=leg.margin_pct,
                exhaust_velocity_ms=leg.exhaust_velocity_ms,
                source=leg.source,
                check=leg.check,
                note=leg.note,
            )
            for leg in body.legs
        ]
        plan = budget(
            legs,
            mass_kg=body.mass_kg,
            exhaust_velocity_ms=body.exhaust_velocity_ms,
            propellant_kg=body.propellant_kg,
        )
        return budget_document(plan)

    @app.get("/api/insertion")
    def insertion(
        orbit: str = "nrho_9_2_l2_southern", v_infinity_kms: float = 0.9
    ) -> dict[str, Any]:
        # One burn at perilune from a trans-lunar arrival: under a second.
        return leg_document(insertion_leg(orbit, v_infinity_kms))

    @app.get("/api/learn", response_model=None)
    def learn() -> dict[str, Any] | JSONResponse:
        # The same twelve escapes solved from each kind of start: shipped, as it
        # takes a quarter of an hour.
        shipped = PRECOMPUTED_DIR / "learn" / "comparison.json"
        if not shipped.exists():
            return _error(404, "not_shipped", "This installation has no start comparison.")
        return {
            **start_comparison_document(json.loads(shipped.read_text())),
            "network_available": learn_available(),
            "thrust_mms2": list(LEARN_THRUST_MMS2),
            "keepout_km": list(LEARN_KEEPOUT_KM),
        }

    @app.get("/api/sweep", response_model=None)
    def sweep() -> dict[str, Any] | JSONResponse:
        # The one-engine escape over a month of dates: an hour to compute, so shipped.
        shipped = PRECOMPUTED_DIR / "sweeps" / "escape--single.json"
        if not shipped.exists():
            return _error(404, "not_shipped", "This installation has no precomputed sweep.")
        result: dict[str, Any] = json.loads(shipped.read_text())
        return result

    @app.get("/api/earth", response_model=None)
    def earth(
        from_altitude_km: float = 400.0,
        to_altitude_km: float = 35_786.0,
        mass_kg: float = 1000.0,
        chemical_isp_s: float = 320.0,
        electric_isp_s: float = 1800.0,
        lead_deg: float = 0.0,
    ) -> dict[str, Any]:
        # The closed forms and the porkchop: a fraction of a second, so no job.
        trip = EarthRequest(
            from_altitude_km=from_altitude_km,
            to_altitude_km=to_altitude_km,
            mass_kg=mass_kg,
            chemical_isp_s=chemical_isp_s,
            electric_isp_s=electric_isp_s,
            lead_deg=lead_deg,
        ).trip()
        return earth_document(earth_trade(trip))

    @app.get("/api/hill", response_model=None)
    def hill(jacobi_nd: float, samples: int = HILL_SAMPLES) -> dict[str, Any]:
        # About 0.05 s at the default samples: quick enough to answer at once.
        return hill_document(hill_region(jacobi_nd, samples=samples))

    @app.get("/api/jobs/{job_id}", response_model=None)
    def get_job(job_id: str) -> dict[str, Any] | JSONResponse:
        return look_up(job_id)

    @app.delete("/api/jobs/{job_id}", response_model=None)
    def cancel_job(job_id: str) -> dict[str, Any] | JSONResponse:
        job = queue.cancel(job_id)
        if job is None:
            return _error(404, "unknown_job", "There is no job with that id.")
        return queue.document(job)

    @app.post("/api/solves", status_code=202, response_model=None)
    def start_solve(request: SolveRequest) -> dict[str, Any] | JSONResponse:
        return start(solve_task(request.mission(), solver))

    @app.get("/api/solves/{job_id}", response_model=None)
    def get_solve(job_id: str) -> dict[str, Any] | JSONResponse:
        return look_up(job_id, "solve")

    if static_dir is not None:
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="viewer")
    return app
