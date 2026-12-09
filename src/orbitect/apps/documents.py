"""JSON documents: what the web API sends, as plain dictionaries.

Three documents, each tagged with a ``schema`` name and version:

``orbitect.options/1``
    What can be chosen: start orbits, destinations, defaults and limits, plus the
    geometry a viewer needs to draw the Earth-Moon system.
``orbitect.orbit/1``
    One period of a start orbit, for drawing.
``orbitect.solve/1``
    A solved mission: headline numbers, every measure of the trajectory, the
    flown trajectory, the thrust history and the reports that check it.
``orbitect.families/1``
    The families of periodic orbits that can be browsed, with plain-language
    names.
``orbitect.family/1``
    One family as a ribbon of orbits: each member's path over one period, its
    stability and its closest pass of the Moon, in order along the family. A
    family computed from the model also lists its branch points, each with the
    request that asks for the family leaving there.
``orbitect.trade/1``
    Every kind of answer for one trip, each with the keep-out zone and without:
    delta-v and propellant against flight time, with a pass or fail on each.
``orbitect.manifold/1``
    The trajectories that leave one orbit, or arrive at it, without thrust, each
    with how it ends, and the best place on the orbit for a small burn.

Conventions: every key that holds a physical quantity ends in its unit (``_km``,
``_kms``, ``_ms``, ``_ms2``, ``_days``, ``_kg``, ``_n``; ``_nd`` for the engine's
nondimensional units), and every block of states names its frame. Positions are
measured from the Earth-Moon barycenter. In the rotating frame the x-axis points
from the Earth to the Moon and z is along the orbital angular momentum.

The trajectory in a solve document is the flown one: the thrust history integrated
by the propagator, which is what the feasibility report checks. The control is
given at the solver's mesh nodes and is linear in between.

Checks come as a list of reports, each a question with a pass or fail answer and
the rows behind it: the feasibility report (can it be flown?) and the Pontryagin
report (is it a local optimum?). A result passes only if every report does.
``prices`` lists what each limit in the problem costs: the saving per unit it is
loosened.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BPoly
from scipy.spatial import cKDTree

from orbitect import __version__
from orbitect.apps.hill import HillRegion
from orbitect.apps.missions import (
    CLOSURE_LIMIT_KM,
    DEFAULT_FAMILY,
    DESTINATIONS,
    ENGINES,
    EPHEMERIS_EXTRA,
    KEEPING_ORBITS,
    LOW_LUNAR,
    MAX_DAYS_RANGE,
    MINIMIZE,
    MODELS,
    MOON_FIELD_DEGREES,
    MOON_RADIUS_KM,
    QUESTIONS,
    ROUTE_KINDS,
    ROUTE_POINTS,
    SHADOW_BELOW,
    SHOOTING_GROWTH,
    ClimbAnswer,
    ClimbResult,
    Coast,
    DesignedTransfer,
    DisposalPlan,
    EarthTrade,
    FamilyMember,
    FamilyRibbon,
    GatewayMission,
    KeepingRun,
    Mission,
    MissionResult,
    RouteTrade,
    Sweep,
    Tubes,
    climb_power_wkg,
    ephemeris_available,
    family_infos,
    moon_distance_km,
    orbit_path,
    start_label,
    sunlight_along,
)
from orbitect.apps.sizing import SizingTrade
from orbitect.apps.transfers import FreeTransfers
from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import exhaust_velocity, propellant_mass
from orbitect.orbits.catalog import PeriodicOrbit, list_orbits, load_orbit
from orbitect.verify.feasibility import Check, FeasibilityReport
from orbitect.verify.pontryagin import PontryaginReport

__all__ = [
    "DISPOSAL_SCHEMA",
    "EARTH_SCHEMA",
    "FAMILIES_SCHEMA",
    "FAMILY_SCHEMA",
    "HILL_SCHEMA",
    "MANIFOLD_SCHEMA",
    "MEMBER_SCHEMA",
    "OPTIONS_SCHEMA",
    "ORBIT_SCHEMA",
    "ORBIT_TRANSFER_SCHEMA",
    "PROBLEM_SCHEMA",
    "SIZING_SCHEMA",
    "SOLVE_SCHEMA",
    "SWEEP_SCHEMA",
    "TRADE_SCHEMA",
    "TRANSFERS_SCHEMA",
    "disposal_document",
    "earth_document",
    "families_document",
    "family_document",
    "family_request_document",
    "hill_document",
    "manifold_document",
    "manifold_request_document",
    "member_document",
    "member_request_document",
    "mission_document",
    "options_document",
    "orbit_document",
    "orbit_transfer_document",
    "problem_document",
    "sizing_document",
    "solve_document",
    "sweep_document",
    "trade_document",
    "trade_request_document",
    "transfers_document",
    "transfers_request_document",
]

OPTIONS_SCHEMA = "orbitect.options/1"
ORBIT_SCHEMA = "orbitect.orbit/1"
SOLVE_SCHEMA = "orbitect.solve/1"
FAMILIES_SCHEMA = "orbitect.families/1"
FAMILY_SCHEMA = "orbitect.family/1"
MANIFOLD_SCHEMA = "orbitect.manifold/1"
TRADE_SCHEMA = "orbitect.trade/1"
HILL_SCHEMA = "orbitect.hill/1"
MEMBER_SCHEMA = "orbitect.member/1"
TRANSFERS_SCHEMA = "orbitect.transfers/1"

_FRAME = "rotating"
_DAY_S = 86400.0


def _finite(value: Any) -> Any:
    """Return a JSON value with every NaN or infinity, at any depth, made null."""
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(item) for item in value]
    return value


def _number(value: float) -> float | None:
    """Return a JSON-safe float: JSON has no NaN or infinity, so those become null."""
    value = float(value)
    return value if math.isfinite(value) else None


def _rows(values: NDArray[np.float64]) -> list[Any]:
    """Return an array as nested lists of finite floats."""
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError("cannot serialize non-finite values")
    out: list[Any] = array.tolist()
    return out


def _position_km(x_nd: float, y_nd: float = 0.0, z_nd: float = 0.0) -> list[float]:
    return [float(units.length_to_km(v, EARTH_MOON)) for v in (x_nd, y_nd, z_nd)]


def mission_document(mission: Mission) -> dict[str, Any]:
    """Return a mission as the request body that poses it."""
    return {
        "start": mission.start,
        "destination": mission.destination,
        "vehicle": asdict(mission.vehicle),
        "options": {
            "keepout_km": mission.keepout_km,
            "max_days": mission.max_days,
            "free_departure": mission.free_departure,
            "engine": mission.engine,
            "track_mass": mission.track_mass,
            "minimize": mission.minimize,
            "cross_check": mission.cross_check,
            "model": mission.model,
            "departure_utc": mission.departure_utc,
            "real_system": mission.real_system,
            "hold_band": mission.hold_band,
            "moon_field_degree": mission.moon_field_degree,
            "on_off": mission.on_off,
            "robust": mission.robust,
            "robust_thrust_pct": mission.robust_thrust_pct,
            "robust_pointing_deg": mission.robust_pointing_deg,
            "robust_delay_hours": mission.robust_delay_hours,
            "robust_outage_hours": mission.robust_outage_hours,
        },
    }


def options_document() -> dict[str, Any]:
    """Return everything a front end needs before the first solve.

    Returns
    -------
    dict
        An ``orbitect.options/1`` document: the system's geometry, the start
        orbits and destinations with plain-language labels, the default mission
        and the accepted ranges.
    """
    system = EARTH_MOON
    lagrange = CR3BP(system.mu).lagrange_points()
    return {
        "schema": OPTIONS_SCHEMA,
        "version": __version__,
        # Whether a mission can be solved again in the real solar system here.
        "real_system_available": ephemeris_available(),
        # Degrees of the Moon's measured gravity a mission can be solved again with.
        "moon_field_degrees": list(MOON_FIELD_DEGREES),
        # Orbits station-keeping is offered on, with plain labels.
        "keeping_orbits": [{"id": key, "label": label} for key, label in KEEPING_ORBITS.items()],
        "system": {
            "name": system.name,
            "frame": _FRAME,
            "length_unit_km": system.LU_km,
            "time_unit_days": system.TU_s / _DAY_S,
            # The rotating frame turns once per time unit of 2 pi.
            "rotation_rate_rad_per_day": _DAY_S / system.TU_s,
            "bodies": [
                {
                    "name": EARTH.name,
                    "radius_km": EARTH.radius_km,
                    "position_km": _position_km(system.x_primary),
                },
                {
                    "name": MOON.name,
                    "radius_km": MOON.radius_km,
                    "position_km": _position_km(system.x_secondary),
                },
            ],
            "lagrange_points": [
                {"name": f"L{i + 1}", "position_km": _position_km(*point)}
                for i, point in enumerate(lagrange)
            ],
        },
        "starts": [
            {
                "id": name,
                "label": start_label(name),
                "description": description,
                "period_days": load_orbit(name).period_days,
                "moon_distance_km": moon_distance_km(load_orbit(name)),
            }
            for name, description in list_orbits().items()
        ],
        "destinations": [
            {"id": d.id, "label": d.label, "description": d.description}
            for d in DESTINATIONS.values()
        ],
        "engines": [
            {"id": key, "label": label, "description": text}
            for key, (label, text) in ENGINES.items()
        ],
        "minimize": [
            {"id": key, "label": label, "description": text}
            for key, (label, text) in MINIMIZE.items()
        ],
        "models": [
            {"id": key, "label": label, "description": text}
            for key, (label, text) in MODELS.items()
        ],
        "defaults": mission_document(Mission()),
        "limits": {
            "keepout_km": {"min": MOON_RADIUS_KM},
            "max_days": {"min": MAX_DAYS_RANGE[0], "max": MAX_DAYS_RANGE[1]},
        },
    }


def orbit_document(name: str, *, points: int = 361) -> dict[str, Any]:
    """Return one period of a shipped orbit, sampled evenly along its path.

    Parameters
    ----------
    name : str
        A shipped orbit's name.
    points : int
        Number of samples; the first and last are one period apart.

    Returns
    -------
    dict
        An ``orbitect.orbit/1`` document with positions in km, rotating frame.

    Raises
    ------
    KeyError
        If there is no orbit with that name.
    """
    orbit = load_orbit(name)
    t, x = orbit_path(CR3BP(orbit.system.mu), orbit.x0, orbit.period, points=points)
    return {
        "schema": ORBIT_SCHEMA,
        "id": name,
        "label": start_label(name),
        "description": orbit.description,
        "period_days": orbit.period_days,
        "frame": _FRAME,
        "t_days": _rows(np.asarray(units.time_to_days(t, orbit.system))),
        "position_km": _rows(np.asarray(units.length_to_km(x[:, :3], orbit.system))),
    }


def _check_rows(checks: Sequence[Check]) -> list[dict[str, Any]]:
    return [
        {
            "name": check.name,
            "desired": check.desired,
            "value": _number(check.value),
            "passed": check.passed,
        }
        for check in checks
    ]


def _feasibility_document(report: FeasibilityReport) -> dict[str, Any]:
    """Return the feasibility report as one entry of a solve document's reports."""
    return {
        "id": "feasibility",
        "title": "Can it be flown?",
        "method": (
            "The thrust plan was flown through the propagator, separately from the "
            "optimizer, and the flown path was checked against every requirement."
        ),
        "passed": report.passed,
        "checks": _check_rows(report.checks),
    }


def _optimality_document(report: PontryaginReport) -> dict[str, Any]:
    """Return the Pontryagin report as one entry of a solve document's reports."""
    return {
        "id": "optimality",
        "title": "Is it a local optimum?",
        "method": (
            "The solver's multipliers were turned into costates and tested against "
            "Pontryagin's conditions. Passing means small changes cannot improve the "
            "answer; a different, better trajectory may still exist."
        ),
        "passed": report.passed,
        "checks": _check_rows(report.checks),
    }


COAST_DRAW_KM = 3.0e6
"""How far out a coast is drawn, in km: past that it is only the Sun's business."""

COAST_DRAW_POINTS = 300
"""Most points of a coast's drawn path, kept to 0.1 km and a thousandth of a day."""


STOP_DRAW_POINTS = 100
"""Most points of the drawn path of a coast after an early stop of the engine."""


def _coast_document(
    coast: Coast, flight_days: float, points: int = COAST_DRAW_POINTS
) -> dict[str, Any]:
    """Return one coast after the engine is off, with its path out to COAST_DRAW_KM."""
    report = coast.report
    summary = report.summary()
    rows = report.rows()
    t = np.array([float(row["t_days"]) for row in rows])
    position = np.array([row["position_km"] for row in rows], dtype=np.float64)
    if coast.rotating_km is not None:
        # A coast in a model whose states are not rotating: drawn in the
        # rotating frame of each date, measured from the Earth-Moon barycenter.
        position = np.asarray(coast.rotating_km, dtype=np.float64)
    distance = np.linalg.norm(position, axis=1)
    near = np.flatnonzero(distance <= COAST_DRAW_KM)
    # Up to where it first goes past the drawing's edge, thinned evenly.
    end = int(near[-1]) + 1 if near.size else 1
    if near.size and np.any(distance[:end] > COAST_DRAW_KM):
        end = int(np.argmax(distance > COAST_DRAW_KM))
    keep = np.unique(np.linspace(0, max(end - 1, 0), min(end, points)).astype(int))
    return {
        "model": coast.model,
        "label": coast.label,
        "passed": bool(report.passed),
        "verdict": str(report.verdict),
        "returned": bool(summary["returned"]),
        "complete": bool(summary["complete"]),
        "duration_days": float(summary["duration_days"]),
        "return_days": None if summary["return_days"] is None else float(summary["return_days"]),
        "closest_km": float(summary["closest_km"]),
        "farthest_km": float(summary["farthest_km"]),
        "return_radius_km": float(summary["return_radius_km"]),
        # Days count from departure, so the coast follows the flight on the time axis.
        "path": {
            "frame": _FRAME,
            "drawn_to_km": COAST_DRAW_KM,
            "t_days": _rows(np.round(t[keep] + flight_days, 3)),
            "position_km": _rows(np.round(position[keep], 1)),
        },
    }


def _real_system_document(result: MissionResult) -> dict[str, Any] | None:
    """Return the answer solved again in the real solar system, or None if not asked."""
    real = result.real_system
    if real is None:
        return None
    if not real.found or real.solution is None or real.report is None:
        return {"found": False, "note": real.note}
    solution, report, optimality = real.solution, real.report, real.optimality
    passed = bool(report.passed) and (optimality is None or bool(optimality.passed))
    vehicle = result.mission.vehicle
    delta_v = float(solution.delta_v_ms)
    assert real.rotating_km is not None and real.t_days is not None
    return {
        "found": True,
        "note": real.note,
        "delta_v_ms": delta_v,
        "flight_days": float(real.t_days[-1]),
        "propellant_kg": propellant_mass(delta_v, vehicle.mass_kg, vehicle.exhaust_velocity_ms),
        "passed": passed,
        "verdict": (
            "It can be flown and is a local optimum"
            if passed
            else "It can be flown, but is not shown to be a local optimum"
            if report.passed
            else "It cannot be flown as solved"
        ),
        # Drawn in the rotating frame of each date, scaled by the Earth-Moon
        # distance then, so the Moon stays in its place.
        "path": {
            "frame": _FRAME,
            "t_days": _rows(np.round(real.t_days, 4)),
            "position_km": _rows(np.round(real.rotating_km, 1)),
        },
    }


SAME_ROUTE_KM = 100.0
"""Closest approaches to the Moon within this many km, or the fraction below, are one route."""

SAME_ROUTE_FRACTION = 0.1


ROBUST_DRAWN_CASES = 24
"""Test cases whose flights a robust plan's document carries for drawing: the extremes first."""

ROBUST_PATH_POINTS = 120
"""Points kept along each drawn flight."""


def _robust_document(result: MissionResult) -> dict[str, Any] | None:
    """Return the plan that survives the spread of errors, or None if not asked."""
    asked = result.robust
    if asked is None:
        return None
    mission = result.mission
    spread = {
        "thrust_pct": mission.robust_thrust_pct,
        "pointing_deg": mission.robust_pointing_deg,
        "delay_hours": mission.robust_delay_hours,
        "outage_hours": mission.robust_outage_hours,
    }
    found = asked.result
    if found is None or found.plan is None:
        return {"found": False, "note": asked.note, "spread": spread}
    scales = found.plan.problem.scales

    def thin(states: Any) -> list[list[float]]:
        points = np.asarray(states, dtype=np.float64)[:, :3]
        step = max(1, len(points) // ROBUST_PATH_POINTS)
        return _rows(np.round(np.asarray(units.length_to_km(points[::step], scales)), 1))

    rows = found.rows()
    flights = found.certificate.flights if found.certificate is not None else []
    cases = []
    for k, row in enumerate(rows):
        cases.append(
            {
                "case": row["case"],
                "passed": bool(row["passed"]),
                "nominal_passed": bool(row.get("nominal_passed", False)),
                "worst_limit": row.get("worst_limit"),
                "path": None
                if k >= ROBUST_DRAWN_CASES or k >= len(flights)
                else {"frame": _FRAME, "position_km": thin(flights[k].x)},
            }
        )
    summary = _finite(found.summary())
    return {
        "found": True,
        "note": asked.note,
        "spread": spread,
        "passed": bool(found.passed),
        "summary": summary,
        "plan_path": {"frame": _FRAME, "position_km": thin(found.plan.x)},
        "cases": cases,
    }


def _sunlight_document(result: MissionResult, report: Any, days: Any) -> dict[str, Any]:
    """Return the sunlight along the flown trajectory, and its shadow passes in hours.

    ``fraction`` is the share of sunlight at each trajectory point, 0 to 1;
    a point below one half counts as in shadow. ``shadow_hours`` is the time
    in shadow in all, ``longest_shadow_hours`` the longest pass, ``passes``
    how many there were and ``first_day`` when the first began.
    """
    light = sunlight_along(result.mission, np.asarray(report.t), np.asarray(report.x)[:, :6])
    dark = light < SHADOW_BELOW
    hours = np.asarray(days, dtype=np.float64) * 24.0
    # Each pass runs from its first dark point to the first lit one after it.
    spans: list[tuple[float, float]] = []
    start = None
    for k, is_dark in enumerate(dark):
        if is_dark and start is None:
            start = k
        elif not is_dark and start is not None:
            spans.append((hours[start], hours[k]))
            start = None
    if start is not None:
        spans.append((hours[start], hours[-1]))
    lengths = [b - a for a, b in spans]
    return {
        "fraction": [round(float(v), 3) for v in light],
        "shadow_hours": float(sum(lengths)),
        "longest_shadow_hours": float(max(lengths, default=0.0)),
        "passes": len(spans),
        "first_day": None if not spans else spans[0][0] / 24.0,
    }


def _on_off_document(result: MissionResult) -> dict[str, Any] | None:
    """Return the answer solved again with the engine only on or off, or None if not asked."""
    asked = result.on_off
    if asked is None:
        return None
    throttled = float(result.solution.delta_v_ms)
    switched = asked.result
    if switched is None or switched.switched is None or not switched.success:
        return {"found": False, "note": asked.note, "throttled_delta_v_ms": throttled}
    flown = switched.switched
    vehicle = result.mission.vehicle
    delta_v = float(flown.summary()["delta_v_ms"])
    phases = flown.summary()["phases"]
    rows = switched.rows()
    level_of = {
        phase["name"]: float(level) for phase, level in zip(phases, switched.levels, strict=True)
    }
    passed = bool(asked.feasible) and asked.optimal is not False
    gap = switched.gap
    return {
        "found": True,
        "note": asked.note,
        "throttled_delta_v_ms": throttled,
        "delta_v_ms": delta_v,
        "change_ms": delta_v - throttled,
        # What switching costs over the throttled bound, in percent.
        "gap_pct": None if gap is None else 100.0 * gap,
        "propellant_kg": propellant_mass(delta_v, vehicle.mass_kg, vehicle.exhaust_velocity_ms),
        "switches": int(switched.levels.size - 1),
        "burn_days": float(sum(p["flight_days"] for p in phases if level_of[p["name"]] > 0.0)),
        "flight_days": float(flown.summary()["flight_days"]),
        "phases": [
            {"name": p["name"], "engine_on": level_of[p["name"]] > 0.0, "days": p["flight_days"]}
            for p in phases
        ],
        "passed": passed,
        "verdict": (
            "It can be flown and is a local optimum"
            if passed
            else "It can be flown, but is not shown to be a local optimum"
            if asked.feasible
            else "It cannot be flown as solved"
        ),
        "path": {
            "frame": _FRAME,
            "t_days": _rows(np.round([row["t_days"] for row in rows], 4)),
            "position_km": _rows(np.round([row["position_km"] for row in rows], 1)),
            "engine_on": [level_of[row["phase"]] > 0.0 for row in rows],
        },
    }


def _moon_field_document(result: MissionResult) -> dict[str, Any] | None:
    """Return the answer solved again with the Moon's measured gravity, or None if not asked."""
    lumpy = result.moon_field
    if lumpy is None:
        return None
    point = {
        "delta_v_ms": float(result.solution.delta_v_ms),
        "lowest_altitude_km": lumpy.point_lowest_km,
    }
    if not lumpy.found or lumpy.solution is None or lumpy.report is None:
        return {"found": False, "degree": lumpy.degree, "note": lumpy.note, "point_moon": point}
    solution, report, optimality = lumpy.solution, lumpy.report, lumpy.optimality
    passed = bool(report.passed) and (optimality is None or bool(optimality.passed))
    vehicle = result.mission.vehicle
    delta_v = float(solution.delta_v_ms)
    scales = solution.problem.scales
    assert lumpy.lowest_km is not None
    # A solve started from the answer can settle on another route; its change in
    # delta-v is then not what the field costs.
    same_route = abs(lumpy.lowest_km - lumpy.point_lowest_km) <= max(
        SAME_ROUTE_KM, SAME_ROUTE_FRACTION * lumpy.point_lowest_km
    )
    return {
        "found": True,
        "degree": lumpy.degree,
        "same_route": same_route,
        "field": "GRGM1200A",
        "note": lumpy.note,
        "delta_v_ms": delta_v,
        "change_ms": delta_v - point["delta_v_ms"],
        "propellant_kg": propellant_mass(delta_v, vehicle.mass_kg, vehicle.exhaust_velocity_ms),
        "lowest_altitude_km": lumpy.lowest_km,
        "flight_days": float(units.time_to_days(solution.t[-1] - solution.t[0], scales)),
        "passed": passed,
        "verdict": (
            "It can be flown and is a local optimum"
            if passed
            else "It can be flown, but is not shown to be a local optimum"
            if report.passed
            else "It cannot be flown as solved"
        ),
        "point_moon": point,
        "path": {
            "frame": _FRAME,
            "t_days": _rows(
                np.round(np.asarray(units.time_to_days(solution.t - solution.t[0], scales)), 4)
            ),
            "position_km": _rows(
                np.round(np.asarray(units.length_to_km(np.asarray(solution.x)[:, :3], scales)), 1)
            ),
        },
    }


def _ephemeris_document(result: MissionResult) -> dict[str, Any]:
    """Return the answer flown again in the full ephemeris, or why it was not."""
    check = result.ephemeris
    if check is None:
        return {
            "available": False,
            "note": "Not flown in the full ephemeris: that needs the optional extra, "
            f"{EPHEMERIS_EXTRA}.",
            "coast": None,
            "moon_field": None,
        }
    field = check.moon_field
    return {
        "available": True,
        "note": "The answer's ending flown again with the Sun, the Earth and the Moon where "
        "they are on the date (JPL's DE440). The engine cannot yet solve in this model, "
        "so this is a flight of the answer, not a new answer.",
        # Drawn in the rotating frame of the Earth and the Moon on each date,
        # scaled by their distance then, so the Moon stays in its place.
        "coast": _coast_document(check.coast, result.duration_days),
        "moon_field": None
        if field is None
        else {
            "passed": field.passed,
            "verdict": field.verdict,
            "days": field.days,
            "degree": field.field_degree,
            "lowest_altitude_km": round(field.lowest_altitude_km, 1),
            "drift_km": round(field.drift_km, 1),
            "orientation": field.orientation,
            "field": field.field,
        },
    }


def _model_document(result: MissionResult, node_days: NDArray[np.float64]) -> dict[str, Any]:
    """Return the model a solve was flown in, with the Sun's direction at each node if present."""
    mission = result.mission
    label, _ = MODELS[mission.model]
    sun: dict[str, Any] | None = None
    ballistic = mission.ballistic_model()
    if isinstance(ballistic, BCR4BP):
        angles = _rows(np.degrees(ballistic.sun_angle(result.solution.t)))
        sun = {
            "frame": _FRAME,
            "t_days": _rows(node_days),
            # Measured from the rotating x axis, toward +y, in the plane of the Moon.
            "angle_deg": angles,
        }
    return {
        "id": mission.model,
        "label": label,
        "sun_angle_deg": mission.sun_angle_deg,
        "sun": sun,
    }


def solve_document(result: MissionResult) -> dict[str, Any]:
    """Return a solved mission as an ``orbitect.solve/1`` document.

    Parameters
    ----------
    result : MissionResult
        A solved and checked mission.

    Returns
    -------
    dict
        Headline numbers under ``summary``; every measure of the trajectory under
        ``measures``; the flown trajectory and the thrust history; the checks
        under ``reports`` and the price of each limit under ``prices``; the shapes
        a viewer should draw under ``scene``; and the solver's own account under
        ``solver``.
    """
    mission, solution, report = result.mission, result.solution, result.report
    problem = solution.problem
    scales = problem.scales
    to_ms2 = 1e3 * float(units.accel_to_kms2(1.0, scales))
    # Times count from departure, which is the mission's start.
    flown_days = np.asarray(units.time_to_days(report.t - report.t[0], scales))
    node_days = np.asarray(units.time_to_days(solution.t - solution.t[0], scales))
    # The disposal sphere is the first terminal constraint; its radius is where
    # the squared-distance form crosses zero at the center.
    target_km = float(units.length_to_km(math.sqrt(-problem.terminal[0].value(np.zeros(6)))))
    document = {
        "schema": SOLVE_SCHEMA,
        "version": __version__,
        "request": mission_document(mission),
        "summary": {
            "delta_v_ms": result.delta_v_ms,
            "propellant_kg": result.propellant_kg,
            "duration_days": result.duration_days,
            "departure_days": result.departure_days,
            "passed": result.passed,
            "verdict": result.verdict,
        },
        # What the vehicle burns, and whether the tanks hold it. With the mass
        # carried the solver keeps to the tanks; otherwise this is checked after.
        "propellant": {
            "burned_kg": result.propellant_kg,
            "on_board_kg": mission.vehicle.propellant_on_board_kg,
            "left_kg": result.propellant_left_kg,
            "passed": result.enough_propellant,
            "follows": "mass"
            if result.solution.summary().get("propellant_fraction") is not None
            else ("delta_v" if result.spent_ms == result.delta_v_ms else "thruster_effort"),
            "thruster_effort_ms": result.solution.summary()["per_axis_effort_ms"],
            "specific_impulse_s": mission.vehicle.specific_impulse_s,
            "enforced": mission.carries_mass,
            "effective_exhaust_velocity_ms": result.effective_exhaust_velocity_ms,
            # The electric engine's specific impulse while firing, and whether it
            # stays in the band; null for any other engine.
            "isp_range_s": None if result.isp_range_s is None else list(result.isp_range_s),
            "isp_in_band": result.isp_in_band,
        },
        "measures": solution.measures(),
        # After the engine is off: the flight coasted on, in its model and the other.
        "coasts": [_coast_document(coast, result.duration_days) for coast in result.coasts],
        # The engine stopped early: the flight coasted on from points before its
        # end, each in both models, so a page can say how much of the thrust
        # leaving needs. The coasts' days count from departure.
        # The answer flown again in the full ephemeris, when the optional extra
        # is installed: a flight of the answer, not a solve in that model.
        "ephemeris": _ephemeris_document(result),
        # The electric engine held to its band inside the solve, step by step.
        "band": None
        if result.band is None
        else {
            "held": result.band.held,
            "top_ms": result.band.top_ms,
            "reached_ms": result.band.reached_ms,
            "note": result.band.note,
            "steps": [
                {"ceiling_ms": ceiling, "converged": ok, "propellant_kg": kg, "floor": floor}
                for ceiling, ok, kg, floor in result.band.steps
            ],
        },
        # The answer solved again in the real solar system, when asked for.
        "real_system": _real_system_document(result),
        # The answer solved again with the Moon's measured gravity, when asked for.
        "moon_field": _moon_field_document(result),
        # The answer solved again with the engine only on or off, when asked for.
        "on_off": _on_off_document(result),
        # The smallest single burn that reaches the goal by coasting, or none.
        "baseline": baseline_document(result.baseline),
        # A plan that survives the spread of errors, when asked for.
        "robust": _robust_document(result),
        "stops": [
            {
                "day": round(stop.day, 3),
                "distance_km": round(stop.distance_km, 1),
                "coasts": [
                    _coast_document(coast, stop.day, STOP_DRAW_POINTS) for coast in stop.coasts
                ],
            }
            for stop in result.stops
        ],
        # The model it was flown in, and the dates: the time axis counts days from
        # the departure, which is the marked start's date plus departure_days.
        "model": _model_document(result, node_days),
        "dates": {
            "scale": "UTC",
            "marked_start_utc": mission.epoch.utc(0),
            "departure_utc": (mission.epoch + result.departure_days * _DAY_S).utc(0),
        },
        "cross_check": None
        if result.cross_check is None
        else {
            "ran": result.cross_check.ran,
            "agrees": result.cross_check.agrees,
            "direct_cost_nd": result.cross_check.direct_cost,
            "indirect_cost_nd": result.cross_check.indirect_cost,
            "note": result.cross_check.note,
        },
        # The flight's energy as it leaves and once its last burn is done: the
        # forbidden region at the end shows whether the way back is open.
        "jacobi_nd": {
            "start": float(CR3BP(EARTH_MOON.mu).jacobi_constant(solution.x[0, :6])),
            "end": float(CR3BP(EARTH_MOON.mu).jacobi_constant(solution.x[-1, :6])),
        },
        # Where the flight is in the Earth's or the Moon's shadow.
        "sunlight": _sunlight_document(result, report, flown_days),
        "trajectory": {
            "frame": _FRAME,
            "source": "propagated",
            "t_days": _rows(flown_days),
            "position_km": _rows(np.asarray(units.length_to_km(report.x[:, :3], scales))),
            "velocity_kms": _rows(np.asarray(units.velocity_to_kms(report.x[:, 3:], scales))),
        },
        "control": {
            "frame": _FRAME,
            "interpolation": "linear",
            "t_days": _rows(node_days),
            "acceleration_ms2": _rows(solution.u * to_ms2),
            "limit_ms2": mission.vehicle.electric_max_thrust_n / mission.vehicle.mass_kg
            if mission.engine == "electric"
            else mission.vehicle.acceleration_ms2,
            "limit_type": "per_axis" if problem.control_norm_max is None else "magnitude",
        },
        "reports": [
            _feasibility_document(report),
            *([] if result.optimality is None else [_optimality_document(result.optimality)]),
        ],
        "prices": [
            {"name": price.name, "active": price.active, "value": price.value, "unit": price.unit}
            for price in (() if result.optimality is None else result.optimality.prices)
        ],
        "scene": {
            "frame": _FRAME,
            "keepout": {
                "label": "Keep-out zone",
                "center_km": _position_km(EARTH_MOON.x_secondary),
                "radius_km": mission.keepout_km,
            },
            "target": {
                "label": "Disposal distance",
                "center_km": [0.0, 0.0, 0.0],
                "radius_km": target_km,
            },
        },
        "solver": {
            "method": "Hermite-Simpson collocation, IPOPT",
            "converged": solution.success,
            "status": solution.status,
            "nodes": int(solution.t.size),
            "cost": solution.cost,
            "cost_type": problem.cost.value,
        },
    }
    # An instant burn has infinite thrust energy, which JSON cannot carry: null.
    finite: dict[str, Any] = _finite(document)
    return finite


def families_document() -> dict[str, Any]:
    """Return the families of orbits that can be browsed.

    Returns
    -------
    dict
        An ``orbitect.families/1`` document: each family's id, plain-language
        label and description, the heading it is listed under, how many members
        it has and the range of their periods, and whether it can also be
        computed from the model. ``default`` is the family a browser should open
        on.
    """
    return {
        "schema": FAMILIES_SCHEMA,
        "version": __version__,
        "default": DEFAULT_FAMILY,
        "families": [
            {
                "id": info.id,
                "label": info.label,
                "description": info.description,
                "group": info.group,
                "members": info.members,
                "period_days": {"min": info.period_days[0], "max": info.period_days[1]},
                "computable": info.computable,
            }
            for info in family_infos().values()
        ],
    }


def family_request_document(
    family_id: str,
    source: str = "catalog",
    branch: Sequence[int] = (),
    max_members: int | None = None,
) -> dict[str, Any]:
    """Return the request body that asks for a family.

    A catalog family is named by its id alone. A computed one also says which
    branch points were taken to reach it and how many orbits were asked for.
    """
    if source == "catalog":
        return {"id": family_id, "source": source}
    return {
        "id": family_id,
        "source": source,
        "branch": [int(index) for index in branch],
        "max_members": max_members,
    }


def _member_document(member: FamilyMember, index: int | None) -> dict[str, Any]:
    """Return one measured orbit of a family: where it is, its numbers and its path."""
    system = EARTH_MOON
    stability = member.stability
    positions = np.asarray(units.length_to_km(member.x[:, :3], system))
    return {
        "index": index,
        "arclength_nd": member.arclength,
        "period_days": member.orbit.period_days,
        "jacobi_nd": member.orbit.jacobi,
        "moon_closest_km": member.moon_closest_km,
        "closure_km": member.closure_km,
        "stability": {
            "stable": stability.stable,
            "stability_index": stability.stability_index,
            "growth_per_revolution": stability.growth,
            "tenfold_days": _number(stability.tenfold_days),
            "modes": [{"kind": mode.kind, "label": mode.label} for mode in stability.modes],
        },
        "state_nd": _rows(member.orbit.x0),
        "t_days": _rows(np.round(np.asarray(units.time_to_days(member.t, system)), 5)),
        "position_km": [[round(v) for v in row] for row in _rows(positions)],
    }


def member_request_document(
    family_id: str,
    branch: Sequence[int],
    max_members: int,
    *,
    arclength_nd: float | None = None,
    period_days: float | None = None,
) -> dict[str, Any]:
    """Return the request body that asks for orbits of a computed family between its members.

    Exactly one of ``arclength_nd`` (a point of the slider) and ``period_days`` is set.
    """
    request: dict[str, Any] = {
        "family": family_request_document(family_id, "computed", branch, max_members)
    }
    if arclength_nd is not None:
        request["arclength_nd"] = float(arclength_nd)
    if period_days is not None:
        request["period_days"] = float(period_days)
    return request


def member_document(orbits: Sequence[FamilyMember], request: dict[str, Any]) -> dict[str, Any]:
    """Return orbits of a family between its members as an ``orbitect.member/1`` document.

    Parameters
    ----------
    orbits : sequence of FamilyMember
        From :func:`orbitect.apps.missions.family_orbits`: one orbit at a point
        of the slider, or every orbit of the family with a given period.
    request : dict
        The request, from :func:`member_request_document`.

    Returns
    -------
    dict
        ``orbits``, each in the same form as a family document's members (with
        ``index`` null, since it lies between them), rotating frame.
    """
    return {
        "schema": MEMBER_SCHEMA,
        "version": __version__,
        "request": request,
        "frame": _FRAME,
        "orbits": [_member_document(orbit, None) for orbit in orbits],
    }


def family_document(ribbon: FamilyRibbon) -> dict[str, Any]:
    """Return a family of orbits as an ``orbitect.family/1`` document.

    Parameters
    ----------
    ribbon : FamilyRibbon
        A family prepared by :func:`orbitect.apps.missions.browse_family`.

    Returns
    -------
    dict
        The family's name and description, and under ``members`` each orbit in
        order along the family: where it is along the family (``arclength_nd``),
        its period, Jacobi constant, stability and closest pass of the Moon's
        center, a state on it, and its path over one period in the rotating
        frame. Positions are rounded to the km and times to about a second. A
        member stays outside a sphere around the Moon exactly when its
        ``moon_closest_km`` is larger than the sphere's radius. Each member's
        ``closure_km`` is how far it ends from where it began after one period,
        flown in the model; it passes as periodic within ``closure_limit_km``.
        ``scene`` gives the Moon's center and radius.

        For a computed family, ``bifurcations`` lists the members at which its
        stability changes: the kind, where along the family, the orbit's path,
        and under ``request`` what to ask for to get the family that leaves
        there (null where none does). ``parent`` says which family this one
        left, and where; it is null for a family that was asked for by name.
    """
    info = ribbon.info
    system = EARTH_MOON
    members: list[dict[str, Any]] = []
    for index, member in enumerate(ribbon.members):
        members.append(_member_document(member, index))
    periods = [member.orbit.period_days for member in ribbon.members]

    def request(branch: Sequence[int]) -> dict[str, Any]:
        return family_request_document(info.id, ribbon.source, branch, ribbon.max_members)

    bifurcations = []
    for index, point in enumerate(ribbon.branch_points):
        found = point.bifurcation
        summary = found.summary()
        bifurcations.append(
            {
                "index": index,
                "kind": found.kind,
                "title": point.title,
                "label": found.label,
                "arclength_nd": found.arclength,
                "period_days": summary["period_days"],
                "jacobi_nd": summary["jacobi"],
                "new_family_period_days": summary["new_family_period_days"],
                "leaves": point.branch_label,
                "request": None
                if point.branch_label is None
                else request([*ribbon.branch, index]),
                "state_nd": _rows(np.asarray(found.orbit.x0)),
                "t_days": _rows(np.round(np.asarray(units.time_to_days(point.t, system)), 5)),
                "position_km": [
                    [round(v) for v in row]
                    for row in _rows(np.asarray(units.length_to_km(point.x[:, :3], system)))
                ],
            }
        )
    parent = None
    if ribbon.branch:
        parent = {
            "request": request(ribbon.branch[:-1]),
            "bifurcation": ribbon.branch[-1],
            "arclength_nd": ribbon.parent_arclength,
        }
    return {
        "schema": FAMILY_SCHEMA,
        "version": __version__,
        "id": info.id,
        "label": ribbon.label,
        "description": ribbon.description,
        "group": info.group,
        "source": ribbon.source,
        "request": request(ribbon.branch),
        "parent": parent,
        "summary": {
            "members": len(members),
            "stable_members": sum(member["stability"]["stable"] for member in members),
            "period_days": {"min": min(periods), "max": max(periods)},
            "arclength_nd": members[-1]["arclength_nd"],
        },
        "frame": _FRAME,
        "closure_limit_km": CLOSURE_LIMIT_KM,
        "members": members,
        "bifurcations": bifurcations,
        "scene": {
            "frame": _FRAME,
            "moon": {
                "center_km": _position_km(system.x_secondary),
                "radius_km": MOON.radius_km,
            },
        },
    }


# What each ending of a trajectory is called, for the two kinds of tube. The keys
# are the engine's outcomes; "keepout" is the one a page applies itself.
_ENDINGS = {
    "unstable": {
        "reached": "Leaves the Earth-Moon system",
        "timeout": "Still nearby after {days:.0f} days",
        "keepout": "Enters the keep-out zone",
        "Moon surface": "Hits the Moon",
        "Earth surface": "Hits the Earth",
        "failed": "Could not be flown",
    },
    "stable": {
        "reached": "Arrives from outside the Earth-Moon system",
        "timeout": "Was already nearby {days:.0f} days earlier",
        "keepout": "Comes through the keep-out zone",
        "Moon surface": "Would have come up from the Moon",
        "Earth surface": "Would have come up from the Earth",
        "failed": "Could not be flown",
    },
}


def manifold_request_document(
    state: Sequence[float],
    period_days: float,
    kind: str = "unstable",
    days: float = 120.0,
    starts: int = 24,
    name: str = "orbit",
) -> dict[str, Any]:
    """Return the request body that asks for an orbit's tubes."""
    return {
        "state_nd": [float(value) for value in state],
        "period_days": float(period_days),
        "kind": kind,
        "days": float(days),
        "starts": int(starts),
        "name": name,
    }


# A trajectory of a tube is drawn from where it has moved this far off its orbit.
# Before that it is the orbit, lap after lap, to within the width of a line.
_OFF_ORBIT_KM = 1000.0


def _drawn(
    model: CR3BP,
    t: NDArray[np.float64],
    x: NDArray[np.float64],
    orbit: cKDTree,
    center: NDArray[np.float64],
    points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return a tube's trajectory as times and positions fit to draw.

    A propagated trajectory holds the integrator's own steps, which are days
    apart where the motion is slow. Straight lines between them would cut
    corners, so the path is first filled in between steps with the fifth-order
    curve that matches the position, the velocity and the model's own
    acceleration at both ends; that follows the true path to a few km. The laps
    it spends on its
    orbit are then dropped: the path starts where it is first
    ``_OFF_ORBIT_KM`` from the orbit's own path. What is left is sampled evenly
    in distance travelled divided by distance from ``center``, which keeps the
    loops near the Moon and thins the long, smooth run outward. The last point
    is the trajectory's own.

    Parameters
    ----------
    model : CR3BP
        The dynamics the trajectory was flown in, for its acceleration.
    t, x : numpy.ndarray
        The trajectory's times, shape (n,), and states, shape (n, 6), in the
        order flown.
    orbit : scipy.spatial.cKDTree
        Positions along the orbit it leaves or arrives at, ready for looking up
        the nearest.
    center : numpy.ndarray
        The Moon's position, shape (3,).
    points : int
        Most points to return.
    """
    order = np.argsort(t)
    pull = np.array([model.rhs(0.0, state)[3:6] for state in x[order]])
    known = np.stack([x[order, :3], x[order, 3:6], pull], axis=1)
    curve = BPoly.from_derivatives(t[order], known)
    # Eight points to a step, in the order flown.
    fine = np.concatenate(
        [np.linspace(a, b, 8, endpoint=False) for a, b in pairwise(t)] + [t[-1:]]
    )
    path = curve(fine)
    gaps, _ = orbit.query(path)
    off = np.flatnonzero(gaps > float(units.length_to_nd(_OFF_ORBIT_KM, EARTH_MOON)))
    first = max(0, int(off[0]) - 1) if off.size else len(fine) - 2
    fine, path = fine[first:], path[first:]
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    away = np.linalg.norm(path - center, axis=1)
    # A twentieth of the length unit, about 19,000 km for the Earth and Moon,
    # keeps the weight finite at a close pass.
    weight = steps / (0.5 * (away[:-1] + away[1:]) + 0.05)
    covered = np.concatenate([[0.0], np.cumsum(weight)])
    wanted = np.linspace(0.0, covered[-1], min(points, len(fine)))
    picked = np.unique(np.clip(np.searchsorted(covered, wanted), 0, len(fine) - 1))
    picked[0], picked[-1] = 0, len(fine) - 1
    return fine[picked], path[picked]


def manifold_document(tubes: Tubes, *, points: int = 200) -> dict[str, Any]:
    """Return an orbit's tubes as an ``orbitect.manifold/1`` document.

    Parameters
    ----------
    tubes : Tubes
        The result of :func:`orbitect.apps.missions.fly_tubes`.
    points : int
        Most points along each trajectory's drawn path.

    Returns
    -------
    dict
        The orbit and its path; under ``trajectories`` each flight with the
        phase of the orbit it starts beside, the side it was stepped off, how it
        ended, how long it flew, its closest pass of the Moon's center and its
        path in the rotating frame. The path is for drawing: it is smoothed
        between the integrator's steps, and it begins where the trajectory has
        moved 1,000 km off the orbit, since until then it is the orbit, lap
        after lap; under ``outcomes`` what each ending is
        called and how many flights end that way; and under ``push`` how well a
        small burn works at each point of the orbit, and which way to point it.

        No keep-out zone is applied. A trajectory enters a zone around the Moon
        exactly when its ``moon_closest_km`` is not larger than the zone's
        radius; its ending is then ``"keepout"``, which ``outcomes`` names too.
        For a stable tube the trajectories were flown backward, so their times
        run from 0 down.
    """
    system = EARTH_MOON
    orbit, flown = tubes.orbit, tubes.manifold
    labels = {key: label.format(days=tubes.days) for key, label in _ENDINGS[tubes.kind].items()}
    rows = flown.rows()
    model = CR3BP(system.mu)
    moon = np.array([system.x_secondary, 0.0, 0.0])
    # The orbit's path, filled in between its samples, to measure how far a
    # trajectory has moved off it.
    along = np.arange(len(tubes.x))
    finer = np.linspace(0.0, along[-1], 12 * len(along))
    beside = cKDTree(np.column_stack([np.interp(finer, along, tubes.x[:, k]) for k in range(3)]))
    trajectories = []
    for row, path, closest in zip(rows, flown.trajectories, tubes.moon_closest_km, strict=True):
        drawn_t, drawn_x = _drawn(model, path.t, path.x, beside, moon, points)
        times = np.asarray(units.time_to_days(drawn_t, system))
        positions = np.asarray(units.length_to_km(drawn_x, system))
        trajectories.append(
            {
                "phase_days": row["phase_days"],
                "side": row["side"],
                "outcome": row["outcome"],
                "flight_days": row["flight_days"],
                "moon_closest_km": float(closest),
                "t_days": _rows(np.round(times, 4)),
                "position_km": [[round(v) for v in point] for point in _rows(positions)],
            }
        )
    ended = [row["outcome"] for row in rows]
    push = tubes.frame.rows()
    best = max(push, key=lambda row: float(row["gain"]))
    return {
        "schema": MANIFOLD_SCHEMA,
        "version": __version__,
        "request": manifold_request_document(
            list(orbit.x0), orbit.period_days, tubes.kind, tubes.days, len(rows) // 2, orbit.name
        ),
        "kind": tubes.kind,
        "days": tubes.days,
        "escape_km": tubes.escape_km,
        "frame": _FRAME,
        "orbit": {
            "name": orbit.name,
            "period_days": orbit.period_days,
            "jacobi_nd": orbit.jacobi,
            "growth_per_revolution": tubes.frame.growth,
            "frame": _FRAME,
            "t_days": _rows(np.round(np.asarray(units.time_to_days(tubes.t, system)), 5)),
            "position_km": [
                [round(v) for v in point]
                for point in _rows(np.asarray(units.length_to_km(tubes.x[:, :3], system)))
            ],
        },
        "outcomes": [
            {"id": key, "label": label, "count": ended.count(key)} for key, label in labels.items()
        ],
        "trajectories": trajectories,
        "push": {
            "frame": _FRAME,
            "best": {
                "phase_days": best["phase_days"],
                "moon_distance_km": float(
                    units.length_to_km(np.linalg.norm(np.array(best["state"][:3]) - moon), system)
                ),
                "direction": best["best_push"],
            },
            "rows": [
                {
                    "phase_days": row["phase_days"],
                    "position_km": [
                        round(float(units.length_to_km(v, system))) for v in row["state"][:3]
                    ],
                    "velocity_kms": [
                        float(units.velocity_to_kms(v, system)) for v in row["state"][3:6]
                    ],
                    "gain": row["gain"],
                    "direction": row["best_push"],
                }
                for row in push
            ],
        },
        "scene": {
            "frame": _FRAME,
            "moon": {
                "center_km": _position_km(system.x_secondary),
                "radius_km": MOON.radius_km,
            },
        },
    }


def trade_request_document(
    mission: Mission,
    flight_days: Sequence[float],
    kinds: Sequence[str] = ROUTE_KINDS,
    shooting_growth: float = SHOOTING_GROWTH,
) -> dict[str, Any]:
    """Return the request body that asks for a trip's trade.

    The mission, the limits on flight time in days, the kinds, and the most one
    shooting arc may multiply a change at its start (no unit).
    """
    return {
        **mission_document(mission),
        "flight_days": [float(days) for days in flight_days],
        "kinds": list(kinds),
        "shooting_growth": float(shooting_growth),
    }


def trade_document(trade: RouteTrade) -> dict[str, Any]:
    """Return a trip's trade as an ``orbitect.trade/1`` document.

    Parameters
    ----------
    trade : RouteTrade
        The result of :func:`orbitect.apps.missions.compare_routes`.

    Returns
    -------
    dict
        Under ``series``, each kind of answer with the keep-out zone (``zone``
        true) and without it: a plain label and description, a ``note`` that
        says why there are no answers or gives a caution, and its ``points``.
        A point has its flight time in days, its delta-v in m/s, its propellant
        in kg for the request's vehicle, a pass or fail with the verdict in
        words, and how the trip is flown. ``cheapest`` names the least delta-v
        among the points that passed, with the zone and without.
    """
    mission = trade.mission

    def point_document(point: Any) -> dict[str, Any]:
        return {
            "flight_days": point.flight_days,
            "delta_v_ms": point.delta_v_ms,
            "propellant_kg": point.propellant_kg,
            "passed": point.passed,
            "verdict": point.verdict,
            "detail": point.detail,
            "limit_days": point.limit_days,
            "arc_starts_days": None
            if point.arc_starts_days is None
            else list(point.arc_starts_days),
            # An aimed burn flown again with the Sun at the trip's date; null otherwise.
            "with_sun": None
            if point.with_sun is None
            else {
                "passed": point.with_sun.passed,
                "flight_days": point.with_sun.flight_days,
                "verdict": point.with_sun.verdict,
            },
        }

    def cheapest(zone: bool) -> dict[str, Any] | None:
        best = trade.cheapest(zone)
        if best is None:
            return None
        kind = next(s.kind for s in trade.series if s.zone == zone and best in s.points)
        return {"kind": kind, **point_document(best)}

    orbit = load_orbit(mission.start)
    destination = DESTINATIONS[mission.destination]
    return {
        "schema": TRADE_SCHEMA,
        "version": __version__,
        "request": trade_request_document(
            mission, trade.flight_days, trade.kinds, trade.shooting_growth
        ),
        "start": {
            "id": mission.start,
            "label": start_label(mission.start),
            "period_days": orbit.period_days,
        },
        "destination": {"id": destination.id, "label": destination.label},
        "zone": {"label": "Keep-out zone", "radius_km": mission.keepout_km},
        "series": [
            {
                "kind": series.kind,
                "zone": series.zone,
                "label": series.label,
                "description": series.description,
                "note": series.note,
                "elapsed_s": series.seconds,
                "points": [point_document(point) for point in series.points],
            }
            for series in trade.series
        ],
        "cheapest": {"with_zone": cheapest(True), "without_zone": cheapest(False)},
    }


def _whole_km(positions_nd: NDArray[np.float64]) -> list[list[int]]:
    """Return positions, nondimensional, in whole km."""
    km = np.asarray(units.length_to_km(np.asarray(positions_nd)[:, :3], EARTH_MOON))
    return [[round(v) for v in row] for row in km.tolist()]


def hill_document(region: HillRegion, *, exact: bool = True) -> dict[str, Any]:
    """Return a Hill region as an ``orbitect.hill/1`` document.

    Parameters
    ----------
    region : HillRegion
        From :func:`orbitect.apps.hill.hill_region`.
    exact : bool
        False when the region stands in for a nearby Jacobi constant, as in a
        demo that ships one region for each range between two gateways.

    Returns
    -------
    dict
        The Jacobi constant, the value at which each gateway opens and which
        are open, the plain labels, and the boundary of the forbidden region in
        the rotating frame: ``surface`` as a mesh, vertices in whole km and
        triangles as triples of vertex indices, and ``curves_km``, its outline in
        the plane of the Moon's orbit as closed lines.
    """
    return {
        "schema": HILL_SCHEMA,
        "version": __version__,
        "jacobi_nd": region.jacobi,
        "exact": exact,
        "gateways_nd": dict(region.gateways),
        "open": dict(region.open),
        "labels": region.labels,
        "frame": _FRAME,
        "surface": {
            "vertices_km": _whole_km(region.surface.vertices),
            "triangles": region.surface.triangles.tolist(),
        },
        "curves_km": [_whole_km(curve) for curve in region.curves],
    }


def transfers_request_document(
    state_nd: Sequence[float],
    period_days: float,
    family: str,
    *,
    days: float = 30.0,
    samples: int = 60,
    member: int | None = None,
    source: str = "catalog",
) -> dict[str, Any]:
    """Return the request body that asks for an orbit's free transfers across the Moon.

    ``member`` and ``source`` say which orbit of its family it is, and whether
    the family came from the catalog or the model; a demo finds its
    precomputed transfers by them.
    """
    request: dict[str, Any] = {
        "state_nd": [float(v) for v in state_nd],
        "period_days": float(period_days),
        "family": family,
        "days": float(days),
        "samples": int(samples),
    }
    if member is not None:
        request["member"] = int(member)
        request["source"] = source
    return request


def _section_points(states: NDArray[np.float64]) -> list[list[float]]:
    """Return section crossings as [y in km, y-velocity in m/s] pairs."""
    y = np.asarray(units.length_to_km(states[:, 1], EARTH_MOON))
    vy = 1e3 * np.asarray(units.velocity_to_kms(states[:, 4], EARTH_MOON))
    return [[round(float(a), 1), round(float(b), 3)] for a, b in zip(y, vy, strict=True)]


def _orbit_block(orbit: PeriodicOrbit, family: str) -> dict[str, Any]:
    """Return one orbit of a transfer: its family, period, energy and path."""
    _, x = orbit_path(CR3BP(EARTH_MOON.mu), orbit.x0, orbit.period, points=241)
    return {
        "family": family,
        "label": family_infos()[family].label,
        "period_days": orbit.period_days,
        "jacobi_nd": orbit.jacobi,
        "state_nd": _rows(orbit.x0),
        "position_km": _whole_km(x),
    }


def transfers_document(found: FreeTransfers, request: dict[str, Any]) -> dict[str, Any]:
    """Return an orbit's free transfers across the Moon as an ``orbitect.transfers/1`` document.

    Parameters
    ----------
    found : FreeTransfers
        From :func:`orbitect.apps.transfers.find_free_transfers`.
    request : dict
        The request that asked for it, from :func:`transfers_request_document`.

    Returns
    -------
    dict
        Everything in the rotating frame, positions in whole km:

        - ``departure`` and ``arrival``: the two orbits, at one Jacobi constant.
        - ``section``: the plane through the Moon the tubes are cut on, the half
          used (``below`` the Moon, y < 0, or above it), and its two
          coordinates, the distance from the Moon's center along y in km and
          the speed along y in m/s.
        - ``cuts``: where each tube crosses it, as [y_km, vy_ms] pairs, with
          ``leaving`` from the departure orbit and ``arriving`` at the other.
        - ``transfers``: each crossing refined, free ones first: its numbers,
          where it crosses the section, its checks with a plain pass or fail,
          and the path flown in one piece from its start.
    """
    transfers = []
    for transfer in found.transfers:
        connection = transfer.connection
        summary = connection.summary()
        gap_m = 1e3 * summary["position_gap_km"]
        miss_m = 1e3 * transfer.miss_km
        days = np.round(np.asarray(units.time_to_days(transfer.t, EARTH_MOON)), 4)
        checks = [
            {
                "name": "free",
                "label": "Needs no burn",
                "passed": transfer.free,
                "detail": f"The two legs meet at the section to {gap_m:.2g} m, "
                f"with {summary['delta_v_ms']:.2g} m/s between them",
            },
            {
                "name": "one_piece",
                "label": "Flown in one piece, it arrives",
                "passed": transfer.miss_km <= CLOSURE_LIMIT_KM,
                "detail": f"Flown from its start with no burn, it ends {miss_m:,.0f} m "
                f"from where the arrival leg ends; the limit is {CLOSURE_LIMIT_KM:g} km",
            },
            {
                "name": "clears_moon",
                "label": "Clears the Moon's surface",
                "passed": transfer.moon_closest_km > MOON.radius_km,
                "detail": f"Lowest point {transfer.moon_closest_km - MOON.radius_km:,.0f} km "
                "above the surface",
            },
        ]
        transfers.append(
            {
                "free": transfer.free,
                "passed": all(check["passed"] for check in checks),
                "flight_days": summary["flight_days"],
                "days_to_section": summary["days_to_section"],
                "delta_v_ms": summary["delta_v_ms"],
                "position_gap_km": summary["position_gap_km"],
                "departure_phase_days": summary["departure_phase_days"],
                "arrival_phase_days": summary["arrival_phase_days"],
                "moon_closest_km": transfer.moon_closest_km,
                "miss_km": transfer.miss_km,
                "section_point": _section_points(np.array([connection.section_out]))[0],
                "checks": checks,
                "t_days": _rows(days),
                "position_km": _whole_km(transfer.x),
            }
        )
    moon_x_km = float(units.length_to_km(EARTH_MOON.x_secondary, EARTH_MOON))
    return {
        "schema": TRANSFERS_SCHEMA,
        "version": __version__,
        "request": request,
        "frame": _FRAME,
        "jacobi_nd": found.departure.jacobi,
        "days": found.days,
        "departure": _orbit_block(found.departure, found.departure_family),
        "arrival": _orbit_block(found.arrival, found.arrival_family),
        "section": {
            "label": "The plane through the Moon, " + ("below it" if found.below else "above it"),
            "x_km": moon_x_km,
            "below": found.below,
            "axes": [
                {"key": "y_km", "label": "Distance from the Moon along its path", "unit": "km"},
                {"key": "vy_ms", "label": "Speed along the Moon's path", "unit": "m/s"},
            ],
        },
        "cuts": {
            "leaving": _section_points(found.leaving.states),
            "arriving": _section_points(found.arriving.states),
        },
        "transfers": transfers,
        "scene": {
            "frame": _FRAME,
            "moon": {
                "center_km": _position_km(EARTH_MOON.x_secondary),
                "radius_km": MOON.radius_km,
            },
        },
    }


EARTH_SCHEMA = "orbitect.earth/1"
"""Schema tag of an Earth-orbit trade document."""


def earth_document(result: EarthTrade) -> dict[str, Any]:
    """Return an Earth-orbit trade as an ``orbitect.earth/1`` document.

    Under ``options`` every way between the two orbits with its delta-v in m/s,
    flight time in days and propellant in kg, and, if they were solved, the
    solved values and a pass or fail from each report. Under ``paths`` each
    option drawn in the orbit plane, Earth-centered and inertial, in km. Under
    ``porkchop`` two-burn transfers to a target on the second orbit by departure
    time and flight time, with the cheapest cell.
    """
    trip, trade, chart = result.trip, result.trade, result.porkchop
    total = chart.delta_v * 1e3
    best = chart.best()
    return {
        "schema": EARTH_SCHEMA,
        "version": __version__,
        "request": {
            "from_altitude_km": trip.from_altitude_km,
            "to_altitude_km": trip.to_altitude_km,
            "mass_kg": trip.mass_kg,
            "chemical_isp_s": trip.chemical_isp_s,
            "electric_isp_s": trip.electric_isp_s,
            "lead_deg": trip.lead_deg,
        },
        "body": {"name": EARTH.name, "radius_km": EARTH.radius_km},
        "r1_km": trip.r1_km,
        "r2_km": trip.r2_km,
        "summary": {
            key: value
            for key, value in trade.summary().items()
            if key not in ("body", "r1_km", "r2_km")
        },
        # Each option, with the burns of a closed-form transfer in m/s (transfer.summary).
        "options": [
            {**row, "burns_ms": result.burns.get(row["name"], {}).get("burns_ms")}
            for row in trade.rows()
        ],
        # A quick low-thrust flight by the Q-law: a feedback law, a preview, not an optimum.
        "preview": None
        if result.preview is None
        else {
            "name": f"Q-law at {result.preview.acceleration_ms2 * 1e3:g} mm/s^2",
            "acceleration_ms2": result.preview.acceleration_ms2,
            "converged": bool(result.preview.summary["converged"]),
            "delta_v_ms": float(result.preview.summary["delta_v_ms"]),
            "flight_days": float(result.preview.summary["flight_days"]),
            "revolutions": float(result.preview.summary["revolutions"]),
            "propellant_kg": float(
                propellant_mass(
                    float(result.preview.summary["delta_v_ms"]),
                    trip.mass_kg,
                    exhaust_velocity(trip.electric_isp_s),
                )
            ),
            "position_km": _rows(np.round(result.preview.position_km, 1)),
        },
        "paths": {
            "frame": "inertial",
            "center": "Earth",
            "plane": "the orbits' plane",
            "options": [
                {
                    "name": path.name,
                    "revolutions": round(path.revolutions, 2),
                    "position_km": _rows(np.round(path.position_km, 1)),
                }
                for path in result.paths
            ],
        },
        "porkchop": {
            "lead_deg": trip.lead_deg,
            "departure_days": _rows(np.round(chart.departures / 86400.0, 6)),
            "flight_days": _rows(np.round(chart.flight_times / 86400.0, 6)),
            # Rows by departure, columns by flight time; null where no transfer.
            "delta_v_ms": [
                [None if not math.isfinite(v) else round(float(v), 1) for v in row]
                for row in total
            ],
            "best": {
                "departure_days": best["departure"] / 86400.0,
                "flight_days": best["flight_time"] / 86400.0,
                "departure_delta_v_ms": best["departure_delta_v"] * 1e3,
                "arrival_delta_v_ms": best["arrival_delta_v"] * 1e3,
                "delta_v_ms": best["delta_v"] * 1e3,
            },
            "complete": bool(chart.complete),
        },
    }


PROBLEM_SCHEMA = "orbitect.problem/1"
"""Schema tag of a climb question's answers."""


def problem_document(result: ClimbResult) -> dict[str, Any]:
    """Return a climb question's answers as an ``orbitect.problem/1`` document.

    Each answer has its exhaust velocity in km/s, propellant as a share of the
    initial mass and in kg, engine-on and flight time in hours, a pass or fail
    from each report, the price of each limit, and its path in pieces (one per
    phase) drawn in the orbit plane, Earth-centered and inertial, in km.
    """
    climb = result.climb
    label, description = QUESTIONS[climb.question]

    def answer(item: ClimbAnswer) -> dict[str, Any]:
        verdict = (
            "It can be flown and is a local optimum"
            if item.flyable and item.optimal
            else "It can be flown, but is not shown to be a local optimum"
            if item.flyable
            else "It cannot be flown as solved"
        )
        return {
            "label": item.label,
            "exhaust_velocity_kms": item.exhaust_kms,
            "propellant_fraction": item.propellant_fraction,
            "propellant_kg": item.propellant_fraction * climb.mass_kg,
            "engine_on_hours": item.engine_on_hours,
            "flight_hours": item.flight_hours,
            "flyable": item.flyable,
            "optimal": item.optimal,
            "passed": item.flyable and item.optimal,
            "verdict": verdict,
            "prices": [
                {key: row.get(key) for key in ("name", "active", "value", "unit")}
                for row in item.prices
                if row.get("value")
            ],
            "pieces": [
                {
                    "name": piece.name,
                    "t_hours": _rows(np.round(piece.t_hours, 5)),
                    "position_km": _rows(np.round(piece.position_km, 1)),
                    "throttle": _rows(np.round(piece.throttle, 4)),
                }
                for piece in item.pieces
            ],
        }

    return {
        "schema": PROBLEM_SCHEMA,
        "version": __version__,
        "request": {
            "question": climb.question,
            "power": climb.power,
            "budget_share": climb.budget_share,
            "mass_kg": climb.mass_kg,
        },
        "question": {"id": climb.question, "label": label, "description": description},
        "power_wkg": climb_power_wkg(climb.power),
        "frame": "inertial",
        "center": "Earth",
        "r1_km": 1.1 * EARTH.radius_km,
        "r2_km": 1.32 * EARTH.radius_km,
        "answers": [answer(item) for item in result.answers],
        "whole": [dict(row) for row in result.whole],
        "phases": [dict(row) for row in result.phases],
        # What whole numbers cost: the chosen values and the extra propellant.
        "rounding": None if result.rounding is None else dict(result.rounding),
        "note": result.note,
    }


ORBIT_TRANSFER_SCHEMA = "orbitect.orbit-transfer/1"
"""Schema tag of the transfer designer's answer."""

_ORBIT_KEYS = ("id", "label", "period_days", "frame", "position_km")


def _scan_document(scan: Any) -> dict[str, Any] | None:
    """Return a two-burn scan as grids of delta-v in m/s, or None without one."""
    if scan is None:
        return None
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, EARTH_MOON))
    to_days = float(units.time_to_days(1.0, EARTH_MOON))
    grid = np.asarray(scan.delta_v, dtype=np.float64) * to_ms
    return {
        "flight_days": _rows(np.round(np.asarray(scan.flight_times) * to_days, 4)),
        "departure_days": _rows(np.round(np.asarray(scan.departures) * to_days, 4)),
        "arrival_days": _rows(np.round(np.asarray(scan.arrivals) * to_days, 4)),
        "delta_v_ms": [
            [[None if not math.isfinite(v) else round(float(v), 1) for v in row] for row in layer]
            for layer in grid
        ],
        "rows": [
            {key: round(float(value), 3) for key, value in row.items()} for row in scan.rows()
        ],
        "complete": bool(scan.complete),
    }


def orbit_transfer_document(result: DesignedTransfer) -> dict[str, Any]:
    """Return the transfer designer's answer as an ``orbitect.orbit-transfer/1`` document.

    ``options`` lists every route found, fastest first: its kind (``direct`` or
    ``low-energy``), delta-v in m/s, flight time in days, burns, propellant in
    kg, the two reports' verdicts and its path, rotating frame, km. ``summary``
    gives the cheapest of each kind. ``departure`` and ``arrival`` draw the two
    orbits.
    """
    pair, trade = result.pair, result.trade
    system = EARTH_MOON

    def route(points: Any) -> dict[str, Any] | None:
        if points is None:
            return None
        keep = np.unique(
            np.linspace(0, len(points) - 1, min(len(points), ROUTE_POINTS)).astype(int)
        )
        return {
            "frame": _FRAME,
            "position_km": _rows(
                np.round(np.asarray(units.length_to_km(points[keep], system)), 1)
            ),
        }

    if pair.arrival == LOW_LUNAR:
        # Any plane will do; it is drawn in the plane of the Moon's orbit.
        radius = MOON_RADIUS_KM + pair.low_lunar_altitude_km
        angle = np.linspace(0.0, 2.0 * math.pi, 121)
        moon_km = float(units.length_to_km(system.x_secondary, system))
        circle = np.column_stack(
            [moon_km + radius * np.cos(angle), radius * np.sin(angle), 0.0 * angle]
        )
        arrival = {
            "id": LOW_LUNAR,
            "label": pair.arrival_label(),
            "radius_km": radius,
            "frame": _FRAME,
            "position_km": _rows(np.round(circle, 1)),
        }
    else:
        drawn = orbit_document(pair.arrival, points=181)
        arrival = {
            key: drawn[key] for key in ("id", "label", "period_days", "frame", "position_km")
        }
    leaving = orbit_document(pair.departure, points=181)
    return {
        "schema": ORBIT_TRANSFER_SCHEMA,
        "version": __version__,
        "request": {
            "departure": pair.departure,
            "arrival": pair.arrival,
            "low_lunar_altitude_km": pair.low_lunar_altitude_km,
            "flight_days": list(pair.flight_days),
            "mass_kg": pair.mass_kg,
            "isp_s": pair.isp_s,
        },
        "departure": {key: leaving[key] for key in _ORBIT_KEYS},
        "arrival": arrival,
        "summary": trade.summary(),
        "complete": bool(trade.complete),
        "low_energy": result.section,
        # The three-body porkchop the direct routes came from: for each flight
        # time, the delta-v of the cheapest coast from each place on the first
        # orbit (rows) to each place on the second (columns); null where none.
        "scan": _scan_document(trade.scan),
        # Routes found; a search the engine skipped is said in low_energy, not listed.
        "options": [
            {**option.row(), "path": route(points)}
            for option, points in zip(trade.options, result.paths, strict=True)
            if math.isfinite(option.delta_v_ms)
        ],
    }


SWEEP_SCHEMA = "orbitect.sweep/1"
"""Schema tag of a departure-date sweep in the real solar system."""


def sweep_document(result: Sweep) -> dict[str, Any]:
    """Return a departure-date sweep as an ``orbitect.sweep/1`` document.

    ``points`` has one entry per date: ``converged``, and for a converged date
    its ``delta_v_ms``, ``flight_days``, ``change_ms`` against the answer
    without the real system, ``passed`` (both reports) and ``seeded_from``; a
    value not found is null. ``reference`` is that answer, and ``summary`` the
    cheapest and dearest dates.
    """
    swept = result.sweep

    def number(value: Any) -> float | None:
        return None if value is None or not math.isfinite(float(value)) else float(value)

    points = []
    for row in swept.rows():
        converged = bool(row["converged"])
        points.append(
            {
                "date": row["date"],
                "converged": converged,
                "delta_v_ms": number(row["delta_v_ms"]),
                "flight_days": number(row["flight_days"]),
                "change_ms": number(row["change_ms"]),
                "passed": None
                if not converged
                else bool(row["flown"]) and row["optimal"] is not False,
                "seeded_from": row["seeded_from"],
            }
        )
    summary = swept.summary()
    return {
        "schema": SWEEP_SCHEMA,
        "version": __version__,
        "request": mission_document(result.mission),
        "reference": {
            "delta_v_ms": float(swept.reference_delta_v_ms),
            "flight_days": float(swept.reference_flight_days),
        },
        "points": points,
        "summary": {
            key: (number(value) if isinstance(value, float) else value)
            for key, value in summary.items()
        },
        "complete": bool(swept.complete),
    }


SIZING_SCHEMA = "orbitect.sizing/1"
"""Schema tag of an engine sizing trade."""


def sizing_document(trade: SizingTrade) -> dict[str, Any]:
    """Return an engine sizing trade as an ``orbitect.sizing/1`` document.

    ``solves`` has every solve in the order made: its ``role`` (a fixed
    ``level``, the ``free`` choice, or the confirming solves ``below`` and
    ``above``), the exhaust velocity in m/s, whether it converged, and its
    propellant in kg and flight in days (null where it did not converge).
    ``summary`` gives the choice, its propellant and a pass or fail: confirmed
    on both sides.
    """

    def number(value: Any) -> float | None:
        return None if value is None or not math.isfinite(float(value)) else float(value)

    summary = trade.summary()
    return {
        "schema": SIZING_SCHEMA,
        "version": __version__,
        "problem": "The reference escape from the L2 halo with the keep-out zone, 45 days, "
        "1,000 kg, an engine of fixed jet power: 1 mm/s^2 on each axis at 3,000 m/s.",
        "summary": {
            "chosen_ms": number(summary["chosen"]),
            "propellant_kg": number(summary.get("propellant_kg")),
            "bracket_low_ms": number(summary["bracket_low"]),
            "bracket_high_ms": number(summary["bracket_high"]),
            "best_fixed_ms": number(summary["best_fixed"]),
            "best_fixed_propellant_kg": number(summary.get("best_fixed_propellant_kg")),
            "confirmed": bool(summary["confirmed"]),
            "on_edge": bool(summary["on_edge"]),
            "complete": bool(summary["complete"]),
            "passed": summary["check"] == "pass",
        },
        "solves": [
            {
                "role": row["role"],
                "exhaust_velocity_ms": number(row["value"]),
                "converged": bool(row["converged"]),
                "propellant_kg": number(row.get("propellant_kg")) if row["converged"] else None,
                "flight_days": number(row["flight_days"]),
                "seeded_from": row["seeded_from"],
            }
            for row in trade.rows()
        ],
    }


DISPOSAL_SCHEMA = "orbitect.disposal/1"
"""Schema tag of a departure and disposal plan."""


def disposal_document(plan: DisposalPlan) -> dict[str, Any]:
    """Return a departure and disposal plan as an ``orbitect.disposal/1`` document.

    ``options`` lists each way out: its delta-v in m/s, propellant in kg and
    flight in days, and its ending coasted ten years with the real Sun at each
    of eight angles (``coasts``: whether it stayed away, when it came back,
    and its margin to the Sun-Earth gateway, a measure, not a verdict). Paths
    are rotating, km.
    """
    trade = plan.trade

    def number(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return value
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def clean(row: dict[str, Any]) -> dict[str, Any]:
        return {
            key: number(value) if isinstance(value, float) else value for key, value in row.items()
        }

    options = []
    for option, row, points in zip(trade.options, trade.rows(), plan.paths, strict=True):
        verdict = option.verdict
        options.append(
            {
                **clean(row),
                # One ten-year coast per Sun angle: stayed away or came back, and
                # the margin to the Sun-Earth gateway, a measure, not a verdict.
                "coasts": None if verdict is None else [clean(angle) for angle in verdict.rows()],
                "gateway": None
                if verdict is None
                else {
                    "jacobi_l1": float(verdict.gateway.jacobi_l1),
                    "jacobi_l2": float(verdict.gateway.jacobi_l2),
                },
                "path": None
                if points is None
                else {
                    "frame": _FRAME,
                    "position_km": _rows(
                        np.round(
                            np.asarray(units.length_to_km(points[:: max(1, len(points) // 240)])),
                            1,
                        )
                    ),
                },
            }
        )
    return {
        "schema": DISPOSAL_SCHEMA,
        "version": __version__,
        "summary": clean(trade.summary()),
        "options": options,
        "complete": bool(trade.complete),
    }


KEEPING_SCHEMA = "orbitect.keeping/1"
"""Schema tag of a station-keeping run."""

BUDGET_SCHEMA = "orbitect.budget/1"
"""Schema tag of a mission budget."""


def keeping_document(run: KeepingRun) -> dict[str, Any]:
    """Return a station-keeping run as an ``orbitect.keeping/1`` document.

    ``summary`` is the engine's: the mean and 95th percentile of the delta-v
    per revolution and per year (m/s), the propellant a year (kg), how many
    trials held and the median revolutions until the uncontrolled orbit is
    lost, with ``check`` "pass" if every trial held. ``rows`` has one trial
    each. ``reference`` and ``drift`` are paths in the rotating frame, km: one
    revolution of the orbit, and the same start with a navigation error and no
    burns.
    """
    summary = {key: _finite(value) for key, value in run.result.summary().items()}
    return {
        "schema": KEEPING_SCHEMA,
        "version": __version__,
        "orbit": run.orbit,
        "label": KEEPING_ORBITS.get(run.orbit, run.orbit),
        "settings": dict(run.settings),
        "summary": summary,
        "rows": [{key: _finite(value) for key, value in row.items()} for row in run.result.rows()],
        "reference": {
            "frame": _FRAME,
            "position_km": _rows(np.round(run.reference_km, 1)),
        },
        "drift": {
            "frame": _FRAME,
            "days": run.drift_days,
            "position_km": _rows(np.round(run.drift_km, 1)),
        },
        # With the Sun: the orbit carried into that model, how far it moved and
        # its speed along x at the far crossings (zero for a symmetric orbit).
        "sun": None
        if run.sun_phase_deg is None
        else {
            "sun_phase_deg": run.sun_phase_deg,
            "carried": _finite(dict(run.carried or {})),
            "carried_path": None
            if run.carried_km is None
            else {"frame": _FRAME, "position_km": _rows(np.round(run.carried_km, 1))},
        },
    }


def leg_document(leg: Any) -> dict[str, Any]:
    """Return one leg as a plain dictionary: its name, delta-v in m/s and where it came from."""
    return {
        "name": leg.name,
        "delta_v_ms": float(leg.delta_v_ms),
        "margin_pct": 100.0 * float(leg.margin),
        "exhaust_velocity_ms": leg.exhaust_velocity_ms,
        "source": leg.source,
        "check": leg.check,
        "note": leg.note,
    }


def budget_document(plan: Any, *, title: str = "Mission budget") -> dict[str, Any]:
    """Return a mission budget as an ``orbitect.budget/1`` document.

    ``legs`` are the legs as given (``margin_pct`` in percent), so a front end
    can edit them; ``rows`` are the engine's, in the order flown: delta-v with
    its margin (m/s), the mass before and after and the propellant (kg).
    ``summary`` has the totals and ``check``: "pass" if the propellant on board
    covers the legs (or none was given) and no leg's own check failed.
    """
    return {
        "schema": BUDGET_SCHEMA,
        "version": __version__,
        "title": title,
        "vehicle": {
            "mass_kg": float(plan.mass_kg),
            "exhaust_velocity_ms": float(plan.exhaust_velocity_ms),
            "propellant_kg": None if plan.propellant_kg is None else float(plan.propellant_kg),
        },
        "legs": [leg_document(leg) for leg in plan.legs],
        "rows": [{key: _finite(value) for key, value in row.items()} for row in plan.rows()],
        "summary": {key: _finite(value) for key, value in plan.summary().items()},
    }


def gateway_document(mission: GatewayMission) -> dict[str, Any]:
    """Return the Gateway-orbit mission: a budget document with its station-keeping run.

    The budget's keys, plus ``settings`` (arrival speed in km/s, years,
    percentile) and ``keeping``, the ``orbitect.keeping/1`` document its middle
    leg comes from.
    """
    return {
        **budget_document(mission.budget, title="A mission on the Gateway's orbit"),
        "settings": dict(mission.settings),
        "keeping": keeping_document(mission.keeping),
    }


def error_details(failure: Exception) -> dict[str, Any]:
    """Return what a failed solve adds to its ``{code, message}``: the least thrust, if found.

    ``least_thrust`` holds the engine's summary (``least_thrust_n`` for the
    vehicle's mass, ``own_thrust_n``, ``enough``, ``full_throttle_days``, the
    two checks) and the least-thrust flight as a rotating-frame ``path`` in km,
    with ``engine_on`` true where the engine is flat out.
    """
    least = getattr(failure, "least", None)
    if least is None:
        return {}
    solution = least.solution
    scales = solution.problem.scales
    throttle = np.linalg.norm(np.asarray(solution.u, dtype=np.float64), axis=1)
    numbers = _finite(least.summary(mass_kg=getattr(failure, "mass_kg", 1000.0)))
    # The engine that failed, not the level the search was posed at.
    own = getattr(failure, "own_thrust_n", None)
    if own is not None:
        numbers["own_thrust_n"] = own
        numbers["enough"] = own >= numbers["least_thrust_n"]
    return {
        "least_thrust": {
            **numbers,
            "path": {
                "frame": _FRAME,
                "t_days": _rows(
                    np.round(np.asarray(units.time_to_days(solution.t - solution.t[0], scales)), 4)
                ),
                "position_km": _rows(
                    np.round(
                        np.asarray(units.length_to_km(np.asarray(solution.x)[:, :3], scales)), 1
                    )
                ),
                "engine_on": [bool(level > 0.99) for level in throttle],
            },
        }
    }


SEARCH_SCHEMA = "orbitect.search/1"
"""Schema tag of a search for a cheaper route."""


def baseline_document(baseline: Any) -> dict[str, Any] | None:
    """Return the low-energy baseline as plain data: found, delta-v in m/s, days and a label."""
    if baseline is None:
        return None
    return dict(_finite(baseline.summary()))


def search_document(result: Any) -> dict[str, Any]:
    """Return a route search as an ``orbitect.search/1`` document.

    ``summary`` is the engine's: the verdict in a sentence, the local and best
    costs, the gain, the budget and the seed. ``answers`` are the distinct
    answers, cheapest first, each with a rotating-frame ``path`` in km;
    ``solves`` has one row per solve. ``baseline`` is the low-energy baseline.
    """
    answers = []
    for row, basin in zip(result.basin_rows(), result.basins, strict=True):
        solution = basin.solution
        scales = solution.problem.scales
        answers.append(
            {
                **_finite(row),
                "path": {
                    "frame": _FRAME,
                    "position_km": _rows(
                        np.round(
                            np.asarray(units.length_to_km(np.asarray(solution.x)[:, :3], scales)),
                            1,
                        )
                    ),
                },
            }
        )
    from orbitect.optimize.collocation import TIMED_OUT

    rows = result.rows()
    starts = [row for row in rows if row.get("kind") == "start"]
    return {
        "schema": SEARCH_SCHEMA,
        "version": __version__,
        # How hard the search looked: starts it made, how many a solve's time
        # limit stopped before they finished, and that limit in seconds.
        "effort": {
            "starts": len(starts),
            "timed_out_starts": sum(1 for row in starts if row.get("status") == TIMED_OUT),
            "timed_out_solves": sum(1 for row in rows if row.get("status") == TIMED_OUT),
            "solve_seconds": _finite(result.budget.get("solve_seconds")),
        },
        "summary": _finite(result.summary()),
        "answers": answers,
        "solves": [_finite(row) for row in rows],
        "baseline": baseline_document(result.baseline),
    }


LEARNED_SCHEMA = "orbitect.learned/1"
"""Schema tag of a trajectory found from learned starts."""

START_COMPARISON_SCHEMA = "orbitect.start-comparison/1"
"""Schema tag of the same solves timed from each kind of start."""


def learned_document(found: Any) -> dict[str, Any]:
    """Return a trajectory found from learned starts as an ``orbitect.learned/1`` document.

    ``candidates`` has one row per proposal (``start``, ``converged``,
    ``flies``, ``optimal``, ``cost``, ``time_s``, ``status``); ``best`` is the
    cheapest that converged and flies, with its delta-v in m/s, flight in days
    and a rotating-frame path in km, or None. ``network`` says whether the
    neural network was among the proposers, and ``network_note`` how to add it.
    """
    from orbitect.apps.missions import LEARN_EXTRA

    best = None
    solution = found.solution
    if solution is not None:
        scales = solution.problem.scales
        best = {
            "delta_v_ms": float(solution.delta_v_ms),
            "flight_days": float(units.time_to_days(solution.t[-1] - solution.t[0], scales)),
            "path": {
                "frame": _FRAME,
                "position_km": _rows(
                    np.round(
                        np.asarray(units.length_to_km(np.asarray(solution.x)[:, :3], scales)), 1
                    )
                ),
            },
        }
    return {
        "schema": LEARNED_SCHEMA,
        "version": __version__,
        "request": {"thrust_mms2": found.thrust_mms2, "keepout_km": found.keepout_km},
        "network": bool(found.network),
        "network_note": ""
        if found.network
        else f"The neural network needs the optional extra: {LEARN_EXTRA}. "
        "The nearest example and the interpolant work without it.",
        "candidates": [_finite(dict(row)) for row in found.candidates],
        "best": best,
    }


def start_comparison_document(summary: dict[str, Any]) -> dict[str, Any]:
    """Return a ``compare_starts`` summary as an ``orbitect.start-comparison/1`` document."""
    return {"schema": START_COMPARISON_SCHEMA, "version": __version__, **_finite(summary)}


CARRIED_SCHEMA = "orbitect.carried/1"
"""Schema tag of an orbit carried into a model with the Sun or the real solar system."""


def carried_document(carried: Any) -> dict[str, Any]:
    """Return an orbit carried into another model as an ``orbitect.carried/1`` document.

    ``summary`` is the engine's: ``passed`` and its verdict, the span in days,
    the largest gap left between arcs (``defect_km``, ``defect_ms``) and how
    far the orbit moved (``moved_km``). ``original`` and ``carried`` are paths
    in the rotating frame (of each date, in the ephemeris), km.
    """
    from orbitect.apps.missions import CARRY_MODELS

    return {
        "schema": CARRIED_SCHEMA,
        "version": __version__,
        "model": carried.model,
        "label": CARRY_MODELS[carried.model],
        "departure_utc": carried.departure_utc,
        "summary": _finite(carried.refined.summary()),
        "original": {"frame": _FRAME, "position_km": _rows(np.round(carried.original_km, 1))},
        "carried": {"frame": _FRAME, "position_km": _rows(np.round(carried.carried_km, 1))},
    }
