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

Conventions: every key that holds a physical quantity ends in its unit (``_km``,
``_kms``, ``_ms``, ``_ms2``, ``_days``, ``_kg``, ``_n``), and every block of states
names its frame. Positions are measured from the Earth-Moon barycenter. In the
rotating frame the x-axis points from the Earth to the Moon and z is along the
orbital angular momentum.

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
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect import __version__
from orbitect.apps.missions import (
    DESTINATIONS,
    MAX_DAYS_RANGE,
    MOON_RADIUS_KM,
    Mission,
    MissionResult,
    moon_distance_km,
    start_label,
)
from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.propagate.propagator import propagate
from orbitect.verify.feasibility import Check, FeasibilityReport
from orbitect.verify.pontryagin import PontryaginReport

__all__ = [
    "OPTIONS_SCHEMA",
    "ORBIT_SCHEMA",
    "SOLVE_SCHEMA",
    "mission_document",
    "options_document",
    "orbit_document",
    "solve_document",
]

OPTIONS_SCHEMA = "orbitect.options/1"
ORBIT_SCHEMA = "orbitect.orbit/1"
SOLVE_SCHEMA = "orbitect.solve/1"

_FRAME = "rotating"
_DAY_S = 86400.0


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
        "defaults": mission_document(Mission()),
        "limits": {
            "keepout_km": {"min": MOON_RADIUS_KM},
            "max_days": {"min": MAX_DAYS_RANGE[0], "max": MAX_DAYS_RANGE[1]},
        },
    }


def orbit_document(name: str, *, points: int = 361) -> dict[str, Any]:
    """Return one period of a shipped orbit, sampled evenly along its path.

    Even spacing in distance, not time, keeps the fast pass close to the Moon as
    smooth on screen as the slow far side.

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
    if points < 2:
        raise ValueError(f"points must be at least 2, got {points}")
    orbit = load_orbit(name)
    model = CR3BP(orbit.system.mu)
    span = (0.0, orbit.period)
    # Measure distance along the path on a fine grid, then pick the times at which
    # the spacecraft has covered equal shares of it.
    fine = np.linspace(*span, 40 * points)
    path = propagate(model, orbit.x0, span, t_eval=fine).x[:, :3]
    covered = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    times = np.interp(np.linspace(0.0, covered[-1], points), covered, fine)
    times[0], times[-1] = span
    flown = propagate(model, orbit.x0, span, t_eval=times)
    return {
        "schema": ORBIT_SCHEMA,
        "id": name,
        "label": start_label(name),
        "description": orbit.description,
        "period_days": orbit.period_days,
        "frame": _FRAME,
        "t_days": _rows(np.asarray(units.time_to_days(flown.t, orbit.system))),
        "position_km": _rows(np.asarray(units.length_to_km(flown.x[:, :3], orbit.system))),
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
    return {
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
        "measures": solution.measures(),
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
            "limit_ms2": mission.vehicle.acceleration_ms2,
            "limit_type": "per_axis",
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
