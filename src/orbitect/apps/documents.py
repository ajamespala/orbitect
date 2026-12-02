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
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect import __version__
from orbitect.apps.missions import (
    DEFAULT_FAMILY,
    DESTINATIONS,
    MAX_DAYS_RANGE,
    MOON_RADIUS_KM,
    FamilyRibbon,
    Mission,
    MissionResult,
    family_infos,
    moon_distance_km,
    orbit_path,
    start_label,
)
from orbitect.apps.study import (
    AWAY_KM,
    CLOSES_WITHIN_KM,
    DEFAULT_STARTS,
    DEFAULT_TUBE_DAYS,
    OUTCOMES,
    HillRegion,
    OrbitStudy,
)
from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import list_orbits, load_orbit
from orbitect.verify.feasibility import Check, FeasibilityReport
from orbitect.verify.pontryagin import PontryaginReport

__all__ = [
    "FAMILIES_SCHEMA",
    "FAMILY_SCHEMA",
    "HILL_SCHEMA",
    "OPTIONS_SCHEMA",
    "ORBIT_SCHEMA",
    "SOLVE_SCHEMA",
    "STUDY_SCHEMA",
    "families_document",
    "family_document",
    "family_request_document",
    "hill_document",
    "mission_document",
    "options_document",
    "orbit_document",
    "solve_document",
    "study_document",
    "study_request_document",
]

OPTIONS_SCHEMA = "orbitect.options/1"
ORBIT_SCHEMA = "orbitect.orbit/1"
SOLVE_SCHEMA = "orbitect.solve/1"
FAMILIES_SCHEMA = "orbitect.families/1"
FAMILY_SCHEMA = "orbitect.family/1"
STUDY_SCHEMA = "orbitect.study/1"
HILL_SCHEMA = "orbitect.hill/1"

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
        ``moon_closest_km`` is larger than the sphere's radius. ``scene`` gives
        the Moon's center and radius.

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
        stability = member.stability
        positions = np.asarray(units.length_to_km(member.x[:, :3], system))
        members.append(
            {
                "index": index,
                "arclength_nd": member.arclength,
                "period_days": member.orbit.period_days,
                "jacobi_nd": member.orbit.jacobi,
                "moon_closest_km": member.moon_closest_km,
                "stability": {
                    "stable": stability.stable,
                    "stability_index": stability.stability_index,
                    "growth_per_revolution": stability.growth,
                    "tenfold_days": _number(stability.tenfold_days),
                    "modes": [
                        {"kind": mode.kind, "label": mode.label} for mode in stability.modes
                    ],
                },
                "state_nd": _rows(member.orbit.x0),
                "t_days": _rows(np.round(np.asarray(units.time_to_days(member.t, system)), 5)),
                "position_km": [[round(v) for v in row] for row in _rows(positions)],
            }
        )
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


TUBE_LABELS = {"unstable": "Leaving the orbit", "stable": "Arriving at the orbit"}


def _km(positions_nd: NDArray[np.float64]) -> list[list[int]]:
    """Positions, nondimensional, as whole km."""
    km = np.asarray(units.length_to_km(np.asarray(positions_nd)[:, :3], EARTH_MOON))
    return [[round(v) for v in row] for row in km.tolist()]


def _days(t_nd: NDArray[np.float64]) -> list[float]:
    """Return times, nondimensional, in days to about ten seconds."""
    return _rows(np.round(np.asarray(units.time_to_days(t_nd, EARTH_MOON)), 4))


def hill_document(region: HillRegion, *, exact: bool = True) -> dict[str, Any]:
    """Return a Hill region as an ``orbitect.hill/1`` document.

    Parameters
    ----------
    region : HillRegion
        From :func:`orbitect.apps.study.hill_region`.
    exact : bool
        False when the region stands in for a nearby Jacobi constant, as in a
        demo that ships one region for each range between two gateways.

    Returns
    -------
    dict
        The Jacobi constant, the gateway values and which are open, the plain
        labels, and the boundary of the forbidden region in the rotating frame:
        ``surface`` as a mesh with vertices in whole km, and ``curves_km``, its
        outline in the plane of the Moon's orbit.
    """
    surface = region.surface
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
            "vertices_km": _km(surface.vertices),
            "triangles": surface.triangles.tolist(),
        },
        "curves_km": [_km(curve) for curve in region.curves],
    }


def study_request_document(
    state_nd: Sequence[float],
    period_nd: float,
    *,
    label: str = "This orbit",
    tube_days: float = DEFAULT_TUBE_DAYS,
    starts: int = DEFAULT_STARTS,
    family: str | None = None,
    member: int | None = None,
) -> dict[str, Any]:
    """Return the request body that asks for an orbit to be studied.

    ``family`` and ``member`` say where the orbit came from; a demo finds its
    precomputed studies by them.
    """
    request: dict[str, Any] = {
        "state_nd": [float(v) for v in state_nd],
        "period_nd": float(period_nd),
        "label": label,
        "tube_days": float(tube_days),
        "starts": int(starts),
    }
    if family is not None:
        request["family"] = family
        request["member"] = member
    return request


def study_document(
    study: OrbitStudy, request: dict[str, Any], hill: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Return a studied orbit as an ``orbitect.study/1`` document.

    Parameters
    ----------
    study : OrbitStudy
        From :func:`orbitect.apps.study.study_orbit`.
    request : dict
        The request that asked for it, from :func:`study_request_document`.
    hill : dict, optional
        The ``orbitect.hill/1`` document to embed; by default the study's own.

    Returns
    -------
    dict
        Everything in the rotating frame, positions in whole km, times in days:

        - ``orbit``: period, Jacobi constant and one period of the path.
        - ``stability``: the engine's ``Floquet.summary()``.
        - ``checks``: the orbit's own checks, each with a plain pass or fail.
        - ``push``: null for a stable orbit; else, at points around the orbit,
          the best direction to push (a unit vector) and how well a push works
          there, as a share of the best, with the best and worst places.
        - ``tubes``: the trajectories that leave (``unstable``) and arrive
          (``stable``), each with how it ends, in plain words, and its path with
          times from where it meets the orbit (negative for arriving ones).
        - ``hill``: the forbidden region at the orbit's Jacobi constant.
    """
    checks = [
        {
            "name": "closes",
            "label": "Comes back to its start after one period",
            "passed": study.closes,
            "detail": f"Ends {study.closure_km * 1e3:,.3g} m from where it began, "
            f"moving {study.closure_ms * 1e3:,.3g} mm/s apart; the limit is "
            f"{CLOSES_WITHIN_KM:g} km",
            "value_km": study.closure_km,
            "limit_km": CLOSES_WITHIN_KM,
        },
        {
            "name": "clears_moon",
            "label": "Clears the Moon's surface",
            "passed": study.clears_moon,
            "detail": f"Lowest point {abs(study.moon_closest_km - MOON.radius_km):,.0f} km "
            + ("above" if study.clears_moon else "below")
            + " the surface",
            "value_km": study.moon_closest_km,
            "limit_km": MOON.radius_km,
        },
    ]
    if study.tubes:
        checks.append(
            {
                "name": "tubes_complete",
                "label": "Every trajectory of the tubes was flown",
                "passed": study.complete,
                "detail": "All flown to the end"
                if study.complete
                else "The time limit cut the tubes short; those flown are shown",
                "value_km": None,
                "limit_km": None,
            }
        )

    push = None
    if study.frame is not None:
        frame = study.frame
        rows = frame.rows()
        gain = np.array([row["gain"] for row in rows])
        best, worst = int(np.argmax(gain)), int(np.argmin(gain))
        push = {
            "frame": _FRAME,
            "best_phase_days": rows[best]["phase_days"],
            "best_position_km": _km(frame.states[best : best + 1])[0],
            "worst_phase_days": rows[worst]["phase_days"],
            "best_over_worst": float(gain[best] / gain[worst]),
            "points": [
                {
                    "phase_days": round(row["phase_days"], 4),
                    "position_km": _km(np.array([row["state"]]))[0],
                    "push": [round(v, 4) for v in row["best_push"]],
                    "gain": round(row["gain"], 4),
                }
                for row in rows
            ],
        }

    tubes = []
    for tube in study.tubes:
        flown = tube.manifold
        rows = flown.rows()
        tubes.append(
            {
                "kind": tube.kind,
                "label": TUBE_LABELS[tube.kind],
                "duration_days": tube.duration_days,
                "complete": flown.complete,
                "outcomes": [
                    {"key": key, "label": OUTCOMES[key][tube.kind], "count": count}
                    for key, count in tube.counts().items()
                ],
                "trajectories": [
                    {
                        "phase_days": round(row["phase_days"], 4),
                        "side": row["side"],
                        "outcome": row["outcome"],
                        "flight_days": round(row["flight_days"], 3),
                        "t_days": _days(t),
                        "position_km": _km(x),
                    }
                    for row, (t, x) in zip(rows, tube.paths, strict=True)
                ],
            }
        )

    summary = study.stability.summary()
    return {
        "schema": STUDY_SCHEMA,
        "version": __version__,
        "label": study.label,
        "request": request,
        "frame": _FRAME,
        "orbit": {
            "period_days": float(units.time_to_days(study.period, EARTH_MOON)),
            "jacobi_nd": study.jacobi,
            "moon_closest_km": study.moon_closest_km,
            "state_nd": _rows(study.x0),
            "t_days": _days(study.t),
            "position_km": _km(study.x),
        },
        "stability": {key: _json_safe(value) for key, value in summary.items()},
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
        "push": push,
        "tubes": tubes,
        "away_km": AWAY_KM,
        "hill": hill if hill is not None else hill_document(study.hill),
    }


def _json_safe(value: Any) -> Any:
    """Replace NaN and infinity, which JSON lacks, with null, at any depth."""
    if isinstance(value, float):
        return _number(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    return value
