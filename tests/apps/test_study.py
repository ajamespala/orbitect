"""Studying one orbit: its checks, best push, tubes and Hill region, and their documents."""

import json
import re

import numpy as np
import pytest

from orbitect.apps.documents import (
    HILL_SCHEMA,
    STUDY_SCHEMA,
    hill_document,
    study_document,
    study_request_document,
)
from orbitect.apps.missions import MissionError, Progress, TimeLimitError
from orbitect.apps.study import (
    GATEWAY_LABELS,
    OUTCOMES,
    OrbitStudy,
    hill_region,
    study_orbit,
)
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.hill import speed

# A key that holds a physical number must end in its unit.
UNIT = re.compile(r"_(km|nd|days|ms|kms|s|kg)$")
PLAIN = {
    "schema", "version", "label", "request", "frame", "orbit", "stability", "passed",
    "checks", "push", "tubes", "hill", "name", "detail", "kind", "complete", "outcomes",
    "key", "count", "trajectories", "side", "outcome", "points", "gain",
    "best_over_worst", "modes", "index", "multiplier", "stable", "stability_index",
    "growth_per_revolution", "exact", "open", "labels", "surface", "triangles",
    "starts", "family", "member", "L1", "L2", "L3", "L4", "L5",
}  # fmt: skip


def keys(document: object) -> set[str]:
    """Every key at any depth of a JSON document."""
    if isinstance(document, dict):
        return set(document) | {k for value in document.values() for k in keys(value)}
    if isinstance(document, list):
        return {k for item in document for k in keys(item)}
    return set()


def request(study: OrbitStudy) -> dict:
    return study_request_document(study.x0, study.period, tube_days=40.0, starts=6)


# --- The orbit's own checks and its stability --------------------------------------------


def test_a_catalog_halo_closes_and_clears_the_moon(halo_study: OrbitStudy) -> None:
    assert halo_study.closes and halo_study.closure_km < 1e-3
    assert halo_study.clears_moon
    assert not halo_study.stability.stable
    assert halo_study.complete


def test_progress_runs_forward_to_the_tubes(
    halo_study: OrbitStudy, study_updates: list[Progress]
) -> None:
    fractions = [update.fraction for update in study_updates if update.fraction is not None]
    assert fractions == sorted(fractions)
    assert any("leaving" in update.message for update in study_updates)
    assert any("arriving" in update.message for update in study_updates)


def test_a_stable_orbit_has_no_tubes_and_no_push() -> None:
    orbit = load_orbit("distant_retrograde")
    study = study_orbit(orbit.x0, orbit.period)
    assert study.stability.stable
    assert study.tubes == () and study.frame is None
    document = study_document(study, study_request_document(orbit.x0, orbit.period))
    assert document["push"] is None and document["tubes"] == []
    assert [check["name"] for check in document["checks"]] == ["closes", "clears_moon"]
    assert document["passed"]


def test_a_state_off_any_orbit_is_refused_in_plain_words() -> None:
    orbit = load_orbit("halo_l2_southern")
    with pytest.raises(MissionError) as caught:
        study_orbit(orbit.x0 + np.array([0, 0, 0, 0.05, 0, 0]), orbit.period)
    assert caught.value.code == "not_periodic"
    assert "km away" in caught.value.message


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"state_nd": [1.0, 0.0]}, "invalid_value"),
        ({"period_nd": -1.0}, "invalid_value"),
        ({"tube_days": 5000.0}, "invalid_value"),
        ({"starts": 1}, "invalid_value"),
    ],
)
def test_requests_out_of_range_are_refused(change: dict, code: str) -> None:
    orbit = load_orbit("halo_l2_southern")
    asked = {"state_nd": orbit.x0, "period_nd": orbit.period} | change
    state, period = asked.pop("state_nd"), asked.pop("period_nd")
    with pytest.raises(MissionError) as caught:
        study_orbit(state, period, **asked)
    assert caught.value.code == code


def test_the_time_limit_stops_the_study() -> None:
    orbit = load_orbit("halo_l2_southern")
    with pytest.raises(TimeLimitError):
        study_orbit(orbit.x0, orbit.period, time_limit_s=1e-6)


# --- Where a push works best -------------------------------------------------------------


def test_the_push_is_a_unit_direction_at_points_around_the_orbit(halo_study: OrbitStudy) -> None:
    push = study_document(halo_study, request(halo_study))["push"]
    assert push["frame"] == "rotating"
    assert len(push["points"]) == 72
    gains = [point["gain"] for point in push["points"]]
    assert max(gains) == pytest.approx(1.0) and min(gains) > 0
    assert push["best_over_worst"] > 1.5
    for point in push["points"]:
        assert np.linalg.norm(point["push"]) == pytest.approx(1.0, abs=1e-3)
    # The best place is a point of the orbit.
    path = np.array(study_document(halo_study, request(halo_study))["orbit"]["position_km"])
    best = np.array(push["best_position_km"])
    assert np.linalg.norm(path - best, axis=1).min() < 2e3


# --- Tubes -------------------------------------------------------------------------------


def test_the_tubes_leave_and_arrive_from_beside_the_orbit(halo_study: OrbitStudy) -> None:
    assert [tube.kind for tube in halo_study.tubes] == ["unstable", "stable"]
    orbit = np.asarray(units.length_to_km(halo_study.x[:, :3], EARTH_MOON))
    for tube in halo_study.tubes:
        assert len(tube.paths) == 12  # six starts, on each side
        assert sum(tube.counts().values()) == 12
        for t, x in tube.paths:
            assert t[0] == 0.0
            assert np.all(np.diff(t) > 0) if tube.kind == "unstable" else np.all(np.diff(t) < 0)
            start = np.asarray(units.length_to_km(x[0, :3], EARTH_MOON))
            # Each starts a small step off the orbit: tens of km, never thousands.
            assert np.linalg.norm(orbit - start, axis=1).min() < 500.0


def test_every_trajectory_ends_in_a_named_way(halo_study: OrbitStudy) -> None:
    document = study_document(halo_study, request(halo_study))
    for tube in document["tubes"]:
        said = {item["key"]: item for item in tube["outcomes"]}
        assert set(said) <= set(OUTCOMES)
        for trajectory in tube["trajectories"]:
            assert trajectory["outcome"] in said
            assert len(trajectory["t_days"]) == len(trajectory["position_km"]) <= 101
            assert trajectory["flight_days"] <= 40.0 + 1e-6
        assert sum(item["count"] for item in tube["outcomes"]) == len(tube["trajectories"])
        assert all(item["label"] == OUTCOMES[item["key"]][tube["kind"]] for item in said.values())


def test_a_tube_that_hits_the_moon_is_said_so() -> None:
    # The planar L1 Lyapunov orbit's tubes reach the Moon's surface within weeks.
    orbit = load_orbit("lyapunov_l1")
    study = study_orbit(orbit.x0, orbit.period, tube_days=120.0, starts=20)
    leaving = study.tubes[0]
    assert leaving.counts().get("moon", 0) > 0
    for (_t, x), outcome in zip(leaving.paths, leaving.manifold.outcomes, strict=True):
        if outcome == "moon":
            moon = np.array([1 - EARTH_MOON.mu, 0, 0])
            gap = float(units.length_to_km(np.linalg.norm(x[-1, :3] - moon), EARTH_MOON))
            assert gap == pytest.approx(1737.4, abs=1.0)


# --- The Hill region ---------------------------------------------------------------------


def test_the_hill_region_at_a_halo_opens_l1_and_l2_only(halo_study: OrbitStudy) -> None:
    hill = halo_study.hill
    assert hill.open == {"L1": True, "L2": True, "L3": False, "L4": False, "L5": False}
    assert hill.labels[:3] == [
        GATEWAY_LABELS["L1"][0],
        GATEWAY_LABELS["L2"][0],
        GATEWAY_LABELS["L3"][1],
    ]
    values = list(hill.gateways.values())
    assert values == sorted(values, reverse=True)


def test_the_surface_is_where_the_speed_is_zero() -> None:
    model = CR3BP(EARTH_MOON.mu)
    region = hill_region(3.1)
    document = hill_document(region)
    vertices = np.asarray(
        units.length_to_nd(np.array(document["surface"]["vertices_km"]), EARTH_MOON)
    )
    # Rounded to the km, a vertex is within a km of the surface, where the speed
    # is zero: at most about sqrt(2 |grad Omega| dr), a few m/s.
    v = np.nan_to_num(speed(model, vertices, 3.1))
    assert float(units.velocity_to_kms(v.max(), EARTH_MOON)) < 0.01
    assert len(document["surface"]["triangles"]) > 1000
    assert all(len(curve) > 10 for curve in document["curves_km"])
    assert all(abs(point[2]) < 1 for curve in document["curves_km"] for point in curve)


def test_a_hill_region_below_every_gateway_opens_them_all() -> None:
    region = hill_region(2.9)
    assert all(region.open.values())
    assert region.labels[-1] == GATEWAY_LABELS["L4"][0]


@pytest.mark.parametrize("jacobi", [float("nan"), float("inf")])
def test_a_hill_region_needs_a_number(jacobi: float) -> None:
    with pytest.raises(MissionError):
        hill_region(jacobi)


# --- Documents ---------------------------------------------------------------------------


def test_the_study_document_is_strict_json_with_units_and_frames(halo_study: OrbitStudy) -> None:
    document = study_document(halo_study, request(halo_study))
    assert document["schema"] == STUDY_SCHEMA
    assert document["hill"]["schema"] == HILL_SCHEMA
    text = json.dumps(document, allow_nan=False)
    assert json.loads(text) == document
    for key in keys(document) - PLAIN:
        assert UNIT.search(key), key
    assert (
        document["frame"] == document["push"]["frame"] == document["hill"]["frame"] == "rotating"
    )
    assert document["passed"] and all(check["passed"] for check in document["checks"])
    assert document["orbit"]["period_days"] == pytest.approx(halo_study.period * 4.4326, rel=1e-3)
    assert document["request"]["starts"] == 6


def test_a_request_from_a_family_names_its_place() -> None:
    asked = study_request_document([1, 0, 0, 0, 0, 0], 3.0, family="halo-l2-s", member=4)
    assert asked["family"] == "halo-l2-s" and asked["member"] == 4
    assert "family" not in study_request_document([1, 0, 0, 0, 0, 0], 3.0)
