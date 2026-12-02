"""An orbit's tubes: the trajectories that leave it or arrive at it, and its best push."""

import json

import numpy as np
import pytest

from orbitect.apps.documents import MANIFOLD_SCHEMA, manifold_document, manifold_request_document
from orbitect.apps.missions import (
    TUBE_KINDS,
    MissionError,
    Progress,
    TimeLimitError,
    Tubes,
    check_tubes,
    fly_tubes,
)
from orbitect.core import units
from orbitect.core.bodies import MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.catalog import load_orbit

LU = EARTH_MOON.LU_km
HALO = load_orbit("halo_l2_southern")
UNITS = ("_km", "_kms", "_ms", "_days", "_nd")


def test_tubes_of_the_reference_halo(tubes: Tubes, tube_updates: list[Progress]) -> None:
    assert tubes.kind == "unstable" and tubes.days == 120.0 and tubes.escape_km == 1.5e6
    assert len(tubes.manifold) == 16 and tubes.manifold.complete
    # Flown forward from beside the orbit, on both sides of it.
    assert sorted(set(tubes.manifold.sides)) == [-1, 1]
    assert all(flown.t[-1] > flown.t[0] for flown in tubes.manifold.trajectories)
    endings = tubes.outcomes()
    assert set(endings) <= {"reached", "timeout", "Moon surface", "Earth surface"}
    assert "reached" in endings and "timeout" in endings
    # A trajectory that reached the goal is 1.5 million km from the barycenter.
    for ended, flown in zip(endings, tubes.manifold.trajectories, strict=True):
        distance = units.length_to_km(np.linalg.norm(flown.x[-1, :3]))
        assert (distance == pytest.approx(1.5e6, rel=1e-6)) == (ended == "reached")
    assert [update.message for update in tube_updates[1:]] == [
        f"Flying trajectory {k} of 16" for k in range(1, 17)
    ]
    fractions = [update.fraction for update in tube_updates]
    assert fractions == sorted(fractions) and fractions[-1] == pytest.approx(1.0)


def test_with_the_reference_keepout_every_trajectory_ends_inside_it(tubes: Tubes) -> None:
    # The families page: the halo itself goes inside the 62,112 km sphere, so
    # nothing that leaves it stays out. Without the sphere some get away.
    assert tubes.outcomes(62_112.0) == ["keepout"] * 16
    assert np.all(tubes.moon_closest_km < 62_112.0)
    assert tubes.outcomes(None) == list(tubes.manifold.outcomes)
    # A zone no trajectory reaches changes nothing.
    assert tubes.outcomes(1.0) == tubes.outcomes()
    moon = np.array([EARTH_MOON.x_secondary, 0.0, 0.0])
    np.testing.assert_array_equal(tubes.moon_closest_km, tubes.manifold.closest_approach_km(moon))


def test_the_best_push_is_at_perilune_along_the_velocity(tubes: Tubes) -> None:
    # Known answer: day 3.22 of the lap, along or against the velocity, 2.86
    # times what the best burn at the starting point does.
    frame = tubes.frame
    best = int(np.argmax(frame.gain))
    assert units.time_to_days(frame.times[best]) == pytest.approx(3.22, abs=0.06)
    velocity = frame.states[best, 3:6]
    along = abs(frame.best_push[best] @ velocity) / np.linalg.norm(velocity)
    assert along > 0.99
    assert frame.gain[best] / frame.gain[0] == pytest.approx(2.86, abs=0.05)


def test_arriving_trajectories_are_flown_backward() -> None:
    arriving = fly_tubes(HALO.x0, HALO.period_days, kind="stable", starts=4, days=40.0)
    assert arriving.kind == "stable" and len(arriving.manifold) == 8
    assert all(flown.t[-1] < flown.t[0] for flown in arriving.manifold.trajectories)
    document = manifold_document(arriving)
    assert document["kind"] == "stable"
    assert all(path["t_days"][-1] < 0.0 for path in document["trajectories"])
    labels = {row["id"]: row["label"] for row in document["outcomes"]}
    assert labels["reached"] == "Arrives from outside the Earth-Moon system"
    assert labels["timeout"] == "Was already nearby 40 days earlier"


def test_what_cannot_be_flown_is_refused_in_plain_words() -> None:
    def refused(
        code: str, state: object = HALO.x0, period: float = HALO.period_days, **more
    ) -> str:
        with pytest.raises(MissionError) as error:
            fly_tubes(state, period, **more)  # type: ignore[arg-type]
        assert error.value.code == code
        return error.value.message

    stable = load_orbit("distant_retrograde")
    words = refused("no_tubes", stable.x0, stable.period_days)
    assert words.startswith("Nothing leaves this orbit on its own")
    nudged = np.array(HALO.x0) + np.array([0.0, 0.0, 0.01, 0.0, 0.0, 0.0])
    assert "not a periodic orbit" in refused("not_periodic", nudged)
    assert "between 5 and 365 days" in refused("invalid_value", days=1.0)
    assert "between 4 and 60." in refused("invalid_value", starts=200)
    refused("invalid_value", kind="sideways")
    refused("invalid_value", [1.0, 2.0, 3.0])
    refused("invalid_value", HALO.x0, -1.0)
    assert TUBE_KINDS == ("unstable", "stable")
    check_tubes(HALO.x0, HALO.period_days, kind="stable", days=60.0, starts=24)
    with pytest.raises(TimeLimitError, match="within 1 seconds"):
        fly_tubes(HALO.x0, HALO.period_days, starts=30, time_limit_s=1.0)


# --- The document --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def document(tubes: Tubes) -> dict:
    """The tubes as JSON, the way a browser would load them."""
    return json.loads(json.dumps(manifold_document(tubes), allow_nan=False))


def test_manifold_document_names_the_orbit_and_its_frame(document: dict, tubes: Tubes) -> None:
    assert document["schema"] == MANIFOLD_SCHEMA and document["kind"] == "unstable"
    assert document["frame"] == "rotating" and document["orbit"]["frame"] == "rotating"
    assert document["days"] == 120.0 and document["escape_km"] == 1.5e6
    asked = manifold_request_document(
        list(HALO.x0), HALO.period_days, "unstable", 120.0, 8, "L2 halo orbit"
    )
    # The period comes back through the engine's units, so to the last digit or so.
    assert document["request"] == {**asked, "period_days": document["request"]["period_days"]}
    assert document["request"]["period_days"] == pytest.approx(HALO.period_days, rel=1e-14)
    orbit = document["orbit"]
    assert orbit["name"] == "L2 halo orbit"
    assert orbit["period_days"] == pytest.approx(HALO.period_days, rel=1e-14)
    assert orbit["growth_per_revolution"] == pytest.approx(1.834, abs=1e-3)
    path = np.array(orbit["position_km"])
    assert path.shape == (181, 3) and np.linalg.norm(path[-1] - path[0]) <= 2.0
    assert document["scene"]["moon"]["radius_km"] == MOON.radius_km


def test_manifold_trajectories_carry_units_and_how_they_end(document: dict, tubes: Tubes) -> None:
    rows = document["trajectories"]
    assert len(rows) == 16
    orbit = np.array(document["orbit"]["position_km"])
    for row, flown, closest in zip(
        rows, tubes.manifold.trajectories, tubes.moon_closest_km, strict=True
    ):
        for key in row:
            assert key.endswith(UNITS) or key in {"side", "outcome"}, key
        assert row["moon_closest_km"] == closest
        assert row["flight_days"] == pytest.approx(units.time_to_days(flown.t[-1] - flown.t[0]))
        path, times = np.array(row["position_km"]), np.array(row["t_days"])
        assert 20 <= len(path) <= 200 and len(times) == len(path)
        assert np.all(np.diff(times) > 0.0)
        # The path ends where the trajectory did, and starts where it has moved
        # off the orbit: until then it is the orbit, lap after lap.
        np.testing.assert_allclose(path[-1], flown.x[-1, :3] * LU, atol=0.5)
        assert times[-1] == pytest.approx(units.time_to_days(flown.t[-1]), abs=1e-4)
        off = np.linalg.norm(orbit - path[1], axis=1).min()
        assert 500.0 < off < 6000.0 and times[0] >= 0.0
    # Most start beside the slow far side of the orbit and take a month to move
    # 1,000 km off it. Those that start beside its fast pass of the Moon are
    # that far along the orbit within a day or two.
    first = sorted(row["t_days"][0] for row in rows)
    assert first[0] < 5.0 and first[len(first) // 2] > 20.0
    # The ending a page works out with a zone is the adapter's.
    with_zone = [
        "keepout" if row["moon_closest_km"] <= 62_112.0 else row["outcome"] for row in rows
    ]
    assert with_zone == tubes.outcomes(62_112.0)
    assert [row["outcome"] for row in rows] == tubes.outcomes()


def test_manifold_outcomes_are_named_and_counted(document: dict, tubes: Tubes) -> None:
    listed = {row["id"]: row for row in document["outcomes"]}
    assert listed["reached"]["label"] == "Leaves the Earth-Moon system"
    assert listed["timeout"]["label"] == "Still nearby after 120 days"
    assert listed["keepout"] == {"id": "keepout", "label": "Enters the keep-out zone", "count": 0}
    assert listed["Moon surface"]["label"] == "Hits the Moon"
    assert sum(row["count"] for row in listed.values()) == 16
    for ended in set(tubes.outcomes()):
        assert listed[ended]["count"] == tubes.outcomes().count(ended)


def test_manifold_push_says_where_a_burn_does_most(document: dict) -> None:
    push = document["push"]
    assert push["frame"] == "rotating" and len(push["rows"]) == 120
    gains = [row["gain"] for row in push["rows"]]
    assert max(gains) == 1.0 and min(gains) > 0.0
    top = push["rows"][gains.index(1.0)]
    assert push["best"]["phase_days"] == top["phase_days"] == pytest.approx(3.22, abs=0.06)
    assert push["best"]["direction"] == top["direction"]
    # At perilune, a few hundred km above the surface.
    assert MOON.radius_km < push["best"]["moon_distance_km"] < MOON.radius_km + 2000.0
    for row in push["rows"]:
        assert np.linalg.norm(row["direction"]) == pytest.approx(1.0, abs=1e-9)
        assert len(row["position_km"]) == 3 and len(row["velocity_kms"]) == 3


def test_manifold_document_stays_small(tubes: Tubes) -> None:
    text = json.dumps(manifold_document(tubes), allow_nan=False, separators=(",", ":"))
    # About 6 kB a trajectory and 20 kB for the orbit and its push.
    assert len(text) < 16 * 7_000 + 30_000
