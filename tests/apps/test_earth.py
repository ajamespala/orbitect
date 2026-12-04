"""The Earth-orbit page's adapter and document: closed forms, paths and a porkchop."""

import json
import math

import numpy as np
import pytest

from orbitect.apps.documents import EARTH_SCHEMA, earth_document
from orbitect.apps.missions import EarthTrip, MissionError, earth_trade
from orbitect.core.bodies import EARTH


@pytest.fixture(scope="module")
def leo_to_geo() -> dict:
    return earth_document(earth_trade())


def test_low_earth_orbit_to_geostationary_by_every_kind(leo_to_geo: dict) -> None:
    # Hohmann from 400 km to geostationary: the textbook 3.85 km/s in 5.3 hours.
    hohmann, bi_elliptic, *spirals = leo_to_geo["options"]
    assert hohmann["name"] == "Hohmann" and hohmann["engine"] == "instant burns"
    assert hohmann["delta_v_ms"] == pytest.approx(3854, abs=2)
    assert 24 * hohmann["flight_days"] == pytest.approx(5.29, abs=0.01)
    # With the far point at twice the radius, the bi-elliptic transfer costs more here.
    assert bi_elliptic["delta_v_ms"] > hohmann["delta_v_ms"]
    # Edelbaum's spirals: the difference of circular speeds, 4.59 km/s, whatever
    # the thrust, and a flight time inversely proportional to it.
    assert [s["delta_v_ms"] for s in spirals] == pytest.approx([4594] * 3, abs=2)
    days = [s["flight_days"] for s in spirals]
    assert days[1] / days[0] == pytest.approx(10.0) and days[2] / days[1] == pytest.approx(10.0)
    # Propellant for 1,000 kg: 707 kg by burns at 320 s, 229 kg by the spiral at 1,800 s.
    assert hohmann["propellant_kg"] == pytest.approx(707, abs=1)
    assert spirals[0]["propellant_kg"] == pytest.approx(229, abs=1)
    summary = leo_to_geo["summary"]
    assert summary["least_delta_v"] == "Hohmann" and summary["solved"] == 0
    assert summary["least_propellant"].startswith("Spiral")


def test_every_option_is_drawn_in_the_orbit_plane(leo_to_geo: dict) -> None:
    paths = leo_to_geo["paths"]
    assert paths["frame"] == "inertial" and paths["center"] == "Earth"
    names = [option["name"] for option in leo_to_geo["options"]]
    assert [path["name"] for path in paths["options"]] == names
    r1, r2 = leo_to_geo["r1_km"], leo_to_geo["r2_km"]
    for path in paths["options"]:
        radius = np.hypot(*np.array(path["position_km"]).T)
        # Each starts on the first orbit and ends on the second.
        assert radius[0] == pytest.approx(r1, abs=1.0)
        assert radius[-1] == pytest.approx(r2, rel=1e-3)
    hohmann, bi_elliptic, *spirals = paths["options"]
    assert hohmann["revolutions"] == 0.5 and bi_elliptic["revolutions"] == 1.0
    # The bi-elliptic transfer reaches its far point, twice the second orbit's radius.
    far = np.hypot(*np.array(bi_elliptic["position_km"]).T).max()
    assert far == pytest.approx(2 * r2, rel=1e-6)
    # A spiral at 0.1 mm/s^2 winds round thousands of times.
    assert spirals[2]["revolutions"] > 1000 > spirals[0]["revolutions"] > 10
    assert all(len(path["position_km"]) <= 1200 for path in spirals)


def test_the_porkchop_finds_the_hohmann_transfer(leo_to_geo: dict) -> None:
    chart = leo_to_geo["porkchop"]
    grid = chart["delta_v_ms"]
    assert len(grid) == len(chart["departure_days"]) == 48
    assert all(len(row) == len(chart["flight_days"]) == 48 for row in grid)
    best = chart["best"]
    # The cheapest two-burn transfer to a target is the Hohmann transfer, met
    # once the target has come round to the right lead.
    assert best["delta_v_ms"] == pytest.approx(3854, rel=0.01)
    assert best["flight_days"] == pytest.approx(leo_to_geo["options"][0]["flight_days"], rel=0.05)
    assert best["departure_delta_v_ms"] + best["arrival_delta_v_ms"] == pytest.approx(
        best["delta_v_ms"]
    )
    assert min(v for row in grid for v in row if v is not None) == pytest.approx(
        best["delta_v_ms"], abs=0.1
    )


def test_the_document_is_versioned_and_keys_carry_units(leo_to_geo: dict) -> None:
    assert leo_to_geo["schema"] == EARTH_SCHEMA == "orbitect.earth/1"
    assert leo_to_geo["body"] == {"name": "Earth", "radius_km": EARTH.radius_km}
    assert leo_to_geo["r1_km"] == pytest.approx(EARTH.radius_km + 400.0)
    json.dumps(leo_to_geo, allow_nan=False)
    assert set(leo_to_geo["request"]) == {
        "from_altitude_km",
        "to_altitude_km",
        "mass_kg",
        "chemical_isp_s",
        "electric_isp_s",
        "lead_deg",
    }


def test_a_target_ahead_moves_the_cheapest_departure() -> None:
    # The same trip with the target 90 degrees further ahead: the same least
    # delta-v, at another departure time.
    behind = earth_trade(EarthTrip(lead_deg=0.0)).porkchop.best()
    ahead = earth_trade(EarthTrip(lead_deg=90.0)).porkchop.best()
    assert ahead["delta_v"] == pytest.approx(behind["delta_v"], rel=0.01)
    assert not math.isclose(ahead["departure"], behind["departure"], rel_tol=0.05)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"from_altitude_km": 100.0}, "height must be between"),
        ({"to_altitude_km": 300.0}, "must be higher than the first"),
        ({"mass_kg": 0.0}, "mass must be positive"),
        ({"electric_isp_s": 1e6}, "specific impulse"),
        ({"lead_deg": math.nan}, "number of degrees"),
    ],
)
def test_a_trip_out_of_range_is_refused_in_plain_words(settings: dict, message: str) -> None:
    with pytest.raises(MissionError, match=message):
        EarthTrip(**settings)


def test_a_quick_preview_by_the_q_law_and_each_transfers_burns(leo_to_geo: dict) -> None:
    # The Q-law reaches the second orbit at 10 mm/s^2, a little dearer than
    # Edelbaum's spiral at the same thrust: a steering law, not an optimum.
    preview = leo_to_geo["preview"]
    spiral = leo_to_geo["options"][2]
    assert preview["converged"] and preview["acceleration_ms2"] == 0.01
    assert spiral["delta_v_ms"] < preview["delta_v_ms"] < 1.1 * spiral["delta_v_ms"]
    assert preview["revolutions"] > 30
    radius = np.hypot(*np.array(preview["position_km"]).T)
    assert radius[0] == pytest.approx(leo_to_geo["r1_km"], rel=1e-3)
    assert radius[-1] == pytest.approx(leo_to_geo["r2_km"], rel=2e-3)
    # The burns of each closed-form transfer add up to its delta-v.
    hohmann, bi_elliptic, *rest = leo_to_geo["options"]
    assert sum(hohmann["burns_ms"]) == pytest.approx(hohmann["delta_v_ms"])
    assert len(bi_elliptic["burns_ms"]) == 3
    assert all(option["burns_ms"] is None for option in rest)
