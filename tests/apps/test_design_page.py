"""The transfer designer's adapter and document, on a trade made by hand."""

import json

import numpy as np
import pytest

from orbitect.apps.documents import ORBIT_TRANSFER_SCHEMA, orbit_transfer_document
from orbitect.apps.missions import (
    LOW_LUNAR,
    DesignedTransfer,
    MissionError,
    OrbitPair,
    _section_between,
)
from orbitect.apps.orbit_transfers import (
    CircularOrbit,
    OrbitTransferTrade,
    TransferOption,
    TwoBurnScan,
)
from orbitect.orbits.catalog import load_orbit


def made_up(pair: OrbitPair) -> DesignedTransfer:
    """Two routes, as the designer lays them out: one drawn, one not."""
    options = (
        TransferOption("direct", "Direct, 3 days", 411.6, 3.0, 2, 122.9, True, True, 420.0),
        TransferOption("low-energy", "Along the manifolds", 0.0, 28.2, 0, 0.0, True, None),
    )
    path = np.column_stack([np.linspace(1.0, 1.15, 500), np.zeros(500), np.zeros(500)])
    grid = np.full((2, 3, 4), np.nan)
    grid[0, 1, 2] = 0.1  # one coast found, at 3 days
    scan = TwoBurnScan(np.array([0.7, 1.4]), np.zeros(3), np.zeros(4), grid, {})
    return DesignedTransfer(
        pair, OrbitTransferTrade(options, scan=scan), (path, None), "Not sought."
    )


def test_the_document_lists_every_route_with_its_path() -> None:
    document = orbit_transfer_document(made_up(OrbitPair()))
    assert document["schema"] == ORBIT_TRANSFER_SCHEMA == "orbitect.orbit-transfer/1"
    direct, slow = document["options"]
    assert direct["kind"] == "direct" and direct["delta_v_ms"] == 411.6
    assert direct["flyable"] and direct["optimal"] and direct["propellant_kg"] == 122.9
    # A route drawn in the rotating frame, thinned to at most 240 points, in km.
    assert direct["path"]["frame"] == "rotating"
    assert len(direct["path"]["position_km"]) == 240
    assert direct["path"]["position_km"][0][0] == pytest.approx(389_703.3, abs=1.0)
    assert slow["path"] is None and slow["optimal"] is None
    assert document["summary"]["direct_delta_v_ms"] == 411.6
    assert document["summary"]["low_energy_delta_v_ms"] == 0.0
    for end in ("departure", "arrival"):
        assert document[end]["frame"] == "rotating"
        assert len(document[end]["position_km"]) == 181
    assert document["departure"]["id"] == "halo_l2_southern"
    assert document["request"]["flight_days"] == [3.0, 6.0, 10.0]
    # The three-body porkchop: one grid per flight time, null where no coast.
    scan = document["scan"]
    assert len(scan["delta_v_ms"]) == len(scan["flight_days"]) == 2
    assert len(scan["delta_v_ms"][0]) == 3 and len(scan["delta_v_ms"][0][0]) == 4
    assert scan["delta_v_ms"][0][1][2] == pytest.approx(101.8, abs=0.1)  # 0.1 velocity units
    assert scan["delta_v_ms"][1][0][0] is None
    json.dumps(document, allow_nan=False)


def test_a_low_lunar_orbit_is_drawn_round_the_moon() -> None:
    pair = OrbitPair(departure="nrho_9_2_l2_southern", arrival=LOW_LUNAR)
    target = pair.arrival_target()
    assert isinstance(target, CircularOrbit)
    assert target.radius_km == pytest.approx(1737.4 + 100.0)
    arrival = orbit_transfer_document(made_up(pair))["arrival"]
    assert arrival["label"] == "Low lunar orbit, 100 km up"
    moon_km = 389_703.3 * (1 - 1.215058560962404e-2)
    radius = [np.hypot(x - moon_km, y) for x, y, _ in arrival["position_km"]]
    assert min(radius) == pytest.approx(1837.4, abs=1.0)
    assert max(radius) == pytest.approx(1837.4, abs=1.0)


def test_low_energy_routes_are_sought_between_orbits_on_either_side_of_the_moon() -> None:
    l1 = load_orbit("lyapunov_l1")
    halo = load_orbit("halo_l2_southern")
    butterfly = load_orbit("butterfly_northern")
    section = _section_between(l1, halo)
    assert section is not None and section.name == "the plane through the Moon"
    assert section.direction == 1
    # The butterfly lies across the Moon from the halo. It is stable, so the
    # engine skips the search itself and says why in its notes.
    assert _section_between(halo, butterfly) is not None


def test_a_search_the_engine_skipped_is_said_not_listed() -> None:
    import math

    skipped = TransferOption(
        "low-energy: not searched", "Along the manifolds", math.nan, math.nan, 0, note="Stable"
    )
    made = made_up(OrbitPair())
    trade = OrbitTransferTrade(
        (*made.trade.options, skipped),
        scan=made.trade.scan,
        notes=("Low-energy routes not searched: the butterfly is stable.",),
    )
    designed = DesignedTransfer(made.pair, trade, (*made.paths, None), trade.notes[0])
    document = orbit_transfer_document(designed)
    assert [option["kind"] for option in document["options"]] == ["direct", "low-energy"]
    assert document["low_energy"].startswith("Low-energy routes not searched")
    json.dumps(document, allow_nan=False)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"departure": "atlantis"}, "no orbit named"),
        ({"arrival": "atlantis"}, "no orbit named"),
        ({"arrival": "halo_l2_southern"}, "two different orbits"),
        ({"arrival": LOW_LUNAR, "low_lunar_altitude_km": 5.0}, "low lunar orbit must be"),
        ({"flight_days": (100.0,)}, "Each flight time"),
        ({"flight_days": ()}, "Each flight time"),
        ({"mass_kg": 0.0}, "mass must be positive"),
        ({"isp_s": 1.0}, "specific impulse"),
    ],
)
def test_a_pair_out_of_range_is_refused_in_plain_words(settings: dict, message: str) -> None:
    with pytest.raises(MissionError, match=message):
        OrbitPair(**settings)
