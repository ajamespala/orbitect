"""Free transfers across the Moon: the section, its cuts, and each transfer's checks."""

import json
import re

import numpy as np
import pytest
from lyapunov import lyapunov

from orbitect.apps.documents import (
    TRANSFERS_SCHEMA,
    transfers_document,
    transfers_request_document,
)
from orbitect.apps.missions import MissionError
from orbitect.apps.transfers import PARTNERS, FreeTransfers, find_free_transfers

UNIT = re.compile(r"_(km|nd|days|ms)$")


def document(found: FreeTransfers) -> dict:
    orbit = found.departure
    request = transfers_request_document(orbit.x0, orbit.period_days, "lyapunov-l1", samples=40)
    return transfers_document(found, request)


def test_the_l1_orbit_reaches_the_l2_orbit_for_nothing_in_28_days(
    l1_transfers: FreeTransfers,
) -> None:
    found = l1_transfers
    assert found.arrival_family == "lyapunov-l2"
    assert found.arrival.jacobi == pytest.approx(found.departure.jacobi, abs=1e-9)
    assert found.departure.period_days == pytest.approx(12.61, abs=0.01)
    assert found.arrival.period_days == pytest.approx(15.16, abs=0.01)
    days = sorted(transfer.connection.flight_days for transfer in found.transfers)
    assert days[:2] == pytest.approx([28.22, 28.28], abs=0.02)
    for transfer in found.transfers[:2]:
        assert transfer.free
        # Flown in one piece from its start, it ends where the arrival leg does.
        assert transfer.miss_km < 1.0
        assert transfer.moon_closest_km > 19_000


def test_the_tubes_are_cut_below_the_moon_on_the_way_out(l1_transfers: FreeTransfers) -> None:
    assert l1_transfers.below
    for cut in (l1_transfers.leaving, l1_transfers.arriving):
        assert len(cut) > 20
        assert np.all(cut.states[:, 1] < 0)
        assert np.allclose(cut.states[:, 0], l1_transfers.section.value)


def test_the_way_back_is_the_mirror_image() -> None:
    orbit = lyapunov(2, 3.15)
    back = find_free_transfers(orbit.x0, orbit.period_days, "lyapunov-l2", samples=40)
    assert not back.below
    days = sorted(transfer.connection.flight_days for transfer in back.transfers if transfer.free)
    assert days[:2] == pytest.approx([28.22, 28.28], abs=0.02)


def test_above_the_l2_gateway_nothing_can_cross() -> None:
    orbit = lyapunov(1, 3.18)
    with pytest.raises(MissionError) as caught:
        find_free_transfers(orbit.x0, orbit.period_days, "lyapunov-l1")
    assert caught.value.code == "closed"
    assert "way past L2 is shut" in caught.value.message


@pytest.mark.parametrize("family", ["dro", "halo-l3-n", "made-up"])
def test_only_families_with_a_partner_across_the_moon(family: str) -> None:
    orbit = lyapunov(1, 3.15)
    with pytest.raises(MissionError) as caught:
        find_free_transfers(orbit.x0, orbit.period_days, family)
    assert caught.value.code == "no_partner"


@pytest.mark.parametrize(("setting", "value"), [("days", 1.0), ("samples", 3)])
def test_settings_out_of_range_are_refused(setting: str, value: float) -> None:
    orbit = lyapunov(1, 3.15)
    with pytest.raises(MissionError) as caught:
        find_free_transfers(orbit.x0, orbit.period_days, "lyapunov-l1", **{setting: value})
    assert caught.value.code == "invalid_value"


def test_every_partner_is_mutual() -> None:
    assert all(PARTNERS[PARTNERS[family]] == family for family in PARTNERS)


def test_the_document_is_strict_json_with_units_frames_and_checks(
    l1_transfers: FreeTransfers,
) -> None:
    found = document(l1_transfers)
    assert found["schema"] == TRANSFERS_SCHEMA
    assert found["frame"] == found["scene"]["frame"] == "rotating"
    assert json.loads(json.dumps(found, allow_nan=False)) == found
    assert found["section"]["label"] == "The plane through the Moon, below it"
    assert [axis["key"] for axis in found["section"]["axes"]] == ["y_km", "vy_ms"]
    assert all(point[0] < 0 for point in found["cuts"]["leaving"])
    first = found["transfers"][0]
    assert first["free"] and first["passed"]
    assert [check["name"] for check in first["checks"]] == ["free", "one_piece", "clears_moon"]
    assert all(check["passed"] for check in first["checks"])
    for key in ("flight_days", "delta_v_ms", "moon_closest_km", "miss_km"):
        assert UNIT.search(key) and key in first
    # The path starts beside the L1 orbit and ends beside the L2 orbit: within the
    # spacing of the 241 points each orbit is drawn with, a few hundred km.
    path = np.array(first["position_km"], dtype=float)
    l1 = np.array(found["departure"]["position_km"], dtype=float)
    l2 = np.array(found["arrival"]["position_km"], dtype=float)
    assert np.linalg.norm(l1 - path[0], axis=1).min() < 1000
    assert np.linalg.norm(l2 - path[-1], axis=1).min() < 1000
    assert found["departure"]["label"] == "L1 Lyapunov orbits"
