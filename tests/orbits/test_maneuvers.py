"""Closed-form transfers between circular orbits, against textbook values."""

import math

import numpy as np
import pytest

from orbitect.core.bodies import EARTH
from orbitect.orbits.maneuvers import bi_elliptic, edelbaum, edelbaum_profile, hohmann

MU = EARTH.mu_km3s2
LEO, GEO = EARTH.radius_km + 200.0, 42164.0


def test_hohmann_low_earth_orbit_to_geostationary() -> None:
    # Vallado, example 6-1 style numbers: 3.93 km/s and 5.26 hours from 200 km.
    transfer = hohmann(LEO, GEO, MU)
    assert transfer.delta_v == pytest.approx(3.932, abs=1e-3)
    assert transfer.burns == pytest.approx((2.4546, 1.4773), abs=1e-4)
    assert transfer.duration / 3600.0 == pytest.approx(5.259, abs=1e-3)
    # Each burn is the difference between vis-viva speeds, computed here afresh.
    a = 0.5 * (LEO + GEO)
    first = math.sqrt(MU * (2 / LEO - 1 / a)) - math.sqrt(MU / LEO)
    assert transfer.burns[0] == pytest.approx(first, rel=1e-14)
    # Coming down costs the same as going up.
    assert hohmann(GEO, LEO, MU).delta_v == pytest.approx(transfer.delta_v, rel=1e-14)
    summary = transfer.summary(velocity_ms=1e3, time_days=1 / 86400.0)
    assert summary["delta_v_ms"] == pytest.approx(3931.9, abs=0.1)
    assert summary["flight_days"] == pytest.approx(0.2191, abs=1e-4)
    assert summary["plane_changes_deg"] == [0.0, 0.0]


def test_a_plane_change_is_shared_so_that_the_total_is_least() -> None:
    # From 28.5 degrees to the equator: 4.27 km/s, with about 2.2 degrees taken
    # out at the first burn and the rest at the slow end.
    turn = math.radians(28.5)
    transfer = hohmann(LEO, GEO, MU, turn)
    assert transfer.delta_v == pytest.approx(4.267, abs=2e-3)
    assert math.degrees(transfer.plane_changes[0]) == pytest.approx(2.17, abs=0.05)
    assert sum(transfer.plane_changes) == pytest.approx(turn, rel=1e-12)
    # Any other split costs more, and all of it at the far end costs more still.
    a = 0.5 * (LEO + GEO)
    speeds = [
        (math.sqrt(MU / LEO), math.sqrt(MU * (2 / LEO - 1 / a))),
        (math.sqrt(MU * (2 / GEO - 1 / a)), math.sqrt(MU / GEO)),
    ]

    def total(first: float) -> float:
        shares = (first, turn - first)
        return sum(
            math.sqrt(u * u + v * v - 2 * u * v * math.cos(s))
            for (u, v), s in zip(speeds, shares, strict=True)
        )

    for other in (0.0, 0.5 * transfer.plane_changes[0], 2.0 * transfer.plane_changes[0]):
        assert total(other) > transfer.delta_v
    assert total(transfer.plane_changes[0]) == pytest.approx(transfer.delta_v, rel=1e-12)


def test_bi_elliptic_wins_only_for_orbits_far_apart() -> None:
    # The classic thresholds: beyond a ratio of 15.58 any far point beats
    # Hohmann; between 11.94 and 15.58 only a distant enough one does.
    for ratio, near_wins, far_wins in (
        (6.4, False, False),
        (12.5, False, True),
        (16.0, True, True),
    ):
        two = hohmann(1.0, ratio, 1.0).delta_v
        assert (bi_elliptic(1.0, ratio, 1.001 * ratio, 1.0).delta_v < two) is near_wins
        assert (bi_elliptic(1.0, ratio, 1e6, 1.0).delta_v < two) is far_wins
    # With the far point on the second orbit it is Hohmann with a third burn of nothing.
    same = bi_elliptic(1.0, 3.0, 3.0, 1.0)
    assert same.delta_v == pytest.approx(hohmann(1.0, 3.0, 1.0).delta_v, rel=1e-12)
    assert same.burns[2] == pytest.approx(0.0, abs=1e-12)
    # Low Earth orbit to geostationary by way of twice the radius: dearer and slower.
    detour = bi_elliptic(LEO, GEO, 2.0 * GEO, MU)
    assert detour.delta_v == pytest.approx(4.242, abs=1e-3)
    assert detour.duration / 3600.0 == pytest.approx(35.38, abs=0.01)
    # A plane change goes almost entirely to the far point, where the vehicle is slow.
    turned = bi_elliptic(LEO, GEO, 5.0 * GEO, MU, math.radians(28.5))
    assert math.degrees(turned.plane_changes[1]) > 26.0
    assert turned.delta_v < bi_elliptic(LEO, GEO, 5.0 * GEO, MU).delta_v + 0.3


def test_edelbaum_spends_the_difference_in_circular_speed() -> None:
    spiral = edelbaum(LEO, GEO, MU, 1e-6)
    assert spiral.delta_v == pytest.approx(math.sqrt(MU / LEO) - math.sqrt(MU / GEO), rel=1e-14)
    assert spiral.delta_v == pytest.approx(4.710, abs=1e-3)
    assert spiral.duration == pytest.approx(spiral.delta_v / 1e-6)
    assert spiral.burns == () and spiral.radii == (LEO, GEO)
    # More than Hohmann: the price of thrusting all the way around.
    assert spiral.delta_v > hohmann(LEO, GEO, MU).delta_v
    # With the 28.5 degree plane change: the textbook 6.0 km/s.
    assert edelbaum(LEO, GEO, MU, 1e-6, math.radians(28.5)).delta_v == pytest.approx(
        6.005, abs=2e-3
    )
    # A plane change alone, on one orbit: the circular speed times pi/2 times the angle.
    v = math.sqrt(MU / LEO)
    small = edelbaum(LEO, LEO, MU, 1e-6, 0.01).delta_v
    assert small == pytest.approx(v * 0.5 * math.pi * 0.01, rel=1e-4)


def test_the_spiral_profile_runs_from_one_orbit_to_the_other() -> None:
    turn = math.radians(28.5)
    profile = edelbaum_profile(LEO, GEO, MU, 1e-6, turn, points=201)
    assert profile["radius"][[0, -1]] == pytest.approx([LEO, GEO], rel=1e-12)
    assert profile["plane_change"][[0, -1]] == pytest.approx([0.0, turn], abs=1e-12)
    assert np.all(np.diff(profile["radius"]) > 0.0) and np.all(np.diff(profile["yaw"]) > 0.0)
    assert profile["t"][-1] == pytest.approx(edelbaum(LEO, GEO, MU, 1e-6, turn).duration)
    # Without a plane change the thrust stays in the orbit plane.
    flat = edelbaum_profile(LEO, GEO, MU, 1e-6)
    assert not flat["yaw"].any() and not flat["plane_change"].any()
    assert flat["radius"][[0, -1]] == pytest.approx([LEO, GEO], rel=1e-12)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="mu"):
        hohmann(1.0, 2.0, 0.0)
    with pytest.raises(ValueError, match="radius"):
        hohmann(-1.0, 2.0, 1.0)
    with pytest.raises(ValueError, match="rb"):
        bi_elliptic(1.0, 2.0, 1.5, 1.0)
    with pytest.raises(ValueError, match="acceleration"):
        edelbaum(1.0, 2.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="2 rad"):
        edelbaum(1.0, 2.0, 1.0, 1e-3, 2.5)
