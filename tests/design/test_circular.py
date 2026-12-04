"""Transfers between circular orbits as one trade: low Earth orbit to geostationary."""

import math
from dataclasses import replace

import numpy as np
import pytest

from orbitect.apps.circular import (
    CanonicalUnits,
    circular_transfer_trade,
    fly_burns,
    solve_hohmann,
    solve_spiral,
)
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.progress import ProgressUpdate
from orbitect.orbits.maneuvers import bi_elliptic, edelbaum, hohmann
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

LEO, GEO = EARTH.radius_km + 200.0, 42164.0
RATIO = GEO / LEO
UNITS = CanonicalUnits(EARTH, LEO)
# Gravity at the first orbit, in m/s^2: the unit thrust accelerations are given in.
GRAVITY = 1e3 * UNITS.AU_kms2


def test_canonical_units_make_the_first_orbit_one() -> None:
    assert UNITS.LU_km == LEO
    assert 2.0 * math.pi * UNITS.TU_s / 60.0 == pytest.approx(88.5, abs=0.1)  # the period
    assert UNITS.VU_kms == pytest.approx(7.784, abs=1e-3)  # circular speed
    assert pytest.approx(9.21, abs=0.01) == GRAVITY


def test_the_closed_forms_alone_are_instant_and_ordered_by_time() -> None:
    trade = circular_transfer_trade(LEO, GEO, mass_kg=1000.0, solve_options=False)
    names = [option.name for option in trade.options]
    assert names[0] == "Hohmann" and names[1].startswith("Bi-elliptic")
    days = [option.flight_days for option in trade.options]
    assert days == sorted(days)
    assert trade["Hohmann"].delta_v_ms == pytest.approx(3931.9, abs=0.1)
    assert trade["Bi-elliptic"].delta_v_ms == pytest.approx(4242.3, abs=0.1)
    spiral = trade["Spiral at 0.1 mm/s^2"]
    assert spiral.delta_v_ms == pytest.approx(4709.6, abs=0.1)
    assert spiral.flight_days == pytest.approx(4709.6 / 1e-4 / 86400.0, rel=1e-4)
    assert all(option.solved_delta_v_ms is None for option in trade.options)
    # The trade against time: Hohmann spends the least delta-v in the least
    # time, and the spiral, for all its extra delta-v, the least propellant.
    summary = trade.summary()
    assert summary["least_delta_v"] == summary["fastest"] == "Hohmann"
    assert summary["least_propellant"].startswith("Spiral")
    assert trade["Hohmann"].propellant_kg == pytest.approx(714.4, abs=0.5)
    assert spiral.propellant_kg == pytest.approx(234.2, abs=0.5)
    assert summary["solved"] == 0 and summary["all_checks_passed"] is None
    assert summary["complete"] and summary["options"] == 5
    row = trade.rows()[0]
    assert {"name", "engine", "delta_v_ms", "flight_days", "propellant_kg"} <= set(row)
    with pytest.raises(KeyError):
        trade["Aerobraking"]


def test_the_solver_reproduces_hohmann_with_instant_burns() -> None:
    solution = solve_hohmann(RATIO, UNITS)
    assert solution.success
    closed = hohmann(1.0, RATIO, 1.0)
    # The cost is flat in the flight time near its optimum, and refinement
    # around a burn stops once a pass gains less than a ten-thousandth.
    assert solution.delta_v == pytest.approx(closed.delta_v, rel=1e-3)
    assert solution.delta_v >= closed.delta_v * (1.0 - 1e-9)
    burns = solution.burns()
    assert len(burns) == 2
    sizes = [float(np.linalg.norm(change)) for _, change in burns]
    assert sizes == pytest.approx(closed.burns, rel=2e-2)
    assert feasibility_report(solution).passed
    assert pontryagin_report(solution).passed
    assert solution.delta_v_ms == pytest.approx(3932.0, abs=4.0)


@pytest.mark.parametrize("plane_change_deg", [0.0, 28.5])
def test_flown_burns_end_on_the_second_orbit(plane_change_deg: float) -> None:
    turn = math.radians(plane_change_deg)
    for transfer in (
        hohmann(1.0, RATIO, 1.0, turn),
        bi_elliptic(1.0, RATIO, 2.0 * RATIO, 1.0, turn),
    ):
        flown = fly_burns(transfer, UNITS)
        assert flown.passed
        assert flown.radius_error_km < 1e-3 and flown.velocity_error_ms < 1e-5
        assert flown.t[-1] == pytest.approx(transfer.duration, rel=1e-12)
        # The plane turned by the angle asked for.
        start = np.cross(flown.x[0, :3], flown.x[0, 3:])
        end = np.cross(flown.x[-1, :3], flown.x[-1, 3:])
        angle = math.acos(start @ end / np.linalg.norm(start) / np.linalg.norm(end))
        assert angle == pytest.approx(turn, abs=1e-9)
    # A first burn that is off by a part in a thousand is caught.
    right = hohmann(1.0, RATIO, 1.0)
    wrong = replace(right, burns=(1.001 * right.burns[0], right.burns[1]))
    assert not fly_burns(wrong, UNITS).passed
    with pytest.raises(ValueError, match="no burns"):
        fly_burns(edelbaum(1.0, RATIO, 1.0, 1e-3), UNITS)


@pytest.mark.slow
@pytest.mark.parametrize("carry_mass", [False, pytest.param(True, marks=pytest.mark.slow)])
def test_the_solved_spiral_approaches_edelbaum_as_thrust_falls(carry_mass: bool) -> None:
    # Least time at fixed thrust over about 6 and 10 revolutions, in
    # equinoctial elements. The gap to Edelbaum's delta-v shrinks with thrust.
    # With a mass the thrust is constant and the acceleration grows, so the
    # same starting acceleration is a stronger push and a wider gap.
    exhaust = 1800.0 * 9.80665e-3 / UNITS.VU_kms if carry_mass else None
    gaps = []
    for thrust in (6e-3, 4e-3):
        solution = solve_spiral(RATIO, thrust, UNITS, exhaust_velocity=exhaust)
        assert solution.success
        assert feasibility_report(solution).passed
        spiral = edelbaum(1.0, RATIO, 1.0, thrust)
        gaps.append(solution.delta_v / spiral.delta_v - 1.0)
        # It ends on a circular orbit of the second radius.
        np.testing.assert_allclose(solution.end_state[:5], [RATIO, 0, 0, 0, 0], atol=1e-9)
        summary = solution.summary()
        assert summary["minimized"] == "Flight time"
        assert summary["revolutions"] == pytest.approx(
            (1.0 - RATIO**-2) / (4.0 * thrust) / (2.0 * math.pi), rel=0.1
        )
        if carry_mass:
            # Thrust is on throughout: the mass follows the rocket equation.
            assert solution.propellant_fraction == pytest.approx(
                1.0 - math.exp(-solution.delta_v / exhaust), rel=1e-6
            )
        else:
            # Full thrust all the way: delta-v is thrust times time.
            elapsed = solution.end_state[6]
            assert solution.delta_v == pytest.approx(thrust * elapsed, rel=1e-6)
    assert 0.0 < gaps[1] < gaps[0] < (0.25 if carry_mass else 0.15)
    # The gap is in proportion to the thrust: two thirds the thrust, two thirds the gap.
    assert gaps[1] / gaps[0] == pytest.approx(4.0 / 6.0, rel=0.25)


@pytest.mark.slow
def test_gate_low_earth_orbit_to_geostationary_as_one_trade() -> None:
    # The three families, each solved or flown with the shared dynamics, each
    # checked, side by side against time.
    seen: list[ProgressUpdate] = []
    trade = circular_transfer_trade(
        LEO,
        GEO,
        accelerations_ms2=(1e-4, 2.8e-2),
        mass_kg=1000.0,
        progress=seen.append,
    )
    assert trade.complete and len(seen) == 4
    two = trade["Hohmann"]
    assert two.agreement == pytest.approx(0.0, abs=1e-3)
    assert two.flyable and two.optimal
    three = trade["Bi-elliptic"]
    assert three.flyable and three.optimal is None and "Hohmann spends less" in three.note
    solved = trade["Spiral at 28 mm/s^2"]
    assert solved.flyable and solved.optimal
    # With the mass the thrust is constant, the push grows, and the gap to
    # Edelbaum's constant-acceleration figure is 10% at this thrust.
    assert 0.0 < solved.agreement < 0.12
    # Carrying the mass, its propellant is the rocket equation's for its delta-v.
    assert solved.solved_propellant_kg == pytest.approx(
        1000.0 * (1.0 - math.exp(-solved.solved_delta_v_ms / (1800.0 * 9.80665))), rel=1e-4
    )
    formula = trade["Spiral at 0.1 mm/s^2"]
    assert formula.solved_delta_v_ms is None and "too many to solve" in formula.note
    # One trade against time: more time buys less propellant, not less delta-v.
    assert two.flight_days < three.flight_days < solved.flight_days < formula.flight_days
    assert two.delta_v_ms < three.delta_v_ms < formula.delta_v_ms
    assert formula.propellant_kg < two.propellant_kg < three.propellant_kg
    summary = trade.summary()
    assert summary["solved"] == 2 and summary["all_checks_passed"] is True


def test_limits_and_other_bodies() -> None:
    cut = circular_transfer_trade(LEO, GEO, max_seconds=1e-3)
    assert not cut.complete
    assert "Not solved" in cut["Hohmann"].note and cut["Hohmann"].solved_delta_v_ms is None
    # About the Moon, from a 100 km orbit to a 10,000 km one.
    lunar = circular_transfer_trade(
        MOON.radius_km + 100.0, 10000.0, body=MOON, solve_options=False, far_radius_km=30000.0
    )
    assert lunar.body == "Moon" and "30,000 km" in lunar["Bi-elliptic"].name
    assert lunar["Hohmann"].delta_v_ms == pytest.approx(
        1e3 * hohmann(MOON.radius_km + 100.0, 10000.0, MOON.mu_km3s2).delta_v, rel=1e-9
    )
    with pytest.raises(ValueError, match="larger"):
        circular_transfer_trade(GEO, LEO)
    with pytest.raises(ValueError, match="far point"):
        circular_transfer_trade(LEO, GEO, far_radius_km=10000.0)
    with pytest.raises(ValueError, match="outward"):
        solve_spiral(0.5, 1e-3, UNITS)
