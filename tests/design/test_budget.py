"""The trade calculator: legs flown through the rocket equation in order."""

import math

import pytest

from orbitect.apps.budget import Leg, mission_budget, station_keeping_leg


def test_one_engine_gives_the_rocket_equation_of_the_summed_delta_v() -> None:
    legs = [Leg("Departure", 163.6), Leg("Disposal", 50.0)]
    budget = mission_budget(legs, mass_kg=1000.0, exhaust_velocity_ms=3000.0)
    summary = budget.summary()
    assert summary["delta_v_ms"] == pytest.approx(213.6)
    assert summary["propellant_kg"] == pytest.approx(1000.0 * (1.0 - math.exp(-213.6 / 3000.0)))
    rows = budget.rows()
    assert rows[1]["mass_before_kg"] == pytest.approx(rows[0]["mass_after_kg"])
    assert summary["check"] == "pass" and summary["propellant_on_board_kg"] is None


def test_with_two_engines_the_order_moves_each_share_not_the_total() -> None:
    # The mass ratios multiply, so the total is the same either way round;
    # each leg's share is not.
    chemical = Leg("Insertion", 300.0, 3000.0)
    electric = Leg("Transfer", 2000.0, 20000.0)
    first = mission_budget([chemical, electric])
    second = mission_budget([electric, chemical])
    total = first.summary()["propellant_kg"]
    assert total == pytest.approx(second.summary()["propellant_kg"], rel=1e-12)
    assert total == pytest.approx(1000.0 * (1.0 - math.exp(-300.0 / 3000.0 - 2000.0 / 20000.0)))
    assert first.rows()[0]["propellant_kg"] > second.rows()[1]["propellant_kg"]
    # With two engines it is not the rocket equation of the summed delta-v.
    assert total != pytest.approx(1000.0 * (1.0 - math.exp(-2300.0 / 3000.0)), rel=1e-3)
    # Each leg's own propellant is its rocket equation from the mass it starts with.
    for row in mission_budget([chemical, electric]).rows():
        expected = row["mass_before_kg"] * (
            1.0 - math.exp(-row["delta_v_ms"] / row["exhaust_velocity_ms"])
        )
        assert row["propellant_kg"] == pytest.approx(expected)


def test_a_margin_is_on_the_delta_v_and_a_tank_is_checked() -> None:
    # 110 m/s at 3,000 m/s on 1,000 kg: 36.0 kg.
    budget = mission_budget([Leg("Departure", 100.0, margin=0.1)], propellant_kg=40.0)
    (row,) = budget.rows()
    assert row["delta_v_ms"] == pytest.approx(110.0) and row["margin_fraction"] == 0.1
    assert budget.summary()["check"] == "pass"
    tight = mission_budget([Leg("Departure", 100.0, margin=0.1)], propellant_kg=35.0)
    assert tight.summary()["check"] == "fail" and tight.summary()["propellant_left_kg"] < 0.0


class _FakeMonteCarlo:
    def summary(self) -> dict:
        return {"trials": 20, "mean_per_year_ms": 1.0, "p95_per_year_ms": 1.4}


def test_station_keeping_comes_from_the_monte_carlo_times_the_years() -> None:
    leg = station_keeping_leg(_FakeMonteCarlo(), 5.0)
    assert leg.delta_v_ms == pytest.approx(7.0) and "p95" in leg.source
    assert station_keeping_leg(_FakeMonteCarlo(), 5.0, percentile="mean").delta_v_ms == 5.0
    with pytest.raises(ValueError, match="percentile"):
        station_keeping_leg(_FakeMonteCarlo(), 5.0, percentile="max")


def test_bad_legs_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one"):
        mission_budget([])
    with pytest.raises(ValueError, match="not negative"):
        Leg("Departure", -1.0)
    with pytest.raises(ValueError, match="positive"):
        Leg("Departure", 1.0, exhaust_velocity_ms=0.0)
    with pytest.raises(ValueError, match="propellant_kg"):
        mission_budget([Leg("Departure", 1.0)], propellant_kg=2000.0)
