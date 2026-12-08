"""Station-keeping by x-axis crossing control, flown as a Monte Carlo."""

import numpy as np
import pytest

from orbitect.apps.stationkeeping import (
    carry_reference,
    crossing_sensitivity,
    station_keeping,
    target_burn,
)
from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit

NRHO = load_orbit("nrho_9_2_l2_southern")
MODEL = CR3BP(EARTH_MOON.mu)


def test_the_crossing_gradient_matches_finite_differences() -> None:
    x = np.array(NRHO.x0, dtype=float)
    x[3:] += [1e-6, 2e-6, -1e-6]
    span = 7.5 * NRHO.period
    value, gradient = crossing_sensitivity(MODEL, 0.0, x, 13, span)
    step = 1e-8
    differences = []
    for k in range(3):
        up, down = x.copy(), x.copy()
        up[3 + k] += step
        down[3 + k] -= step
        high = crossing_sensitivity(MODEL, 0.0, up, 13, span)
        low = crossing_sensitivity(MODEL, 0.0, down, 13, span)
        assert high is not None and low is not None
        differences.append((high[0] - low[0]) / (2.0 * step))
    assert gradient == pytest.approx(np.array(differences), rel=1e-5)
    assert abs(value) > 1e-4  # the push shows downstream


def test_the_targeted_burn_puts_the_crossing_back_on_the_plane() -> None:
    x = np.array(NRHO.x0, dtype=float)
    x[3:] += [1e-6, 2e-6, -1e-6]
    span = 7.5 * NRHO.period
    burn = target_burn(MODEL, 0.0, x, 13, span)
    assert burn is not None
    fixed = x.copy()
    fixed[3:] += burn
    found = crossing_sensitivity(MODEL, 0.0, fixed, 13, span)
    assert found is not None and abs(found[0]) < 1e-10
    # The smallest such burn: about the size of the push it undoes, or less.
    assert np.linalg.norm(burn) < 3e-6


@pytest.fixture(scope="module")
def monte_carlo():  # type: ignore[no-untyped-def]
    return station_keeping(trials=2, revolutions=3)


def test_control_holds_the_orbit_that_is_lost_without_it(monte_carlo) -> None:  # type: ignore[no-untyped-def]
    summary = monte_carlo.summary()
    assert summary["check"] == "pass" and summary["held"] == 2
    # With 1 km and 1 cm/s navigation errors: centimetres per second each turn,
    # about a metre per second a year.
    assert 0.005 < summary["mean_per_revolution_ms"] < 0.05
    assert 0.3 < summary["mean_per_year_ms"] < 3.0
    assert summary["p95_per_revolution_ms"] >= summary["mean_per_revolution_ms"] * 0.9
    # Without control the same first error loses the orbit within weeks.
    assert all(revs < 24 for revs in monte_carlo.uncontrolled_revolutions)
    assert summary["period_days"] == pytest.approx(6.56, abs=0.01)


def test_rows_carry_units_and_propellant(monte_carlo) -> None:  # type: ignore[no-untyped-def]
    rows = monte_carlo.rows()
    assert len(rows) == 2 and all(row["revolutions"] == 3 for row in rows)
    for row in rows:
        assert row["propellant_kg"] == pytest.approx(
            1000.0 * (1.0 - np.exp(-row["delta_v_ms"] / 3000.0))
        )
        assert row["largest_burn_ms"] <= row["delta_v_ms"]
    # Without a vehicle, delta-v alone.
    bare = station_keeping(trials=1, revolutions=1, mass_kg=None)
    assert "propellant_kg" not in bare.rows()[0]
    assert "mean_propellant_per_year_kg" not in bare.summary()


@pytest.mark.slow
def test_a_better_navigation_costs_less() -> None:
    rough = station_keeping(trials=2, revolutions=4, seed=3)
    fine = station_keeping(
        trials=2, revolutions=4, seed=3, nav_position_km=0.1, nav_velocity_ms=0.001
    )
    assert fine.summary()["mean_per_revolution_ms"] < rough.summary()["mean_per_revolution_ms"]


def test_the_same_seed_gives_the_same_run_and_progress_is_told() -> None:
    told = []
    first = station_keeping(trials=2, revolutions=1, seed=7, progress=told.append)
    second = station_keeping(trials=2, revolutions=1, seed=7)
    assert first.rows() == second.rows()
    assert [update.done for update in told] == [1, 2]
    short = station_keeping(trials=5, revolutions=2, max_seconds=1e-3)
    assert not short.complete and short.summary()["check"] == "fail"


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="positive"):
        station_keeping(trials=0)
    with pytest.raises(ValueError, match="x-z plane"):
        station_keeping(orbit="long_period_l4")


# --- With the Sun: the orbit carried into the model first ------------------------------


def test_a_burn_can_aim_at_a_value_other_than_zero() -> None:
    x = np.array(NRHO.x0, dtype=float)
    span = 7.5 * NRHO.period
    wanted = 2e-5
    burn = target_burn(MODEL, 0.0, x, 13, span, target=wanted)
    assert burn is not None and np.linalg.norm(burn) > 0.0
    fixed = x.copy()
    fixed[3:] += burn
    reached = crossing_sensitivity(MODEL, 0.0, fixed, 13, span)
    assert reached is not None
    assert reached[0] == pytest.approx(wanted, abs=1e-10)


def test_with_no_sun_the_carried_orbit_is_the_orbit_and_the_run_is_the_same() -> None:
    # The bicircular model with the Sun's mass at zero is the CR3BP: the
    # carried orbit must be the shipped one, and the Monte Carlo the same run.
    no_sun = BCR4BP.from_system(sun_phase_deg=30.0, sun_scale=0.0)
    carried = carry_reference("nrho_9_2_l2_southern", no_sun, 16)
    about = carried.summary()
    assert about["converged"] and about["revolutions"] == 16
    assert about["moved_km"] < 1e-3 and about["largest_vx_ms"] < 1e-6
    assert about["far_crossing_spread_km"] < 1e-3
    assert carried.times[0] == pytest.approx(NRHO.period, rel=1e-9) or carried.times[0] < 1e-9
    np.testing.assert_allclose(carried.states[0], NRHO.x0, atol=1e-9)
    assert np.diff(carried.times) == pytest.approx(0.5 * NRHO.period, rel=1e-6)
    plain = station_keeping("nrho_9_2_l2_southern", trials=2, revolutions=2, seed=3)
    same = station_keeping(
        "nrho_9_2_l2_southern", trials=2, revolutions=2, seed=3, model=no_sun, reference=carried
    )
    assert same.summary()["check"] == "pass" and same.summary()["reference_converged"]
    assert same.uncontrolled_revolutions == plain.uncontrolled_revolutions
    for ours, theirs in zip(same.rows(), plain.rows(), strict=True):
        assert ours["delta_v_ms"] == pytest.approx(theirs["delta_v_ms"], rel=1e-3)


def test_an_orbit_that_was_not_carried_is_not_flown() -> None:
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    cut = carry_reference("nrho_9_2_l2_southern", sun, 4, max_seconds=1e-6)
    assert not cut.converged
    run = station_keeping(
        "nrho_9_2_l2_southern", trials=2, revolutions=1, model=sun, reference=cut
    )
    summary = run.summary()
    assert summary["check"] == "fail" and summary["trials"] == 0
    assert summary["reference_converged"] is False
    # Carried for too few revolutions is refused the same way.
    short = carry_reference("nrho_9_2_l2_southern", BCR4BP.from_system(sun_scale=0.0), 3)
    few = station_keeping(
        "nrho_9_2_l2_southern", trials=1, revolutions=2, model=sun, reference=short
    )
    assert few.summary()["check"] == "fail" and not few.trials
    with pytest.raises(ValueError, match="at least 1"):
        carry_reference("nrho_9_2_l2_southern", sun, 0)


@pytest.mark.slow
def test_station_keeping_with_the_sun_holds_the_carried_orbit() -> None:
    # The 9:2 orbit carried into the bicircular model, then kept. The Sun
    # moves the orbit by a few thousand km and gives it a metre per second
    # along x at its far crossings; the control aims at those values and
    # holds every trial for about the CR3BP's cost.
    sun = BCR4BP.from_system(sun_phase_deg=30.0)
    carried = carry_reference("nrho_9_2_l2_southern", sun, 24)
    about = carried.summary()
    assert about["converged"]
    assert 2000.0 < about["moved_km"] < 6000.0
    assert 0.3 < about["largest_vx_ms"] < 5.0
    run = station_keeping(
        "nrho_9_2_l2_southern", trials=4, revolutions=4, model=sun, reference=carried
    )
    summary = run.summary()
    assert summary["check"] == "pass" and summary["held"] == 4
    assert 0.010 < summary["mean_per_revolution_ms"] < 0.040
    assert summary["reference_moved_km"] == pytest.approx(about["moved_km"])
    # Without burns the same first errors lose the orbit within two dozen revolutions.
    assert max(run.uncontrolled_revolutions) < 16
