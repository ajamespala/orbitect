"""Station-keeping by x-axis crossing control, flown as a Monte Carlo."""

import numpy as np
import pytest

from orbitect.apps.stationkeeping import crossing_sensitivity, station_keeping, target_burn
from orbitect.core.systems import EARTH_MOON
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
    return station_keeping(trials=3, revolutions=4)


def test_control_holds_the_orbit_that_is_lost_without_it(monte_carlo) -> None:  # type: ignore[no-untyped-def]
    summary = monte_carlo.summary()
    assert summary["check"] == "pass" and summary["held"] == 3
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
    assert len(rows) == 3 and all(row["revolutions"] == 4 for row in rows)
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
