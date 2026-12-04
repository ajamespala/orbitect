"""The departure and disposal planner: the Sun-Earth gateway, long coasts and the trade."""

import dataclasses
import math

import numpy as np
import pytest

from orbitect.apps.disposal import (
    DEFAULT_SUN_PHASES_DEG,
    judge_disposal,
    sun_earth_gateway,
    sun_earth_jacobi,
)
from orbitect.core import units
from orbitect.models.bcr4bp import BCR4BP
from orbitect.propagate import propagate

REAL = BCR4BP.from_system(sun_phase_deg=30.0)


def test_the_gateway_values_are_the_sun_earth_problems() -> None:
    gateway = sun_earth_gateway(REAL)
    # The Sun-Earth(+Moon) problem, mu = 3.04e-6: the classic values.
    assert gateway.mu == pytest.approx(3.0404e-6, rel=1e-4)
    assert gateway.jacobi_l1 == pytest.approx(3.000898, abs=2e-6)
    assert gateway.jacobi_l2 == pytest.approx(3.000894, abs=2e-6)
    assert gateway.jacobi_l1 > gateway.jacobi_l2
    # About 1.5 million km from the barycenter.
    assert units.length_to_km(gateway.distance_l1) == pytest.approx(1.497e6, rel=2e-3)


def test_with_no_moon_the_sun_earth_jacobi_constant_is_kept_exactly() -> None:
    # With the Moon's mass gone, the bicircular model about the barycenter is
    # the Sun-Earth restricted problem, whose Jacobi constant is a first integral.
    no_moon = dataclasses.replace(REAL, mu=1e-12)
    x0 = np.array([3.0, 0.5, 0.1, 0.05, -0.3, 0.01])
    flight = propagate(no_moon, x0, (0.0, 60.0), t_eval=np.linspace(0.0, 60.0, 7), rtol=1e-12)
    values = sun_earth_jacobi(no_moon, flight.t, flight.x)
    assert np.ptp(values) < 1e-10
    # With the Moon it is nearly kept out here, a million km away.
    flight = propagate(REAL, x0, (0.0, 60.0), t_eval=np.linspace(0.0, 60.0, 7), rtol=1e-12)
    assert np.ptp(sun_earth_jacobi(REAL, flight.t, flight.x)) < 1e-5


def test_the_sun_earth_jacobi_constant_matches_its_definition_in_the_sun_frame() -> None:
    # At the Sun-Earth L1 point, standing still in the Sun-Earth frame, the
    # value is the gateway's, whatever the Sun's angle.
    gateway = sun_earth_gateway(REAL)
    for t in (0.0, 1.7, 5.0):
        sun = REAL.sun_position(t)
        toward_sun = np.asarray(sun) / np.linalg.norm(sun)
        spin = 1.0 - (1.0 + REAL.sun_rate)
        for side, distance, expected in (
            (1.0, gateway.distance_l1, gateway.jacobi_l1),
            (-1.0, gateway.distance_l2, gateway.jacobi_l2),
        ):
            r = side * distance * toward_sun
            # Still in the Sun frame: in the Earth-Moon frame it turns backward.
            v = -spin * np.array([-r[1], r[0], 0.0])
            value = sun_earth_jacobi(REAL, t, np.concatenate([r, v]))
            assert value == pytest.approx(expected, abs=1e-9)


def test_a_state_far_out_and_fast_is_closed_off_and_stays_away() -> None:
    # 2 million km out, moving away: above the gateway and gone.
    r = np.array([5.2, 0.0, 0.0])
    v = np.array([0.4, 0.0, 0.0])
    verdict = judge_disposal(0.0, np.concatenate([r, v]), REAL, days=365.25)
    summary = verdict.summary()
    assert summary["check"] == "pass" and summary["came_back"] == 0
    (row,) = verdict.rows()
    assert row["sun_phase_deg"] == pytest.approx(30.0)
    assert row["coast"] == "stayed away"
    assert {"sun_earth_jacobi", "gateway_margin", "gateway", "closest_km"} <= set(row)


def test_a_state_near_the_earth_is_not_closed_off_however_high_its_value() -> None:
    # A low orbit has a very high Sun-Earth value but sits inside the Earth's region.
    r = np.array([0.05, 0.0, 0.0])
    v = np.array([0.0, 3.0, 0.0])
    verdict = judge_disposal(0.0, np.concatenate([r, v]), coast=False)
    assert all(check.sun_earth_jacobi > verdict.gateway.jacobi_l1 for check in verdict.checks)
    assert not verdict.closed
    assert all(row["gateway"] == "open" for row in verdict.rows())
    assert verdict.summary()["check"] == "fail"  # nothing was flown


def test_without_a_model_the_real_sun_is_put_at_eight_angles() -> None:
    state = np.array([5.2, 0.0, 0.0, 0.4, 0.0, 0.0])
    verdict = judge_disposal(2.0, state, coast=False)
    angles = [row["sun_phase_deg"] for row in verdict.rows()]
    assert angles == pytest.approx(list(DEFAULT_SUN_PHASES_DEG))
    assert len(angles) == 8
    # The Earth-Moon seal is reported beside it, as a check.
    summary = verdict.summary()
    assert summary["earth_moon_l2"] == pytest.approx(3.172, abs=1e-3)
    assert isinstance(summary["earth_moon_sealed"], bool)


def test_the_time_limit_reaches_into_the_coasts_and_progress_is_told() -> None:
    state = np.array([5.2, 0.0, 0.0, 0.4, 0.0, 0.0])
    told = []
    judge_disposal(0.0, state, days=365.25, progress=told.append)
    assert [update.done for update in told] == list(range(1, 9))
    short = judge_disposal(0.0, state, days=3652.5, max_seconds=1e-3)
    assert not short.complete and short.summary()["check"] == "fail"


def test_bad_settings_are_refused() -> None:
    no_sun = dataclasses.replace(REAL, sun_mass=0.0)
    state = np.array([5.2, 0.0, 0.0, 0.4, 0.0, 0.0])
    with pytest.raises(ValueError, match="Sun"):
        sun_earth_jacobi(no_sun, 0.0, state)
    with pytest.raises(ValueError, match="Sun"):
        judge_disposal(0.0, state, no_sun)
    with pytest.raises(ValueError, match="at least one"):
        judge_disposal(0.0, state, sun_phases_deg=[])
    assert math.isfinite(float(sun_earth_jacobi(REAL, 0.0, state)))


def test_a_coasting_exit_cannot_shut_the_gateway_at_one_and_a_half_million_km() -> None:
    # Brought to rest in the Sun-Earth frame, which gives the most a point can
    # have, a vehicle 1.5 million km out is at or below the gateway in every
    # direction: leaving through a neck needs a value below it, and stopping
    # there cannot lift it above. Farther out along the Sun line it can.
    gateway = sun_earth_gateway(REAL)
    sun = np.asarray(REAL.sun_position(0.0))
    along = sun / np.linalg.norm(sun)
    across = np.array([-along[1], along[0], 0.0])
    spin = -REAL.sun_rate

    def at_rest(km: float, degrees: float) -> float:
        angle = math.radians(degrees)
        r = float(units.length_to_nd(km)) * (math.cos(angle) * along + math.sin(angle) * across)
        v = -spin * np.array([-r[1], r[0], 0.0])
        return float(sun_earth_jacobi(REAL, 0.0, np.concatenate([r, v])))

    for degrees in (0.0, 45.0, 90.0, 135.0, 180.0):
        assert at_rest(1.5e6, degrees) < gateway.jacobi_l1 + 1e-6
    assert at_rest(5.0e6, 0.0) > gateway.jacobi_l1 + 1e-3
    assert at_rest(5.0e6, 90.0) < gateway.jacobi_l1


@pytest.mark.slow
def test_the_planner_on_the_reference_halo_with_the_keepout_sphere() -> None:
    from orbitect.apps.disposal import plan_departure

    trade = plan_departure(coast_days=3652.5)
    rows = {row["name"]: row for row in trade.rows()}
    instant = rows["Chemical, instant burns"]
    low = rows["Low thrust, 2 mm/s^2"]
    # Direct and high thrust: the escape page's 163.6 m/s; long and low thrust,
    # with the vehicle's mass: 192.8 m/s.
    assert instant["found"] and instant["delta_v_ms"] == pytest.approx(163.6, abs=0.5)
    assert low["found"] and low["delta_v_ms"] == pytest.approx(192.8, abs=1.0)
    assert instant["propellant_kg"] == pytest.approx(
        1000.0 * (1.0 - math.exp(-instant["delta_v_ms"] / 3000.0))
    )
    # Both stay away for ten years at all eight Sun angles, with the
    # Sun-Earth gateway open behind them.
    for row in (instant, low):
        assert row["check"] == "pass" and row["came_back"] == 0 and row["sun_angles"] == 8
        assert row["gateway_closed"] is False and row["lowest_gateway_margin"] < 0.0
    # With the sphere there is no low-energy way out of this halo.
    assert not rows["Low-energy baseline"]["found"]
    assert trade.summary()["cheapest"] == "Chemical, instant burns"
