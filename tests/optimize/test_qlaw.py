"""The Q-law: a feedback law that flies a low-thrust transfer for a starting guess."""

import math

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.models.equinoctial import EquinoctialThrust
from orbitect.optimize.qlaw import qlaw
from orbitect.orbits.maneuvers import edelbaum
from orbitect.propagate import propagate_control

RATIO = 42164.0 / 6578.137  # geostationary radius over a 200 km orbit's
THRUST = 3e-3  # of gravity at the first orbit


@pytest.fixture(scope="module")
def climb() -> object:
    model = EquinoctialThrust(1.0, "time")
    _, x0 = model.start([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    seen: list[ProgressUpdate] = []
    flight = qlaw(
        model, x0, thrust=THRUST, semi_major_axis=RATIO, eccentricity=0.0, progress=seen.append
    )
    return flight, seen


def test_the_law_reaches_the_target_orbit(climb: tuple) -> None:
    flight, seen = climb
    # The flight stops where the miss crosses the tolerance, to the accuracy
    # the integrator finds that moment.
    assert flight.converged and flight.miss <= 1.01e-3 and seen
    summary = flight.summary()
    assert summary["semi_major_axis"] == pytest.approx(RATIO, rel=1e-3)
    assert summary["eccentricity"] < 1.01e-3
    # Thrusting nearly all the way, it spends about what Edelbaum's spiral
    # does: within 5% here, and never less than Hohmann's two burns.
    spiral = edelbaum(1.0, RATIO, 1.0, THRUST)
    assert flight.delta_v == pytest.approx(spiral.delta_v, rel=5e-2)
    assert flight.duration >= flight.delta_v / THRUST
    assert 10.0 < flight.revolutions < 25.0
    assert np.all(np.linalg.norm(flight.u, axis=1) <= THRUST * (1.0 + 1e-12))


def test_the_flight_is_the_models_own(climb: tuple) -> None:
    # Flying the stored thrust through the propagator follows the stored states
    # for the first revolutions; thrust between samples is interpolated, so the
    # match is to the sampling, not to rounding.
    flight, _ = climb
    part = flight.t <= 3.0 * 2.0 * math.pi
    _, x = propagate_control(flight.model, flight.x[0], flight.t[part], flight.u[part])
    np.testing.assert_allclose(x[-1, :5], flight.x[part][-1, :5], atol=2e-4)


def test_it_seeds_either_clock(climb: tuple) -> None:
    flight, _ = climb
    by_time, by_angle = flight.guess("time"), flight.guess()
    np.testing.assert_array_equal(by_time.x, by_angle.x)
    assert by_time.t[-1] == pytest.approx(flight.duration)
    # In the plane the clock angle is the true longitude.
    np.testing.assert_allclose(by_angle.t, flight.x[:, 5], atol=5e-3)
    assert np.all(np.diff(by_angle.t) > 0.0)
    with pytest.raises(ValueError, match="independent"):
        flight.guess("longitude")


def test_a_plane_change_and_a_vehicle_with_mass() -> None:
    lean = math.tan(0.5 * math.radians(28.5))
    model = EquinoctialThrust(1.0, "time", exhaust_velocity=2.0)
    _, x0 = model.start([1.0, 0.0, 0.0, lean, 0.0, 0.0])
    flight = qlaw(
        model, x0, thrust=THRUST, semi_major_axis=RATIO, eccentricity=0.0, inclination=0.0
    )
    assert flight.converged
    summary = flight.summary(velocity_ms=7784.3, time_days=0.0098)
    assert summary["inclination_deg"] < 0.1
    # Dearer than the flight in the plane, and within a fifth of Edelbaum's
    # figure with the plane change, which it does not try to match.
    turned = edelbaum(1.0, RATIO, 1.0, THRUST, math.radians(28.5))
    assert turned.delta_v < flight.delta_v < 1.2 * turned.delta_v
    assert summary["propellant_fraction"] == pytest.approx(
        1.0 - math.exp(-flight.delta_v / 2.0), rel=1e-9
    )
    assert summary["delta_v_ms"] == pytest.approx(7784.3 * flight.delta_v)


def test_limits_and_bad_inputs() -> None:
    model = EquinoctialThrust(1.0, "time")
    _, x0 = model.start([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    short = qlaw(model, x0, thrust=THRUST, semi_major_axis=RATIO, max_time=20.0)
    assert not short.converged and short.duration == pytest.approx(20.0)
    assert 1.0 < short.summary()["semi_major_axis"] < RATIO
    hurried = qlaw(model, x0, thrust=THRUST, semi_major_axis=RATIO, max_seconds=1e-4)
    assert not hurried.converged
    # Already there: nothing to fly.
    there = qlaw(model, x0, thrust=THRUST, semi_major_axis=1.0)
    assert there.converged and there.t.size == 1 and there.delta_v == 0.0
    with pytest.raises(ValueError, match="at least one"):
        qlaw(model, x0, thrust=THRUST)
    with pytest.raises(ValueError, match="thrust"):
        qlaw(model, x0, thrust=0.0, semi_major_axis=2.0)
    with pytest.raises(ValueError, match="time as the independent"):
        qlaw(EquinoctialThrust(1.0, "angle"), x0, thrust=THRUST, semi_major_axis=2.0)
