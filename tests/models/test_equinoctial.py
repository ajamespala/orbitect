"""Two-body motion under thrust in modified equinoctial elements."""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from orbitect.models.equinoctial import (
    EquinoctialThrust,
    elements_to_equinoctial,
    equinoctial_to_elements,
)
from orbitect.optimize.symbolic import dynamics_function
from orbitect.orbits.elements import Elements, from_elements
from orbitect.propagate import propagate_control

ORBIT = Elements(a=1.3, e=0.2, i=0.4, raan=0.7, argp=1.1, nu=0.5)
THRUST = np.array([0.01, 0.02, -0.015])  # radial, transverse, normal
SPAN = 7.0


def held(count: int = 2) -> np.ndarray:
    return np.tile(THRUST, (count, 1))


def cartesian_flight() -> np.ndarray:
    """The same flight in positions and velocities, by an independent integration."""
    r0, v0 = from_elements(ORBIT, 1.0)

    def rate(t: float, y: np.ndarray) -> np.ndarray:
        r, v = y[:3], y[3:]
        radial = r / np.linalg.norm(r)
        normal = np.cross(r, v) / np.linalg.norm(np.cross(r, v))
        across = np.cross(normal, radial)
        push = THRUST[0] * radial + THRUST[1] * across + THRUST[2] * normal
        return np.concatenate([v, -r / np.linalg.norm(r) ** 3 + push])

    flown = solve_ivp(rate, (0.0, SPAN), [*r0, *v0], rtol=1e-12, atol=1e-13, method="DOP853")
    return np.asarray(flown.y[:, -1])


def test_elements_convert_both_ways_and_to_positions() -> None:
    elements = equinoctial_to_elements(elements_to_equinoctial(ORBIT))
    for name in ("a", "e", "i", "raan", "argp", "nu"):
        assert getattr(elements, name) == pytest.approx(getattr(ORBIT, name), abs=1e-13)
    r, v = from_elements(ORBIT, 1.0)
    for independent in ("time", "angle"):
        model = EquinoctialThrust(1.0, independent)
        begin, x0 = model.start(ORBIT, t0=2.0)
        np.testing.assert_allclose(model.cartesian(begin, x0), [*r, *v], atol=1e-14)
        assert model.radius(x0) == pytest.approx(np.linalg.norm(r), rel=1e-14)
        # The independent variable starts at the time, or at the true longitude.
        assert begin == (2.0 if independent == "time" else pytest.approx(x0[5]))
        assert x0[6] == 2.0 and x0[7] == 0.0
    # A circular orbit in the reference plane has no node or periapsis to speak of.
    flat = equinoctial_to_elements([2.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert (flat.a, flat.e, flat.i, flat.raan, flat.argp) == (2.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="180"):
        elements_to_equinoctial(Elements(1.0, 0.0, math.pi, 0.0, 0.0, 0.0))


def test_flight_matches_an_independent_integration_in_positions() -> None:
    model = EquinoctialThrust(1.0, "time")
    _, x0 = model.start(ORBIT)
    _, x = propagate_control(model, x0, np.array([0.0, SPAN]), held())
    np.testing.assert_allclose(model.cartesian(SPAN, x[-1]), cartesian_flight(), atol=1e-10)
    # The clock and the delta-v counter keep time and thrust.
    assert x[-1, 6] == pytest.approx(SPAN, abs=1e-12)
    assert x[-1, 7] == pytest.approx(np.linalg.norm(THRUST) * SPAN, rel=1e-12)


def test_the_angle_domain_is_the_same_flight_on_another_clock() -> None:
    by_time = EquinoctialThrust(1.0, "time")
    by_angle = EquinoctialThrust(1.0, "angle")
    _, x0 = by_time.start(ORBIT)
    begin, _ = by_angle.start(ORBIT)
    _, reference = propagate_control(by_time, x0, np.array([0.0, SPAN]), held())

    def flown(end: float) -> np.ndarray:
        return propagate_control(by_angle, x0, np.array([begin, end]), held())[1][-1]

    # Fly in angle until the time state reads the same time.
    end = brentq(lambda angle: flown(angle)[6] - SPAN, begin + 1.0, begin + 20.0, xtol=1e-13)
    np.testing.assert_allclose(flown(end), reference[-1], atol=1e-11)
    # With thrust along the normal the true longitude and the clock angle part ways.
    assert abs((reference[-1, 5] - x0[5]) - (end - begin)) > 1e-3
    assert by_angle.independent_unit == ("revolution", 2.0 * math.pi)
    assert by_time.independent_unit is None


def test_mass_follows_the_rocket_equation() -> None:
    model = EquinoctialThrust(1.0, "angle", exhaust_velocity=2.0)
    begin, x0 = model.start(ORBIT)
    assert model.state_dim == 9 and model.mass_index == 8 and x0[8] == 1.0
    # Under a thrust this strong the orbit opens up within two turns, so stop short.
    _, x = propagate_control(model, x0, np.array([begin, begin + 5.0]), held())
    assert x[-1, 8] == pytest.approx(math.exp(-x[-1, 7] / 2.0), rel=1e-12)
    # A lighter vehicle gains more from the same thrust.
    plain = EquinoctialThrust(1.0, "angle")
    _, light = propagate_control(plain, x0[:8], np.array([begin, begin + 5.0]), held())
    assert x[-1, 7] > light[-1, 7]


@pytest.mark.parametrize("independent", ["time", "angle"])
@pytest.mark.parametrize("exhaust", [None, 2.0])
def test_jacobians_match_finite_differences(independent: str, exhaust: float | None) -> None:
    model = EquinoctialThrust(1.0, independent, exhaust)
    _, x = model.start(ORBIT)
    n = model.state_dim
    A, B = model.jacobians(0.3, x, THRUST)
    h = 1e-6

    def slope(index: int, of_state: bool) -> np.ndarray:
        step = h * np.eye(n if of_state else 3)[index]
        if of_state:
            return (model.rhs(0.3, x + step, THRUST) - model.rhs(0.3, x - step, THRUST)) / (2 * h)
        return (model.rhs(0.3, x, THRUST + step) - model.rhs(0.3, x, THRUST - step)) / (2 * h)

    np.testing.assert_allclose(A, np.column_stack([slope(i, True) for i in range(n)]), atol=1e-8)
    np.testing.assert_allclose(B, np.column_stack([slope(i, False) for i in range(3)]), atol=1e-8)
    # Linear in the thrust and in its magnitude, with either clock.
    B0, e = model.effort_jacobians(0.3, x)
    rebuilt = model.rhs(0.3, x, np.zeros(3), 0.0) + B0 @ THRUST + e * model.spent(THRUST)
    np.testing.assert_allclose(rebuilt, model.rhs(0.3, x, THRUST), atol=1e-14)
    # The optimizer's symbolic form is the same function.
    symbolic = np.array(dynamics_function(model)(0.3, x, THRUST, model.spent(THRUST))).ravel()
    np.testing.assert_allclose(symbolic, model.rhs(0.3, x, THRUST), rtol=1e-14)


def test_an_unpowered_orbit_keeps_its_elements() -> None:
    model = EquinoctialThrust(1.0, "angle")
    begin, x0 = model.start(ORBIT)
    _, x = propagate_control(
        model, x0, np.array([begin, begin + 20.0 * math.pi]), np.zeros((2, 3))
    )
    np.testing.assert_allclose(x[-1, :5], x0[:5], atol=1e-12)
    # Ten revolutions take ten periods.
    assert x[-1, 6] == pytest.approx(10.0 * 2.0 * math.pi * ORBIT.a**1.5, rel=1e-11)
    assert x[-1, 5] - x0[5] == pytest.approx(20.0 * math.pi, abs=1e-11)


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="mu"):
        EquinoctialThrust(-1.0)
    with pytest.raises(ValueError, match="independent"):
        EquinoctialThrust(1.0, "longitude")
    with pytest.raises(ValueError, match="exhaust_velocity"):
        EquinoctialThrust(1.0, "time", 0.0)
