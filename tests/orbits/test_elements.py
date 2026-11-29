import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from orbitect.orbits.elements import Elements, from_elements, to_elements

MU = 398600.4418
angle = st.floats(0.05, 2 * math.pi - 0.05)


def test_vallado_example_2_5() -> None:
    # Vallado, Fundamentals of Astrodynamics and Applications, example 2-5.
    el = to_elements([6524.834, 6862.875, 6448.296], [4.901327, 5.533756, -1.976341], 398600.4418)
    np.testing.assert_allclose(el.a, 36127.343, rtol=1e-6)
    np.testing.assert_allclose(el.e, 0.832853, rtol=1e-5)
    np.testing.assert_allclose(math.degrees(el.i), 87.870, atol=1e-3)
    np.testing.assert_allclose(math.degrees(el.raan), 227.898, atol=1e-3)
    np.testing.assert_allclose(math.degrees(el.argp), 53.38, atol=1e-2)
    np.testing.assert_allclose(math.degrees(el.nu), 92.335, atol=1e-3)


@given(
    a=st.floats(7000.0, 50000.0),
    e=st.floats(0.01, 0.9),
    i=st.floats(0.05, math.pi - 0.05),
    raan=angle,
    argp=angle,
    nu=angle,
)
def test_elliptic_round_trip(
    a: float, e: float, i: float, raan: float, argp: float, nu: float
) -> None:
    el = Elements(a, e, i, raan, argp, nu)
    back = to_elements(*from_elements(el, MU), MU)
    np.testing.assert_allclose(
        [back.a / a, back.e, back.i, back.raan, back.argp, back.nu],
        [1.0, e, i, raan, argp, nu],
        rtol=0,
        atol=1e-9,
    )


def test_hyperbolic_round_trip() -> None:
    el = Elements(a=-20000.0, e=1.5, i=0.4, raan=1.0, argp=2.0, nu=1.0)
    r, v = from_elements(el, MU)
    assert 0.5 * v @ v - MU / np.linalg.norm(r) > 0
    back = to_elements(r, v, MU)
    np.testing.assert_allclose(
        [back.a, back.e, back.i, back.raan, back.argp, back.nu],
        [el.a, el.e, el.i, el.raan, el.argp, el.nu],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "el",
    [
        Elements(a=8000.0, e=0.0, i=0.7, raan=1.0, argp=0.0, nu=2.5),  # circular inclined
        Elements(a=8000.0, e=0.2, i=0.0, raan=0.0, argp=1.3, nu=2.5),  # equatorial
        Elements(a=8000.0, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=4.0),  # circular equatorial
        Elements(a=8000.0, e=0.2, i=math.pi, raan=0.0, argp=1.3, nu=2.5),  # retrograde eq.
        Elements(a=8000.0, e=0.0, i=math.pi, raan=0.0, argp=0.0, nu=4.0),
    ],
)
def test_degenerate_orbits_follow_the_conventions(el: Elements) -> None:
    r, v = from_elements(el, MU)
    back = to_elements(r, v, MU)
    np.testing.assert_allclose(
        [back.a, back.e, back.i, back.raan, back.argp, back.nu],
        [el.a, el.e, el.i, el.raan, el.argp, el.nu],
        rtol=0,
        atol=1e-8,
    )
    # Whatever the angles are called, the state must round-trip.
    r2, v2 = from_elements(back, MU)
    np.testing.assert_allclose(r2, r, rtol=0, atol=1e-6)
    np.testing.assert_allclose(v2, v, rtol=0, atol=1e-9)


def test_circular_orbit_speed_and_geometry() -> None:
    r, v = from_elements(Elements(a=7000.0, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=0.0), MU)
    np.testing.assert_allclose(r, [7000.0, 0, 0], atol=1e-9)
    np.testing.assert_allclose(v, [0, math.sqrt(MU / 7000.0), 0], atol=1e-12)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="rectilinear"):
        to_elements([7000.0, 0, 0], [1.0, 0, 0], MU)
    with pytest.raises(ValueError, match="parabolic"):
        to_elements([7000.0, 0, 0], [0, math.sqrt(2 * MU / 7000.0), 0], MU)
    with pytest.raises(ValueError, match="ellipse or hyperbola"):
        from_elements(Elements(a=7000.0, e=1.5, i=0, raan=0, argp=0, nu=0), MU)
    with pytest.raises(ValueError, match="asymptote"):
        from_elements(Elements(a=-7000.0, e=1.5, i=0, raan=0, argp=0, nu=3.0), MU)
