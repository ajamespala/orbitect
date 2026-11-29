import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON, Body
from orbitect.core.systems import EARTH_MOON

from tolerances import ROUNDTRIP_RTOL


def test_earth_constants() -> None:
    assert EARTH.mu_km3s2 == 398600.4418
    assert EARTH.radius_km == 6378.137
    assert EARTH.j2 == 1.08262668e-3


def test_moon_constants_agree_with_the_earth_moon_system() -> None:
    assert MOON.radius_km == 1737.4
    assert MOON.mu_km3s2 == 4902.800118
    # The Moon's share of the total mass is the three-body mass ratio. The two
    # sets of constants come from different sources and agree to seven figures.
    ratio = MOON.mu_km3s2 / (EARTH.mu_km3s2 + MOON.mu_km3s2)
    assert ratio == pytest.approx(EARTH_MOON.mu, rel=1e-6)


def test_canonical_units_make_mu_one() -> None:
    # GM in canonical units = GM * TU^2 / LU^3.
    np.testing.assert_allclose(
        EARTH.mu_km3s2 * EARTH.TU_s**2 / EARTH.LU_km**3, 1.0, rtol=ROUNDTRIP_RTOL
    )
    # The time unit is the period of a surface-skimming circular orbit over 2*pi:
    # about 806.8 s, and the velocity unit is that orbit's speed, about 7.905 km/s.
    np.testing.assert_allclose(EARTH.TU_s, 806.81, rtol=1e-5)
    np.testing.assert_allclose(EARTH.VU_kms, 7.9054, rtol=1e-5)
    np.testing.assert_allclose(EARTH.AU_kms2, 9.7983e-3, rtol=1e-4)


def test_units_functions_accept_a_body() -> None:
    assert units.length_to_nd(EARTH.radius_km, EARTH) == 1.0
    np.testing.assert_allclose(units.velocity_to_kms(1.0, EARTH), EARTH.VU_kms)
    x = units.state_to_nd([EARTH.radius_km, 0, 0, 0, EARTH.VU_kms, 0], EARTH)
    np.testing.assert_allclose(x, [1, 0, 0, 0, 1, 0], rtol=ROUNDTRIP_RTOL)


@pytest.mark.parametrize(
    "kwargs", [{"mu_km3s2": 0.0}, {"radius_km": -1.0}, {"mu_km3s2": math.nan}]
)
def test_body_rejects_bad_values(kwargs: dict[str, float]) -> None:
    base = {"mu_km3s2": 1.0, "radius_km": 1.0, "j2": 0.0}
    with pytest.raises(ValueError):
        Body(name="bad", **(base | kwargs))
