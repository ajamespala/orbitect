import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, System

from tolerances import ROUNDTRIP_RTOL, THESIS_5SIG_RTOL, THESIS_7SIG_RTOL, THESIS_TABLE31_RTOL

# Values near the float floor (about 2.2e-308) turn subnormal once scaled and lose
# relative precision. No physical quantity here is that small, so they are excluded.
finite = st.floats(
    min_value=-1e12,
    max_value=1e12,
    allow_nan=False,
    allow_infinity=False,
    allow_subnormal=False,
).filter(lambda v: v == 0.0 or abs(v) > 1e-290)

ROUND_TRIPS = [
    (units.length_to_nd, units.length_to_km),
    (units.time_to_nd, units.time_to_s),
    (units.days_to_nd, units.time_to_days),
    (units.velocity_to_nd, units.velocity_to_kms),
    (units.accel_to_nd, units.accel_to_kms2),
]


# --- System ---------------------------------------------------------------------


def test_earth_moon_matches_jpl_values() -> None:
    assert EARTH_MOON.mu == 1.215058560962404e-2
    assert EARTH_MOON.LU_km == 389703.264829278
    assert EARTH_MOON.TU_s == 382981.289129055


def test_derived_units() -> None:
    # Hand-computed from the JPL values: VU = LU/TU, AU = LU/TU^2.
    np.testing.assert_allclose(EARTH_MOON.VU_kms, 1.0175517078536906, rtol=ROUNDTRIP_RTOL)
    np.testing.assert_allclose(EARTH_MOON.AU_kms2, 2.656922770738289e-6, rtol=ROUNDTRIP_RTOL)
    np.testing.assert_allclose(
        EARTH_MOON.AU_kms2, EARTH_MOON.VU_kms / EARTH_MOON.TU_s, rtol=ROUNDTRIP_RTOL
    )


def test_primaries_are_one_length_unit_apart() -> None:
    assert EARTH_MOON.x_primary == -EARTH_MOON.mu
    np.testing.assert_allclose(
        EARTH_MOON.x_secondary - EARTH_MOON.x_primary, 1.0, rtol=ROUNDTRIP_RTOL
    )


def test_rotation_period_in_days() -> None:
    # One revolution of the rotating frame is 2*pi time units, about 27.85 days.
    # This is not the 27.32-day sidereal month: JPL fits LU and G(m1 + m2) instead.
    np.testing.assert_allclose(units.time_to_days(2 * math.pi), 27.8511852868099, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mu": 0.0},
        {"mu": -0.1},
        {"mu": 0.6},
        {"mu": math.nan},
        {"LU_km": 0.0},
        {"LU_km": -1.0},
        {"TU_s": math.inf},
    ],
)
def test_system_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    base = {"mu": 0.01, "LU_km": 1.0, "TU_s": 1.0}
    with pytest.raises(ValueError):
        System(name="bad", **(base | kwargs))


def test_system_is_immutable() -> None:
    with pytest.raises(AttributeError):
        EARTH_MOON.mu = 0.1  # type: ignore[misc]


# --- Scalar conversions ---------------------------------------------------------


@pytest.mark.parametrize(("to_nd", "to_dim"), ROUND_TRIPS)
@given(value=finite)
def test_scalar_round_trip(to_nd, to_dim, value: float) -> None:
    np.testing.assert_allclose(to_dim(to_nd(value)), value, rtol=ROUNDTRIP_RTOL, atol=0)


@pytest.mark.parametrize(("to_nd", "to_dim"), ROUND_TRIPS)
def test_scalar_in_float_out(to_nd, to_dim) -> None:
    assert type(to_nd(1.0)) is float
    assert type(to_dim(1)) is float


@pytest.mark.parametrize(("to_nd", "to_dim"), ROUND_TRIPS)
def test_array_shape_preserved(to_nd, to_dim) -> None:
    x = np.arange(12.0).reshape(3, 4)
    out = to_nd(x)
    assert isinstance(out, np.ndarray)
    assert out.shape == x.shape
    np.testing.assert_allclose(to_dim(out), x, rtol=ROUNDTRIP_RTOL)


def test_conversions_use_the_given_system() -> None:
    other = System(name="test", mu=0.1, LU_km=2.0, TU_s=4.0)
    assert units.length_to_nd(2.0, other) == 1.0
    assert units.time_to_nd(4.0, other) == 1.0
    assert units.velocity_to_nd(0.5, other) == 1.0
    assert units.accel_to_nd(0.125, other) == 1.0


# --- Thesis values (MOONSET Table 3.1 and Appendix A) --------------------------


def test_thesis_max_acceleration() -> None:
    # 1 N on 1,000 kg is 0.001 m/s^2 = 1e-6 km/s^2, quoted as 3.7637e-1 scaled.
    np.testing.assert_allclose(units.accel_to_nd(1e-6), 3.7637e-1, rtol=THESIS_5SIG_RTOL)


def test_thesis_keepout_and_final_radius() -> None:
    np.testing.assert_allclose(units.length_to_km(1.5938e-1), 6.2112e4, rtol=THESIS_5SIG_RTOL)
    np.testing.assert_allclose(units.length_to_nd(1.50e6), 3.8491, rtol=THESIS_5SIG_RTOL)


def test_appendix_a_halo_initial_state() -> None:
    # Appendix A gives the southern L2 halo state in km and km/s to 7 digits.
    x_km = [3.965212e5, 0.0, -6.967025e4, 0.0, -9.481664e-2, 0.0]
    x_nd = units.state_to_nd(x_km)
    np.testing.assert_allclose(units.state_to_dim(x_nd), x_km, rtol=THESIS_7SIG_RTOL)
    # Table 3.1's scaled state agrees with it only to about 4 digits, although it
    # prints 5. (Its km column is wrong for x0, vy0 and vz0; see the brief's errata.)
    np.testing.assert_allclose(x_nd[0], 1.0175, rtol=THESIS_TABLE31_RTOL)
    np.testing.assert_allclose(x_nd[2], -1.7880e-1, rtol=THESIS_TABLE31_RTOL)
    np.testing.assert_allclose(x_nd[4], -9.3200e-2, rtol=THESIS_TABLE31_RTOL)


# --- State conversions ----------------------------------------------------------


@given(x=arrays(np.float64, (5, 6), elements=finite))
def test_state_round_trip(x: np.ndarray) -> None:
    np.testing.assert_allclose(
        units.state_to_dim(units.state_to_nd(x)), x, rtol=ROUNDTRIP_RTOL, atol=0
    )


def test_state_scales_position_and_velocity_separately() -> None:
    x = units.state_to_nd([EARTH_MOON.LU_km, 0, 0, EARTH_MOON.VU_kms, 0, 0])
    np.testing.assert_allclose(x, [1, 0, 0, 1, 0, 0], rtol=ROUNDTRIP_RTOL)


def test_state_conversion_does_not_mutate_input() -> None:
    x = np.ones(6)
    units.state_to_nd(x)
    units.state_to_dim(x)
    np.testing.assert_array_equal(x, np.ones(6))


@pytest.mark.parametrize("shape", [(5,), (7,), (6, 5), ()])
def test_state_rejects_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        units.state_to_nd(np.zeros(shape))
