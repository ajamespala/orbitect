import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from orbitect.models.two_body import TwoBody
from orbitect.orbits.elements import Elements, from_elements
from orbitect.orbits.kepler import (
    KeplerError,
    kepler_propagate,
    lambert,
    stumpff_c,
    stumpff_s,
)
from orbitect.propagate import propagate

MU = 398600.4418


# --- Stumpff functions ----------------------------------------------------------


def test_stumpff_known_values_and_continuity() -> None:
    assert stumpff_c(0.0) == 0.5
    assert stumpff_s(0.0) == 1 / 6
    np.testing.assert_allclose(stumpff_c(math.pi**2), 2 / math.pi**2, rtol=1e-15)
    np.testing.assert_allclose(stumpff_s(math.pi**2), 1 / math.pi**2, rtol=1e-15)
    np.testing.assert_allclose(stumpff_c(-4.0), (math.cosh(2) - 1) / 4, rtol=1e-15)
    # The series and closed forms meet at the switch points.
    for z in (1e-6, -1e-6):
        for f in (stumpff_c, stumpff_s):
            np.testing.assert_allclose(f(z * 0.999), f(z * 1.001), rtol=1e-8)


# --- Kepler propagation ---------------------------------------------------------


def test_kepler_vallado_example_2_4() -> None:
    # Vallado, example 2-4: 40 minutes of flight.
    r, v = kepler_propagate(
        [1131.340, -2282.343, 6672.423], [-5.64305, 4.30333, 2.42879], 40 * 60.0, MU
    )
    np.testing.assert_allclose(r, [-4219.7527, 4363.0292, -3958.7666], atol=1e-3)
    np.testing.assert_allclose(v, [3.689866, -1.916735, -6.112511], atol=1e-6)


@settings(max_examples=40, deadline=None)
@given(
    e=st.floats(0.0, 0.9),
    i=st.floats(0.0, math.pi),
    nu=st.floats(0.0, 6.2),
    fraction=st.floats(-2.5, 2.5),
)
def test_kepler_matches_numerical_integration(
    e: float, i: float, nu: float, fraction: float
) -> None:
    # Canonical units; propagate by a fraction of the period, forward or backward.
    r0, v0 = from_elements(Elements(a=1.5, e=e, i=i, raan=0.4, argp=1.1, nu=nu), 1.0)
    dt = fraction * 2 * math.pi * 1.5**1.5
    r, v = kepler_propagate(r0, v0, dt, 1.0)
    numeric = propagate(TwoBody(), np.concatenate([r0, v0]), (0.0, dt)).x[-1]
    np.testing.assert_allclose(np.concatenate([r, v]), numeric, rtol=0, atol=1e-9)


def test_kepler_full_period_returns_to_start_and_zero_is_identity() -> None:
    r0, v0 = from_elements(Elements(a=26600.0, e=0.74, i=1.1, raan=0.2, argp=4.7, nu=1.0), MU)
    period = 2 * math.pi * math.sqrt(26600.0**3 / MU)
    r, v = kepler_propagate(r0, v0, period, MU)
    np.testing.assert_allclose(r, r0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(v, v0, rtol=0, atol=1e-9)
    same_r, same_v = kepler_propagate(r0, v0, 0.0, MU)
    np.testing.assert_array_equal(same_r, r0)
    np.testing.assert_array_equal(same_v, v0)


def test_kepler_hyperbolic_and_parabolic_conserve_energy_and_momentum() -> None:
    for speed_factor in (1.0, 1.3):  # parabolic, hyperbolic
        r0 = np.array([7000.0, 0.0, 0.0])
        v0 = np.array([0.5, speed_factor * math.sqrt(2 * MU / 7000.0), 0.3])
        r, v = kepler_propagate(r0, v0, 5000.0, MU)
        energy0 = 0.5 * v0 @ v0 - MU / 7000.0
        energy = 0.5 * v @ v - MU / np.linalg.norm(r)
        np.testing.assert_allclose(energy, energy0, rtol=0, atol=1e-9)
        h0 = np.cross(r0, v0)
        np.testing.assert_allclose(np.cross(r, v), h0, rtol=0, atol=1e-12 * np.linalg.norm(h0))
        assert np.linalg.norm(r) > 7000.0


# --- Lambert --------------------------------------------------------------------


def test_lambert_curtis_example_5_2() -> None:
    # Roadmap gate. Curtis, Orbital Mechanics for Engineering Students, example 5.2
    # (mu = 398600 km^3/s^2, prograde, one hour).
    v1, v2 = lambert([5000.0, 10000.0, 2100.0], [-14600.0, 2500.0, 7000.0], 3600.0, 398600.0)
    np.testing.assert_allclose(v1, [-5.9925, 1.9254, 3.2456], atol=1e-4)
    np.testing.assert_allclose(v2, [-3.3125, -4.1966, -0.38529], atol=1e-4)


def test_lambert_vallado_example_7_5() -> None:
    # Vallado, example 7-5: 76 minutes, short way.
    v1, v2 = lambert([15945.34, 0.0, 0.0], [12214.83899, 10249.46731, 0.0], 76 * 60.0, MU)
    np.testing.assert_allclose(v1, [2.058913, 2.915965, 0.0], atol=1e-6)
    np.testing.assert_allclose(v2, [-3.451565, 0.910315, 0.0], atol=1e-6)


@settings(max_examples=60, deadline=None)
@given(
    e=st.floats(0.0, 0.8),
    i=st.floats(0.1, 3.0),
    nu=st.floats(0.0, 6.2),
    fraction=st.floats(0.05, 0.9),
)
def test_lambert_recovers_the_orbit_it_came_from(
    e: float, i: float, nu: float, fraction: float
) -> None:
    # Take two points on a known orbit, less than one revolution apart, and ask
    # Lambert for the velocity. The transfer angle must be away from 0 and 180
    # degrees, where the plane is undefined.
    r1, v1_true = from_elements(Elements(a=1.5, e=e, i=i, raan=0.4, argp=1.1, nu=nu), 1.0)
    dt = fraction * 2 * math.pi * 1.5**1.5
    r2, v2_true = kepler_propagate(r1, v1_true, dt, 1.0)
    cos_angle = r1 @ r2 / (np.linalg.norm(r1) * np.linalg.norm(r2))
    if abs(cos_angle) > 0.999:
        return
    prograde = bool(np.cross(r1, v1_true)[2] > 0)
    v1, v2 = lambert(r1, r2, dt, 1.0, prograde=prograde)
    np.testing.assert_allclose(v1, v1_true, rtol=0, atol=1e-8)
    np.testing.assert_allclose(v2, v2_true, rtol=0, atol=1e-8)


def test_lambert_retrograde_and_hyperbolic_solutions_arrive() -> None:
    r1, r2 = np.array([15945.34, 0.0, 0.0]), np.array([12214.83899, 10249.46731, 0.0])
    v1, _ = lambert(r1, r2, 76 * 60.0, MU, prograde=False)
    assert np.cross(r1, v1)[2] < 0
    np.testing.assert_allclose(kepler_propagate(r1, v1, 76 * 60.0, MU)[0], r2, atol=1e-7)

    # Ten minutes for a quarter turn forces a hyperbolic transfer.
    r1, r2 = np.array([7000.0, 0.0, 0.0]), np.array([0.0, 9000.0, 1000.0])
    v1, _ = lambert(r1, r2, 600.0, MU)
    assert 0.5 * v1 @ v1 - MU / 7000.0 > 0
    np.testing.assert_allclose(kepler_propagate(r1, v1, 600.0, MU)[0], r2, atol=1e-7)


def test_lambert_rejects_impossible_requests() -> None:
    with pytest.raises(ValueError, match="positive"):
        lambert([1.0, 0, 0], [0, 1.0, 0], 0.0, 1.0)
    with pytest.raises(KeplerError, match="collinear"):
        lambert([1.0, 0, 0], [-2.0, 0, 0], 1.0, 1.0)
    with pytest.raises(KeplerError, match="more than one revolution"):
        lambert([1.0, 0, 0], [0, 1.0, 0], 1e30, 1.0)
