"""The rotating frame of two real bodies at a date."""

import math

import numpy as np
import pytest

from orbitect.core.frames import rotating_to_inertial
from orbitect.core.synodic import SynodicFrame, mean_sun_phase_deg, synodic_frame
from orbitect.core.systems import EARTH_MOON
from orbitect.core.time import Epoch

MU = EARTH_MOON.mu
LU, TU = EARTH_MOON.LU_km, EARTH_MOON.TU_s
STATE = np.array([1.1, 0.05, -0.17, 0.02, -0.21, 0.04])


def circular_bodies(t: float) -> tuple[np.ndarray, ...]:
    """The CR3BP's own primaries at nondimensional time ``t``, in km and km/s."""
    c, s = math.cos(t), math.sin(t)
    direction, velocity = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    return (
        -MU * LU * direction,
        -MU * LU / TU * velocity,
        (1.0 - MU) * LU * direction,
        (1.0 - MU) * LU / TU * velocity,
    )


def wobbling_bodies(t: float) -> tuple[np.ndarray, ...]:
    """Two bodies on an orbit that breathes and tilts, as smooth functions of time in s.

    Not a solution of anything: a test of the kinematics, with a known
    acceleration. Positions in km.
    """

    def relative(time: complex) -> np.ndarray:
        n = 2.6e-6
        d = 3.8e5 * (1.0 + 0.06 * np.cos(0.9 * n * time))
        tilt = 0.09 + 0.03 * np.sin(0.2 * n * time)
        angle = n * time + 0.3
        return d * np.array(
            [np.cos(angle), np.sin(angle) * np.cos(tilt), np.sin(angle) * np.sin(tilt)]
        )

    def center(time: complex) -> np.ndarray:
        return np.array([1.5e8 + 29.0 * time, -4.0e6 + 3.0 * time, 2.0e5 - 0.5 * time])

    h = 1.0
    r = relative(t).real
    v = (relative(t + h) - relative(t - h)).real / (2 * h)
    a = (relative(t + h) - 2 * relative(t) + relative(t - h)).real / h**2
    rb = center(t).real
    vb = np.array([29.0, 3.0, -0.5])
    return rb - MU * r, vb - MU * v, rb + (1 - MU) * r, vb + (1 - MU) * v, a


@pytest.mark.parametrize("units", ["fixed", "pulsating"])
@pytest.mark.parametrize("t", [0.0, 0.8, 4.0])
def test_reduces_to_the_cr3bp_frame_for_bodies_on_a_circle(units: str, t: float) -> None:
    frame = synodic_frame(*circular_bodies(t))
    assert frame.distance_km == pytest.approx(LU, rel=1e-14)
    assert frame.distance_rate_kms == pytest.approx(0.0, abs=1e-12)
    assert frame.angular_rate == pytest.approx(1.0 / TU, rel=1e-13)
    expected = rotating_to_inertial(STATE, t)
    got = frame.to_inertial(STATE, units)
    np.testing.assert_allclose(got[:3] / LU, expected[:3], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(got[3:] * TU / LU, expected[3:], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(frame.to_rotating(got, units), STATE, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("units", ["fixed", "pulsating"])
def test_round_trip_for_real_looking_bodies(units: str) -> None:
    *bodies, acceleration = wobbling_bodies(4.0e5)
    frame = synodic_frame(*bodies, acceleration_kms2=acceleration)
    assert isinstance(frame, SynodicFrame)
    back = frame.to_rotating(frame.to_inertial(STATE, units), units)
    np.testing.assert_allclose(back, STATE, rtol=1e-12, atol=1e-13)
    # The axes are orthonormal and right-handed, and stay so as they turn.
    R, R_dot = frame.rotation, frame.rotation_rate
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-14)
    spin = R.T @ R_dot
    np.testing.assert_allclose(spin, -spin.T, atol=1e-20)


def test_pulsating_units_pin_the_bodies_in_place() -> None:
    r1, v1, r2, v2, acceleration = wobbling_bodies(1.3e6)
    frame = synodic_frame(r1, v1, r2, v2, acceleration_kms2=acceleration)
    assert abs(frame.distance_rate_kms) > 1e-3  # the orbit is breathing here
    at_primary = frame.to_rotating(np.concatenate([r1, v1]))
    at_secondary = frame.to_rotating(np.concatenate([r2, v2]))
    np.testing.assert_allclose(at_primary, [-MU, 0, 0, 0, 0, 0], atol=1e-13)
    np.testing.assert_allclose(at_secondary, [1 - MU, 0, 0, 0, 0, 0], atol=1e-13)
    # In fixed units the smaller body is off its CR3BP place and moving.
    fixed = frame.to_rotating(np.concatenate([r2, v2]), "fixed")
    assert abs(fixed[0] - (1 - MU)) > 1e-3 and abs(fixed[3]) > 1e-3
    assert abs(fixed[1]) < 1e-13 and abs(fixed[2]) < 1e-13


@pytest.mark.parametrize("units", ["fixed", "pulsating"])
def test_velocity_is_the_rate_of_change_of_position(units: str) -> None:
    # A point moving in the rotating frame along a known path. Its inertial
    # velocity must equal the finite difference of its inertial positions,
    # built from frames at neighboring instants: a check of every rate term,
    # the turning of the orbital plane included.
    t0, h = 7.7e5, 20.0

    def frame_at(t: float) -> SynodicFrame:
        *bodies, acceleration = wobbling_bodies(t)
        return synodic_frame(*bodies, acceleration_kms2=acceleration)

    def scaled_position(t: float) -> np.ndarray:
        s = (t - t0) / TU
        return STATE[:3] + STATE[3:] * s + np.array([0.3, -0.2, 0.1]) * s**2

    def inertial_position(t: float) -> np.ndarray:
        return frame_at(t).to_inertial(np.concatenate([scaled_position(t), np.zeros(3)]), units)[
            :3
        ]

    frame = frame_at(t0)
    numeric = (inertial_position(t0 + h) - inertial_position(t0 - h)) / (2 * h)
    # The state's velocity is the rate in the convention's own time unit.
    time_unit = TU if units == "fixed" else math.sqrt(frame.distance_km**3 / frame.gm_km3s2)
    state = np.concatenate([STATE[:3], STATE[3:] * time_unit / TU])
    np.testing.assert_allclose(frame.to_inertial(state, units)[3:], numeric, rtol=1e-8, atol=1e-9)
    # Without the acceleration the plane's turning is missed, by a little.
    *bodies, _ = wobbling_bodies(t0)
    flat = synodic_frame(*bodies).to_inertial(state, units)[3:]
    assert 1e-7 < np.abs(flat - numeric).max() < 1e-2


def test_mean_sun_phase_at_known_new_and_full_moons() -> None:
    # New moon 2000-01-06 18:14 UTC and full moon 2000-01-21 04:40 UTC. The
    # mean angle is within 6 degrees of the true one.
    new = mean_sun_phase_deg(Epoch.from_utc("2000-01-06T18:14:00"))
    full = mean_sun_phase_deg(Epoch.from_utc("2000-01-21T04:40:00"))
    assert min(new, 360.0 - new) < 6.0
    assert abs(full - 180.0) < 6.0
    # It falls by 360 degrees every mean synodic month, 29.5306 days.
    start = Epoch.from_utc("2026-12-01T00:00:00")
    month = 29.530589 * 86400.0
    assert mean_sun_phase_deg(start + month) == pytest.approx(mean_sun_phase_deg(start), abs=1e-3)
    quarter = (mean_sun_phase_deg(start) - mean_sun_phase_deg(start + month / 4)) % 360.0
    assert quarter == pytest.approx(90.0, abs=1e-3)
    assert 0.0 <= mean_sun_phase_deg(Epoch(-5e9)) < 360.0


def test_bad_input_is_refused() -> None:
    r1, v1, r2, v2 = circular_bodies(0.0)
    with pytest.raises(ValueError, match="orbital plane"):
        synodic_frame(r1, v1, r1, v2)
    with pytest.raises(ValueError, match="orbital plane"):
        synodic_frame(r1, np.zeros(3), r2, 1e-3 * (r2 - r1))
    with pytest.raises(ValueError, match="shape"):
        synodic_frame(r1[:2], v1, r2, v2)
    frame = synodic_frame(r1, v1, r2, v2)
    with pytest.raises(ValueError, match="units"):
        frame.to_inertial(STATE, "metric")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        frame.to_rotating(STATE[:3])
