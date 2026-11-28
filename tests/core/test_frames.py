import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from orbitect.core.frames import (
    Frame,
    FrameError,
    State,
    inertial_to_rotating,
    rotating_to_inertial,
)
from orbitect.core.systems import EARTH_MOON

from tolerances import EPS, ROUNDTRIP_RTOL

# Cislunar states are order 1 in nondimensional units; 1e3 covers anything inside
# the Sun's sphere of influence with room to spare.
coord = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)
state6 = arrays(np.float64, (6,), elements=coord)
times = st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False)

# A rotation and its inverse lose a few ulps relative to the largest component,
# plus the error in cos/sin of a large angle.
FRAME_ATOL_PER_UNIT = 64 * EPS


def _atol(x: np.ndarray, t: float) -> float:
    return FRAME_ATOL_PER_UNIT * (1.0 + np.max(np.abs(x))) * (1.0 + abs(t))


# --- Raw transforms -------------------------------------------------------------


@given(x=state6, t=times)
def test_rotating_inertial_round_trip(x: np.ndarray, t: float) -> None:
    back = inertial_to_rotating(rotating_to_inertial(x, t), t)
    np.testing.assert_allclose(back, x, rtol=0, atol=_atol(x, t))


@given(x=state6, t=times)
def test_inertial_rotating_round_trip(x: np.ndarray, t: float) -> None:
    back = rotating_to_inertial(inertial_to_rotating(x, t), t)
    np.testing.assert_allclose(back, x, rtol=0, atol=_atol(x, t))


@given(x=state6, t=times)
def test_position_norm_and_z_preserved(x: np.ndarray, t: float) -> None:
    xi = rotating_to_inertial(x, t)
    np.testing.assert_allclose(
        np.linalg.norm(xi[:3]), np.linalg.norm(x[:3]), rtol=0, atol=_atol(x, t)
    )
    assert xi[2] == x[2]
    assert xi[5] == x[5]


def test_frames_coincide_at_t0_except_for_omega_cross_r() -> None:
    x = np.array([0.8, 0.3, 0.1, 0.01, -0.02, 0.03])
    xi = rotating_to_inertial(x, 0.0)
    np.testing.assert_array_equal(xi[:3], x[:3])
    np.testing.assert_allclose(xi[3:], [0.01 - 0.3, -0.02 + 0.8, 0.03], rtol=ROUNDTRIP_RTOL)


def test_point_fixed_in_rotating_frame_circles_in_inertial_frame() -> None:
    # A point at rest at (x, y, z) in the rotating frame moves on a circle of radius
    # rho = sqrt(x^2 + y^2) with speed rho, one revolution per 2*pi time units.
    x = np.array([0.6, -0.4, 0.2, 0.0, 0.0, 0.0])
    rho = math.hypot(0.6, -0.4)
    t = np.linspace(0.0, 2 * math.pi, 25)
    xi = rotating_to_inertial(np.broadcast_to(x, (t.size, 6)), t)
    np.testing.assert_allclose(np.hypot(xi[:, 0], xi[:, 1]), rho, rtol=4 * EPS)
    np.testing.assert_allclose(np.linalg.norm(xi[:, 3:], axis=1), rho, rtol=4 * EPS)
    np.testing.assert_allclose(xi[:, 2], 0.2, rtol=0, atol=0)
    np.testing.assert_allclose(xi[-1], xi[0], rtol=0, atol=1e-15)
    # Velocity is perpendicular to the in-plane position: circular motion.
    np.testing.assert_allclose(np.sum(xi[:, :2] * xi[:, 3:5], axis=1), 0.0, atol=1e-15)


def test_moon_moves_counterclockwise_at_one_radian_per_time_unit() -> None:
    d = EARTH_MOON.x_secondary
    moon = np.array([d, 0, 0, 0, 0, 0])
    xi = rotating_to_inertial(moon, math.pi / 2)
    np.testing.assert_allclose(xi, [0, d, 0, -d, 0, 0], rtol=0, atol=4 * EPS)


def test_inertial_rest_point_appears_to_rotate_clockwise() -> None:
    xr = inertial_to_rotating([1.0, 0, 0, 0, 0, 0], math.pi / 2)
    np.testing.assert_allclose(xr, [0, -1, 0, -1, 0, 0], rtol=0, atol=4 * EPS)


def test_velocity_matches_finite_difference_of_inertial_position() -> None:
    # Independent check of the transport theorem: take a smooth rotating-frame
    # trajectory, map its positions to the inertial frame, differentiate numerically
    # and compare with the transformed velocity.
    def traj(t: float) -> np.ndarray:
        r = np.array([0.9 + 0.1 * math.cos(3 * t), 0.2 * math.sin(2 * t), 0.05 * t])
        v = np.array([-0.3 * math.sin(3 * t), 0.4 * math.cos(2 * t), 0.05])
        return np.concatenate([r, v])

    t0, h = 0.7, 1e-5
    r_plus = rotating_to_inertial(traj(t0 + h), t0 + h)[:3]
    r_minus = rotating_to_inertial(traj(t0 - h), t0 - h)[:3]
    v_fd = (r_plus - r_minus) / (2 * h)
    # Central difference error is O(h^2) ~ 1e-10 for these order-1 derivatives.
    np.testing.assert_allclose(rotating_to_inertial(traj(t0), t0)[3:], v_fd, atol=1e-9)


def test_batched_transform_matches_loop() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 3, 6))
    t = rng.normal(size=(4, 3))
    batched = rotating_to_inertial(x, t)
    for i in range(4):
        for j in range(3):
            np.testing.assert_array_equal(batched[i, j], rotating_to_inertial(x[i, j], t[i, j]))


def test_scalar_time_broadcasts_over_batch() -> None:
    x = np.ones((5, 6))
    out = rotating_to_inertial(x, 0.3)
    assert out.shape == (5, 6)
    np.testing.assert_array_equal(out, np.broadcast_to(rotating_to_inertial(x[0], 0.3), (5, 6)))


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((2, 7))])
def test_transforms_reject_wrong_shape(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        rotating_to_inertial(bad, 0.0)
    with pytest.raises(ValueError):
        inertial_to_rotating(bad, 0.0)


# --- State ----------------------------------------------------------------------


def test_state_is_read_only_copy() -> None:
    x = np.zeros(6)
    s = State(x, 0.0, Frame.ROTATING)
    x[0] = 1.0
    assert s.x[0] == 0.0
    with pytest.raises(ValueError):
        s.x[0] = 2.0
    with pytest.raises(AttributeError):
        s.t = 1.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "x", [np.zeros(5), np.zeros((6, 1)), [0, 0, 0, 0, 0, np.nan], [0, 0, np.inf, 0, 0, 0]]
)
def test_state_rejects_bad_vectors(x: object) -> None:
    with pytest.raises(ValueError):
        State(x, 0.0, Frame.ROTATING)  # type: ignore[arg-type]


def test_state_requires_a_frame() -> None:
    with pytest.raises(TypeError):
        State(np.zeros(6), 0.0, "rotating")  # type: ignore[arg-type]


def test_to_frame_round_trip_and_tags() -> None:
    s = State([1.0175, 0.0, -0.1788, 0.0, -0.0932, 0.0], 1.3, Frame.ROTATING)
    si = s.to_frame(Frame.INERTIAL)
    assert si.frame is Frame.INERTIAL
    assert si.t == s.t
    assert si.system is s.system
    back = si.to_frame(Frame.ROTATING)
    assert back.frame is Frame.ROTATING
    np.testing.assert_allclose(back.x, s.x, rtol=0, atol=_atol(s.x, s.t))
    assert s.to_frame(Frame.ROTATING) is s


def test_require_raises_on_frame_mismatch() -> None:
    s = State(np.zeros(6), 0.0, Frame.INERTIAL)
    assert s.require(Frame.INERTIAL) is s
    with pytest.raises(FrameError, match="expected a rotating state, got inertial"):
        s.require(Frame.ROTATING)


def test_from_dimensional_keeps_frame_and_converts_units() -> None:
    lu, vu, tu = EARTH_MOON.LU_km, EARTH_MOON.VU_kms, EARTH_MOON.TU_s
    for frame in Frame:
        s = State.from_dimensional([lu, 0, 0], [0, vu, 0], tu, frame)
        assert s.frame is frame
        np.testing.assert_allclose(s.x, [1, 0, 0, 0, 1, 0], rtol=ROUNDTRIP_RTOL)
        np.testing.assert_allclose(s.t, 1.0, rtol=ROUNDTRIP_RTOL)
        np.testing.assert_allclose(s.r_km, [lu, 0, 0], rtol=ROUNDTRIP_RTOL)
        np.testing.assert_allclose(s.v_kms, [0, vu, 0], rtol=ROUNDTRIP_RTOL)
        np.testing.assert_allclose(s.t_s, tu, rtol=ROUNDTRIP_RTOL)


def test_repr_names_frame_and_round_trips_values() -> None:
    s = State([0.1, 0.2, 0.3, 0.4, 0.5, 1 / 3], 2.0, Frame.ROTATING)
    text = repr(s)
    assert "frame=ROTATING" in text
    assert "0.3333333333333333" in text
