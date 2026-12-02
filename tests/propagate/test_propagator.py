import math
import time
from dataclasses import dataclass

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import Model
from orbitect.models.cr3bp import CR3BP
from orbitect.propagate import PropagationError, propagate, time_limit

from tolerances import EPS

CR = CR3BP(EARTH_MOON.mu)

# Southern L2 halo from the JPL catalog, as quoted to 7 digits in the reference.
HALO_X0 = units.state_to_nd([3.965212e5, 0.0, -6.967025e4, 0.0, -9.481664e-2, 0.0])
HALO_PERIOD = float(units.days_to_nd(6.432787))
HALO_STABILITY_INDEX = 1.189602822223940


@dataclass(frozen=True)
class Oscillator:
    """x'' = -x: exact solution and STM are rotations by t."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])


@dataclass(frozen=True)
class Forced:
    """x' = cos(t): depends on time only, so it checks that t reaches the model."""

    state_dim: int = 1

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([math.cos(t)])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.zeros((1, 1))


@dataclass(frozen=True)
class BlowUp:
    """x' = x^2 from x(0) = 1 reaches infinity at t = 1."""

    state_dim: int = 1

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return x * x

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[2 * x[0]]])


def rotation(t: float) -> np.ndarray:
    return np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])


# --- Any model plugs in ---------------------------------------------------------


def test_models_satisfy_the_interface() -> None:
    for model in (CR, Oscillator(), Forced()):
        assert isinstance(model, Model)


def test_cr3bp_class_matches_functions_and_validates_mu() -> None:
    from orbitect.models import cr3bp

    np.testing.assert_array_equal(CR.rhs(0.0, HALO_X0), cr3bp.eom(0.0, HALO_X0, CR.mu))
    np.testing.assert_array_equal(CR.jacobian(5.0, HALO_X0), cr3bp.jacobian(HALO_X0, CR.mu))
    np.testing.assert_array_equal(CR.lagrange_points(), cr3bp.lagrange_points(CR.mu))
    with pytest.raises(ValueError):
        CR3BP(0.0)


def test_oscillator_state_and_stm_match_exact_solution() -> None:
    # Ten revolutions; global error stays within a few hundred steps' worth of the
    # per-step tolerance.
    t_end = 20 * math.pi
    x0 = np.array([0.3, -0.7])
    traj = propagate(Oscillator(), x0, (0.0, t_end), stm=True, t_eval=[1.0, 7.5, t_end])
    assert traj.stm is not None
    for t, x, phi in zip(traj.t, traj.x, traj.stm, strict=True):
        np.testing.assert_allclose(x, rotation(t) @ x0, rtol=0, atol=1e-11)
        np.testing.assert_allclose(phi, rotation(t), rtol=0, atol=1e-11)


def test_time_is_passed_to_the_model() -> None:
    traj = propagate(Forced(), [0.0], (0.0, 2.0), stm=True)
    assert traj.stm is not None
    np.testing.assert_allclose(traj.x[-1], [math.sin(2.0)], rtol=0, atol=1e-13)
    np.testing.assert_array_equal(traj.stm[-1], [[1.0]])


# --- Outputs and options --------------------------------------------------------


def test_output_shapes_and_endpoints() -> None:
    traj = propagate(CR, HALO_X0, (0.0, 1.0))
    assert traj.t[0] == 0.0
    assert traj.t[-1] == 1.0
    assert traj.x.shape == (traj.t.size, 6)
    np.testing.assert_array_equal(traj.x[0], HALO_X0)
    assert traj.stm is None
    assert traj.t_events == ()
    assert not traj.terminated

    with_stm = propagate(CR, HALO_X0, (0.0, 1.0), stm=True, t_eval=[0.0, 0.5, 1.0])
    assert with_stm.stm is not None
    assert with_stm.stm.shape == (3, 6, 6)
    np.testing.assert_array_equal(with_stm.stm[0], np.eye(6))
    # The state does not depend on whether the STM rides along, beyond step choices.
    np.testing.assert_allclose(with_stm.x[-1], traj.x[-1], rtol=0, atol=1e-12)


def test_terminal_event_finds_the_half_period_crossing() -> None:
    # The halo starts on the y = 0 plane moving toward -y and is symmetric about
    # it, so it crosses back upward at half a period.
    def crossing(t: float, x: np.ndarray) -> float:
        return float(x[1])

    crossing.terminal = True  # type: ignore[attr-defined]
    crossing.direction = 1  # type: ignore[attr-defined]

    traj = propagate(CR, HALO_X0, (0.0, HALO_PERIOD), events=[crossing], stm=True)
    assert traj.terminated
    assert traj.t_events[0].shape == (1,)
    assert traj.x_events[0].shape == (1, 6)
    # The 7-digit period limits agreement to about 1e-7 relative.
    np.testing.assert_allclose(traj.t[-1], HALO_PERIOD / 2, rtol=1e-6)
    assert abs(traj.x[-1, 1]) < 1e-12
    # A perpendicular crossing: vx = vz = 0 to the accuracy of the 7-digit state.
    assert abs(traj.x[-1, 3]) < 1e-6
    assert abs(traj.x[-1, 5]) < 1e-6


def test_non_terminal_event_records_without_stopping() -> None:
    # x(t) = cos(t) crosses zero at pi/2 and 3*pi/2 before t = 7.
    def crossing(t: float, x: np.ndarray) -> float:
        return float(x[0])

    traj = propagate(Oscillator(), [1.0, 0.0], (0.0, 7.0), events=[crossing])
    assert not traj.terminated
    np.testing.assert_allclose(traj.t_events[0], [math.pi / 2, 3 * math.pi / 2], rtol=1e-12)


def test_an_event_that_never_fires_gives_empty_results() -> None:
    # Regression: with several events, one that never fired used to crash the
    # propagator. x = cos(t) crosses zero twice before t = 7 but never reaches 2.
    def crossing(t: float, x: np.ndarray) -> float:
        return float(x[0])

    def unreachable(t: float, x: np.ndarray) -> float:
        return float(x[0]) - 2.0

    for stm in (False, True):
        traj = propagate(
            Oscillator(), [1.0, 0.0], (0.0, 7.0), events=[crossing, unreachable], stm=stm
        )
        assert traj.x_events[0].shape == (2, 2)
        assert traj.t_events[1].shape == (0,)
        assert traj.x_events[1].shape == (0, 2)


def test_bad_inputs_and_failures() -> None:
    with pytest.raises(ValueError, match="shape"):
        propagate(CR, np.zeros(5), (0.0, 1.0))
    with pytest.raises(ValueError, match="finite"):
        propagate(CR, [np.nan, 0, 0, 0, 0, 0], (0.0, 1.0))
    with pytest.raises(PropagationError):
        propagate(BlowUp(), [1.0], (0.0, 2.0))


# --- CR3BP validation -----------------------------------------------------------


def test_l4_at_rest_stays_put() -> None:
    l4 = np.concatenate([CR.lagrange_points()[3], np.zeros(3)])
    traj = propagate(CR, l4, (0.0, 10.0))
    np.testing.assert_allclose(traj.x[-1], l4, rtol=0, atol=1e-12)


def test_halo_reversibility() -> None:
    # Forward one period, then back. The reference reports 2.2e-11 for this orbit with
    # a tuned integrator; DOP853 at these tolerances measures about 3e-14.
    fwd = propagate(CR, HALO_X0, (0.0, HALO_PERIOD))
    back = propagate(CR, fwd.x[-1], (HALO_PERIOD, 0.0))
    assert back.t[-1] == 0.0
    assert np.abs(back.x[-1] - HALO_X0).max() < 1e-12


def test_halo_jacobi_drift_and_periodicity() -> None:
    traj = propagate(CR, HALO_X0, (0.0, HALO_PERIOD))
    c = CR.jacobi_constant(traj.x)
    assert np.abs(c - c[0]).max() < 1e-12  # measured 6.5e-14
    # Closure is limited by the 7-digit initial state and period, not the integrator.
    assert np.abs(traj.x[-1] - HALO_X0).max() < 1e-7  # measured 1.4e-8


def test_halo_stability_index_matches_catalog() -> None:
    # Monodromy matrix = STM over one period. Stability index = (|l| + 1/|l|) / 2
    # for its largest eigenvalue l.
    traj = propagate(CR, HALO_X0, (0.0, HALO_PERIOD), stm=True)
    assert traj.stm is not None
    monodromy = traj.stm[-1]
    lam = np.abs(np.linalg.eigvals(monodromy)).max()
    np.testing.assert_allclose(0.5 * (lam + 1 / lam), HALO_STABILITY_INDEX, rtol=1e-6)
    # trace(A) = 0, so the flow preserves volume: det(STM) = 1.
    np.testing.assert_allclose(np.linalg.det(monodromy), 1.0, rtol=1e-9)
    # Eigenvalues come in reciprocal pairs, and a periodic orbit has a pair at 1.
    mags = np.sort(np.abs(np.linalg.eigvals(monodromy)))
    np.testing.assert_allclose(mags * mags[::-1], 1.0, rtol=1e-8)
    np.testing.assert_allclose(mags[2:4], 1.0, rtol=1e-6)


def test_stm_matches_finite_differences_of_the_flow() -> None:
    # Independent of the Jacobian: perturb the initial state and re-propagate.
    # Central differences with h = 1e-7: truncation shrinks as h^2 while the
    # propagation error (about 1e-11) is amplified by 1 / (2h), about 5e-5 absolute
    # against entries of order 1e3.
    t_end = HALO_PERIOD / 2
    traj = propagate(CR, HALO_X0, (0.0, t_end), stm=True)
    assert traj.stm is not None
    h = 1e-7
    fd = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        plus = propagate(CR, HALO_X0 + e, (0.0, t_end)).x[-1]
        minus = propagate(CR, HALO_X0 - e, (0.0, t_end)).x[-1]
        fd[:, j] = (plus - minus) / (2 * h)
    scale = np.abs(fd).max()
    np.testing.assert_allclose(traj.stm[-1], fd, rtol=0, atol=1e-7 * scale)


def test_stm_composes() -> None:
    # Phi(t2, t0) = Phi(t2, t1) @ Phi(t1, t0).
    t1, t2 = 0.4, 1.1
    whole = propagate(CR, HALO_X0, (0.0, t2), stm=True)
    first = propagate(CR, HALO_X0, (0.0, t1), stm=True)
    second = propagate(CR, first.x[-1], (t1, t2), stm=True)
    assert whole.stm is not None and first.stm is not None and second.stm is not None
    product = second.stm[-1] @ first.stm[-1]
    scale = np.abs(product).max()
    np.testing.assert_allclose(whole.stm[-1], product, rtol=0, atol=1e-10 * scale)


def test_max_step_is_respected() -> None:
    traj = propagate(CR, HALO_X0, (0.0, 0.1), max_step=0.001)
    assert np.diff(traj.t).max() <= 0.001 * (1 + 4 * EPS)


@dataclass(frozen=True)
class Sluggish:
    """The oscillator, with a right-hand side that takes a millisecond to evaluate."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        time.sleep(1e-3)
        return np.array([x[1], -x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])


def test_a_time_limit_stops_a_slow_propagation() -> None:
    # Unlimited, this flight needs thousands of evaluations: many seconds.
    began = time.monotonic()
    with time_limit(0.2), pytest.raises(PropagationError, match="time limit"):
        propagate(Sluggish(), [1.0, 0.0], (0.0, 2000.0))
    assert time.monotonic() - began < 0.6


def test_a_time_limit_is_shared_and_cannot_be_extended_from_inside() -> None:
    began = time.monotonic()
    # None changes nothing, and an inner block cannot outlast the outer one.
    with time_limit(0.2), time_limit(None), time_limit(60.0), pytest.raises(PropagationError):
        propagate(Sluggish(), [1.0, 0.0], (0.0, 2000.0))
    assert time.monotonic() - began < 0.6


def test_a_time_limit_ends_with_its_block_and_leaves_quick_flights_alone() -> None:
    with time_limit(30.0):
        inside = propagate(Oscillator(), [1.0, 0.0], (0.0, 1.0))
    with time_limit(0.0):
        pass
    after = propagate(Oscillator(), [1.0, 0.0], (0.0, 1.0))
    np.testing.assert_array_equal(inside.x, after.x)
    np.testing.assert_allclose(after.x[-1], [math.cos(1.0), -math.sin(1.0)], atol=1e-10)
