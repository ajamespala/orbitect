"""Propagation in a stretched time: accuracy through close passes, and the same answers."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.two_body import TwoBody
from orbitect.propagate.propagator import propagate
from orbitect.propagate.regularized import propagate_regularized

MU = EARTH_MOON.mu
MOON = [1.0 - MU, 0.0, 0.0]
EARTH = [-MU, 0.0, 0.0]


class Counted:
    """A model that counts how often its right-hand side is evaluated."""

    def __init__(self, model) -> None:
        self.model, self.calls, self.state_dim = model, 0, model.state_dim

    def rhs(self, t, x):
        self.calls += 1
        return self.model.rhs(t, x)

    def jacobian(self, t, x):
        return self.model.jacobian(t, x)


def comet(eccentricity: float) -> tuple[np.ndarray, float]:
    """Apoapsis state and period of a unit-semi-major-axis orbit about a unit mass."""
    speed = math.sqrt((1.0 - eccentricity) / (1.0 + eccentricity))
    return np.array([1.0 + eccentricity, 0.0, 0.0, 0.0, speed, 0.0]), 2.0 * math.pi


def test_a_near_parabolic_orbit_closes_far_better_for_the_same_work() -> None:
    # Eccentricity 0.999: periapsis is a thousandth of the semi-major axis, and
    # an error made there is magnified on the way back out. After one period
    # the exact answer is the starting state.
    x0, period = comet(0.999)
    plain, stretched = Counted(TwoBody(1.0)), Counted(TwoBody(1.0))
    loose = propagate(plain, x0, (0.0, period), rtol=1e-8, atol=1e-10)
    tight = propagate_regularized(
        stretched, x0, (0.0, period), centers=[[0.0, 0.0, 0.0]], rtol=1e-12, atol=1e-14
    )
    plain_error = np.abs(loose.x[-1] - x0).max()
    stretched_error = np.abs(tight.x[-1] - x0).max()
    assert stretched.calls < plain.calls
    assert stretched_error < 1e-3 * plain_error
    assert stretched_error < 1e-8
    assert tight.t[0] == 0.0 and tight.t[-1] == period
    assert np.all(np.diff(tight.t) > 0.0)
    # The steps are short in time at periapsis and long at apoapsis.
    steps = np.diff(tight.t)
    assert steps.max() / steps.min() > 1e3


@pytest.mark.parametrize("power", [0.0, 1.0, 1.5, 2.0])
def test_the_answer_does_not_depend_on_the_stretching(power: float) -> None:
    # A close lunar flyby in the CR3BP: 1,000 km over the surface.
    x0 = np.array([1.0 - MU - 0.012, 0.004, 0.0, 0.9, -1.6, 0.05])
    span = (0.0, 0.6)
    reference = propagate(CR3BP(MU), x0, span)
    assert np.linalg.norm(reference.x[:, :3] - MOON, axis=1).min() * EARTH_MOON.LU_km < 3000.0
    flown = propagate_regularized(CR3BP(MU), x0, span, centers=[EARTH, MOON], power=power)
    np.testing.assert_allclose(flown.x[-1], reference.x[-1], rtol=0, atol=2e-9)


def test_state_transition_matrix_is_the_one_for_a_fixed_final_time() -> None:
    x0 = np.array([1.0 - MU - 0.012, 0.004, 0.0, 0.9, -1.6, 0.05])
    span = (0.0, 0.4)
    plain = propagate(CR3BP(MU), x0, span, stm=True)
    stretched = propagate_regularized(CR3BP(MU), x0, span, centers=[EARTH, MOON], stm=True)
    assert plain.stm is not None and stretched.stm is not None
    np.testing.assert_allclose(stretched.stm[0], np.eye(6), atol=0)
    scale = np.abs(plain.stm[-1]).max()
    np.testing.assert_allclose(stretched.stm[-1], plain.stm[-1], rtol=0, atol=1e-7 * scale)
    # And against finite differences of the stretched propagation itself.
    h = 1e-7
    numeric = np.empty((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        plus = propagate_regularized(CR3BP(MU), x0 + e, span, centers=[EARTH, MOON]).x[-1]
        minus = propagate_regularized(CR3BP(MU), x0 - e, span, centers=[EARTH, MOON]).x[-1]
        numeric[:, j] = (plus - minus) / (2 * h)
    np.testing.assert_allclose(stretched.stm[-1], numeric, rtol=0, atol=1e-5 * scale)


def test_backward_and_time_dependent_models_and_moving_centers() -> None:
    # The four-body model depends on time, which is carried as a state here.
    sun = BCR4BP.from_system(sun_phase_deg=70.0)
    x0 = np.array([1.1, 0.05, 0.02, 0.05, -0.2, 0.01])
    forward = propagate_regularized(sun, x0, (1.0, 4.0), centers=[EARTH, MOON])
    np.testing.assert_allclose(forward.x[-1], propagate(sun, x0, (1.0, 4.0)).x[-1], atol=1e-10)
    back = propagate_regularized(sun, forward.x[-1], (4.0, 1.0), centers=[EARTH, MOON])
    assert back.t[0] == 4.0 and back.t[-1] == 1.0
    np.testing.assert_allclose(back.x[-1], x0, rtol=0, atol=1e-9)
    # A center may move: here one that follows the Moon in a frame where it does not.
    moving = propagate_regularized(sun, x0, (1.0, 4.0), centers=[EARTH, lambda t: MOON])
    np.testing.assert_allclose(moving.x[-1], forward.x[-1], rtol=0, atol=1e-12)


def test_bad_input_is_refused() -> None:
    x0, period = comet(0.5)
    model = TwoBody(1.0)
    with pytest.raises(ValueError, match="at least one center"):
        propagate_regularized(model, x0, (0.0, period), centers=[])
    with pytest.raises(ValueError, match="power"):
        propagate_regularized(model, x0, (0.0, period), centers=[[0, 0, 0]], power=-1.0)
    with pytest.raises(ValueError, match="shape"):
        propagate_regularized(model, x0[:4], (0.0, period), centers=[[0, 0, 0]])
    with pytest.raises(ValueError, match="differ"):
        propagate_regularized(model, x0, (1.0, 1.0), centers=[[0, 0, 0]])
