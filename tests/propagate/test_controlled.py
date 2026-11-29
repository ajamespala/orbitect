import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.propagate import propagate, propagate_control

from toy_models import DoubleIntegrator

CR = CR3BP(EARTH_MOON.mu)
HALO = np.array([1.02, 0.0, -0.18, 0.0, -0.09, 0.0])


def test_piecewise_linear_control_integrates_exactly_on_the_double_integrator() -> None:
    # u ramps 0 -> 1 on [0, 1], then 1 -> -1 on [1, 3]. Velocity and position are
    # piecewise polynomials: v(1) = 1/2, x(1) = 1/6; on the second leg with
    # s = t - 1, v = 1/2 + s - s^2 / 2 and x = 1/6 + s / 2 + s^2 / 2 - s^3 / 6.
    t = np.array([0.0, 1.0, 3.0])
    u = np.array([[0.0], [1.0], [-1.0]])
    times, states = propagate_control(DoubleIntegrator(), [0.0, 0.0], t, u)
    np.testing.assert_array_equal(times, t)
    np.testing.assert_allclose(states[1], [1 / 6, 1 / 2], rtol=0, atol=1e-14)
    np.testing.assert_allclose(states[2], [1 / 6 + 1 + 2 - 8 / 6, 1 / 2], rtol=0, atol=1e-14)


def test_samples_add_points_inside_each_interval() -> None:
    t = np.array([0.0, 1.0, 3.0])
    u = np.array([[0.0], [1.0], [-1.0]])
    times, states = propagate_control(DoubleIntegrator(), [0.0, 0.0], t, u, samples=4)
    np.testing.assert_allclose(times, [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3], rtol=0, atol=1e-15)
    assert states.shape == (9, 2)
    # Every fourth state is a node, and the nodes agree with the coarse call.
    _, coarse = propagate_control(DoubleIntegrator(), [0.0, 0.0], t, u)
    np.testing.assert_allclose(states[::4], coarse, rtol=0, atol=1e-14)
    # Velocity at t = 2 (s = 1 on the second leg): 1/2 + 1 - 1/2 = 1.
    assert states[6, 1] == pytest.approx(1.0, abs=1e-14)


def test_zero_control_matches_ballistic_propagation() -> None:
    t = np.linspace(0.0, 2.0, 9)
    _, states = propagate_control(AccelerationControl(CR), HALO, t, np.zeros((9, 3)))
    truth = propagate(CR, HALO, (0.0, 2.0), t_eval=t)
    # Restarting the integrator at each node changes the step sequence, so the two
    # agree to the accumulated per-step tolerance, not bit for bit.
    np.testing.assert_allclose(states, truth.x, rtol=0, atol=1e-11)


def test_constant_control_obeys_the_work_energy_relation() -> None:
    # In the rotating frame a constant acceleration u changes the Jacobi constant
    # at the rate dC/dt = -2 u . v, so C(t) - C(0) = -2 u . (r(t) - r(0)).
    u0 = np.array([0.05, -0.02, 0.01])
    t = np.linspace(0.0, 1.5, 7)
    _, states = propagate_control(AccelerationControl(CR), HALO, t, np.tile(u0, (7, 1)))
    change = CR.jacobi_constant(states) - CR.jacobi_constant(HALO)
    np.testing.assert_allclose(change, -2.0 * (states[:, :3] - HALO[:3]) @ u0, rtol=0, atol=1e-12)


def test_inputs_are_validated() -> None:
    model = DoubleIntegrator()
    with pytest.raises(ValueError, match="strictly increasing"):
        propagate_control(model, [0.0, 0.0], [0.0, 0.0], np.zeros((2, 1)))
    with pytest.raises(ValueError, match="u must have shape"):
        propagate_control(model, [0.0, 0.0], [0.0, 1.0], np.zeros((3, 1)))
    with pytest.raises(ValueError, match="samples"):
        propagate_control(model, [0.0, 0.0], [0.0, 1.0], np.zeros((2, 1)), samples=0)
    assert math.isfinite(
        propagate_control(model, [0.0, 0.0], [0.0, 1.0], np.ones((2, 1)))[1][-1, 0]
    )
