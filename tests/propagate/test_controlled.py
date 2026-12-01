import math
from typing import Any

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ImpulsiveControl, ThrustWithMass
from orbitect.propagate import (
    PropagationError,
    propagate,
    propagate_control,
    propagate_held,
    propagate_pieces,
)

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


# --- A held control with its sensitivities ----------------------------------------


@pytest.mark.parametrize(
    "vehicle",
    ["acceleration", "mass", "instant burns"],
)
def test_held_control_sensitivities_match_finite_differences(vehicle: str) -> None:
    # The state transition matrix and the sensitivity to the control come from
    # the model's own Jacobians. Check both against central differences over
    # most of a revolution of a halo, under a thrust of about 50 micro-g.
    model: Any
    x0 = HALO
    if vehicle == "acceleration":
        model = AccelerationControl(CR)
    elif vehicle == "mass":
        model, x0 = ThrustWithMass(CR, 3.0), np.append(HALO, 1.0)
    else:
        model = ImpulsiveControl(CR)
    u = np.array([2e-2, -1e-2, 1.5e-2])
    span = (0.3, 2.3)
    times, states, stm, control_stm = propagate_held(model, x0, u, span, t_eval=[1.0, 2.3])
    np.testing.assert_array_equal(times, [1.0, 2.3])
    assert states.shape == (2, x0.size) and stm.shape == (2, x0.size, x0.size)
    assert control_stm.shape == (2, x0.size, 3)
    step = 1e-6

    def end(start: np.ndarray, control: np.ndarray) -> np.ndarray:
        return propagate_held(model, start, control, span)[1][-1]

    by_state = np.column_stack(
        [(end(x0 + d, u) - end(x0 - d, u)) / (2 * step) for d in step * np.eye(x0.size)]
    )
    by_control = np.column_stack(
        [(end(x0, u + d) - end(x0, u - d)) / (2 * step) for d in step * np.eye(3)]
    )
    # Measured 2e-9 and 1e-8 of the largest entry.
    np.testing.assert_allclose(stm[-1], by_state, atol=1e-7 * np.abs(by_state).max())
    np.testing.assert_allclose(control_stm[-1], by_control, atol=1e-7 * np.abs(stm[-1]).max())
    if vehicle == "instant burns":
        # Between burns the control plays no part.
        np.testing.assert_array_equal(control_stm, 0.0)
        skipped = propagate_held(model, x0, u, span, control_sensitivity=False)
        np.testing.assert_array_equal(skipped[3], 0.0)
        np.testing.assert_allclose(skipped[1][-1], states[-1], atol=1e-11)
    else:
        assert np.abs(control_stm[-1]).max() > 0.1


def test_held_control_matches_the_piecewise_propagator_and_validates_inputs() -> None:
    model = AccelerationControl(CR)
    u = np.array([1e-2, 0.0, -2e-2])
    _, held, _, _ = propagate_held(model, HALO, u, (0.0, 1.5))
    _, pieces = propagate_pieces(model, HALO, [0.0, 1.5], [lambda t: u])
    np.testing.assert_allclose(held[-1], pieces[-1], atol=1e-11)
    with pytest.raises(ValueError, match="shape"):
        propagate_held(model, HALO[:5], u, (0.0, 1.0))
    with pytest.raises(ValueError, match="shape"):
        propagate_held(model, HALO, u[:2], (0.0, 1.0))
    # A state that is not a number cannot be flown, and says so.
    with pytest.raises(PropagationError):
        propagate_held(model, np.full(6, np.nan), u, (0.0, 1.0))
