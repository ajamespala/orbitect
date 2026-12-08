"""One commanded control flown in several cases at once."""

import math

import casadi as ca
import numpy as np
import pytest

from orbitect.models.cr3bp import CR3BP
from orbitect.models.scenarios import Case, Cases
from orbitect.models.thrust import AccelerationControl, ImpulsiveControl, ThrustWithMass
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate.controlled import propagate_control

from toy_models import DoubleIntegrator

HALO = load_orbit("halo_l2_southern")
BALLISTIC = CR3BP(HALO.system.mu)
CASES = (
    Case(),
    Case("Strong", thrust=1.03),
    Case("Off", pointing=(0.0, 0.02, -0.01)),
    Case("Out", thrust=0.98, outage=(0.2, 0.3)),
)


def test_a_case_says_what_it_changes() -> None:
    assert Case().nominal
    assert not Case(thrust=1.01).nominal and not Case(delay=0.1).nominal
    assert not Case(outage=(0.0, 1.0)).nominal and not Case(pointing=(0.0, 0.0, 0.01)).nominal
    for wrong in (
        {"thrust": 0.0},
        {"thrust": math.inf},
        {"pointing": (0.1, 0.2)},
        {"delay": -1.0},
        {"outage": (0.0, 0.0)},
    ):
        with pytest.raises(ValueError):
            Case(**wrong)


def test_a_pointing_error_turns_the_thrust_without_shrinking_it() -> None:
    case = Case(thrust=1.05, pointing=(0.0, 0.0, 0.1))
    gain = case.gain(3)
    # A rotation times the thrust factor: orthogonal up to that factor.
    np.testing.assert_allclose(gain @ gain.T, 1.05**2 * np.eye(3), atol=1e-14)
    # About z by 0.1 rad: x turns toward y.
    np.testing.assert_allclose(
        gain @ [1.0, 0.0, 0.0], 1.05 * np.array([math.cos(0.1), math.sin(0.1), 0.0])
    )
    np.testing.assert_array_equal(Case(thrust=0.9).gain(2), 0.9 * np.eye(2))
    with pytest.raises(ValueError, match="three components"):
        Case(pointing=(0.0, 0.0, 0.1)).gain(1)


def test_an_outage_is_exactly_off_inside_and_exactly_on_outside() -> None:
    case = Case(outage=(2.0, 1.0))
    ramp = 0.1
    t = np.array([0.0, 1.99, 2.0, 2.05, 2.1, 2.5, 2.9, 2.95, 3.0, 3.5])
    through = np.array([case.window(float(v), ramp) for v in t])
    np.testing.assert_array_equal(through[[0, 1, 2, 8, 9]], 1.0)
    np.testing.assert_array_equal(through[[4, 5, 6]], 0.0)
    assert through[3] == pytest.approx(0.5) and through[7] == pytest.approx(0.5)
    assert Case().window(1.0, ramp) == 1.0
    # It evaluates on the optimizer's symbols too, to the same values.
    symbol = ca.SX.sym("t")
    function = ca.Function("w", [symbol], [case.window(symbol, ramp)])
    np.testing.assert_allclose([float(function(v)) for v in t], through, atol=1e-15)


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_the_stack_keeps_positions_first_and_round_trips(mass: bool) -> None:
    inner = ThrustWithMass(BALLISTIC, 3.0) if mass else AccelerationControl(BALLISTIC)
    stack = Cases(inner, CASES)
    n = inner.state_dim
    assert stack.count == 4 and stack.state_dim == 4 * n and stack.control_dim == 3
    assert stack.position_dim == 12
    rng = np.random.default_rng(0)
    states = rng.normal(size=(5, 4, n))
    stacked = stack.stack(states)
    np.testing.assert_array_equal(stack.unstack(stacked), states)
    # All positions, then all velocities, then the masses.
    np.testing.assert_array_equal(stacked[:, :12].reshape(5, 4, 3), states[:, :, :3])
    np.testing.assert_array_equal(stacked[:, 12:24].reshape(5, 4, 3), states[:, :, 3:6])
    if mass:
        np.testing.assert_array_equal(stacked[:, 24:], states[:, :, 6])
        assert stack.mass_index == 24 and stack.effort == "magnitude"
    else:
        assert stack.mass_index is None and stack.effort is None
    assert sorted(np.concatenate([stack.columns(i) for i in range(4)])) == list(range(4 * n))
    assert stack.state_names[int(stack.columns(1)[0])] == "Strong: state 0"
    with pytest.raises(IndexError):
        stack.columns(4)
    with pytest.raises(ValueError, match="must end in shape"):
        stack.stack(np.zeros((4, n + 1)))
    lifted = stack.lifted(lambda x: x[0] + 10.0 * x[3], 2)
    assert lifted(list(stacked[0])) == pytest.approx(states[0, 2, 0] + 10.0 * states[0, 2, 3])


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_each_case_flies_the_inner_model_under_its_own_thrust(mass: bool) -> None:
    inner = ThrustWithMass(BALLISTIC, 3.0) if mass else AccelerationControl(BALLISTIC)
    stack = Cases(inner, CASES)
    x0 = np.append(HALO.x0, 1.0) if mass else np.array(HALO.x0)
    states = np.tile(x0, (4, 1)) + 1e-3 * np.arange(4)[:, None]
    u = np.array([0.2, -0.1, 0.3])
    for t in (0.1, 0.35, 0.6):
        rate = stack.unstack(stack.rhs(t, stack.stack(states), u))
        for index, case in enumerate(CASES):
            through = float(case.window(t, stack.ramp))
            delivered = through * case.gain(3) @ u
            if mass:
                paid = through * case.thrust * float(np.linalg.norm(u))
                expected = inner.rhs(t, states[index], delivered, paid)
            else:
                expected = inner.rhs(t, states[index], delivered)
            np.testing.assert_allclose(rate[index], expected, rtol=1e-13, atol=1e-13)
    # The engine that is out at t = 0.35 coasts there, and spends nothing.
    out = stack.unstack(stack.rhs(0.35, stack.stack(states), u))[3]
    coast = (
        inner.rhs(0.35, states[3], np.zeros(3), 0.0)
        if mass
        else inner.rhs(0.35, states[3], np.zeros(3))
    )
    np.testing.assert_allclose(out, coast, atol=1e-14)


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_jacobians_of_the_stack_match_finite_differences(mass: bool) -> None:
    inner = ThrustWithMass(BALLISTIC, 3.0) if mass else AccelerationControl(BALLISTIC)
    stack = Cases(inner, CASES)
    x0 = np.append(HALO.x0, 0.9) if mass else np.array(HALO.x0)
    rng = np.random.default_rng(1)
    x = stack.stack(np.tile(x0, (4, 1)) + 1e-2 * rng.normal(size=(4, inner.state_dim)))
    u = np.array([0.2, -0.1, 0.3])
    t = 0.23  # on the ramp of the outage, where the window has a slope
    A, B = stack.jacobians(t, x, u)
    step = 1e-6
    for j in range(stack.state_dim):
        bump = np.zeros(stack.state_dim)
        bump[j] = step
        slope = (stack.rhs(t, x + bump, u) - stack.rhs(t, x - bump, u)) / (2.0 * step)
        np.testing.assert_allclose(A[:, j], slope, rtol=1e-6, atol=1e-7)
    for j in range(3):
        bump = np.zeros(3)
        bump[j] = step
        slope = (stack.rhs(t, x, u + bump) - stack.rhs(t, x, u - bump)) / (2.0 * step)
        np.testing.assert_allclose(B[:, j], slope, rtol=1e-6, atol=1e-7)
    if mass:
        # Linear in the thrust and in the thrust paid for: f = f0 + B u + e E.
        by_thrust, by_paid = stack.effort_jacobians(t, x)
        paid = 0.7
        rebuilt = stack.rhs(t, x, np.zeros(3), 0.0) + by_thrust @ u + by_paid * paid
        np.testing.assert_allclose(stack.rhs(t, x, u, paid), rebuilt, rtol=1e-12, atol=1e-13)


def test_the_stack_is_flown_by_the_propagator_like_any_model() -> None:
    # Two cases of a double integrator under one unit push for one time unit:
    # the strong engine ends 5 percent further and faster.
    stack = Cases(DoubleIntegrator(), (Case(), Case("Strong", thrust=1.05)))
    times = np.linspace(0.0, 1.0, 5)
    _, states = propagate_control(stack, np.zeros(4), times, np.ones((5, 1)))
    ends = stack.unstack(states[-1])
    np.testing.assert_allclose(ends[0], [0.5, 1.0], rtol=1e-9)
    np.testing.assert_allclose(ends[1], [0.525, 1.05], rtol=1e-9)


def test_what_cannot_be_stacked_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one case"):
        Cases(DoubleIntegrator(), ())
    with pytest.raises(ValueError, match="limited thrust"):
        Cases(ImpulsiveControl(BALLISTIC), (Case(),))
    with pytest.raises(ValueError, match="ramp"):
        Cases(DoubleIntegrator(), (Case(),), ramp=0.0)
    with pytest.raises(ValueError, match="three components"):
        Cases(DoubleIntegrator(), (Case(pointing=(0.0, 0.0, 0.1)),))
    with pytest.raises(ValueError, match="thrust paid for"):
        stack = Cases(ThrustWithMass(BALLISTIC, 3.0), (Case(),))
        stack.equations(0.0, list(np.append(HALO.x0, 1.0)), [0.0, 0.0, 0.0])
