"""State transition tensors: the flow's expansion past the matrix."""

from dataclasses import dataclass

import numpy as np
import pytest
from scipy.linalg import expm

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ThrustWithMass
from orbitect.propagate import FlowExpansion, flow_expansion, propagate, propagate_held
from orbitect.verify.benchmarks import escape_problem

CR = CR3BP(EARTH_MOON.mu)
HALO = np.array([1.02, 0.0, -0.18, 0.0, -0.09, 0.0])
# A point on the catalog's southern L2 halo, the reference orbit.
ON_ORBIT = np.array(escape_problem().x0[:6])


@dataclass(frozen=True)
class Squared:
    """dx/dt = x^2, whose flow is x0 / (1 - x0 t)."""

    state_dim: int = 1

    def equations(self, t, x):
        return (x[0] * x[0],)


@dataclass(frozen=True)
class Spring:
    """A linear spring: every tensor past the matrix is zero."""

    state_dim: int = 2

    def equations(self, t, x):
        return x[1], -4.0 * x[0]


@dataclass(frozen=True)
class Parabola:
    """x1 stays, x2 grows as x1^2: a flow that is exactly quadratic in its start."""

    state_dim: int = 2

    def equations(self, t, x):
        return 0.0 * x[0], x[0] * x[0]


def test_a_flow_with_a_closed_form() -> None:
    x0, t = 0.4, 1.5
    flow = flow_expansion(Squared(), [x0], (0.0, t), order=3)
    assert isinstance(flow, FlowExpansion) and flow.order == 3
    left = 1.0 - x0 * t
    assert flow.xf[0] == pytest.approx(x0 / left, rel=1e-11)
    assert flow.stm[0, 0] == pytest.approx(1.0 / left**2, rel=1e-10)
    assert flow.tensors[1][0, 0, 0] == pytest.approx(2.0 * t / left**3, rel=1e-10)
    assert flow.tensors[2][0, 0, 0, 0] == pytest.approx(6.0 * t**2 / left**4, rel=1e-10)
    # Backward in time too.
    back = flow_expansion(Squared(), [x0], (0.0, -t), order=2)
    assert back.tensors[1][0, 0, 0] == pytest.approx(-2.0 * t / (1.0 + x0 * t) ** 3, rel=1e-10)


def test_a_linear_flow_has_nothing_past_the_matrix() -> None:
    flow = flow_expansion(Spring(), [1.0, 0.5], (0.0, 2.0), order=3)
    np.testing.assert_allclose(
        flow.stm, expm(2.0 * np.array([[0.0, 1.0], [-4.0, 0.0]])), atol=1e-11
    )
    assert np.abs(flow.tensors[1]).max() < 1e-12 and np.abs(flow.tensors[2]).max() < 1e-12
    np.testing.assert_allclose(
        flow.predict([0.3, -0.2]), flow.stm @ [0.3, -0.2] + flow.xf, atol=1e-12
    )


def _by_differences(model, x0, span, order, step, control=None):
    """The tensor of one order higher, by central differences of the one below."""
    n = len(x0)
    columns = []
    for c in range(n):
        shift = np.zeros(n)
        shift[c] = step
        above = flow_expansion(model, x0 + shift, span, order=order, control=control)
        below = flow_expansion(model, x0 - shift, span, order=order, control=control)
        columns.append((above.tensors[-1] - below.tensors[-1]) / (2.0 * step))
    return np.stack(columns, axis=-1)


def test_three_body_tensors_match_differences_of_the_one_below() -> None:
    span = (0.0, 0.8)
    flow = flow_expansion(CR, HALO, span, order=3)
    # The matrix is the propagator's own.
    np.testing.assert_allclose(
        flow.stm, propagate(CR, HALO, span, stm=True).stm[-1], rtol=1e-9, atol=1e-9
    )
    second, third = flow.tensors[1], flow.tensors[2]
    scale2, scale3 = np.abs(second).max(), np.abs(third).max()
    # Central differences with a step of 1e-6 resolve about six digits of
    # the largest entry; their error falls as the step squared.
    np.testing.assert_allclose(
        second, _by_differences(CR, HALO, span, 1, 1e-6), atol=1e-6 * scale2
    )
    np.testing.assert_allclose(third, _by_differences(CR, HALO, span, 2, 1e-6), atol=1e-6 * scale3)
    # Symmetric in the start indices.
    np.testing.assert_allclose(second, second.transpose(0, 2, 1), atol=1e-9 * scale2)
    np.testing.assert_allclose(third, third.transpose(0, 2, 1, 3), atol=1e-9 * scale3)
    np.testing.assert_allclose(third, third.transpose(0, 3, 2, 1), atol=1e-9 * scale3)


def test_each_order_buys_a_power_of_the_displacement() -> None:
    # Doubling the displacement multiplies the error of the expansion by two
    # to the power of the order plus one: 4, 8 and 16.
    span = (0.0, 2.0)
    flow = flow_expansion(CR, HALO, span, order=3)
    direction = np.array([1.0, -0.5, 0.3, 0.2, 0.4, -0.1])
    direction /= np.linalg.norm(direction)
    errors = {}
    for size in (1e-4, 2e-4):
        truth = propagate(CR, HALO + size * direction, span).x[-1]
        errors[size] = [
            np.linalg.norm(flow.predict(size * direction, order=k) - truth) for k in (1, 2, 3)
        ]
    for k in (1, 2, 3):
        gain = errors[2e-4][k - 1] / errors[1e-4][k - 1]
        assert gain == pytest.approx(2.0 ** (k + 1), rel=0.1)
    assert errors[1e-4][0] > 100.0 * errors[1e-4][1] > 1e4 * errors[1e-4][2]


def test_a_long_coast_from_the_halo_where_the_matrix_alone_falls_short() -> None:
    # Six time units from the reference halo with no thrust at all, 26 days
    # and nearly two revolutions: the kind of flight a cheap departure rides.
    # A start tens of kilometres off ends hundreds away; the matrix places it
    # to within kilometres and the second order to within a tenth of that.
    span = (0.0, 6.0)
    flow = flow_expansion(CR, ON_ORBIT, span, order=2)
    direction = np.array([1.0, -0.5, 0.3, 0.2, 0.4, -0.1])
    direction /= np.linalg.norm(direction)
    errors = {}
    for size in (5e-5, 1e-4):
        truth = propagate(CR, ON_ORBIT + size * direction, span).x[-1]
        errors[size] = [
            np.linalg.norm((flow.predict(size * direction, order=k) - truth)[:3]) for k in (1, 2)
        ]
    assert errors[1e-4][0] / errors[5e-5][0] == pytest.approx(4.0, rel=0.2)
    assert errors[1e-4][1] / errors[5e-5][1] == pytest.approx(8.0, rel=0.3)
    assert errors[1e-4][1] < 0.1 * errors[1e-4][0]


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_a_hard_burn_with_and_without_the_vehicles_mass(mass: bool) -> None:
    # A direct case: thrust held at fifty times the reference engine's for a
    # fifth of a time unit, about a day. The tensors are of the flow under
    # that thrust, and with the mass in the model it is one more state.
    model = ThrustWithMass(CR, 3.0) if mass else AccelerationControl(CR)
    start = np.append(HALO, 1.0) if mass else HALO
    push = np.array([0.15, -0.1, 0.05])
    span = (0.0, 0.2)
    flow = flow_expansion(model, start, span, order=2, control=push)
    _, states, stm, _ = propagate_held(model, start, push, span)
    np.testing.assert_allclose(flow.xf, states[-1], atol=1e-10)
    np.testing.assert_allclose(flow.stm, stm[-1], atol=1e-9)
    second = flow.tensors[1]
    by_differences = _by_differences(model, start, span, 1, 1e-6, control=push)
    np.testing.assert_allclose(second, by_differences, atol=1e-7 * np.abs(second).max())
    if mass:
        # A lighter vehicle is pushed harder by the same thrust: the end
        # velocity depends on the starting mass, to second order too.
        assert np.abs(second[3:6, 6, 6]).max() > 1e-3
    shift = 1e-3 * np.ones(start.size)
    truth = propagate_held(model, start + shift, push, span)[1][-1]
    first_error = np.linalg.norm(flow.predict(shift, order=1) - truth)
    second_error = np.linalg.norm(flow.predict(shift) - truth)
    assert second_error < 0.05 * first_error


def test_gaussian_moments_of_an_exactly_quadratic_flow() -> None:
    # x2(t) = x2 + t x1^2. For x1 Gaussian with mean m and deviation s the end
    # has mean x2 + t (m^2 + s^2) and variance t^2 (4 m^2 s^2 + 2 s^4), and
    # the second-order formulas are exact.
    m, s, t = 0.7, 0.2, 3.0
    flow = flow_expansion(Parabola(), [m, 0.1], (0.0, t), order=2)
    mean, spread = flow.gaussian(np.diag([s * s, 0.0]))
    assert mean[1] == pytest.approx(0.1 + t * (m * m + s * s), rel=1e-10)
    assert spread[1, 1] == pytest.approx(t * t * (4 * m * m * s * s + 2 * s**4), rel=1e-10)
    assert spread[0, 1] == pytest.approx(2 * t * m * s * s, rel=1e-10)
    linear, flat = flow_expansion(Parabola(), [m, 0.1], (0.0, t), order=1).gaussian(
        np.diag([s * s, 0.0])
    )
    assert linear[1] == pytest.approx(0.1 + t * m * m, rel=1e-10)
    assert flat[1, 1] == pytest.approx(t * t * 4 * m * m * s * s, rel=1e-10)


def test_the_mean_of_a_cloud_leaves_the_reference() -> None:
    # A cloud of starts around a point on the halo, 20 km and 2 cm/s in each
    # direction, coasted three time units. The starts come in opposite pairs,
    # so the first-order spread cancels in the cloud's mean and what is left
    # is the bend of the flow: the second-order mean follows it, and the
    # first-order mean stays on the reference.
    span = (0.0, 3.0)
    sigma = np.array([5e-5] * 3 + [2e-5] * 3)
    flow = flow_expansion(CR, ON_ORBIT, span, order=2)
    rng = np.random.default_rng(7)
    half = sigma * rng.standard_normal((150, 6))
    ends = np.array(
        [
            propagate(CR, ON_ORBIT + step, span, rtol=1e-11, atol=1e-11).x[-1]
            for step in np.vstack([half, -half])
        ]
    )
    mean, spread = flow.gaussian(np.diag(sigma**2))
    off_reference = np.linalg.norm(ends.mean(axis=0) - flow.xf)
    off_second = np.linalg.norm(ends.mean(axis=0) - mean)
    assert off_second < 0.3 * off_reference
    # The cloud's size is close to the linear one at this spread.
    assert np.trace(spread) == pytest.approx(np.trace(np.cov(ends.T)), rel=0.2)


def test_what_cannot_be_expanded_is_refused() -> None:
    with pytest.raises(ValueError, match="order must be 1, 2 or 3"):
        flow_expansion(CR, HALO, (0.0, 1.0), order=4)
    with pytest.raises(ValueError, match="6 finite values"):
        flow_expansion(CR, HALO[:5], (0.0, 1.0))
    with pytest.raises(ValueError, match="needs the control held"):
        flow_expansion(AccelerationControl(CR), HALO, (0.0, 1.0))
    with pytest.raises(ValueError, match="3 components"):
        flow_expansion(AccelerationControl(CR), HALO, (0.0, 1.0), control=[0.1, 0.0])
    flow = flow_expansion(CR, HALO, (0.0, 0.5), order=1)
    with pytest.raises(ValueError, match="between 1 and 1"):
        flow.predict(np.zeros(6), order=2)
    with pytest.raises(ValueError, match="6 components"):
        flow.predict(np.zeros(5))
    with pytest.raises(ValueError, match="shape \\(6, 6\\)"):
        flow.gaussian(np.eye(5))
