import math

import numpy as np
import pytest

from orbitect.core.bodies import EARTH
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import ControlledModel, Model, SymbolicModel
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, OpenLoop, propellant_mass
from orbitect.models.two_body import J2, TwoBody
from orbitect.propagate import propagate

from tolerances import EPS

CR = CR3BP(EARTH_MOON.mu)
BALLISTIC = [CR, TwoBody(), J2.for_body(EARTH)]
RNG = np.random.default_rng(7)
# States one to two units from the origin: clear of the CR3BP primaries and outside
# the unit-radius body of the canonical two-body models.
STATES = np.hstack([RNG.uniform(1.0, 2.0, size=(20, 3)), RNG.uniform(-1.0, 1.0, size=(20, 3))])
CONTROLS = RNG.uniform(-0.5, 0.5, size=(20, 3))


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_shipped_models_are_symbolic_and_equations_reproduce_rhs(model: SymbolicModel) -> None:
    assert isinstance(model, SymbolicModel)
    # rhs evaluates the same expressions on arrays, so floats agree to round-off.
    for x in STATES:
        np.testing.assert_allclose(
            model.equations(0.0, list(x)), model.rhs(0.0, x), rtol=4 * EPS, atol=4 * EPS
        )


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_control_adds_to_the_velocity_rates_only(model: SymbolicModel) -> None:
    controlled = AccelerationControl(model)
    assert isinstance(controlled, ControlledModel)
    assert (controlled.state_dim, controlled.control_dim) == (6, 3)
    for x, u in zip(STATES, CONTROLS, strict=True):
        diff = controlled.rhs(0.0, x, u) - model.rhs(0.0, x)
        np.testing.assert_array_equal(diff[:3], 0.0)
        np.testing.assert_allclose(diff[3:], u, rtol=0, atol=8 * EPS)
        np.testing.assert_array_equal(controlled.rhs(0.0, x, np.zeros(3)), model.rhs(0.0, x))
        np.testing.assert_allclose(
            controlled.equations(0.0, list(x), list(u)),
            controlled.rhs(0.0, x, u),
            rtol=4 * EPS,
            atol=4 * EPS,
        )


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_jacobians_match_complex_step(model: SymbolicModel) -> None:
    # The equations are analytic in their arguments, so a complex step of 1e-30
    # gives derivatives to round-off with no subtraction error.
    controlled = AccelerationControl(model)
    h = 1e-30
    for x, u in zip(STATES[:8], CONTROLS[:8], strict=True):
        A, B = controlled.jacobians(0.0, x, u)
        z = np.concatenate([x, u]).astype(complex)
        full = np.empty((6, 9))
        for j in range(9):
            zc = z.copy()
            zc[j] += 1j * h
            full[:, j] = np.imag(np.array(controlled.equations(0.0, zc[:6], zc[6:]))) / h
        scale = np.abs(full).max()
        np.testing.assert_allclose(A, full[:, :6], rtol=0, atol=64 * EPS * scale)
        np.testing.assert_allclose(B, full[:, 6:], rtol=0, atol=64 * EPS * scale)


def test_rejects_models_without_position_and_velocity() -> None:
    class Scalar:
        state_dim = 1

    with pytest.raises(ValueError, match="6 components"):
        AccelerationControl(Scalar())  # type: ignore[arg-type]


def test_open_loop_is_a_model_and_matches_constant_acceleration() -> None:
    # With gravity switched off by distance this would be hard to check, so use the
    # exact relation instead: a constant control changes the two-body energy at the
    # rate u . v, and OpenLoop must pass the time through to the control.
    controlled = AccelerationControl(TwoBody())
    u0 = np.array([0.01, -0.02, 0.005])
    flown = OpenLoop(controlled, lambda t: u0 * math.cos(t))
    assert isinstance(flown, Model)
    x0 = np.array([1.2, 0.0, 0.1, 0.0, 0.95, 0.0])
    np.testing.assert_array_equal(flown.rhs(0.5, x0), controlled.rhs(0.5, x0, u0 * math.cos(0.5)))
    np.testing.assert_array_equal(flown.jacobian(0.5, x0), TwoBody().jacobian(0.5, x0))

    # Energy rate: dE/dt = u(t) . v. Integrate it as a seventh state and compare.
    class WithWork:
        state_dim = 7

        def rhs(self, t: float, y: np.ndarray) -> np.ndarray:
            return np.append(flown.rhs(t, y[:6]), u0 * math.cos(t) @ y[3:6])

        def jacobian(self, t: float, y: np.ndarray) -> np.ndarray:
            raise NotImplementedError

    traj = propagate(WithWork(), np.append(x0, 0.0), (0.0, 3.0))
    energy = TwoBody().energy(traj.x[:, :6])
    np.testing.assert_allclose(energy - energy[0], traj.x[:, 6], rtol=0, atol=1e-12)


def test_zero_control_reproduces_ballistic_propagation() -> None:
    x0 = np.array([1.02, 0.0, -0.18, 0.0, -0.09, 0.0])
    flown = OpenLoop(AccelerationControl(CR), lambda t: np.zeros(3))
    a = propagate(flown, x0, (0.0, 2.0), stm=True)
    b = propagate(CR, x0, (0.0, 2.0), stm=True)
    np.testing.assert_array_equal(a.x[-1], b.x[-1])
    assert a.stm is not None and b.stm is not None
    np.testing.assert_array_equal(a.stm[-1], b.stm[-1])


def test_propellant_mass_is_the_rocket_equation() -> None:
    # Thesis Table 3.4: 264.7 m/s on 1,000 kg at 3,000 m/s exhaust velocity is
    # 84.4 kg, quoted to three figures (the formula gives 84.45).
    assert propellant_mass(264.7, 1000.0, 3000.0) == pytest.approx(84.4, abs=0.06)
    # Burning ve * ln(2) halves the mass; a small delta-v costs m0 * dv / ve.
    assert propellant_mass(3000.0 * math.log(2.0), 500.0, 3000.0) == pytest.approx(
        250.0, rel=1e-14
    )
    assert propellant_mass(1e-6, 1000.0, 3000.0) == pytest.approx(1e-6 / 3.0, rel=1e-9)
    assert propellant_mass(0.0, 1000.0, 3000.0) == 0.0
    for bad in ((-1.0, 1000.0, 3000.0), (1.0, 0.0, 3000.0), (1.0, 1000.0, 0.0)):
        with pytest.raises(ValueError):
            propellant_mass(*bad)
