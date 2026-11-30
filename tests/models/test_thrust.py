import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.bodies import EARTH
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import ControlledModel, Model, SymbolicModel
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import (
    STANDARD_GRAVITY_MS2,
    AccelerationControl,
    ImpulsiveControl,
    OpenLoop,
    PowerLimitedThrust,
    ThrustWithMass,
    exhaust_velocity,
    propellant_mass,
    thrust_at_power,
)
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


# --- Thrust on a vehicle that carries its mass ------------------------------------

EXHAUST = 3.0  # exhaust velocity, in the model's velocity units
MASSES = RNG.uniform(0.5, 1.0, size=20)


@pytest.mark.parametrize("thrusters", ["single", "per_axis"])
@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_mass_model_adds_thrust_over_mass_and_burns_propellant(
    model: SymbolicModel, thrusters: str
) -> None:
    vehicle = ThrustWithMass(model, EXHAUST, thrusters)
    assert isinstance(vehicle, ControlledModel)
    assert (vehicle.state_dim, vehicle.control_dim, vehicle.mass_index) == (7, 3, 6)
    assert vehicle.effort == ("magnitude" if thrusters == "single" else "per_axis")
    for x, u, mass in zip(STATES, CONTROLS, MASSES, strict=True):
        rate = vehicle.rhs(0.0, np.append(x, mass), u)
        ballistic = model.rhs(0.0, x)
        np.testing.assert_allclose(rate[:3], ballistic[:3], rtol=4 * EPS)
        np.testing.assert_allclose(rate[3:6], ballistic[3:] + u / mass, rtol=8 * EPS, atol=8 * EPS)
        paid = np.linalg.norm(u) if thrusters == "single" else np.abs(u).sum()
        assert vehicle.spent(u) == pytest.approx(paid, rel=4 * EPS)
        assert rate[6] == pytest.approx(-paid / EXHAUST, rel=4 * EPS)
        # Thrust paid for can be commanded on its own: opposing thrusters that
        # fire together pay for more than they deliver.
        wasteful = vehicle.rhs(0.0, np.append(x, mass), u, paid + 0.25)
        np.testing.assert_array_equal(wasteful[:6], rate[:6])
        assert wasteful[6] == pytest.approx(-(paid + 0.25) / EXHAUST, rel=4 * EPS)
        # The symbolic form, given the thrust paid for, is the same expression.
        np.testing.assert_allclose(
            vehicle.equations(0.0, [*x, mass], list(u), paid), rate, rtol=8 * EPS, atol=8 * EPS
        )


@pytest.mark.parametrize("thrusters", ["single", "per_axis"])
@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_mass_model_jacobians_match_finite_differences(
    model: SymbolicModel, thrusters: str
) -> None:
    # The thrust paid for has a kink at zero thrust, so a complex step does not
    # apply. Central differences with step h have error O(h^2) plus rounding
    # eps / h: about 1e-10 relative at h = 1e-6 on these order-one states.
    vehicle = ThrustWithMass(model, EXHAUST, thrusters)
    h = 1e-6
    for x, u, mass in zip(STATES[:8], CONTROLS[:8], MASSES[:8], strict=True):
        state = np.append(x, mass)
        A, B = vehicle.jacobians(0.0, state, u)
        for j in range(7):
            step = np.zeros(7)
            step[j] = h
            slope = (vehicle.rhs(0.0, state + step, u) - vehicle.rhs(0.0, state - step, u)) / (
                2 * h
            )
            np.testing.assert_allclose(A[:, j], slope, rtol=1e-7, atol=1e-8)
        for j in range(3):
            step = np.zeros(3)
            step[j] = h
            slope = (vehicle.rhs(0.0, state, u + step) - vehicle.rhs(0.0, state, u - step)) / (
                2 * h
            )
            np.testing.assert_allclose(B[:, j], slope, rtol=1e-7, atol=1e-8)
        # The dynamics are linear in the thrust and in the thrust paid for.
        linear, paid_rate = vehicle.effort_jacobians(0.0, state)
        np.testing.assert_allclose(linear[3:6], np.eye(3) / mass, rtol=4 * EPS)
        np.testing.assert_array_equal(paid_rate[:6], 0.0)
        assert paid_rate[6] == pytest.approx(-1.0 / EXHAUST)
        np.testing.assert_allclose(
            vehicle.rhs(0.0, state, u, 0.7),
            vehicle.rhs(0.0, state, np.zeros(3), 0.0) + linear @ u + 0.7 * paid_rate,
            rtol=1e-13,
            atol=1e-13,
        )


def test_mass_model_reproduces_the_rocket_equation() -> None:
    # In two-body motion far from the planet gravity is negligible over a short
    # burn; a steady thrust then changes the speed by ve ln(m0 / m), whatever the
    # thrust level. Here the check is exact because it compares the velocity
    # gained with the same burn flown without gravity's change: the mass history.
    vehicle = ThrustWithMass(TwoBody(), EXHAUST, "single")
    thrust = np.array([0.02, 0.0, 0.0])
    flown = propagate(
        OpenLoop(vehicle, lambda t: thrust), [40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (0.0, 5.0)
    )
    final_mass = flown.x[-1, 6]
    # The mass falls at |thrust| / ve exactly.
    assert final_mass == pytest.approx(1.0 - 5.0 * 0.02 / EXHAUST, rel=1e-13)
    # Gravity at 40 radii pulls back at 1 / 1600; the rest is the rocket equation.
    gained = flown.x[-1, 3] + 5.0 / 1600.0
    assert gained == pytest.approx(EXHAUST * math.log(1.0 / final_mass), rel=1e-3)


def test_mass_model_is_validated() -> None:
    with pytest.raises(ValueError, match="exhaust_velocity"):
        ThrustWithMass(CR, 0.0)
    with pytest.raises(ValueError, match="thrusters"):
        ThrustWithMass(CR, EXHAUST, "both")

    class Odd:
        state_dim = 5

    with pytest.raises(ValueError, match="as many velocities"):
        ThrustWithMass(Odd(), EXHAUST)  # type: ignore[arg-type]


# --- An electric engine at constant power ------------------------------------------

POWER = 0.7


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_constant_power_model_burns_propellant_as_thrust_squared(model: SymbolicModel) -> None:
    vehicle = PowerLimitedThrust(model, POWER)
    assert isinstance(vehicle, ControlledModel)
    assert (vehicle.state_dim, vehicle.control_dim, vehicle.mass_index) == (7, 3, 6)
    assert vehicle.effort == "energy"
    for x, u, mass in zip(STATES, CONTROLS, MASSES, strict=True):
        rate = vehicle.rhs(0.0, np.append(x, mass), u)
        ballistic = model.rhs(0.0, x)
        np.testing.assert_allclose(rate[:3], ballistic[:3], rtol=4 * EPS)
        np.testing.assert_allclose(rate[3:6], ballistic[3:] + u / mass, rtol=8 * EPS, atol=8 * EPS)
        assert vehicle.spent(u) == pytest.approx(0.5 * u @ u, rel=4 * EPS)
        assert rate[6] == pytest.approx(-(u @ u) / (2.0 * POWER), rel=4 * EPS)
        np.testing.assert_allclose(
            vehicle.equations(0.0, [*x, mass], list(u)), rate, rtol=8 * EPS, atol=8 * EPS
        )


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_constant_power_jacobians_match_finite_differences(model: SymbolicModel) -> None:
    # Central differences with step h have error O(h^2) plus rounding eps / h:
    # about 1e-10 relative at h = 1e-6 on these order-one states.
    vehicle = PowerLimitedThrust(model, POWER)
    h = 1e-6
    for x, u, mass in zip(STATES[:8], CONTROLS[:8], MASSES[:8], strict=True):
        state = np.append(x, mass)
        A, B = vehicle.jacobians(0.0, state, u)
        for j in range(7):
            step = np.zeros(7)
            step[j] = h
            slope = (vehicle.rhs(0.0, state + step, u) - vehicle.rhs(0.0, state - step, u)) / (
                2 * h
            )
            np.testing.assert_allclose(A[:, j], slope, rtol=1e-7, atol=1e-8)
        for j in range(3):
            step = np.zeros(3)
            step[j] = h
            slope = (vehicle.rhs(0.0, state, u + step) - vehicle.rhs(0.0, state, u - step)) / (
                2 * h
            )
            np.testing.assert_allclose(B[:, j], slope, rtol=1e-7, atol=1e-8)
        # The dynamics are linear in the thrust and in the thrust energy.
        linear, paid_rate = vehicle.effort_jacobians(0.0, state)
        np.testing.assert_allclose(
            vehicle.rhs(0.0, state, u, 0.7),
            vehicle.rhs(0.0, state, np.zeros(3), 0.0) + linear @ u + 0.7 * paid_rate,
            rtol=1e-13,
            atol=1e-13,
        )


def test_constant_power_mass_follows_the_acceleration_squared() -> None:
    # Along any flight 1 / m grows by the integral of a^2 / (2 p), a = u / m the
    # acceleration. Steady thrust far from the planet: m falls at u^2 / (2 p).
    vehicle = PowerLimitedThrust(TwoBody(), POWER)
    thrust = np.array([0.03, -0.02, 0.01])
    flown = propagate(
        OpenLoop(vehicle, lambda t: thrust), [40.0, 0.0, 0.0, 0.0, 0.1, 0.0, 1.0], (0.0, 5.0)
    )
    assert flown.x[-1, 6] == pytest.approx(
        1.0 - 5.0 * (thrust @ thrust) / (2.0 * POWER), rel=1e-13
    )


def test_constant_power_model_is_validated() -> None:
    with pytest.raises(ValueError, match="specific_power"):
        PowerLimitedThrust(CR, 0.0)

    class Odd:
        state_dim = 5

    with pytest.raises(ValueError, match="as many velocities"):
        PowerLimitedThrust(Odd(), POWER)  # type: ignore[arg-type]


def test_engine_helpers() -> None:
    # 300 s of specific impulse is 2,941.995 m/s of exhaust velocity.
    assert exhaust_velocity(300.0) == pytest.approx(300.0 * STANDARD_GRAVITY_MS2)
    assert pytest.approx(9.80665) == STANDARD_GRAVITY_MS2
    # 5 kW at 60 percent into a 20 km/s jet: T = 2 * 0.6 * 5000 / 20000 = 0.3 N.
    assert thrust_at_power(5000.0, 20000.0, 0.6) == pytest.approx(0.3)
    for bad in ((0.0, 2e4, 1.0), (5e3, 0.0, 1.0), (5e3, 2e4, 0.0), (5e3, 2e4, 1.2)):
        with pytest.raises(ValueError):
            thrust_at_power(*bad)
    with pytest.raises(ValueError):
        exhaust_velocity(0.0)
    # W/kg is m^2/s^3: an acceleration times a velocity.
    one = units.specific_power_to_nd(1.0)
    assert one == pytest.approx(
        float(units.accel_to_nd(1e-3)) * float(units.velocity_to_nd(1e-3)), rel=1e-14
    )
    assert units.specific_power_to_wkg(one) == pytest.approx(1.0, rel=1e-14)


# --- Burns that act in an instant ---------------------------------------------------


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_instant_burns_change_velocity_and_nothing_else(model: SymbolicModel) -> None:
    vehicle = ImpulsiveControl(model)
    assert isinstance(vehicle, ControlledModel)
    assert vehicle.impulsive
    assert (vehicle.state_dim, vehicle.control_dim) == (6, 3)
    np.testing.assert_array_equal(vehicle.kick_matrix, np.vstack([np.zeros((3, 3)), np.eye(3)]))
    for x, u in zip(STATES, CONTROLS, strict=True):
        np.testing.assert_array_equal(vehicle.kick(x, u), [*x[:3], *(x[3:] + u)])
        # Between burns the vehicle coasts, whatever control is passed.
        np.testing.assert_array_equal(vehicle.rhs(0.0, x, u), model.rhs(0.0, x))
        np.testing.assert_array_equal(vehicle.rhs(0.0, x), model.rhs(0.0, x))
        A, B = vehicle.jacobians(0.0, x, u)
        np.testing.assert_array_equal(A, model.jacobian(0.0, x))
        np.testing.assert_array_equal(B, np.zeros((6, 3)))
        np.testing.assert_allclose(
            vehicle.equations(0.0, list(x), list(u)), model.rhs(0.0, x), rtol=8 * EPS, atol=8 * EPS
        )


def test_instant_burn_model_is_validated() -> None:
    class Odd:
        state_dim = 5

    with pytest.raises(ValueError, match="as many velocities"):
        ImpulsiveControl(Odd())  # type: ignore[arg-type]
