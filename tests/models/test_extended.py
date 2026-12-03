"""Extra states: constants the solver chooses, totals over a flight and a clock."""

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import CR3BP
from orbitect.models.extended import Extended, Total, mass_index, position_dim
from orbitect.models.thrust import AccelerationControl, PowerLimitedThrust, ThrustWithMass
from orbitect.optimize.symbolic import dynamics_function

MU = EARTH_MOON.mu
STATE = np.array([1.02, 0.01, -0.18, 0.01, -0.09, 0.02])
THRUST = np.array([0.3, -0.5, 0.2])


def vehicle() -> Extended:
    """A vehicle with a free exhaust velocity and thrust level, a total and a clock."""
    return Extended(
        build=lambda c: ThrustWithMass(CR3BP(MU), exhaust_velocity=c["Exhaust velocity"]),
        constants={"Exhaust velocity": 2.9, "Thrust level": 0.4},
        totals=(
            Total(
                "Engine-on time", lambda t, x, u, paid, c: paid / c["Thrust level"], "days", 4.34
            ),
        ),
        clock=True,
        control_factor=lambda c: c["Thrust level"],
    )


def test_layout_names_every_state_and_keeps_the_inner_models_roles() -> None:
    model = vehicle()
    assert model.state_dim == 11 and model.control_dim == 3
    assert model.state_names[7:] == ("Exhaust velocity", "Thrust level", "Engine-on time", "Clock")
    assert position_dim(model) == 3 and mass_index(model) == 6 and model.effort == "magnitude"
    assert model.index("Thrust level") == 8
    with pytest.raises(KeyError):
        model.index("Power")
    start = model.start([*STATE, 1.0], t0=0.3, **{"Thrust level": 0.5})
    assert start[7:].tolist() == [2.9, 0.5, 0.0, 0.3]
    assert model.factor(start) == 0.5
    # A plain model: half its state is positions, and anything beyond is the mass.
    plain = ThrustWithMass(CR3BP(MU), 2.9)
    assert position_dim(plain) == 3 and mass_index(plain) == 6
    assert mass_index(AccelerationControl(CR3BP(MU))) is None


def test_rates_are_the_inner_models_at_the_chosen_constants() -> None:
    model = vehicle()
    x = model.start([*STATE, 0.9], t0=0.3)
    rate = model.rhs(0.0, x, THRUST)
    inner = ThrustWithMass(CR3BP(MU), 2.9).rhs(0.3, x[:7], 0.4 * THRUST)
    np.testing.assert_allclose(rate[:7], inner, rtol=1e-14)
    # Constants do not change, the total grows with the throttle, the clock ticks.
    np.testing.assert_allclose(rate[7:], [0.0, 0.0, np.linalg.norm(THRUST), 1.0], rtol=1e-14)
    # Another exhaust velocity changes the propellant flow and nothing else.
    x[7] = 5.8
    np.testing.assert_allclose(model.rhs(0.0, x, THRUST)[6], 0.5 * rate[6], rtol=1e-14)


def test_the_clock_feeds_the_inner_model_its_time() -> None:
    sun = BCR4BP.from_system(EARTH_MOON)
    model = Extended(model=AccelerationControl(sun), clock=True)
    x = model.start(STATE, t0=1.7)
    expected = AccelerationControl(sun).rhs(1.7, STATE, THRUST)
    np.testing.assert_allclose(model.rhs(0.0, x, THRUST)[:6], expected, rtol=1e-14)


@pytest.mark.parametrize("build", [vehicle, None])
def test_jacobians_match_finite_differences(build: object) -> None:
    if build is None:
        model = Extended(
            build=lambda c: PowerLimitedThrust(CR3BP(MU), specific_power=c["Power"]),
            constants={"Power": 0.7},
            totals=(Total("Time near the Moon", lambda t, x, u, paid, c: x[0] * x[0]),),
        )
        x = model.start([*STATE, 0.9])
    else:
        model = vehicle()
        x = model.start([*STATE, 0.9], t0=0.3)
    A, B = model.jacobians(0.0, x, THRUST)
    h = 1e-6
    n = model.state_dim
    A_fd = np.column_stack(
        [
            (model.rhs(0.0, x + h * e, THRUST) - model.rhs(0.0, x - h * e, THRUST)) / (2 * h)
            for e in np.eye(n)
        ]
    )
    B_fd = np.column_stack(
        [
            (model.rhs(0.0, x, THRUST + h * e) - model.rhs(0.0, x, THRUST - h * e)) / (2 * h)
            for e in np.eye(3)
        ]
    )
    np.testing.assert_allclose(A, A_fd, atol=2e-8)
    np.testing.assert_allclose(B, B_fd, atol=2e-8)
    # Linear in the thrust and in the thrust paid for: f = f0 + B u + e E(u).
    B0, e = model.effort_jacobians(0.0, x)
    paid = model.spent(THRUST)
    rebuilt = model.rhs(0.0, x, np.zeros(3), 0.0) + B0 @ THRUST + e * paid
    np.testing.assert_allclose(rebuilt, model.rhs(0.0, x, THRUST), atol=1e-13)


def test_the_optimizer_sees_the_same_equations() -> None:
    model = vehicle()
    x = model.start([*STATE, 0.9], t0=0.3)
    paid = model.spent(THRUST)
    symbolic = np.array(dynamics_function(model)(0.0, x, THRUST, paid)).ravel()
    np.testing.assert_allclose(symbolic, model.rhs(0.0, x, THRUST), rtol=1e-14)


def test_bad_definitions_are_refused() -> None:
    inner = AccelerationControl(CR3BP(MU))
    with pytest.raises(ValueError, match="exactly one"):
        Extended()
    with pytest.raises(ValueError, match="exactly one"):
        Extended(model=inner, build=lambda c: inner)
    with pytest.raises(ValueError, match="distinct"):
        Extended(
            model=inner, constants={"a": 1.0}, totals=(Total("a", lambda t, x, u, p, c: 1.0),)
        )
    with pytest.raises(KeyError):
        Extended(model=inner, constants={"a": 1.0}).start(STATE, b=2.0)
