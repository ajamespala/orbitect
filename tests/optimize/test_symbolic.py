"""The optimizer's symbolic dynamics are the propagator's dynamics."""

import casadi as ca
import numpy as np
import pytest

from orbitect.core.bodies import EARTH
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import SymbolicModel
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.models.two_body import J2, TwoBody
from orbitect.optimize.symbolic import dynamics_function, split

from tolerances import EPS

BALLISTIC = [CR3BP(EARTH_MOON.mu), TwoBody(), J2.for_body(EARTH)]
RNG = np.random.default_rng(11)
STATES = np.hstack([RNG.uniform(1.0, 2.0, size=(20, 3)), RNG.uniform(-1.0, 1.0, size=(20, 3))])
CONTROLS = RNG.uniform(-0.5, 0.5, size=(20, 3))


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_symbolic_function_equals_numeric_rhs(model: SymbolicModel) -> None:
    controlled = AccelerationControl(model)
    f = dynamics_function(controlled)
    assert (f.size1_in("x"), f.size1_in("u"), f.size1_out("xdot")) == (6, 3, 6)
    for x, u in zip(STATES, CONTROLS, strict=True):
        # Same expressions, evaluated by CasADi and by NumPy: round-off only.
        np.testing.assert_allclose(
            np.array(f(0.0, x, u)).ravel(), controlled.rhs(0.0, x, u), rtol=8 * EPS, atol=8 * EPS
        )


@pytest.mark.parametrize("model", BALLISTIC, ids=lambda m: type(m).__name__)
def test_automatic_jacobians_equal_the_analytic_ones(model: SymbolicModel) -> None:
    controlled = AccelerationControl(model)
    f = dynamics_function(controlled)
    t, x, u = ca.SX.sym("t"), ca.SX.sym("x", 6), ca.SX.sym("u", 3)
    jac = ca.Function(
        "jacobians", [t, x, u], [ca.jacobian(f(t, x, u), x), ca.jacobian(f(t, x, u), u)]
    )
    for xv, uv in zip(STATES, CONTROLS, strict=True):
        A_ad, B_ad = (np.array(m) for m in jac(0.0, xv, uv))
        A, B = controlled.jacobians(0.0, xv, uv)
        scale = np.abs(A).max()
        np.testing.assert_allclose(A_ad, A, rtol=0, atol=64 * EPS * scale)
        np.testing.assert_array_equal(B_ad, B)


def test_wrong_number_of_equations_is_rejected() -> None:
    class Broken:
        state_dim = 6
        control_dim = 3

        def equations(self, t: object, x: list, u: list) -> tuple:
            return tuple(x[:5])

    with pytest.raises(ValueError, match="5 components"):
        dynamics_function(Broken())  # type: ignore[arg-type]


def test_jacobi_expression_is_the_jacobi_constant_for_numbers_and_symbols() -> None:
    cr = CR3BP(EARTH_MOON.mu)
    x = ca.SX.sym("x", 6)
    symbolic = ca.Function("C", [x], [cr.jacobi_expression(split(x))])
    for state in STATES:
        expected = float(cr.jacobi_constant(state))
        assert cr.jacobi_expression(list(state)) == pytest.approx(expected, rel=4 * EPS)
        assert float(symbolic(state)) == pytest.approx(expected, rel=16 * EPS)
