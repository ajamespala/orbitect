"""A model written as equations: its Jacobians come from CasADi and match finite differences."""

import casadi as ca
import numpy as np
import pytest

from orbitect.benchmarks import EquationModel
from orbitect.benchmarks.equations import exp
from orbitect.benchmarks.textbook import goddard


def finite_difference(f, z: np.ndarray, step: float = 1e-6) -> np.ndarray:
    columns = []
    for i in range(z.size):
        dz = np.zeros_like(z)
        dz[i] = step
        columns.append((f(z + dz) - f(z - dz)) / (2.0 * step))
    return np.stack(columns, axis=1)


def test_goddard_jacobians_match_finite_differences() -> None:
    model = goddard().problem.model
    x, u = np.array([1.003, 0.12, 0.8]), np.array([1.7])
    a, b = model.jacobians(0.0, x, u)
    np.testing.assert_allclose(
        a, finite_difference(lambda z: model.rhs(0.0, z, u), x), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        b, finite_difference(lambda z: model.rhs(0.0, x, z), u), rtol=1e-6, atol=1e-8
    )


def test_numbers_and_symbols_give_the_same_rates() -> None:
    model = goddard().problem.model
    x, u = [1.01, 0.05, 0.9], [2.0]
    on_numbers = np.array(model.equations(0.0, x, u), dtype=float)
    np.testing.assert_allclose(model.rhs(0.0, np.array(x), np.array(u)), on_numbers, rtol=1e-14)
    assert isinstance(exp(ca.SX.sym("z")), ca.SX)
    assert exp(0.0) == 1.0


def test_shapes_and_settings_are_checked() -> None:
    model = EquationModel(2, 1, lambda t, x, u: (x[1], u[0]))
    assert (model.state_dim, model.control_dim) == (2, 1)
    assert not hasattr(model, "position_dim")
    with pytest.raises(ValueError, match="expected 2"):
        EquationModel(2, 1, lambda t, x, u: (x[1],))
    with pytest.raises(ValueError, match="position_dim"):
        EquationModel(2, 1, lambda t, x, u: (x[1], u[0]), position_dim=3)
    with pytest.raises(ValueError, match="at least 1"):
        EquationModel(0, 1, lambda t, x, u: ())
