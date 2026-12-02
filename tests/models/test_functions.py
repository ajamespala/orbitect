"""Elementary functions that evaluate on numbers and on CasADi symbols alike."""

import casadi as ca
import numpy as np
import pytest

from orbitect.models import functions

CASES = [
    (functions.sin, np.sin, np.cos),
    (functions.cos, np.cos, lambda v: -np.sin(v)),
    (functions.exp, np.exp, np.exp),
    (functions.log, np.log, lambda v: 1.0 / v),
    (functions.sqrt, np.sqrt, lambda v: 0.5 / np.sqrt(v)),
    (functions.tanh, np.tanh, lambda v: 1.0 - np.tanh(v) ** 2),
]


@pytest.mark.parametrize(("function", "expected", "slope"), CASES)
def test_same_value_on_every_kind_of_number(function, expected, slope) -> None:
    value = 0.7
    assert function(value) == expected(value)
    np.testing.assert_array_equal(
        function(np.array([0.2, value])), expected(np.array([0.2, value]))
    )
    # A complex step gives the derivative with no subtraction.
    assert np.imag(function(value + 1e-30j)) / 1e-30 == pytest.approx(slope(value), rel=1e-14)
    for symbol in (ca.SX.sym("v"), ca.MX.sym("v")):
        expression = function(symbol)
        assert functions.is_symbolic(expression)
        evaluate = ca.Function("f", [symbol], [expression, ca.jacobian(expression, symbol)])
        got, got_slope = (float(v) for v in evaluate(value))
        assert got == pytest.approx(expected(value), rel=1e-15)
        assert got_slope == pytest.approx(slope(value), rel=1e-14)


def test_numbers_and_arrays_are_not_symbolic() -> None:
    assert not functions.is_symbolic(1.0)
    assert not functions.is_symbolic(np.ones(3))
    assert functions.is_symbolic(ca.DM(1.0))
