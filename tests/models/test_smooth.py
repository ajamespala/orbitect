"""Smooth stand-ins for steps, signs and absolute values: values, limits and slopes."""

import casadi as ca
import numpy as np
import pytest

from orbitect.models.smooth import (
    clip,
    smooth_abs,
    smooth_max,
    smooth_min,
    smooth_sign,
    smooth_step,
)

XS = np.linspace(-3.0, 3.0, 61)
WIDTH = 0.4

ONE_ARGUMENT = {
    "step": lambda x, w: smooth_step(x, w),
    "compact step": lambda x, w: smooth_step(x, w, compact=True),
    "sign": smooth_sign,
    "abs": smooth_abs,
    "max with 0.3": lambda x, w: smooth_max(x, 0.3, w),
    "min with 0.3": lambda x, w: smooth_min(x, 0.3, w),
}


def test_values_at_the_points_that_define_them() -> None:
    assert smooth_step(0.0, WIDTH) == 0.5
    assert smooth_step(0.0, WIDTH, compact=True) == 0.5
    assert smooth_sign(0.0, WIDTH) == 0.0
    assert smooth_abs(0.0, WIDTH) == 0.0
    # The compact step is exactly 0 and 1 beyond its width; the tanh step is
    # 12 percent short at one width and under a part in a thousand at four.
    assert smooth_step(-WIDTH, WIDTH, compact=True) == 0.0
    assert smooth_step(WIDTH, WIDTH, compact=True) == 1.0
    assert smooth_step(-5.0, WIDTH, compact=True) == 0.0
    assert smooth_step(WIDTH, WIDTH) == pytest.approx(0.8808, abs=1e-4)
    assert 1.0 - smooth_step(4 * WIDTH, WIDTH) < 1e-3
    # Symmetries.
    np.testing.assert_allclose(smooth_step(XS, WIDTH) + smooth_step(-XS, WIDTH), 1.0, rtol=1e-15)
    np.testing.assert_allclose(
        smooth_step(XS, WIDTH, compact=True) + smooth_step(-XS, WIDTH, compact=True),
        1.0,
        rtol=1e-14,
    )
    np.testing.assert_array_equal(smooth_sign(-XS, WIDTH), -smooth_sign(XS, WIDTH))
    np.testing.assert_array_equal(smooth_abs(-XS, WIDTH), smooth_abs(XS, WIDTH))


def test_error_bounds_hold_and_shrink_with_the_width() -> None:
    for width in (0.2, 0.02, 0.002):
        gap = np.abs(XS) - smooth_abs(XS, width)
        assert np.all(gap >= 0.0) and gap.max() <= width
        over = smooth_max(XS, 0.3, width) - np.maximum(XS, 0.3)
        assert np.all(over >= 0.0) and over.max() <= 0.5 * width * (1 + 1e-12)
        under = np.minimum(XS, 0.3) - smooth_min(XS, 0.3, width)
        assert np.all(under >= 0.0) and under.max() <= 0.5 * width * (1 + 1e-12)
        away = np.abs(XS) > 10 * width
        assert np.abs(smooth_sign(XS, width) - np.sign(XS))[away].max() < 1e-8
        assert np.abs(smooth_step(XS, width) - (XS > 0))[away].max() < 1e-8
    # The pair always adds up to the sum of its arguments.
    np.testing.assert_allclose(
        smooth_max(XS, 0.3, WIDTH) + smooth_min(XS, 0.3, WIDTH), XS + 0.3, rtol=1e-14, atol=1e-15
    )


def test_steps_rise_monotonically() -> None:
    for compact in (False, True):
        values = smooth_step(XS, WIDTH, compact=compact)
        assert np.all(np.diff(values) >= 0.0)
        assert values.min() >= 0.0 and values.max() <= 1.0


@pytest.mark.parametrize("name", list(ONE_ARGUMENT))
def test_symbols_give_the_same_values_and_slopes(name: str) -> None:
    function = ONE_ARGUMENT[name]
    h = 1e-6
    for symbol in (ca.SX.sym("x"), ca.MX.sym("x")):
        expression = function(symbol, WIDTH)
        evaluate = ca.Function("f", [symbol], [expression, ca.jacobian(expression, symbol)])
        for x in XS:
            value, slope = (float(v) for v in evaluate(x))
            assert value == pytest.approx(float(function(x, WIDTH)), rel=1e-14, abs=1e-15)
            central = (function(x + h, WIDTH) - function(x - h, WIDTH)) / (2 * h)
            assert slope == pytest.approx(float(central), rel=1e-7, abs=1e-8)


@pytest.mark.parametrize("name", ["step", "sign", "abs", "max with 0.3", "min with 0.3"])
def test_complex_step_gives_the_slope(name: str) -> None:
    # The analytic forms take complex numbers, which gives their slope with no
    # subtraction error.
    function = ONE_ARGUMENT[name]
    symbol = ca.SX.sym("x")
    slope = ca.Function("d", [symbol], [ca.jacobian(function(symbol, WIDTH), symbol)])
    for x in XS:
        numeric = np.imag(function(x + 1e-30j, WIDTH)) / 1e-30
        assert numeric == pytest.approx(float(slope(x)), rel=1e-13, abs=1e-15)


def test_compact_step_has_two_continuous_derivatives() -> None:
    # Its first and second derivatives vanish at both ends of the rise, where
    # it joins the constants 0 and 1.
    symbol = ca.SX.sym("x")
    step = smooth_step(symbol, WIDTH, compact=True)
    first = ca.jacobian(step, symbol)
    second = ca.jacobian(first, symbol)
    derivatives = ca.Function("d", [symbol], [first, second])
    for edge in (-WIDTH, WIDTH):
        for side in (-1e-9, 1e-9):
            d1, d2 = (float(v) for v in derivatives(edge + side))
            assert abs(d1) < 1e-12 and abs(d2) < 1e-6
    # The steepest slope is at the middle: 15 / (16 width).
    assert float(derivatives(0.0)[0]) == pytest.approx(15.0 / (16.0 * WIDTH), rel=1e-14)
    # The tanh step's is 1 / (2 width).
    tanh_step = ca.Function("t", [symbol], [ca.jacobian(smooth_step(symbol, WIDTH), symbol)])
    assert float(tanh_step(0.0)) == pytest.approx(0.5 / WIDTH, rel=1e-14)


def test_clip_holds_numbers_arrays_and_symbols() -> None:
    assert clip(5.0, -1.0, 2.0) == 2.0
    np.testing.assert_array_equal(clip(np.array([-3.0, 0.5, 9.0]), -1.0, 2.0), [-1.0, 0.5, 2.0])
    symbol = ca.SX.sym("x")
    held = ca.Function("c", [symbol], [clip(symbol, -1.0, 2.0)])
    assert [float(held(v)) for v in (-3.0, 0.5, 9.0)] == [-1.0, 0.5, 2.0]


@pytest.mark.parametrize("width", [0.0, -1.0, float("nan")])
def test_width_must_be_positive(width: float) -> None:
    for function in ONE_ARGUMENT.values():
        with pytest.raises(ValueError, match="width must be positive"):
            function(1.0, width)
