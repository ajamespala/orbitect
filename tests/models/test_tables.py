"""Interpolation tables: the same function on numbers and on symbols, with slopes."""

import casadi as ca
import numpy as np
import pytest
from scipy.interpolate import CubicSpline, PchipInterpolator, RectBivariateSpline

from orbitect.models.smooth import smooth_step
from orbitect.models.tables import Table1D, Table2D
from orbitect.optimize import Cost, Guess, Problem, solve_on_mesh
from orbitect.propagate.propagator import propagate

X = np.array([0.0, 0.4, 1.0, 1.5, 2.5, 3.0, 4.2])
Y = np.sin(X) + 0.3 * X
INSIDE = np.linspace(0.0, 4.2, 85)
BEYOND = np.linspace(-1.0, 5.0, 61)

GX = np.array([0.0, 0.5, 1.5, 2.0, 3.0])
GY = np.array([-1.0, 0.0, 0.7, 2.0])


def surface(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.cos(x) * (1.0 + 0.5 * y) + 0.1 * x * y * y


GZ = surface(GX[:, None], GY[None, :])


# --- One dimension ----------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["cubic", "pchip", "linear"])
def test_passes_through_every_point(kind: str) -> None:
    table = Table1D(X, Y, kind=kind)
    np.testing.assert_allclose(table(X), Y, rtol=1e-14, atol=1e-15)
    assert isinstance(float(table(1.2)), float)


def test_matches_scipy() -> None:
    np.testing.assert_allclose(Table1D(X, Y)(INSIDE), CubicSpline(X, Y)(INSIDE), rtol=1e-13)
    np.testing.assert_allclose(
        Table1D(X, Y, kind="pchip")(INSIDE), PchipInterpolator(X, Y)(INSIDE), rtol=1e-13
    )
    np.testing.assert_allclose(
        Table1D(X, Y, kind="linear")(INSIDE), np.interp(INSIDE, X, Y), rtol=1e-13
    )


def test_cubic_reproduces_a_cubic_and_converges_at_fourth_order() -> None:
    cubic = 1.0 - 2.0 * X + 0.5 * X**2 - 0.1 * X**3
    table = Table1D(X, cubic)
    np.testing.assert_allclose(
        table(INSIDE), 1.0 - 2.0 * INSIDE + 0.5 * INSIDE**2 - 0.1 * INSIDE**3, rtol=1e-13
    )
    errors = []
    for n in (21, 41):
        grid = np.linspace(0.0, 4.0, n)
        fine = np.linspace(0.0, 4.0, 401)
        errors.append(np.abs(Table1D(grid, np.sin(grid))(fine) - np.sin(fine)).max())
    assert 12.0 < errors[0] / errors[1] < 20.0


def test_pchip_never_overshoots_where_a_spline_does() -> None:
    # A step in the data. The spline rings; the monotone cubic stays between
    # the values it joins.
    grid = np.arange(8.0)
    data = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])
    fine = np.linspace(0.0, 7.0, 141)
    spline = Table1D(grid, data)(fine)
    monotone = Table1D(grid, data, kind="pchip")(fine)
    assert spline.max() > 1.05 and spline.min() < -0.05
    assert monotone.min() >= 0.0 and monotone.max() <= 1.0
    assert np.all(np.diff(monotone) >= 0.0)


@pytest.mark.parametrize("kind", ["cubic", "pchip", "linear"])
@pytest.mark.parametrize("outside", ["hold", "extend"])
def test_symbols_give_the_same_values_and_slopes(kind: str, outside: str) -> None:
    table = Table1D(X, Y, kind=kind, outside=outside)
    # Stay off the grid points, where a piecewise function's slope is one-sided.
    points = BEYOND + 0.0137
    for symbol in (ca.SX.sym("x"), ca.MX.sym("x")):
        expression = table(symbol)
        evaluate = ca.Function("f", [symbol], [expression, ca.jacobian(expression, symbol)])
        for x in points:
            value, slope = (float(v) for v in evaluate(x))
            assert value == pytest.approx(float(table(x)), rel=1e-13, abs=1e-14)
            assert slope == pytest.approx(float(table.derivative(x)), rel=1e-12, abs=1e-13)
    # The slope as an expression is the same function too.
    symbol = ca.SX.sym("x")
    slope = ca.Function("d", [symbol], [table.derivative(symbol)])
    for x in points:
        assert float(slope(x)) == pytest.approx(float(table.derivative(x)), rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("kind", ["cubic", "pchip", "linear"])
@pytest.mark.parametrize("outside", ["hold", "extend"])
def test_derivative_matches_complex_step(kind: str, outside: str) -> None:
    table = Table1D(X, Y, kind=kind, outside=outside)
    points = BEYOND + 0.0137
    numeric = np.imag(table(points + 1e-30j)) / 1e-30
    np.testing.assert_allclose(table.derivative(points), numeric, rtol=1e-13, atol=1e-14)


def test_cubic_has_two_continuous_derivatives_and_linear_has_corners() -> None:
    h = 1e-7
    smooth, straight = Table1D(X, Y), Table1D(X, Y, kind="linear")
    for knot in X[1:-1]:
        jump = smooth.derivative(knot + h) - smooth.derivative(knot - h)
        assert abs(jump) < 1e-5
        assert abs(straight.derivative(knot + h) - straight.derivative(knot - h)) > 1e-2


def test_outside_the_grid() -> None:
    held = Table1D(X, Y)
    assert held(-3.0) == Y[0] and held(99.0) == Y[-1]
    assert held.derivative(-3.0) == 0.0 and held.derivative(99.0) == 0.0
    extended = Table1D(X, Y, outside="extend")
    spline = CubicSpline(X, Y)
    np.testing.assert_allclose(extended([-0.5, 4.6]), spline([-0.5, 4.6]), rtol=1e-13)
    np.testing.assert_allclose(
        extended.derivative([-0.5, 4.6]), spline([-0.5, 4.6], 1), rtol=1e-12
    )


def test_small_tables() -> None:
    # Two points make a line and three a parabola, whatever the kind asked for.
    line = Table1D([0.0, 2.0], [1.0, 5.0])
    assert line(0.5) == pytest.approx(2.0, rel=1e-15)
    assert line.derivative(0.5) == pytest.approx(2.0, rel=1e-15)
    parabola = Table1D([0.0, 1.0, 3.0], [0.0, 1.0, 9.0])
    assert parabola(2.0) == pytest.approx(4.0, rel=1e-13)
    symbol = ca.SX.sym("x")
    assert float(ca.Function("f", [symbol], [line(symbol)])(0.5)) == pytest.approx(2.0)


def test_bad_tables_are_refused() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        Table1D([1.0], [1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        Table1D([0.0, 1.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="values must have shape"):
        Table1D([0.0, 1.0], [0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        Table1D([0.0, 1.0], [0.0, np.nan])
    with pytest.raises(ValueError, match="kind"):
        Table1D(X, Y, kind="quintic")
    with pytest.raises(ValueError, match="outside"):
        Table1D(X, Y, outside="wrap")


# --- Two dimensions ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["cubic", "linear"])
def test_surface_passes_through_every_point(kind: str) -> None:
    table = Table2D(GX, GY, GZ, kind=kind)
    np.testing.assert_allclose(table(GX[:, None], GY[None, :]), GZ, rtol=1e-13, atol=1e-14)


def test_surface_matches_scipy() -> None:
    xs = np.linspace(0.0, 3.0, 31)[:, None]
    ys = np.linspace(-1.0, 2.0, 25)[None, :]
    reference = RectBivariateSpline(GX, GY, GZ, kx=3, ky=3, s=0)(xs.ravel(), ys.ravel())
    np.testing.assert_allclose(Table2D(GX, GY, GZ)(xs, ys), reference, rtol=1e-11, atol=1e-12)
    # A product of a cubic in x and a cubic in y is reproduced exactly.
    exact = (1.0 + GX[:, None] ** 3) * (2.0 - GY[None, :] ** 2 + GY[None, :] ** 3)
    np.testing.assert_allclose(
        Table2D(GX, GY, exact)(xs, ys), (1.0 + xs**3) * (2.0 - ys**2 + ys**3), rtol=1e-12
    )
    # Bilinear: a product of two lines is reproduced exactly.
    plane = (1.0 + 2.0 * GX[:, None]) * (3.0 - GY[None, :])
    np.testing.assert_allclose(
        Table2D(GX, GY, plane, kind="linear")(xs, ys), (1.0 + 2.0 * xs) * (3.0 - ys), rtol=1e-13
    )


@pytest.mark.parametrize("kind", ["cubic", "linear"])
@pytest.mark.parametrize("outside", ["hold", "extend"])
def test_surface_on_symbols_gives_the_same_values_and_slopes(kind: str, outside: str) -> None:
    table = Table2D(GX, GY, GZ, kind=kind, outside=outside)
    rng = np.random.default_rng(3)
    points = np.column_stack([rng.uniform(-0.6, 3.6, 40), rng.uniform(-1.5, 2.5, 40)])
    for make in (ca.SX.sym, ca.MX.sym):
        x, y = make("x"), make("y")
        expression = table(x, y)
        by_x, by_y = table.gradient(x, y)
        evaluate = ca.Function(
            "f",
            [x, y],
            [expression, ca.jacobian(expression, x), ca.jacobian(expression, y), by_x, by_y],
        )
        for px, py in points:
            value, auto_x, auto_y, sym_x, sym_y = (float(v) for v in evaluate(px, py))
            want_x, want_y = table.gradient(px, py)
            assert value == pytest.approx(float(table(px, py)), rel=1e-12, abs=1e-13)
            assert auto_x == pytest.approx(float(want_x), rel=1e-11, abs=1e-12)
            assert auto_y == pytest.approx(float(want_y), rel=1e-11, abs=1e-12)
            assert sym_x == pytest.approx(float(want_x), rel=1e-12, abs=1e-13)
            assert sym_y == pytest.approx(float(want_y), rel=1e-12, abs=1e-13)
    # One symbol and one number mix.
    x = ca.SX.sym("x")
    mixed = ca.Function("m", [x], [table(x, 0.3)])
    assert float(mixed(1.1)) == pytest.approx(float(table(1.1, 0.3)), rel=1e-12)


@pytest.mark.parametrize("kind", ["cubic", "linear"])
@pytest.mark.parametrize("outside", ["hold", "extend"])
def test_surface_gradient_matches_complex_step(kind: str, outside: str) -> None:
    table = Table2D(GX, GY, GZ, kind=kind, outside=outside)
    rng = np.random.default_rng(4)
    px, py = rng.uniform(-0.6, 3.6, 60), rng.uniform(-1.5, 2.5, 60)
    by_x, by_y = table.gradient(px, py)
    np.testing.assert_allclose(
        by_x, np.imag(table(px + 1e-30j, py)) / 1e-30, rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(
        by_y, np.imag(table(px, py + 1e-30j)) / 1e-30, rtol=1e-12, atol=1e-13
    )


def test_surface_outside_the_grid_and_bad_input() -> None:
    table = Table2D(GX, GY, GZ)
    assert table(-5.0, 0.3) == pytest.approx(float(table(0.0, 0.3)), rel=1e-14)
    assert table(1.0, 50.0) == pytest.approx(float(table(1.0, 2.0)), rel=1e-14)
    by_x, by_y = table.gradient(-5.0, 0.3)
    assert by_x == 0.0 and by_y != 0.0
    with pytest.raises(ValueError, match="values must have shape"):
        Table2D(GX, GY, GZ.T)
    with pytest.raises(ValueError, match="kind"):
        Table2D(GX, GY, GZ, kind="pchip")
    with pytest.raises(ValueError, match="strictly increasing"):
        Table2D(GX[::-1], GY, GZ)
    with pytest.raises(ValueError, match="finite"):
        Table2D(GX, GY, np.full_like(GZ, np.inf))
    with pytest.raises(ValueError, match="outside"):
        Table2D(GX, GY, GZ, outside="wrap")


# --- Inside a model: the propagator and the optimizer use the same function -------------


class TabulatedSpring:
    """A mass on a spring whose force comes from a table, switched by a smooth step.

    x'' = -F(x) * step(x + 2), with F tabulated. A ballistic model with the
    one interface every model has.
    """

    state_dim = 2

    def __init__(self) -> None:
        grid = np.linspace(-2.0, 2.0, 9)
        self.force = Table1D(grid, grid + 0.3 * grid**3)

    def equations(self, t, x):
        return x[1], -self.force(x[0]) * smooth_step(x[0] + 2.0, 0.5)

    def rhs(self, t, x):
        return np.array(self.equations(t, x), dtype=np.float64)

    def jacobian(self, t, x):
        step = smooth_step(x[0] + 2.0, 0.5)
        h = 1e-6
        step_slope = (smooth_step(x[0] + 2.0 + h, 0.5) - smooth_step(x[0] + 2.0 - h, 0.5)) / (
            2 * h
        )
        slope = -self.force.derivative(x[0]) * step - self.force(x[0]) * step_slope
        return np.array([[0.0, 1.0], [float(slope), 0.0]])


def collocation_gap(intervals: int) -> float:
    """Collocate the tabulated spring with thrust locked off; compare with the propagator."""
    model = TabulatedSpring()
    x0, tf = np.array([1.2, 0.0]), 3.0
    truth = propagate(model, x0, (0.0, tf)).x[-1]
    problem = Problem(
        model=AccelerationControl1D(model),
        x0=x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(1),
        control_upper=np.zeros(1),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, intervals + 1)
    start = propagate(model, x0, (0.0, tf), t_eval=t)
    sol = solve_on_mesh(
        problem, Guess(t, start.x, np.zeros((t.size, 1))), mesh=intervals, tol=1e-12
    )
    assert sol.success, sol.status
    return float(np.abs(sol.x[-1] - truth).max())


class AccelerationControl1D:
    """A force on the tabulated spring, as a controlled model."""

    state_dim, control_dim = 2, 1

    def __init__(self, model: TabulatedSpring) -> None:
        self.model = model

    def rhs(self, t, x, u):
        return self.model.rhs(t, x) + np.array([0.0, u[0]])

    def jacobians(self, t, x, u):
        return self.model.jacobian(t, x), np.array([[0.0], [1.0]])

    def equations(self, t, x, u):
        rate = self.model.equations(t, x)
        return rate[0], rate[1] + u[0]


def test_a_model_built_on_a_table_is_one_model_for_propagator_and_optimizer() -> None:
    # The propagator evaluates the table by lookup, the optimizer by its
    # symbolic form. With thrust locked off collocation is an integrator of
    # the symbolic one, and it converges on the propagator's answer at
    # Hermite-Simpson's fourth order.
    coarse, fine = collocation_gap(20), collocation_gap(40)
    assert fine < 1e-5
    assert 10.0 < coarse / fine < 22.0
