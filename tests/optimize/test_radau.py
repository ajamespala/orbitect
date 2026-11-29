"""Radau collocation: its points and matrices, its accuracy, and agreement with Hermite-Simpson."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, solve, solve_on_mesh
from orbitect.optimize.collocation import bernstein_matrix, radau_matrices, radau_points
from orbitect.optimize.refine import switch_intervals
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_control, propagate_pieces
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator, rest_to_rest_guess

# IPOPT converges these order-one problems to about this level.
NLP_ATOL = 1e-7

# Sums of a handful of order-one terms in double precision.
ROUNDING = 1e-13


# --- Points, weights and the integration matrix ------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 7])
def test_radau_quadrature_is_exact_to_degree_2k_minus_2(degree: int) -> None:
    points, weights = radau_points(degree)
    assert points[0] == -1.0 and np.all(np.diff(points) > 0.0) and points[-1] < 1.0
    assert np.all(weights > 0.0)
    for power in range(2 * degree - 1):
        exact = 0.0 if power % 2 else 2.0 / (power + 1)
        assert weights @ points**power == pytest.approx(exact, abs=ROUNDING)
    # One degree higher it is no longer exact.
    power = 2 * degree - 1
    assert abs(weights @ points**power) > 1e-5


def test_radau_points_match_known_values() -> None:
    # Two points: -1 and 1/3, with weights 1/2 and 3/2. Three points: -1 and
    # (1 -+ sqrt(6)) / 5, with weights 2/9 and (16 +- sqrt(6)) / 18.
    points, weights = radau_points(2)
    np.testing.assert_allclose(points, [-1.0, 1.0 / 3.0], atol=ROUNDING)
    np.testing.assert_allclose(weights, [0.5, 1.5], atol=ROUNDING)
    points, weights = radau_points(3)
    root = math.sqrt(6.0)
    np.testing.assert_allclose(points, [-1.0, (1 - root) / 5, (1 + root) / 5], atol=ROUNDING)
    np.testing.assert_allclose(weights, [2 / 9, (16 + root) / 18, (16 - root) / 18], atol=ROUNDING)
    with pytest.raises(ValueError, match="at least 1"):
        radau_points(0)


@pytest.mark.parametrize("degree", [2, 3, 5])
def test_integration_matrix_integrates_polynomials_exactly(degree: int) -> None:
    # For x(s) = s^p with p up to the degree, x at each later point is x(-1) plus
    # the matrix applied to dx/ds at the Radau points.
    points, weights, integration = radau_matrices(degree)
    later = np.append(points[1:], 1.0)
    for power in range(1, degree + 1):
        rate = power * points ** (power - 1)
        np.testing.assert_allclose((-1.0) ** power + integration @ rate, later**power, atol=1e-12)
    # Reaching the end of the interval is the quadrature.
    np.testing.assert_allclose(integration[-1], weights, atol=1e-12)


# --- What the control does between nodes -------------------------------------------


def radau_like_solution() -> Solution:
    """Two mesh intervals of three control nodes each, with a jump between them."""
    problem = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-10.0],
        control_upper=[10.0],
        tf_bounds=(1.0, 4.0),
    )
    t = np.array([0.0, 0.5, 1.5, 2.0, 2.5, 3.5, 4.0])
    first = 1.0 + t[:3] ** 2  # a parabola on the first interval
    second = -2.0 + 0.0 * t[3:6]  # a constant on the second
    u = np.concatenate([first, second, [-2.0]])[:, None]
    return Solution(
        problem,
        t,
        np.zeros((7, 2)),
        u,
        0.0,
        True,
        "manual",
        0,
        knots=np.array([0, 3, 6]),
        closed=False,
    )


def test_control_is_the_polynomial_through_each_intervals_nodes() -> None:
    sol = radau_like_solution()
    np.testing.assert_array_equal(sol.knot_times, [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(sol.mesh, [0.0, 0.5, 1.0])
    # Between nodes, and carried past the last control node to the interval's end.
    inside = np.array([0.25, 1.0, 1.9, 1.999999])
    np.testing.assert_allclose(sol.control(inside)[:, 0], 1.0 + inside**2, rtol=1e-12)
    # At the mesh point the control jumps; the value there is the one after it.
    assert sol.control(2.0)[0] == pytest.approx(-2.0)
    np.testing.assert_allclose(sol.control([2.7, 4.0, 9.0])[:, 0], -2.0, rtol=1e-12)
    assert sol.control(-1.0)[0] == pytest.approx(1.0)
    # The same functions, one interval at a time, as the propagator flies them.
    assert sol.interval_control(0)(2.0)[0] == pytest.approx(5.0, rel=1e-12)
    assert sol.interval_control(0)(0.5)[0] == pytest.approx(1.25, rel=1e-12)
    assert sol.interval_control(1)(3.0)[0] == pytest.approx(-2.0)


def test_control_integrals_follow_the_polynomial() -> None:
    # Integral of 1 + t^2 over [0, 2] is 14/3; of |-2| over [2, 4] is 4.
    sol = radau_like_solution()
    assert sol.control_l1 == pytest.approx(14.0 / 3.0 + 4.0, rel=1e-12)
    assert sol.delta_v == pytest.approx(14.0 / 3.0 + 4.0, rel=1e-12)
    # Integral of (1 + t^2)^2 / 2 over [0, 2] is (2 + 16/3 + 32/5) / 2; plus 2 * 2.
    assert sol.control_energy == pytest.approx(0.5 * (2 + 16 / 3 + 32 / 5) + 4.0, rel=1e-12)


def test_piecewise_propagation_matches_the_linear_case() -> None:
    # A control given as straight-line pieces is the linear case, bit for bit.
    model = DoubleIntegrator()
    t = np.array([0.0, 0.4, 1.0])
    u = np.array([[1.0], [-0.5], [0.25]])
    pieces = [
        lambda time: u[0] + (time - 0.0) * (u[1] - u[0]) / 0.4,
        lambda time: u[1] + (time - 0.4) * (u[2] - u[1]) / 0.6,
    ]
    times, states = propagate_pieces(model, [0.0, 0.0], t, pieces, samples=3)
    reference_t, reference = propagate_control(model, [0.0, 0.0], t, u, samples=3)
    np.testing.assert_array_equal(times, reference_t)
    np.testing.assert_allclose(states, reference, rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="control pieces"):
        propagate_pieces(model, [0.0, 0.0], t, pieces[:1])


# --- Known solutions ---------------------------------------------------------------


def test_radau_solves_minimum_energy_exactly_with_exact_costates() -> None:
    # Rest to rest over distance 1 in time 1 with x'' = u: u = 6 - 12 t, cost 6,
    # costates (-12, 12 t - 6). The state is a cubic, which three Radau points per
    # interval represent exactly.
    p = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        xf=[1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-10.0],
        control_upper=[10.0],
        tf_bounds=(1.0, 1.0),
    )
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=3, method="radau", degree=3)
    assert sol.success, sol.status
    assert sol.knots is not None and not sol.closed
    np.testing.assert_array_equal(sol.knots, [0, 3, 6, 9])
    assert sol.t.size == 10 and sol.u.shape == (10, 1)
    assert sol.cost == pytest.approx(6.0, abs=NLP_ATOL)
    np.testing.assert_allclose(sol.u[:, 0], 6.0 - 12.0 * sol.t, atol=NLP_ATOL)
    np.testing.assert_allclose(sol.x[:, 0], 3 * sol.t**2 - 2 * sol.t**3, atol=NLP_ATOL)
    assert sol.control_energy == pytest.approx(6.0, abs=NLP_ATOL)
    duals = sol.duals
    assert duals is not None
    exact = np.column_stack([np.full(4, -12.0), 12.0 * sol.knot_times - 6.0])
    np.testing.assert_allclose(duals.costate_after, exact, atol=NLP_ATOL)
    np.testing.assert_allclose(duals.costate_before, exact, atol=NLP_ATOL)
    assert duals.control.shape == (10, 1)
    assert feasibility_report(sol).passed
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    # The report fills in the costate at the nodes between mesh points by flying
    # the costate equation, and gets the exact line there too.
    np.testing.assert_allclose(report.costate[:, 1], 12.0 * sol.t - 6.0, atol=NLP_ATOL)
    np.testing.assert_allclose(report.hamiltonian, -18.0, atol=1e-6)


def test_method_and_degree_are_validated() -> None:
    p = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(1.0, 1.0),
    )
    guess = Guess(*rest_to_rest_guess(1.0))
    with pytest.raises(ValueError, match="method"):
        solve_on_mesh(p, guess, mesh=3, method="spline")
    with pytest.raises(ValueError, match="degree"):
        solve_on_mesh(p, guess, mesh=3, method="radau", degree=1)


# --- Accuracy on the real model ----------------------------------------------------


def ballistic_error(intervals: int, degree: int) -> float:
    """Collocate a quarter of the halo with thrust locked off; compare to the propagator."""
    cr = CR3BP(EARTH_MOON.mu)
    orbit = load_orbit("halo_l2_southern")
    tf = orbit.period / 4.0
    truth = propagate(cr, orbit.x0, (0.0, tf))
    p = Problem(
        model=AccelerationControl(cr),
        x0=orbit.x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(3),
        control_upper=np.zeros(3),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, 60)
    start = propagate(cr, orbit.x0, (0.0, tf), t_eval=t)
    sol = solve_on_mesh(
        p,
        Guess(t, start.x, np.zeros((t.size, 3))),
        mesh=intervals,
        method="radau",
        degree=degree,
        tol=1e-13,
    )
    assert sol.success, sol.status
    return float(np.abs(sol.x[-1] - truth.x[-1]).max())


@pytest.mark.parametrize("degree", [2, 3])
def test_radau_converges_at_order_2k_minus_1_on_the_cr3bp(degree: int) -> None:
    # With no freedom left, collocation is an implicit integrator. Radau with K
    # points per interval has global error O(h^(2K - 1)), so doubling the
    # intervals divides the error by 8 for K = 2 and by 32 for K = 3. This also
    # checks that it integrates the same CR3BP as the propagator.
    coarse, fine = ballistic_error(8, degree), ballistic_error(16, degree)
    expected = 2.0 ** (2 * degree - 1)
    assert 0.75 * expected < coarse / fine < 1.25 * expected


def test_radau_is_far_more_accurate_than_hermite_simpson_for_the_same_work() -> None:
    # Four Radau points on four intervals evaluate the dynamics 16 times.
    # Hermite-Simpson on eight intervals evaluates them 17 times, at nine nodes
    # and eight midpoints.
    cr = CR3BP(EARTH_MOON.mu)
    orbit = load_orbit("halo_l2_southern")
    tf = orbit.period / 4.0
    truth = propagate(cr, orbit.x0, (0.0, tf))
    p = Problem(
        model=AccelerationControl(cr),
        x0=orbit.x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(3),
        control_upper=np.zeros(3),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, 60)
    start = propagate(cr, orbit.x0, (0.0, tf), t_eval=t)
    simpson = solve_on_mesh(p, Guess(t, start.x, np.zeros((60, 3))), mesh=8, tol=1e-13)
    assert simpson.success, simpson.status
    radau_error = ballistic_error(4, 4)
    assert radau_error < 1e-9
    assert np.abs(simpson.x[-1] - truth.x[-1]).max() > 100.0 * radau_error


# --- The two transcriptions agree --------------------------------------------------


def test_radau_and_hermite_simpson_agree_on_a_cr3bp_transfer() -> None:
    # A short thrusting leg off the L2 halo, minimizing thrust energy, each
    # refined until it matches the propagator. Costs, costates and reports agree.
    cr = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    tf = 0.4
    t = np.linspace(0.0, tf, 25)
    coast = propagate(cr, halo.x0, (0.0, tf), t_eval=t)
    target = coast.x[-1] + np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.01])
    p = Problem(
        model=AccelerationControl(cr),
        x0=halo.x0,
        xf=target,
        cost=Cost.CONTROL_ENERGY,
        control_lower=-5.0 * np.ones(3),
        control_upper=5.0 * np.ones(3),
        tf_bounds=(tf, tf),
    )
    guess = Guess(t, coast.x, np.zeros((t.size, 3)))
    simpson = solve(p, guess)
    radau = solve(p, guess, mesh=6, method="radau")
    assert simpson.success and radau.success
    assert radau.t.size < 0.5 * simpson.t.size
    assert radau.cost == pytest.approx(simpson.cost, rel=1e-7)
    assert radau.control_energy == pytest.approx(radau.cost, rel=1e-9)
    assert simpson.duals is not None and radau.duals is not None
    np.testing.assert_allclose(
        radau.duals.costate_before[0], simpson.duals.costate_before[0], atol=1e-6
    )
    # The controls agree less closely than the costs: near an optimum the cost is
    # flat, so a small difference in control changes it only at second order.
    np.testing.assert_allclose(radau.control(t), simpson.control(t), atol=1e-4)
    for solution in (simpson, radau):
        assert feasibility_report(solution).passed
        report = pontryagin_report(solution)
        assert report.passed, str(report)
        assert report["Costate equation"].value < 1e-8


# --- Thrust switches ---------------------------------------------------------------


@pytest.mark.parametrize("degree", [2, 4, 6])
def test_bernstein_coefficients_bound_the_polynomial(degree: int) -> None:
    # A polynomial lies between its smallest and largest Bernstein coefficient
    # everywhere on the interval, and its end values are the end coefficients.
    points, _ = radau_points(degree)
    matrix = bernstein_matrix(points)
    rng = np.random.default_rng(degree)
    dense = np.linspace(-1.0, 1.0, 401)
    for _ in range(20):
        coefficients = rng.normal(size=degree)
        nodes = np.polynomial.polynomial.polyval(points, coefficients)
        curve = np.polynomial.polynomial.polyval(dense, coefficients)
        bernstein = matrix @ nodes
        assert bernstein.min() - 1e-10 <= curve.min() and curve.max() <= bernstein.max() + 1e-10
        assert bernstein[0] == pytest.approx(curve[0], abs=1e-10)
        assert bernstein[-1] == pytest.approx(curve[-1], abs=1e-10)
    # A constant has every coefficient equal to it.
    np.testing.assert_allclose(matrix @ np.full(degree, 0.7), 0.7, atol=1e-12)


def test_control_margins_see_a_polynomial_between_its_nodes() -> None:
    # The parabola 1 + t^2 reaches 5 at the end of the first interval, past its
    # last node (3.25 at t = 1.5); the limit is 10. The second interval holds -2.
    components, magnitude = radau_like_solution().control_margins()
    np.testing.assert_allclose(components, [5.0, 8.0], rtol=1e-12)
    assert np.all(np.isinf(magnitude))


def rest_to_rest(cost: Cost, tf_bounds: tuple[float, float], **overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "xf": [1.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": tf_bounds,
    }
    return Problem(**(settings | overrides))


def test_radau_resolves_bang_off_bang_thrust_within_its_limits() -> None:
    # Least fuel, rest to rest in time 3 with |u| <= 1: burn until tb, coast,
    # brake from 3 - tb, with tb = (3 - sqrt(5)) / 2 and cost 2 tb. A polynomial
    # cannot follow a switch, so the mesh narrows the intervals that hold one, and
    # the control is confined to its limits between nodes as well as at them.
    tb = (3.0 - math.sqrt(5.0)) / 2.0
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    sol = solve(p, Guess(*rest_to_rest_guess(3.0)), mesh=20, method="radau")
    assert sol.success, sol.status
    assert sol.cost == pytest.approx(2.0 * tb, abs=1e-5)
    assert sol.cost >= 2.0 * tb - NLP_ATOL  # the continuous optimum is a lower bound
    # What the solver minimized is the effort of the control it returns.
    assert sol.control_l1 == pytest.approx(sol.cost, abs=1e-6)
    dense = np.linspace(0.0, 3.0, 20001)
    flown = sol.control(dense)[:, 0]
    assert flown.min() >= -1.0 - 1e-7 and flown.max() <= 1.0 + 1e-7
    np.testing.assert_allclose(flown[dense < tb - 0.01], 1.0, atol=1e-3)
    np.testing.assert_allclose(
        flown[(dense > tb + 0.01) & (dense < 3.0 - tb - 0.01)], 0, atol=1e-3
    )
    np.testing.assert_allclose(flown[dense > 3.0 - tb + 0.01], -1.0, atol=1e-3)
    components, _ = sol.control_margins()
    assert components.min() >= -1e-7
    feasibility = feasibility_report(sol)
    assert feasibility.passed, str(feasibility)
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    # The price of thrust counts the multipliers between the nodes too: the cost
    # a (3 - s), s = sqrt(9 - 4 / a), falls by 0.1305 per unit of thrust at a = 1.
    s = math.sqrt(5.0)
    price = (2.0 / s - (3.0 - s)) * EARTH_MOON.VU_kms * 1e3 / (EARTH_MOON.AU_kms2 * 1e6)
    assert report.price("Thrust limit").value == pytest.approx(price, rel=0.02)


def test_radau_solves_minimum_time_and_a_speed_limit() -> None:
    # Fastest rest-to-rest move: bang-bang, tf = 2. With a speed limit of 0.5 it
    # cruises on the limit and tf = 2.5; a unit more speed would save 3.
    guess = Guess(*rest_to_rest_guess(3.0))
    fast = solve(rest_to_rest(Cost.TIME, (0.5, 10.0)), guess, mesh=20, method="radau")
    assert fast.success and fast.tf == pytest.approx(2.0, abs=1e-6)
    assert feasibility_report(fast).passed and pontryagin_report(fast).passed
    limit = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.5)
    cruise = solve(
        rest_to_rest(Cost.TIME, (0.5, 10.0), path=[limit]), guess, mesh=20, method="radau"
    )
    assert cruise.success and cruise.tf == pytest.approx(2.5, abs=1e-6)
    assert feasibility_report(cruise).passed
    report = pontryagin_report(cruise)
    assert report.passed, str(report)
    days = EARTH_MOON.TU_s / 86400.0
    assert report.price("Speed limit").value == pytest.approx(3.0 * days, rel=0.01)


def test_a_smooth_control_does_not_trigger_switch_refinement() -> None:
    # The minimum-energy control is a straight line, well inside its limits. A
    # polynomial follows it exactly, so three intervals stay three.
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    sol = solve(p, Guess(*rest_to_rest_guess(1.0)), mesh=3, method="radau", degree=3)
    assert sol.success and sol.mesh.size == 4
    assert not switch_intervals(sol).any()
    # Hermite-Simpson's control is linear between nodes, and any sizeable change
    # across an interval counts as a switch for it.
    simpson = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=3)
    assert switch_intervals(simpson).all()
