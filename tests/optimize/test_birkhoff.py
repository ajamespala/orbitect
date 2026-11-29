"""Birkhoff collocation on Lobatto points: its matrices, its accuracy, and agreement."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Cost, Guess, Problem, Solution, solve, solve_on_mesh
from orbitect.optimize.collocation import birkhoff_matrix, lobatto_points
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator, rest_to_rest_guess

# IPOPT converges these order-one problems to about this level.
NLP_ATOL = 1e-7

# Sums of a handful of order-one terms in double precision.
ROUNDING = 1e-13


# --- Points, weights and the integration matrix ------------------------------------


def test_lobatto_points_match_known_values() -> None:
    # Degree 2: -1, 0, 1 with Simpson's weights. Degree 3: +-1 and +-1 / sqrt(5),
    # with weights 1/6 and 5/6.
    points, weights = lobatto_points(2)
    np.testing.assert_allclose(points, [-1.0, 0.0, 1.0], atol=ROUNDING)
    np.testing.assert_allclose(weights, [1 / 3, 4 / 3, 1 / 3], atol=ROUNDING)
    points, weights = lobatto_points(3)
    root = 1.0 / math.sqrt(5.0)
    np.testing.assert_allclose(points, [-1.0, -root, root, 1.0], atol=ROUNDING)
    np.testing.assert_allclose(weights, [1 / 6, 5 / 6, 5 / 6, 1 / 6], atol=ROUNDING)
    with pytest.raises(ValueError, match="at least 1"):
        lobatto_points(0)


@pytest.mark.parametrize("degree", [1, 2, 5, 8])
def test_lobatto_quadrature_is_exact_to_degree_2k_minus_1(degree: int) -> None:
    points, weights = lobatto_points(degree)
    assert points[0] == -1.0 and points[-1] == 1.0 and np.all(np.diff(points) > 0.0)
    for power in range(2 * degree):
        exact = 0.0 if power % 2 else 2.0 / (power + 1)
        assert weights @ points**power == pytest.approx(exact, abs=1e-12)
    # One degree higher it is no longer exact.
    assert abs(weights @ points ** (2 * degree) - 2.0 / (2 * degree + 1)) > 1e-5


@pytest.mark.parametrize("degree", [2, 3, 6])
def test_birkhoff_matrix_integrates_polynomials_exactly(degree: int) -> None:
    # For x(s) = s^p with p up to degree + 1, x at each point is x(-1) plus the
    # matrix applied to dx/ds at the points.
    points, weights = lobatto_points(degree)
    matrix = birkhoff_matrix(degree)
    for power in range(1, degree + 2):
        rate = power * points ** (power - 1)
        np.testing.assert_allclose((-1.0) ** power + matrix @ rate, points**power, atol=1e-12)
    # Nothing is integrated to reach the first point; reaching the last is the
    # quadrature.
    np.testing.assert_allclose(matrix[0], 0.0, atol=ROUNDING)
    np.testing.assert_allclose(matrix[-1], weights, atol=1e-12)


def test_birkhoff_matrix_stays_tame_at_high_degree() -> None:
    # A matrix that differentiates a polynomial on these points has entries that
    # grow as the square of the degree. The integration matrix's entries shrink.
    assert np.abs(birkhoff_matrix(4)).max() < 1.0
    assert np.abs(birkhoff_matrix(100)).max() < 0.1
    np.testing.assert_allclose(birkhoff_matrix(100)[-1].sum(), 2.0, atol=1e-11)


# --- Known solutions ---------------------------------------------------------------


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


def test_birkhoff_solves_minimum_energy_exactly_with_exact_costates() -> None:
    # Rest to rest over distance 1 in time 1 with x'' = u: u = 6 - 12 t, cost 6,
    # costates (-12, 12 t - 6).
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=3, method="birkhoff", degree=3)
    assert sol.success, sol.status
    # Every node carries a control, and the control is continuous across the mesh.
    assert sol.knots is not None and sol.closed
    np.testing.assert_array_equal(sol.knots, [0, 3, 6, 9])
    assert sol.cost == pytest.approx(6.0, abs=NLP_ATOL)
    np.testing.assert_allclose(sol.u[:, 0], 6.0 - 12.0 * sol.t, atol=NLP_ATOL)
    np.testing.assert_allclose(sol.x[:, 0], 3 * sol.t**2 - 2 * sol.t**3, atol=NLP_ATOL)
    duals = sol.duals
    assert duals is not None
    exact = np.column_stack([np.full(4, -12.0), 12.0 * sol.knot_times - 6.0])
    np.testing.assert_allclose(duals.costate_after, exact, atol=NLP_ATOL)
    np.testing.assert_allclose(duals.costate_before, exact, atol=NLP_ATOL)
    assert feasibility_report(sol).passed
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    np.testing.assert_allclose(report.costate[:, 1], 12.0 * sol.t - 6.0, atol=NLP_ATOL)
    with pytest.raises(ValueError, match="degree"):
        solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=3, method="birkhoff", degree=1)


def test_birkhoff_resolves_bang_off_bang_thrust_within_its_limits() -> None:
    # Least fuel, rest to rest in time 3 with |u| <= 1: cost 3 - sqrt(5). The
    # control is continuous here, so each switch is a short ramp inside a
    # narrowed interval, held within the limits between nodes.
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    sol = solve(p, Guess(*rest_to_rest_guess(3.0)), mesh=20, method="birkhoff")
    assert sol.success, sol.status
    assert sol.cost == pytest.approx(3.0 - math.sqrt(5.0), abs=1e-5)
    flown = sol.control(np.linspace(0.0, 3.0, 20001))[:, 0]
    assert flown.min() >= -1.0 - 1e-7 and flown.max() <= 1.0 + 1e-7
    assert feasibility_report(sol).passed
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    s = math.sqrt(5.0)
    price = (2.0 / s - (3.0 - s)) * EARTH_MOON.VU_kms * 1e3 / (EARTH_MOON.AU_kms2 * 1e6)
    assert report.price("Thrust limit").value == pytest.approx(price, rel=0.02)


# --- Accuracy on the real model ----------------------------------------------------


def ballistic(intervals: int, method: str, degree: int = 4) -> Solution:
    """Collocate a quarter of the halo with thrust locked off."""
    cr = CR3BP(EARTH_MOON.mu)
    orbit = load_orbit("halo_l2_southern")
    tf = orbit.period / 4.0
    p = Problem(
        model=AccelerationControl(cr),
        x0=orbit.x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(3),
        control_upper=np.zeros(3),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, 200)
    start = propagate(cr, orbit.x0, (0.0, tf), t_eval=t)
    sol = solve_on_mesh(
        p,
        Guess(t, start.x, np.zeros((t.size, 3))),
        mesh=intervals,
        method=method,
        degree=degree,
        tol=1e-13,
    )
    assert sol.success, sol.status
    return sol


def ballistic_error(intervals: int, degree: int) -> float:
    cr = CR3BP(EARTH_MOON.mu)
    orbit = load_orbit("halo_l2_southern")
    truth = propagate(cr, orbit.x0, (0.0, orbit.period / 4.0))
    return float(np.abs(ballistic(intervals, "birkhoff", degree).x[-1] - truth.x[-1]).max())


@pytest.mark.parametrize("degree", [2, 3])
def test_birkhoff_converges_at_order_2k_on_the_cr3bp(degree: int) -> None:
    # Collocation at K + 1 Lobatto points has global error O(h^(2K)): doubling the
    # intervals divides the error by 16 for K = 2 and by 64 for K = 3.
    coarse, fine = ballistic_error(8, degree), ballistic_error(16, degree)
    expected = 2.0 ** (2 * degree)
    assert 0.75 * expected < coarse / fine < 1.25 * expected


def test_birkhoff_of_degree_two_is_hermite_simpson() -> None:
    # Three Lobatto points are an interval's ends and its midpoint, and Simpson's
    # rule is their quadrature. With no control to represent differently, the two
    # transcriptions are the same equations and give the same states.
    simpson = ballistic(8, "hermite_simpson")
    birkhoff = ballistic(8, "birkhoff", degree=2)
    np.testing.assert_allclose(birkhoff.x[::2], simpson.x, rtol=0, atol=1e-11)


@pytest.mark.parametrize("degree", [30, 100])
def test_birkhoff_stays_accurate_at_high_degree(degree: int) -> None:
    # One interval with a polynomial of degree 30, then 100. The answer is at
    # rounding level both times: the conditioning does not degrade with degree.
    assert ballistic_error(1, degree) < 1e-12


# --- The three transcriptions agree ------------------------------------------------


def test_three_transcriptions_agree_on_a_cr3bp_transfer() -> None:
    # A short thrusting leg off the L2 halo, minimizing thrust energy.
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
    birkhoff = solve(p, guess, mesh=6, method="birkhoff")
    # One interval of degree 24: no mesh at all, and no limits between nodes.
    spectral = solve(p, guess, mesh=1, method="birkhoff", degree=24)
    assert simpson.duals is not None
    for other in (radau, birkhoff, spectral):
        assert other.success, other.status
        assert other.cost == pytest.approx(simpson.cost, rel=1e-7)
        assert other.duals is not None
        np.testing.assert_allclose(
            other.duals.costate_before[0], simpson.duals.costate_before[0], atol=1e-6
        )
        assert feasibility_report(other).passed
        report = pontryagin_report(other)
        assert report.passed, str(report)
    assert spectral.mesh.size == 2 and spectral.t.size == 25
