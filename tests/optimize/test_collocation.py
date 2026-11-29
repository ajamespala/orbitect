"""Hermite-Simpson collocation against problems with known answers."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize.collocation import Guess, Solution, solve_on_mesh, uniform_mesh
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate

from toy_models import DoubleIntegrator, rest_to_rest_guess

# IPOPT stops when its scaled optimality error is below 1e-8. Costs and states of
# these order-one problems are then good to roughly that level.
NLP_ATOL = 1e-7


# An interior-point solver approaches an active bound from inside, so a control "at"
# its bound sits within about this distance of it.
BOUND_ATOL = 1e-5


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


# --- Known optimal solutions ------------------------------------------------------


def test_minimum_energy_matches_the_analytic_solution() -> None:
    # Rest to rest over distance 1 in time 1 with x'' = u, minimizing the integral
    # of u^2 / 2: u = 6 - 12 t, x = 3 t^2 - 2 t^3, cost 6. The control is linear and
    # the state cubic, which Hermite-Simpson represents exactly, so even a coarse
    # mesh is exact to solver tolerance.
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=8)
    assert sol.success, sol.status
    assert sol.cost == pytest.approx(6.0, abs=NLP_ATOL)
    np.testing.assert_allclose(sol.u[:, 0], 6.0 - 12.0 * sol.t, atol=NLP_ATOL)
    np.testing.assert_allclose(sol.x[:, 0], 3 * sol.t**2 - 2 * sol.t**3, atol=NLP_ATOL)
    np.testing.assert_allclose(sol.x[:, 1], 6 * sol.t - 6 * sol.t**2, atol=NLP_ATOL)


def test_minimum_time_is_bang_bang() -> None:
    # Fastest rest-to-rest move over distance 1 with |u| <= 1: full thrust for one
    # time unit, full reverse for one, tf = 2. With an even number of intervals a
    # node sits on the switch; the linear control then ramps across one interval of
    # width h, which costs O(h^2) in time.
    p = rest_to_rest(Cost.TIME, (0.5, 10.0))
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=40)
    assert sol.success, sol.status
    h = sol.tf / 40
    assert 2.0 <= sol.tf <= 2.0 + h**2
    assert sol.cost == sol.tf
    np.testing.assert_allclose(sol.u[sol.t < 1.0 - h, 0], 1.0, atol=BOUND_ATOL)
    np.testing.assert_allclose(sol.u[sol.t > 1.0 + h, 0], -1.0, atol=BOUND_ATOL)


def test_minimum_fuel_is_bang_off_bang() -> None:
    # Rest to rest over distance 1 in fixed time 3 with |u| <= 1, minimizing the
    # integral of |u|: burn for tb, coast, brake for tb, with tb (3 - tb) = 1, so
    # tb = (3 - sqrt(5)) / 2 and the cost is 2 tb. The discrete control ramps over
    # one interval at each switch, which changes the cost at O(h^2).
    tb = (3.0 - math.sqrt(5.0)) / 2.0
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=120)
    assert sol.success, sol.status
    h = 3.0 / 120
    assert sol.cost == pytest.approx(2.0 * tb, abs=4 * h**2)
    assert sol.cost >= 2.0 * tb - NLP_ATOL  # the continuous optimum is a lower bound
    # The solver's cost counts p + q, which exceeds |p - q| only by solver tolerance.
    assert sol.cost - 1e-6 <= sol.control_l1 <= sol.cost + 1e-12
    coasting = (sol.t > tb + h) & (sol.t < 3.0 - tb - h)
    np.testing.assert_allclose(sol.u[coasting, 0], 0.0, atol=BOUND_ATOL)
    np.testing.assert_allclose(sol.u[sol.t < tb - h, 0], 1.0, atol=BOUND_ATOL)
    np.testing.assert_allclose(sol.u[sol.t > 3.0 - tb + h, 0], -1.0, atol=BOUND_ATOL)
    assert np.all(np.abs(sol.u) <= 1.0 + 1e-9)


def test_path_constraint_is_active_and_respected() -> None:
    # Same minimum-time move with a speed limit of 0.5: accelerate for 0.5, cruise
    # at the limit, brake for 0.5. Distance 1 = 0.25 + 0.5 * cruise, so tf = 2.5.
    limit = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.5)
    p = rest_to_rest(Cost.TIME, (0.5, 10.0), path=[limit])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=50)
    assert sol.success, sol.status
    h = sol.tf / 50
    assert sol.tf == pytest.approx(2.5, abs=2 * h**2)
    assert sol.x[:, 1].max() == pytest.approx(0.5, abs=NLP_ATOL)
    assert np.all(limit.margin(sol.x) >= -NLP_ATOL)


def test_terminal_constraint_replaces_a_fixed_final_state() -> None:
    # Reach x >= 1 at any speed as fast as possible: full thrust, tf = sqrt(2).
    reach = Constraint("reach", lambda x: x[0], lower=1.0)
    p = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        cost=Cost.TIME,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(0.1, 10.0),
        terminal=[reach],
    )
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=10)
    assert sol.success, sol.status
    assert sol.tf == pytest.approx(math.sqrt(2.0), abs=NLP_ATOL)
    assert sol.x[-1, 0] == pytest.approx(1.0, abs=NLP_ATOL)
    np.testing.assert_allclose(sol.u, 1.0, atol=BOUND_ATOL)


# --- Accuracy on the real model ---------------------------------------------------


def ballistic_error(intervals: int) -> float:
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
    t = np.linspace(0.0, tf, intervals + 1)
    start = propagate(cr, orbit.x0, (0.0, tf), t_eval=t)
    sol = solve_on_mesh(p, Guess(t, start.x, np.zeros((t.size, 3))), mesh=intervals, tol=1e-12)
    assert sol.success, sol.status
    return float(np.abs(sol.x[-1] - truth.x[-1]).max())


def test_collocation_converges_at_fourth_order_on_the_cr3bp() -> None:
    # With no freedom left, collocation is an implicit integrator. Hermite-Simpson
    # has global error O(h^4), so doubling the intervals divides the error by 16.
    # This also checks that the optimizer integrates the same CR3BP as the propagator.
    coarse, fine = ballistic_error(20), ballistic_error(40)
    assert fine < 1e-6
    assert 12.0 < coarse / fine < 20.0


# --- Solution helpers and input checks --------------------------------------------


def manual_solution(t: list[float], u: list[list[float]]) -> Solution:
    p = rest_to_rest(Cost.L1_CONTROL, (1.0, 10.0))
    nodes = np.array(t)
    return Solution(p, nodes, np.zeros((nodes.size, 2)), np.array(u), 0.0, True, "manual", 0)


def test_control_is_linear_between_nodes_and_held_outside() -> None:
    sol = manual_solution([0.0, 1.0, 3.0], [[0.0], [1.0], [-1.0]])
    np.testing.assert_allclose(sol.control([-1.0, 0.5, 1.0, 2.0, 9.0])[:, 0], [0, 0.5, 1, 0, -1])
    assert sol.control(0.25).shape == (1,)
    assert sol.tf == 3.0
    np.testing.assert_array_equal(sol.mesh, [0.0, 1 / 3, 1.0])


def test_control_integrals_are_exact_for_a_piecewise_linear_control() -> None:
    # |u| over [0, 1] rising 0 to 1 is 1/2; over [1, 3] falling 1 to -1 it crosses
    # zero, giving two triangles of area 1/2 each. A plain trapezoid rule on the
    # second interval would give 2, not 1.
    sol = manual_solution([0.0, 1.0, 3.0], [[0.0], [1.0], [-1.0]])
    assert sol.control_l1 == pytest.approx(1.5, rel=1e-15)
    # In one dimension the Euclidean norm is the absolute value, kink included.
    assert sol.delta_v == pytest.approx(1.5, rel=1e-15)
    constant = manual_solution([0.0, 2.0], [[0.6], [0.6]])
    assert constant.delta_v == pytest.approx(1.2, rel=1e-15)
    assert constant.control_l1 == pytest.approx(1.2, rel=1e-15)


def test_delta_v_is_the_integral_of_the_control_magnitude() -> None:
    # u = (3, 4) (1 - 2 s) on [0, 1] has magnitude 5 |1 - 2 s|, which integrates to
    # 5 / 2 with a kink at the middle; the per-axis effort is 7 / 2.
    p = Problem(
        model=AccelerationControl(CR3BP(EARTH_MOON.mu)),
        x0=load_orbit("halo_l2_southern").x0,
        cost=Cost.L1_CONTROL,
        control_lower=-5.0 * np.ones(3),
        control_upper=5.0 * np.ones(3),
        tf_bounds=(1.0, 1.0),
    )
    u = np.array([[3.0, 4.0, 0.0], [-3.0, -4.0, 0.0]])
    sol = Solution(p, np.array([0.0, 1.0]), np.zeros((2, 6)), u, 0.0, True, "manual", 0)
    assert sol.delta_v == pytest.approx(2.5, rel=1e-14)
    assert sol.control_l1 == pytest.approx(3.5, rel=1e-14)
    # A smooth case: u from (1, 0) to (0, 1) has |u|^2 = 1 - 2 s + 2 s^2, whose
    # square root integrates to (sqrt(2) + asinh(1)) / (2 sqrt(2)). Two 5-point
    # Gauss panels on this smooth integrand are good to about 1e-8.
    u = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    sol = Solution(p, np.array([0.0, 1.0]), np.zeros((2, 6)), u, 0.0, True, "manual", 0)
    exact = (math.sqrt(2.0) + math.asinh(1.0)) / (2.0 * math.sqrt(2.0))
    assert sol.delta_v == pytest.approx(exact, rel=1e-7)


def test_results_convert_to_engineering_units() -> None:
    sol = manual_solution([0.0, 2.0], [[0.6], [0.6]])
    assert sol.delta_v_ms == pytest.approx(1.2 * EARTH_MOON.VU_kms * 1e3, rel=1e-15)
    assert sol.control_l1_ms == pytest.approx(sol.delta_v_ms, rel=1e-15)
    assert sol.duration_days == pytest.approx(2.0 * EARTH_MOON.TU_s / 86400.0, rel=1e-15)


def test_solution_restarts_a_solve_on_a_finer_mesh() -> None:
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    coarse = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=30)
    fine = solve_on_mesh(p, coarse.as_guess(), mesh=120)
    assert coarse.success and fine.success
    assert fine.t.size == 121
    assert fine.cost <= coarse.cost + 1e-7  # a finer mesh resolves the switches better


def test_warm_start_reaches_the_same_answer_from_a_nearby_solution() -> None:
    # Re-solving on a finer mesh from the coarse solution, warm or cold, gives the
    # same optimum; the warm start begins close to it rather than pushing every
    # control off its bound first.
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    coarse = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=30)
    warm = solve_on_mesh(p, coarse.as_guess(), mesh=120, warm_start=True)
    cold = solve_on_mesh(p, coarse.as_guess(), mesh=120)
    assert warm.success and cold.success
    assert warm.cost == pytest.approx(cold.cost, abs=1e-6)
    np.testing.assert_allclose(warm.x, cold.x, atol=1e-4)


def test_mesh_and_guess_are_validated() -> None:
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0))
    guess = Guess(*rest_to_rest_guess(1.0))
    np.testing.assert_array_equal(uniform_mesh(4), [0.0, 0.25, 0.5, 0.75, 1.0])
    with pytest.raises(ValueError, match="at least 1"):
        uniform_mesh(0)
    for bad in ([0.0, 0.5, 0.4, 1.0], [0.1, 1.0], [0.0, 0.9]):
        with pytest.raises(ValueError, match="mesh"):
            solve_on_mesh(p, guess, mesh=bad)
    with pytest.raises(ValueError, match="strictly increasing"):
        Guess([0.0, 0.0], np.zeros((2, 2)), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="one row per time"):
        Guess([0.0, 1.0], np.zeros((3, 2)), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="state and 1 control"):
        solve_on_mesh(p, Guess([0.0, 1.0], np.zeros((2, 3)), np.zeros((2, 1))))


def test_infeasible_problem_reports_failure() -> None:
    # Distance 1 in time 1 needs more than |u| <= 1 can give (at most 0.25).
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0))
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=10, max_iter=200)
    assert not sol.success
    assert sol.status not in ("Solve_Succeeded", "Solved_To_Acceptable_Level")
