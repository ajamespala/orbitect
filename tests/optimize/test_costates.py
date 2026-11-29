"""Costates and multipliers mapped from the solver, against known answers.

A costate is the gradient of the optimal cost with respect to the state, and a
multiplier is its gradient with respect to a limit. Both can therefore be checked
two ways: against problems whose costates are known in closed form, and against
the change in the optimal cost when the problem is solved again with the state or
the limit moved a little.
"""

import math
from collections.abc import Callable

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, solve_on_mesh
from orbitect.optimize.collocation import Duals
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate

from toy_models import DoubleIntegrator, PlanarIntegrator, rest_to_rest_guess

# IPOPT converges these order-one problems to about this level.
NLP_ATOL = 1e-7

# A central difference of two re-solved optimal costs with step 1e-4: truncation
# is of order 1e-8, and the costs themselves are good to about 1e-9, which the
# step divides.
STEP = 1e-4
RESOLVE_ATOL = 2e-5


def duals_of(solution: Solution) -> Duals:
    assert solution.success, solution.status
    assert solution.duals is not None
    return solution.duals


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


def slope(cost_at: Callable[[float], float], at: float, step: float = STEP) -> float:
    """Central difference of a re-solved optimal cost with respect to one setting."""
    return (cost_at(at + step) - cost_at(at - step)) / (2.0 * step)


# --- Costates in closed form -------------------------------------------------------


def test_minimum_energy_costates_match_the_analytic_solution() -> None:
    # Rest to rest over distance 1 in time 1 with x'' = u, minimizing the integral
    # of u^2 / 2. With H = u^2 / 2 + l1 v + l2 u: u = -l2, l1' = 0, l2' = -l1, and
    # the known control u = 6 - 12 t gives l2 = 12 t - 6 and l1 = -12.
    # Hermite-Simpson represents this solution exactly, so the costates are exact.
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=8)
    duals = duals_of(sol)
    exact = np.column_stack([np.full(9, -12.0), 12.0 * sol.t - 6.0])
    np.testing.assert_allclose(duals.costate_after, exact, atol=NLP_ATOL)
    np.testing.assert_allclose(duals.costate_before, exact, atol=NLP_ATOL)
    np.testing.assert_allclose(duals.costate, exact, atol=NLP_ATOL)
    # Nothing but the ends is constrained.
    assert duals.path == () and duals.path_mid == () and duals.terminal.size == 0
    assert duals.control_norm is None and duals.departure == 0.0
    np.testing.assert_allclose(duals.control, 0.0, atol=NLP_ATOL)


def test_fixed_end_and_fixed_time_multipliers_are_cost_gradients() -> None:
    # The same problem over distance D in time T costs 6 D^2 / T^3. Its gradient
    # with respect to the final position is 12 D / T^3 = 12, and with respect to
    # the time -18 D^2 / T^4 = -18. A multiplier is positive on an upper bound
    # that would lower the cost if raised: here the time, by 18 per unit.
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    duals = duals_of(solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=8))
    assert duals.flight_time == pytest.approx(18.0, abs=1e-6)
    # The final state's multipliers equal the costate there: l(tf) = (-12, 6).
    # Moving the target out by dx costs -(-12) dx, as the gradient above says.
    np.testing.assert_allclose(duals.final_state, [-12.0, 6.0], atol=NLP_ATOL)
    np.testing.assert_allclose(duals.costate_after[-1], duals.final_state, atol=NLP_ATOL)


def test_minimum_fuel_costates_cross_one_at_the_switches() -> None:
    # Rest to rest in fixed time 3 with |u| <= 1, minimizing the integral of |u|:
    # burn until tb, coast, brake from 3 - tb, with tb = (3 - sqrt(5)) / 2. The
    # velocity costate is the switching function. It is linear in time, -1 at the
    # first switch and +1 at the second, so its slope is 2 / (3 - 2 tb), which is
    # minus the (constant) position costate. The discrete control ramps across one
    # interval at each switch, so the switch times, and with them the costates,
    # are resolved to within one interval length h. The costate's slope is of
    # order one here, so its error stays below h, and shrinks with the mesh.
    tb = (3.0 - math.sqrt(5.0)) / 2.0
    rate = 2.0 / (3.0 - 2.0 * tb)
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    for intervals in (120, 480):
        sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=intervals)
        costate = duals_of(sol).costate
        exact = np.column_stack([np.full(sol.t.size, -rate), -1.0 + rate * (sol.t - tb)])
        assert np.abs(costate - exact).max() < 3.0 / intervals


# --- Costates as gradients of the re-solved cost -----------------------------------


def halo_transfer(x0: np.ndarray) -> tuple[Problem, Guess]:
    """A short thrusting leg off the L2 halo in the CR3BP, minimizing thrust energy."""
    cr = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    tf = 0.4
    t = np.linspace(0.0, tf, 25)
    coast = propagate(cr, halo.x0, (0.0, tf), t_eval=t)
    target = coast.x[-1] + np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.01])
    problem = Problem(
        model=AccelerationControl(cr),
        x0=x0,
        xf=target,
        cost=Cost.CONTROL_ENERGY,
        control_lower=-5.0 * np.ones(3),
        control_upper=5.0 * np.ones(3),
        tf_bounds=(tf, tf),
    )
    return problem, Guess(t, coast.x, np.zeros((t.size, 3)))


def test_initial_costate_is_the_gradient_of_the_cost_on_the_cr3bp() -> None:
    # The costate at the start is d(optimal cost)/d(initial state). Solve the same
    # transfer from twelve nudged starts, on the same mesh, and difference the costs.
    x0 = load_orbit("halo_l2_southern").x0

    def cost_from(start: np.ndarray) -> float:
        sol = solve_on_mesh(*halo_transfer(start), mesh=24, tol=1e-11)
        assert sol.success, sol.status
        return sol.cost

    base = solve_on_mesh(*halo_transfer(np.array(x0)), mesh=24, tol=1e-11)
    duals = duals_of(base)
    gradient = np.array(
        [(cost_from(x0 + STEP * e) - cost_from(x0 - STEP * e)) / (2.0 * STEP) for e in np.eye(6)]
    )
    assert np.abs(gradient).min() > 0.1  # every component is exercised
    np.testing.assert_allclose(duals.costate_before[0], gradient, atol=RESOLVE_ATOL)
    np.testing.assert_allclose(duals.costate_after[0], gradient, atol=RESOLVE_ATOL)
    # With no path constraints the costate is continuous at every node.
    np.testing.assert_allclose(duals.costate_before, duals.costate_after, atol=1e-8)


# --- Limits on the state -----------------------------------------------------------

SPEED_LIMIT = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.5)


def test_costate_jumps_by_the_multiplier_where_a_path_constraint_is_active() -> None:
    # Fastest rest-to-rest move with a speed limit: accelerate, cruise on the
    # limit, brake. Along the cruise the limit's multipliers kick the velocity
    # costate at every node; the position costate is untouched.
    p = rest_to_rest(Cost.TIME, (0.5, 10.0), path=[SPEED_LIMIT])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=50)
    duals = duals_of(sol)
    jump = duals.costate_before - duals.costate_after
    np.testing.assert_allclose(jump[:, 0], 0.0, atol=1e-8)
    np.testing.assert_allclose(jump[:, 1], duals.path[0], atol=1e-8)
    # The limit is an upper bound, so no multiplier is negative, and most of
    # their weight falls on the cruise. (How the solver shares that weight between
    # neighboring nodes and midpoints is not unique: once the speed is on the
    # limit at two nodes it is on it between them.)
    assert np.all(duals.path[0] >= 0.0) and np.all(duals.path_mid[0] >= 0.0)
    cruising = (sol.t > 0.6) & (sol.t < 1.9)
    assert duals.path[0][cruising].sum() > 0.5 * duals.path[0].sum() > 0.1
    # Off the limit there is no multiplier and no jump.
    np.testing.assert_allclose(duals.path[0][sol.t < 0.4], 0.0, atol=1e-6)


def test_path_multipliers_sum_to_the_price_of_the_limit() -> None:
    # With speed limit v, distance 1 and unit acceleration the fastest time is
    # 1 / v + v, so raising the limit saves 1 / v^2 - 1 = 3 per unit at v = 0.5.
    p = rest_to_rest(Cost.TIME, (0.5, 10.0), path=[SPEED_LIMIT])
    duals = duals_of(solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=100))
    total = duals.path[0].sum() + duals.path_mid[0].sum()
    assert total == pytest.approx(3.0, rel=5e-3)
    # The same analysis prices the thrust: time 1 / v + v / a falls by v / a^2 = 0.5
    # per unit of acceleration. Both bounds are used, one to speed up and one to brake.
    assert np.abs(duals.control).sum() == pytest.approx(0.5, rel=5e-3)
    assert duals.control[0, 0] > 0.0 > duals.control[-1, 0]
    # The free final time is strictly inside its bounds.
    assert duals.flight_time == pytest.approx(0.0, abs=1e-6)


def test_terminal_multiplier_is_the_price_of_the_end_condition() -> None:
    # Reach x >= D as fast as possible from rest: tf = sqrt(2 D), which grows by
    # 1 / sqrt(2 D) per unit of D. A lower bound that costs to raise has a
    # negative multiplier.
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
    duals = duals_of(solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=10))
    assert duals.terminal[0] == pytest.approx(-1.0 / math.sqrt(2.0), abs=1e-6)
    # Transversality: the costate at the end is the multiplier times the
    # constraint's gradient, here along position only.
    np.testing.assert_allclose(duals.costate_after[-1], [duals.terminal[0], 0.0], atol=1e-9)
    np.testing.assert_allclose(duals.costate_before[-1], duals.costate_after[-1], atol=1e-9)


# --- Limits on the thrust, in each representation of the control -------------------


def fuel_price(accel: float, tf: float = 3.0) -> float:
    """d(cost)/d(accel) of the least-fuel rest-to-rest move: cost = a (tf - s)."""
    s = math.sqrt(tf * tf - 4.0 / accel)
    return (tf - s) - 2.0 / (accel * s)


def test_per_axis_bound_multipliers_sum_to_the_price_of_thrust() -> None:
    # Least fuel, rest to rest, |u| <= a in fixed time 3: the cost is a (3 - s)
    # with s = sqrt(9 - 4 / a). More thrust shortens the burns and lowers it.
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    # The switch times are resolved to within one mesh interval, and the price
    # inherits that accuracy.
    duals = duals_of(solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=480))
    assert fuel_price(1.0) < 0.0
    assert np.abs(duals.control).sum() == pytest.approx(-fuel_price(1.0), rel=0.02)
    # Positive while burning forward on the upper bound, negative while braking.
    assert duals.control[:40].min() > 0.0 and duals.control[-40:].max() < 0.0
    # No multiplier while coasting: zero thrust is not a limit of the problem.
    np.testing.assert_allclose(duals.control[200:280], 0.0, atol=1e-6)


def diagonal(cost: Cost, **overrides: object) -> tuple[Problem, Guess]:
    """Rest to rest across the plane's diagonal in fixed time 3."""
    target = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0])
    settings: dict = {
        "model": PlanarIntegrator(),
        "x0": np.zeros(4),
        "xf": target,
        "cost": cost,
        "control_lower": [-1.0, -1.0],
        "control_upper": [1.0, 1.0],
        "tf_bounds": (3.0, 3.0),
    }
    t = np.linspace(0.0, 3.0, 5)
    guess = Guess(
        t, np.outer(t / 3.0, target), 0.1 * np.outer(np.cos(math.pi * t / 3.0), target[:2])
    )
    return Problem(**(settings | overrides)), guess


def resolved(cost: Cost, mesh: int, **overrides: object) -> Solution:
    sol = solve_on_mesh(*diagonal(cost, **overrides), mesh=mesh, tol=1e-11)
    assert sol.success, sol.status
    return sol


def test_magnitude_limit_multipliers_with_a_throttle_and_direction() -> None:
    # Delta-v cost with one engine, |u| <= 1: along the line of travel this is the
    # one-dimensional least-fuel move, with the same price of thrust.
    duals = duals_of(resolved(Cost.DELTA_V, 480, control_norm_max=1.0))
    assert duals.control_norm is not None
    assert np.all(duals.control_norm >= 0.0)
    assert duals.control_norm.sum() == pytest.approx(-fuel_price(1.0), rel=0.02)
    # The per-axis bounds lie outside the ball and are never reached.
    np.testing.assert_allclose(duals.control, 0.0, atol=1e-12)


def test_magnitude_limit_multipliers_match_the_re_solved_cost() -> None:
    # Minimum energy with a magnitude limit low enough to bind. The limit enters
    # the program as |u|^2 <= r^2; the multipliers are restated per unit of r.
    def cost_at(radius: float) -> float:
        return resolved(Cost.CONTROL_ENERGY, 40, control_norm_max=radius).cost

    sol = resolved(Cost.CONTROL_ENERGY, 40, control_norm_max=0.6)
    duals = duals_of(sol)
    assert duals.control_norm is not None
    assert np.linalg.norm(sol.u, axis=1).max() == pytest.approx(0.6, abs=1e-6)
    price = slope(cost_at, 0.6)
    assert price < -0.01
    assert duals.control_norm.sum() == pytest.approx(-price, abs=RESOLVE_ATOL)


def test_per_axis_multipliers_with_a_throttle_match_the_re_solved_cost() -> None:
    # Delta-v cost with a bound on each axis and none on the magnitude. Across the
    # diagonal both axes sit on their bounds while burning; the bounds enter the
    # program as constraint rows on throttle times direction.
    def cost_at(bound: float) -> float:
        limits = {"control_lower": [-bound, -bound], "control_upper": [bound, bound]}
        return resolved(Cost.DELTA_V, 60, **limits).cost

    sol = resolved(Cost.DELTA_V, 60, control_lower=[-0.8, -0.8], control_upper=[0.8, 0.8])
    duals = duals_of(sol)
    assert duals.control_norm is None
    assert np.abs(sol.u).max() == pytest.approx(0.8, abs=1e-6)
    price = slope(cost_at, 0.8)
    assert price < -0.01
    assert np.abs(duals.control).sum() == pytest.approx(-price, abs=RESOLVE_ATOL)
