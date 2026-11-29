"""The delta-v cost and the thrust-magnitude limit, against known answers.

A point in the plane moves from rest at the origin to rest one unit away, in a
direction at some angle to the x axis. Along the line of travel this is the
one-dimensional rest-to-rest problem, whose answers are known:

* fastest move with acceleration a: tf = 2 / sqrt(a);
* least fuel in fixed time tf with acceleration a: burn for tb, coast, brake for
  tb, with a tb (tf - tb) = 1, costing 2 a tb.

With a limit on the thrust magnitude the answer cannot depend on the angle. With
a limit on each axis, a diagonal move may use both axes at once, 1.41 times the
single-axis thrust, and a per-axis cost charges that at 1.41 times its magnitude.
"""

import math

import numpy as np
import pytest

from orbitect.optimize import Cost, Guess, Problem, solve, solve_on_mesh

from toy_models import DoubleIntegrator, PlanarIntegrator, rest_to_rest_guess

TF = 3.0
DIAGONAL = math.pi / 4.0


def burn_time(accel: float, tf: float = TF) -> float:
    """Length of each burn in the least-fuel rest-to-rest move over distance 1."""
    return (tf - math.sqrt(tf * tf - 4.0 / accel)) / 2.0


def planar(
    cost: Cost, angle: float, tf_bounds: tuple[float, float], **overrides: object
) -> Problem:
    settings: dict = {
        "model": PlanarIntegrator(),
        "x0": np.zeros(4),
        "xf": [math.cos(angle), math.sin(angle), 0.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0, -1.0],
        "control_upper": [1.0, 1.0],
        "tf_bounds": tf_bounds,
    }
    return Problem(**(settings | overrides))


def straight_guess(problem: Problem, tf: float) -> Guess:
    """Rest to rest along a straight line, with a small push toward the target."""
    assert problem.xf is not None
    t = np.linspace(0.0, tf, 5)
    x = np.outer(t / tf, problem.xf)
    u = 0.1 * np.outer(np.cos(math.pi * t / tf), problem.xf[:2])
    return Guess(t, x, u)


@pytest.mark.parametrize("angle", [0.0, math.pi / 6.0, DIAGONAL, 2.0])
def test_delta_v_with_a_magnitude_limit_does_not_depend_on_direction(angle: float) -> None:
    # One engine, |u| <= 1: burn 0.382, coast, brake 0.382, whatever the direction.
    p = planar(Cost.DELTA_V, angle, (TF, TF), control_norm_max=1.0)
    sol = solve(p, straight_guess(p, TF), mesh=30)
    assert sol.success, sol.status
    exact = 2.0 * burn_time(1.0)
    assert sol.delta_v == pytest.approx(exact, abs=1e-5)
    assert sol.cost == pytest.approx(exact, abs=1e-5)
    size = np.linalg.norm(sol.u, axis=1)
    assert size.max() <= 1.0 + 1e-7
    # The thrust lies along the line of travel: first toward the target, then against.
    toward = sol.u @ np.array([math.cos(angle), math.sin(angle)])
    np.testing.assert_allclose(np.abs(toward), size, atol=1e-5)
    burning = size > 0.5
    assert np.all(toward[burning & (sol.t < TF / 2)] > 0.0)
    assert np.all(toward[burning & (sol.t > TF / 2)] < 0.0)
    # Bang-off-bang in magnitude.
    assert np.mean((size < 1e-3) | (size > 1.0 - 1e-3)) > 0.9


def test_per_axis_cost_and_limits_on_a_diagonal_move() -> None:
    # Per-axis limits and per-axis cost: each axis solves its own problem over a
    # distance of 0.707 and the costs add. Both axes burn together, so the thrust
    # magnitude is 1.41 and the burns are shorter than a single engine's.
    p = planar(Cost.L1_CONTROL, DIAGONAL, (TF, TF))
    sol = solve(p, straight_guess(p, TF), mesh=30)
    assert sol.success, sol.status
    tb = burn_time(1.0 / math.cos(DIAGONAL))  # distance 0.707 at acceleration 1
    assert sol.cost == pytest.approx(2.0 * 2.0 * tb, abs=1e-5)
    # The same control measured by its magnitude: 1.41 for each burn.
    assert sol.delta_v == pytest.approx(2.0 * math.sqrt(2.0) * tb, abs=1e-5)
    assert np.linalg.norm(sol.u, axis=1).max() == pytest.approx(math.sqrt(2.0), abs=1e-5)
    # So the per-axis cost overstates this control's delta-v by 1.41, while a
    # single engine limited to magnitude 1 needs more delta-v than this one uses.
    assert sol.cost / sol.delta_v == pytest.approx(math.sqrt(2.0), abs=1e-4)
    assert sol.delta_v < 2.0 * burn_time(1.0)


def test_delta_v_cost_with_per_axis_limits_uses_the_corner() -> None:
    # Delta-v cost but limits on each axis only: the diagonal thrust of 1.41 is
    # allowed, and the components stay within their own bounds.
    p = planar(Cost.DELTA_V, DIAGONAL, (TF, TF))
    sol = solve(p, straight_guess(p, TF), mesh=30)
    assert sol.success, sol.status
    assert sol.delta_v == pytest.approx(2.0 * math.sqrt(2.0) * burn_time(math.sqrt(2.0)), abs=1e-5)
    assert np.abs(sol.u).max() <= 1.0 + 1e-7
    assert np.linalg.norm(sol.u, axis=1).max() == pytest.approx(math.sqrt(2.0), abs=1e-5)


def test_magnitude_limit_slows_the_fastest_diagonal_move() -> None:
    # Fastest rest-to-rest move over distance 1 is tf = 2 / sqrt(a). Per-axis limits
    # give a = 1.41 on the diagonal; a magnitude limit gives a = 1 in any direction.
    per_axis = planar(Cost.TIME, DIAGONAL, (0.5, 10.0))
    single = planar(Cost.TIME, DIAGONAL, (0.5, 10.0), control_norm_max=1.0)
    fast = solve_on_mesh(per_axis, straight_guess(per_axis, 2.5), mesh=40)
    slow = solve_on_mesh(single, straight_guess(single, 2.5), mesh=40)
    assert fast.success and slow.success
    h = 2.0 / 40
    assert fast.tf == pytest.approx(2.0 / 2.0**0.25, abs=h**2)
    assert slow.tf == pytest.approx(2.0, abs=h**2)
    assert np.linalg.norm(slow.u, axis=1).max() <= 1.0 + 1e-7
    assert np.linalg.norm(fast.u, axis=1).max() == pytest.approx(math.sqrt(2.0), abs=1e-5)


def test_with_one_control_the_delta_v_cost_is_the_l1_cost() -> None:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "xf": [1.0, 0.0],
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (TF, TF),
    }
    guess = Guess(*rest_to_rest_guess(TF))
    a = solve_on_mesh(Problem(cost=Cost.DELTA_V, **settings), guess, mesh=60)
    b = solve_on_mesh(Problem(cost=Cost.L1_CONTROL, **settings), guess, mesh=60)
    assert a.success and b.success
    assert a.cost == pytest.approx(b.cost, abs=1e-9)
    np.testing.assert_allclose(a.u, b.u, atol=1e-7)


def test_problem_validates_the_magnitude_limit() -> None:
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="control_norm_max"):
            planar(Cost.DELTA_V, 0.0, (TF, TF), control_norm_max=bad)
    with pytest.raises(ValueError, match="include zero"):
        planar(Cost.DELTA_V, 0.0, (TF, TF), control_lower=[0.5, -1.0])
