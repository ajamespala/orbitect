"""Choosing what to minimize: one problem, several costs, every measure reported.

The test case is the rest-to-rest move over distance 1 with |u| <= 1, whose
answers are known for each cost:

* least thrust energy in time 3: u = (2/3)(1 - 2t/3), energy 6/27, effort 1;
* least fuel in time 3: burn, coast, brake with tb = (3 - sqrt(5)) / 2, effort
  2 tb, energy tb;
* least time: full thrust then full reverse, tf = 2, effort 2, energy 1.

Each answer is the best under its own cost and worse under the others.
"""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, solve
from orbitect.verify.benchmarks import escape_problem

from toy_models import DoubleIntegrator, rest_to_rest_guess

TB = (3.0 - math.sqrt(5.0)) / 2.0


def move(cost: Cost, tf_bounds: tuple[float, float] = (3.0, 3.0)) -> Problem:
    return Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        xf=[1.0, 0.0],
        cost=cost,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=tf_bounds,
    )


def manual(t: list[float], u: list[list[float]], cost: Cost = Cost.DELTA_V) -> Solution:
    nodes = np.array(t)
    return Solution(move(cost), nodes, np.zeros((nodes.size, 2)), np.array(u), 0.0, True, "", 0)


def test_every_cost_has_a_plain_label() -> None:
    labels = {cost: cost.label for cost in Cost}
    assert labels == {
        Cost.L1_CONTROL: "Per-axis thrust effort",
        Cost.CONTROL_ENERGY: "Thrust energy",
        Cost.DELTA_V: "Delta-v",
        Cost.TIME: "Flight time",
        Cost.END: "Value at the end",
    }


def test_with_cost_changes_only_the_cost() -> None:
    fuel = move(Cost.L1_CONTROL)
    energy = fuel.with_cost(Cost.CONTROL_ENERGY)
    assert (fuel.cost, energy.cost) == (Cost.L1_CONTROL, Cost.CONTROL_ENERGY)
    assert energy.model is fuel.model and energy.tf_bounds == fuel.tf_bounds
    np.testing.assert_array_equal(energy.x0, fuel.x0)
    np.testing.assert_array_equal(energy.control_upper, fuel.control_upper)
    # The new problem is validated like any other.
    lopsided = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        cost=Cost.TIME,
        control_lower=[0.5],
        control_upper=[1.0],
        tf_bounds=(1.0, 2.0),
    )
    with pytest.raises(ValueError, match="include zero"):
        lopsided.with_cost(Cost.DELTA_V)


def test_replace_changes_any_setting_and_validates_the_result() -> None:
    p = move(Cost.DELTA_V)
    longer = p.replace(tf_bounds=(2.0, 6.0), time_tiebreak=0.0)
    assert longer.tf_bounds == (2.0, 6.0) and longer.time_tiebreak == 0.0
    assert p.tf_bounds == (3.0, 3.0) and p.time_tiebreak == 1e-3  # the original is untouched
    assert longer.cost is p.cost and longer.model is p.model
    with pytest.raises(ValueError, match="tf_bounds"):
        p.replace(tf_bounds=(5.0, 2.0))
    with pytest.raises(TypeError):
        p.replace(flight_time=3.0)


def test_thrust_energy_is_exact_for_a_piecewise_linear_control() -> None:
    # u rises 0 to 1 over [0, 1]: half the integral of s^2 is 1/6. Then it falls
    # 1 to -1 over [1, 3]: half the integral of (1 - s)^2 over two units is 1/3.
    sol = manual([0.0, 1.0, 3.0], [[0.0], [1.0], [-1.0]])
    assert sol.control_energy == pytest.approx(0.5, rel=1e-15)
    to_m2s3 = (EARTH_MOON.AU_kms2 * 1e3) ** 2 * EARTH_MOON.TU_s
    assert sol.control_energy_m2s3 == pytest.approx(0.5 * to_m2s3, rel=1e-15)
    # A constant control: one half of u squared, times the time.
    assert manual([0.0, 2.0], [[0.6], [0.6]]).control_energy == pytest.approx(0.36, rel=1e-15)


def test_measures_report_everything_whichever_cost_was_minimized() -> None:
    sol = manual([0.0, 2.0], [[0.6], [0.6]], Cost.CONTROL_ENERGY)
    m = sol.measures()
    assert list(m) == [
        "minimized",
        "delta_v_ms",
        "per_axis_effort_ms",
        "thrust_energy_m2s3",
        "flight_days",
    ]
    assert m["minimized"] == "Thrust energy"
    assert m["delta_v_ms"] == sol.delta_v_ms and m["per_axis_effort_ms"] == sol.control_l1_ms
    assert m["thrust_energy_m2s3"] == sol.control_energy_m2s3
    assert m["flight_days"] == sol.duration_days


def test_each_cost_wins_on_its_own_measure() -> None:
    fuel_problem = move(Cost.DELTA_V)
    guess = Guess(*rest_to_rest_guess(3.0))
    fuel = solve(fuel_problem, guess, mesh=30)
    energy = solve(fuel_problem.with_cost(Cost.CONTROL_ENERGY), guess, mesh=30)
    fastest = solve(move(Cost.TIME, (0.5, 3.0)), guess, mesh=30)
    assert fuel.success and energy.success and fastest.success

    # The known answers, each measured three ways: effort, energy, time.
    expected = {
        "fuel": (fuel, 2.0 * TB, TB, 3.0),
        "energy": (energy, 1.0, 6.0 / 27.0, 3.0),
        "time": (fastest, 2.0, 1.0, 2.0),
    }
    for name, (sol, effort, thrust_energy, duration) in expected.items():
        assert sol.delta_v == pytest.approx(effort, abs=2e-3), name
        assert sol.control_energy == pytest.approx(thrust_energy, abs=2e-3), name
        assert sol.tf == pytest.approx(duration, abs=2e-3), name

    # The energy answer is smooth, as derived: a straight line through zero.
    np.testing.assert_allclose(energy.u[:, 0], (2 / 3) * (1 - 2 * energy.t / 3), atol=1e-6)

    # No answer is best at everything: each wins only on what it minimized.
    assert fuel.delta_v < min(energy.delta_v, fastest.delta_v)
    assert energy.control_energy < min(fuel.control_energy, fastest.control_energy)
    assert fastest.tf < min(fuel.tf, energy.tf)


def test_escape_problem_takes_any_cost_with_either_vehicle() -> None:
    assert escape_problem().cost is Cost.L1_CONTROL
    assert escape_problem(single_thruster=True).cost is Cost.DELTA_V
    # A cost on the final state needs its function too; it has tests of its own.
    for cost in (cost for cost in Cost if cost is not Cost.END):
        assert escape_problem(cost=cost).cost is cost
        one_engine = escape_problem(single_thruster=True, cost=cost)
        assert one_engine.cost is cost and one_engine.control_norm_max is not None


# --- A price on flight time ---------------------------------------------------------


def speed_problem(cost: Cost, **overrides: object) -> Problem:
    """From rest, reach a speed of 0.5 at any time up to 10, with |u| <= 1."""
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (0.2, 10.0),
        "terminal": [Constraint("speed", lambda x: x[1], lower=0.5)],
    }
    return Problem(**(settings | overrides))


def test_time_tiebreak_ends_a_fuel_optimal_flight_at_the_goal() -> None:
    # Reaching a speed of 0.5 costs 0.5 of fuel whenever the burn happens, and
    # coasting afterward is free, so every flight time from 0.5 to 10 is equally
    # cheap. The price on time picks the shortest: full thrust from the start.
    guess = Guess(np.array([0.0, 4.0]), np.array([[0.0, 0.0], [1.0, 0.5]]), np.zeros((2, 1)))
    priced = solve(speed_problem(Cost.DELTA_V), guess, mesh=20)
    assert priced.success, priced.status
    # An interior-point solver stops a hair inside the thrust bound, so the
    # flight is a few parts in 1e5 longer than the exact 0.5.
    assert priced.tf == pytest.approx(0.5, abs=1e-4)
    np.testing.assert_allclose(priced.u, 1.0, atol=1e-3)
    # The reported cost is the fuel alone, without the price on time.
    assert priced.cost == pytest.approx(0.5, abs=1e-6)
    assert priced.cost == pytest.approx(priced.delta_v, abs=1e-6)

    # With the price off the cost is the same and the flight time is whatever the
    # solver happened to land on.
    free = solve(speed_problem(Cost.DELTA_V, time_tiebreak=0.0), guess, mesh=20)
    assert free.success, free.status
    assert free.cost == pytest.approx(0.5, abs=1e-6)
    assert free.tf >= 0.5 - 1e-6


def test_time_tiebreak_leaves_the_energy_cost_alone() -> None:
    # Thrust energy does depend on flight time: the gentlest way to reach a speed
    # of 0.5 is a constant 0.05 for the full 10 time units, energy 0.0125. A price
    # on time would trade that away, so it is not applied to this cost.
    guess = Guess(np.array([0.0, 4.0]), np.array([[0.0, 0.0], [1.0, 0.5]]), np.full((2, 1), 0.1))
    for price in (0.0, 1e-3, 1e-1):
        sol = solve(speed_problem(Cost.CONTROL_ENERGY, time_tiebreak=price), guess, mesh=20)
        assert sol.success, sol.status
        assert sol.tf == pytest.approx(10.0, abs=1e-6)
        assert sol.cost == pytest.approx(0.0125, abs=1e-7)
        np.testing.assert_allclose(sol.u, 0.05, atol=1e-6)


def test_time_tiebreak_is_validated() -> None:
    for bad in (-1e-3, math.inf, math.nan):
        with pytest.raises(ValueError, match="time_tiebreak"):
            speed_problem(Cost.DELTA_V, time_tiebreak=bad)
