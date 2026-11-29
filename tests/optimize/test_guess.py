"""Burn-then-coast shooting for starting guesses."""

import math

import numpy as np
import pytest

from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    GuessError,
    Problem,
    burn_coast_guess,
    coast_guess,
    solve_on_mesh,
)
from orbitect.propagate import propagate_control

from toy_models import DoubleIntegrator, PlanarIntegrator

REACH = Constraint("reach", lambda x: x[0], lower=1.0)


def reach_problem(**overrides: object) -> Problem:
    """From rest at 0, get to x >= 1 with |u| <= 1."""
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "cost": Cost.L1_CONTROL,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (0.5, 10.0),
        "terminal": [REACH],
    }
    return Problem(**(settings | overrides))


def test_picks_the_cheapest_burn_that_arrives_in_time() -> None:
    # Burning +1 for d leaves speed d at position d^2 / 2, so x = 1 is reached at
    # t = 1 / d + d / 2. For d = 0.1 that is 10.05, just too late; d = 0.2 arrives
    # at 5.1 and is the cheapest that works. Burning -1 never arrives.
    guess = burn_coast_guess(reach_problem(), [0.1, 0.2, 0.4], points=50)
    assert guess.t.size == 50 and guess.t[0] == 0.0
    assert guess.t[-1] == pytest.approx(5.1, abs=1e-8)
    burning = guess.t <= 0.2
    np.testing.assert_array_equal(guess.u[burning, 0], 1.0)
    np.testing.assert_array_equal(guess.u[~burning, 0], 0.0)
    # The returned control falls to zero over a sliver of time after the burn
    # (a millionth of the coast), which adds a few parts per million of impulse.
    assert guess.x[-1, 0] == pytest.approx(1.0, abs=1e-4)
    assert guess.x[-1, 1] == pytest.approx(0.2, abs=1e-5)
    # The guess obeys the dynamics: flying its control reproduces its states.
    _, flown = propagate_control(DoubleIntegrator(), [0.0, 0.0], guess.t, guess.u)
    np.testing.assert_allclose(flown, guess.x, rtol=0, atol=1e-12)


def test_minimum_time_picks_the_fastest_candidate() -> None:
    # Arrival times 1 / d + d / 2: 5.1, 2.7 and 1.5 for d = 0.2, 0.4, 1.0.
    guess = burn_coast_guess(reach_problem(cost=Cost.TIME), [0.2, 0.4, 1.0])
    assert guess.t[-1] == pytest.approx(1.5, abs=1e-8)


def test_candidates_that_break_a_path_constraint_are_skipped() -> None:
    # A speed limit of 0.3 rules out the 0.4 burn; 0.2 is the fastest left.
    limit = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.3)
    guess = burn_coast_guess(reach_problem(cost=Cost.TIME, path=[limit]), [0.2, 0.4])
    assert guess.t[-1] == pytest.approx(5.1, abs=1e-8)
    assert guess.x[:, 1].max() <= 0.2 + 1e-5


def test_arrivals_before_the_earliest_final_time_are_rejected() -> None:
    # d = 1.0 arrives at 1.5, before the earliest allowed final time of 2.
    guess = burn_coast_guess(reach_problem(cost=Cost.TIME, tf_bounds=(2.0, 10.0)), [0.4, 1.0])
    assert guess.t[-1] == pytest.approx(2.7, abs=1e-8)


def test_default_durations_scale_with_the_allowed_flight_time() -> None:
    guess = burn_coast_guess(reach_problem())
    # Defaults run from 0.2 to 20 percent of the 10 time units allowed; the
    # shortest that arrives in time is the first above 0.1.
    durations = np.geomspace(0.002, 0.2, 16) * 10.0
    expected = durations[durations / 2 + 1 / durations <= 10.0][0]
    assert guess.t[np.flatnonzero(guess.u[:, 0] > 0.0)[-1]] == pytest.approx(expected, rel=1e-12)


def test_failure_and_bad_input_are_reported() -> None:
    with pytest.raises(GuessError, match="no burn-then-coast candidate"):
        burn_coast_guess(reach_problem(tf_bounds=(0.5, 2.0)), [0.1, 0.2])
    with pytest.raises(ValueError, match="terminal constraint"):
        burn_coast_guess(reach_problem(terminal=[]))
    with pytest.raises(ValueError, match="fixed final state"):
        burn_coast_guess(reach_problem(xf=[1.0, 0.0]))
    for bad in ([0.0, 1.0], [20.0]):
        with pytest.raises(ValueError, match="burn durations"):
            burn_coast_guess(reach_problem(), bad)


def test_candidates_respect_a_thrust_magnitude_limit() -> None:
    # Reach x + y >= 1.5 in the plane with |u| <= 1. The cheapest way per unit of
    # delta-v is the diagonal, which the per-axis levels give as (1, 1), magnitude
    # 1.41. It must be scaled back to magnitude 1.
    goal = Constraint("reach", lambda x: x[0] + x[1], lower=1.5)
    problem = Problem(
        model=PlanarIntegrator(),
        x0=np.zeros(4),
        cost=Cost.DELTA_V,
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        control_norm_max=1.0,
        tf_bounds=(0.5, 10.0),
        terminal=[goal],
    )
    guess = burn_coast_guess(problem, [0.2, 0.4])
    size = np.linalg.norm(guess.u, axis=1)
    assert size.max() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(guess.u[0], [math.sqrt(0.5), math.sqrt(0.5)], rtol=1e-12)
    assert goal.margin(guess.x[-1]) == pytest.approx(0.0, abs=1e-4)


def test_coast_guess_extends_a_solution_with_a_ballistic_arc() -> None:
    # Full thrust reaches x = 1 at t = sqrt(2) with speed sqrt(2); coasting on to
    # t = 3 adds (3 - sqrt(2)) sqrt(2) of distance at that speed.
    problem = reach_problem(cost=Cost.TIME)
    guess = Guess(np.array([0.0, 2.0]), np.array([[0.0, 0.0], [1.0, 1.0]]), np.ones((2, 1)))
    sol = solve_on_mesh(problem, guess, mesh=10)
    assert sol.success and sol.tf == pytest.approx(math.sqrt(2.0), abs=1e-7)
    longer = coast_guess(sol, 3.0, points=5)
    assert longer.t.size == sol.t.size + 5 and longer.t[-1] == 3.0
    np.testing.assert_array_equal(longer.u[: sol.t.size], sol.u)
    np.testing.assert_array_equal(longer.u[sol.t.size :], 0.0)
    assert longer.x[-1, 1] == pytest.approx(math.sqrt(2.0), abs=1e-4)
    assert longer.x[-1, 0] == pytest.approx(
        1.0 + (3.0 - math.sqrt(2.0)) * math.sqrt(2.0), abs=1e-3
    )
    with pytest.raises(ValueError, match="later than"):
        coast_guess(sol, 1.0)
    with pytest.raises(ValueError, match="points"):
        coast_guess(sol, 3.0, points=0)
