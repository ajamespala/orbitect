"""Automatic scaling: the same problem in any units gives the same answer."""

import numpy as np
import pytest
from unit_size_problem import RADIUS_KM, TIME_S, transfer

from orbitect.optimize import Scaling, auto_scaling, solve, solve_on_mesh
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

EARTH_MOON_UNITS = (389703.264829278, 382981.289129055)
UNITS = {"canonical": (RADIUS_KM, TIME_S), "km and s": (1.0, 1.0), "Earth-Moon": EARTH_MOON_UNITS}


def test_sizes_come_from_the_guess_and_the_bounds() -> None:
    problem, guess = transfer(1.0, 1.0)
    sizes = auto_scaling(problem, guess)
    # Positions share the largest radius, 8,400 km; velocities are a few km/s
    # and stay; the thrust limit is millimetres per second squared.
    assert sizes.state.tolist() == [8400.0] * 3 + [1.0] * 3
    assert sizes.control == pytest.approx(0.5 * 398600.4418 / 7000.0**2)
    assert sizes.time == pytest.approx(guess.t[-1])
    assert not sizes.trivial
    assert sizes.summary()["state"][0] == 8400.0
    # In canonical units nothing needs scaling, and nothing is scaled.
    assert auto_scaling(*transfer(RADIUS_KM, TIME_S)).trivial
    # A wider band leaves more alone.
    assert auto_scaling(problem, guess, band=(1e-6, 1e6)).trivial


def test_a_problem_near_unit_size_is_left_exactly_as_it_was() -> None:
    problem = escape_problem()
    from orbitect.optimize import burn_coast_guess

    guess = burn_coast_guess(problem)
    assert auto_scaling(problem, guess).trivial
    plain = solve_on_mesh(problem, guess, 20, scaling=None)
    auto = solve_on_mesh(problem, guess, 20)
    assert auto.iterations == plain.iterations
    np.testing.assert_array_equal(auto.x, plain.x)


@pytest.mark.parametrize("name", list(UNITS))
def test_the_answer_does_not_depend_on_the_units(name: str) -> None:
    length, time = UNITS[name]
    reference_problem, reference_guess = transfer(RADIUS_KM, TIME_S)
    reference = solve_on_mesh(reference_problem, reference_guess, 30, scaling=None)
    problem, guess = transfer(length, time)
    answer = solve_on_mesh(problem, guess, 30)
    assert answer.success and reference.success
    # Thrust energy has units of length squared over time cubed.
    to_canonical = (length / RADIUS_KM) ** 2 / (time / TIME_S) ** 3
    assert answer.cost * to_canonical == pytest.approx(reference.cost, rel=1e-9)
    np.testing.assert_allclose(answer.x[:, :3] * length / RADIUS_KM, reference.x[:, :3], atol=1e-8)
    # The multipliers come back in the problem's own units: the costate, flown
    # through the propagator with the model's Jacobian, obeys its equation.
    # The report's tolerances are in the problem's own units: a ten-thousandth
    # of the orbit's radius and of its speed, whatever they are called.
    flown = feasibility_report(
        answer,
        position_tol=1e-4 * RADIUS_KM / length,
        velocity_tol=1e-4 * (RADIUS_KM / TIME_S) / (length / time),
    )
    assert flown.passed, str(flown)
    report = pontryagin_report(answer)
    assert report.passed, str(report)
    # A costate is cost per unit of state: position costates scale accordingly.
    assert answer.duals is not None and reference.duals is not None
    factor = to_canonical * RADIUS_KM / length
    # Multipliers settle to the solver's tolerance in its own scaled units, so
    # two unit systems agree on them less closely than on the cost: 3e-6 seen.
    np.testing.assert_allclose(
        answer.duals.costate[:, :3] * factor, reference.duals.costate[:, :3], rtol=1e-5
    )


def test_given_sizes_are_used_and_checked() -> None:
    problem, guess = transfer(1.0, 1.0)
    by_hand = Scaling(state=[7000.0] * 3 + [7.5] * 3, control=4e-3, time=1500.0, rows=False)
    answer = solve(problem, guess, mesh=30, scaling=by_hand)
    auto = solve(problem, guess, mesh=30)
    assert answer.success and answer.cost == pytest.approx(auto.cost, rel=1e-8)
    with pytest.raises(ValueError, match="shape"):
        solve_on_mesh(problem, guess, 10, scaling=Scaling(state=[1.0, 1.0]))
    with pytest.raises(ValueError, match="positive"):
        Scaling(state=[1.0, 0.0])
    with pytest.raises(ValueError, match="band"):
        Scaling(state=[1.0], band=(2.0, 3.0))
    with pytest.raises(ValueError, match="'auto'"):
        solve_on_mesh(problem, guess, 10, scaling="yes")
    with pytest.raises(ValueError, match="'auto'"):
        solve(problem, guess, 10, scaling="yes")
