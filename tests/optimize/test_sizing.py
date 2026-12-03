"""Constants the solver chooses, a cost on the final state and budgets over a flight."""

import numpy as np
import pytest
from sizing_problem import sizing_guess, sizing_model, sizing_problem

from orbitect.optimize import Cost, solve, solve_on_mesh
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

# The least propellant is flat near its optimum: 1% in exhaust velocity moves it
# by a part in 100,000. So the propellant is compared tightly and the chosen
# exhaust velocity loosely.
PROPELLANT_RTOL = 1e-4
CHOICE_RTOL = 2e-2


def spent(solution: object) -> float:
    return float(1.0 - solution.x[-1, 2])  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def chosen() -> object:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    return solve(problem, sizing_guess(problem), mesh=20)


def test_the_solver_chooses_the_exhaust_velocity_and_both_reports_pass(chosen: object) -> None:
    assert chosen.success  # type: ignore[attr-defined]
    velocity = float(chosen.x[0, 3])  # type: ignore[attr-defined]
    assert 9.0 < velocity < 10.0
    # A constant does not change along the flight.
    assert np.ptp(chosen.x[:, 3]) < 1e-9  # type: ignore[attr-defined]
    flown = feasibility_report(chosen)  # type: ignore[arg-type]
    assert flown.passed, str(flown)
    assert flown["Values chosen at the start: smallest margin to their bounds"].value > 1.0
    report = pontryagin_report(chosen)  # type: ignore[arg-type]
    assert report.passed, str(report)
    # Free and off its bounds, the constant is worth nothing more at the margin.
    assert report["Transversality: values chosen at the start"].passed
    for side in ("lowest", "highest"):
        price = report.price(f"Exhaust velocity: {side} allowed")
        assert price.active == "no" and price.value == 0.0


def test_fixed_values_on_either_side_spend_more(chosen: object) -> None:
    best = float(chosen.x[0, 3])  # type: ignore[attr-defined]
    for factor in (0.9, 1.04):
        fixed = sizing_problem(factor * best, factor * best)
        answer = solve(fixed, sizing_guess(fixed), mesh=20)
        assert answer.success
        assert spent(answer) > spent(chosen) * (1.0 + 1e-4)


def test_a_bound_that_binds_is_priced_by_what_loosening_it_saves() -> None:
    answers = []
    for highest in (8.0, 8.02):
        problem = sizing_problem(0.5, highest, nominal=3.0)
        answers.append(solve(problem, sizing_guess(problem), mesh=20))
    tight, looser = answers
    assert tight.success and looser.success
    assert tight.x[0, 3] == pytest.approx(8.0, abs=1e-6)
    report = pontryagin_report(tight)
    assert report.passed, str(report)
    price = report.price("Exhaust velocity: highest allowed")
    assert price.active == "yes"
    saved = (spent(tight) - spent(looser)) / 0.02
    assert price.value == pytest.approx(saved, rel=2e-2)


def test_a_budget_on_engine_time_costs_propellant_and_has_a_price(chosen: object) -> None:
    free_time = float(chosen.x[-1, 4])  # type: ignore[attr-defined]
    answers = []
    step = 0.005
    for limit in (0.8 * free_time, 0.8 * free_time - step, 0.8 * free_time + step):
        problem = sizing_problem(0.5, 12.0, nominal=3.0, on_time=limit)
        answers.append(solve(problem, sizing_guess(problem), mesh=20))
    tight, tighter, looser = answers
    assert all(answer.success for answer in answers)
    assert tight.x[-1, 4] == pytest.approx(0.8 * free_time, abs=1e-7)
    assert spent(tight) > spent(chosen)
    flown = feasibility_report(tight)
    assert flown.passed, str(flown)
    assert flown["Engine-on time: margin at the end"].value == pytest.approx(0.0, abs=1e-6)
    report = pontryagin_report(tight)
    assert report.passed, str(report)
    # The total's costate is constant: its price, all the way along.
    held = report.costate[:, 4]
    assert np.ptp(held) < 1e-6 * abs(held).max()
    price = report.price("Engine-on time")
    saved = (spent(tighter) - spent(looser)) / (2.0 * step)
    assert price.active == "at the end" and price.value == pytest.approx(saved, rel=1e-2)
    # A budget above what the flight uses changes nothing and costs nothing.
    roomy = sizing_problem(0.5, 12.0, nominal=3.0, on_time=1.2 * free_time)
    same = solve(roomy, sizing_guess(roomy), mesh=20)
    assert spent(same) == pytest.approx(spent(chosen), rel=PROPELLANT_RTOL)
    assert pontryagin_report(same).price("Engine-on time").value == 0.0


@pytest.mark.parametrize("method", ["radau", "birkhoff"])
def test_every_transcription_reaches_the_same_propellant(chosen: object, method: str) -> None:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    answer = solve(problem, sizing_guess(problem), mesh=20, method=method, mesh_tol=1e-10)
    assert answer.success
    assert spent(answer) == pytest.approx(spent(chosen), rel=PROPELLANT_RTOL)
    assert answer.x[0, 3] == pytest.approx(chosen.x[0, 3], rel=CHOICE_RTOL)  # type: ignore[attr-defined]
    assert feasibility_report(answer).passed
    report = pontryagin_report(answer)
    assert report.passed, str(report)


def test_the_summary_reports_thrust_not_throttle(chosen: object) -> None:
    measures = chosen.measures()  # type: ignore[attr-defined]
    assert measures["minimized"] == "Propellant"
    assert measures["constant: Exhaust velocity"] == pytest.approx(chosen.x[0, 3])  # type: ignore[attr-defined]
    assert measures["total: Engine-on time"] == pytest.approx(chosen.x[-1, 4])  # type: ignore[attr-defined]
    # The control is a throttle; the thrust is ten over the exhaust velocity times it.
    level = 10.0 / float(chosen.x[0, 3])  # type: ignore[attr-defined]
    assert chosen.thrust_factor == pytest.approx(level)  # type: ignore[attr-defined]
    assert chosen.delta_v * level == pytest.approx(  # type: ignore[attr-defined]
        level * float(chosen.x[-1, 4]),  # type: ignore[attr-defined]
        rel=1e-3,
    )


def test_problem_checks_its_new_settings() -> None:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    model = sizing_model()
    nan = np.full(model.state_dim, np.nan)
    with pytest.raises(ValueError, match="both"):
        problem.replace(start_upper=None)
    with pytest.raises(ValueError, match="same places"):
        problem.replace(start_upper=nan)
    with pytest.raises(ValueError, match="within"):
        low, high = nan.copy(), nan.copy()
        low[3], high[3] = 5.0, 12.0
        problem.replace(start_lower=low, start_upper=high)
    with pytest.raises(ValueError, match="only with it"):
        problem.replace(cost=Cost.TIME)
    with pytest.raises(ValueError, match="whole-number"):
        problem.replace(whole=(2,))
    assert problem.start_free.tolist() == [False, False, False, True, False]
    # On a fixed mesh too, the chosen value is the solver's, not the nominal one.
    once = solve_on_mesh(problem, sizing_guess(problem), 40)
    assert once.success and once.x[0, 3] > 8.0


def test_a_price_on_time_settles_a_flight_whose_time_is_free() -> None:
    # The same trip with between 2 and 3 time units allowed. More time always
    # saves propellant here, so with no price the flight takes all 3. A price on
    # time above what the last moment saves makes the solver stop short of 3,
    # and the Hamiltonian balances that price.
    from dataclasses import replace

    base = sizing_problem(0.5, 12.0, nominal=3.0).replace(tf_bounds=(2.0, 3.0))
    unpriced = solve(base, sizing_guess(base), mesh=20)
    assert unpriced.success and unpriced.t[-1] == pytest.approx(3.0, abs=1e-6)
    saved_at_the_limit = abs(pontryagin_report(unpriced).hamiltonian_expected)
    priced_cost = replace(base.end_cost, time_price=4.0 * saved_at_the_limit)
    priced = solve(base.replace(end_cost=priced_cost), sizing_guess(base), mesh=20)
    assert priced.success and 2.0 < priced.t[-1] < 3.0 - 1e-3
    # The reported cost is the propellant alone, and it is more than with all the time.
    assert priced.cost == pytest.approx(-priced.x[-1, 2])
    assert spent(priced) > spent(unpriced)
    report = pontryagin_report(priced)
    assert report.passed, str(report)
    assert report.hamiltonian_expected == pytest.approx(-priced_cost.time_price, rel=1e-6)
