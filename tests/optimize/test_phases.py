"""Several phases in one problem, joined by linkage conditions."""

import numpy as np
import pytest
from phased_problem import DISTANCE, DURATION, EXHAUST, one_phase, three_phases

from orbitect.core.progress import ProgressUpdate
from orbitect.optimize import (
    TIMED_OUT,
    Constraint,
    Cost,
    Link,
    Phases,
    solve,
    solve_phases,
    solve_phases_on_mesh,
)
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator

# Two transcriptions of the same optimum, each refined to a thousandth of the
# flight at its thrust switches.
SAME_OPTIMUM_RTOL = 1e-4


@pytest.fixture(scope="module")
def single() -> object:
    problem, guess = one_phase()
    return solve(problem.replace(time_tiebreak=0.0), guess, mesh=20)


@pytest.fixture(scope="module")
def phased() -> object:
    return solve_phases(*three_phases(), 8)


def test_three_phases_agree_with_the_one_phase_answer(single: object, phased: object) -> None:
    assert single.success and phased.success  # type: ignore[attr-defined]
    assert phased.cost == pytest.approx(single.cost, rel=SAME_OPTIMUM_RTOL)  # type: ignore[attr-defined]
    burn, coast, brake = phased.solutions  # type: ignore[attr-defined]
    # Each phase starts where and when the one before it ends.
    for before, after in ((burn, coast), (coast, brake)):
        np.testing.assert_allclose(after.x[0], before.x[-1], atol=1e-9)
        assert after.t[0] == pytest.approx(before.t[-1], abs=1e-12)
    assert brake.t[-1] - burn.t[0] == pytest.approx(DURATION, abs=1e-9)
    np.testing.assert_allclose(brake.x[-1, :2], [DISTANCE, 0.0], atol=1e-9)
    assert np.all(coast.u == 0.0)
    spent = 1.0 - brake.x[-1, 2]
    assert spent == pytest.approx(1.0 - single.x[-1, 2], rel=SAME_OPTIMUM_RTOL)  # type: ignore[attr-defined]
    assert phased.summary()["propellant_fraction"] == pytest.approx(spent)  # type: ignore[attr-defined]


def test_both_reports_cover_the_phases_and_the_junctions(phased: object) -> None:
    flown = phased_feasibility_report(phased)  # type: ignore[arg-type]
    assert flown.passed, str(flown)
    # The flight is flown in one piece: the coast starts where the flown burn ended.
    assert flown["Coast: Initial state error"].value < 1e-8
    assert flown["Brake: Endpoint position error"].passed
    report = phased_pontryagin_report(phased)  # type: ignore[arg-type]
    assert report.passed, str(report)
    # Neither junction's time is pinned, so the Hamiltonian is continuous across both.
    assert len(report.junctions) == 2
    assert report["Junction Burn to Coast: step in the Hamiltonian"].value < 1e-4
    assert report["Coast: Costate equation"].passed
    # The whole flight's time is fixed, and making it longer would save propellant.
    assert phased.total_time_multiplier > 0.0  # type: ignore[attr-defined]
    summary = report.summary()
    assert summary["passed"] and [phase["name"] for phase in summary["phases"]] == [
        "Burn",
        "Coast",
        "Brake",
    ]
    assert any(price["name"].startswith("Brake: End position") for price in summary["prices"])
    assert "PASS" in str(report) and "Junctions" in str(report)


def test_the_costate_carries_across_a_plain_junction(phased: object) -> None:
    burn, coast, brake = phased.solutions  # type: ignore[attr-defined]
    for before, after in ((burn, coast), (coast, brake)):
        np.testing.assert_allclose(
            after.duals.costate_before[0], before.duals.costate_before[-1], atol=1e-7
        )
    # And it is the one-phase costate: the position costate is one constant.
    held = [phase.duals.costate[:, 0] for phase in phased.solutions]  # type: ignore[attr-defined]
    assert np.ptp(np.concatenate(held)) < 1e-6


@pytest.mark.parametrize("method", ["radau", "birkhoff"])
def test_every_transcription_solves_phases(single: object, method: str) -> None:
    answer = solve_phases(*three_phases(), 6, method=method)
    assert answer.success
    assert answer.cost == pytest.approx(single.cost, rel=SAME_OPTIMUM_RTOL)  # type: ignore[attr-defined]
    assert phased_feasibility_report(answer).passed
    report = phased_pontryagin_report(answer, costate_tol=1e-5)
    assert report.passed, str(report)


def test_two_engines_share_one_tank() -> None:
    spent = {}
    for engines in ((EXHAUST, EXHAUST), (EXHAUST, 2.0 * EXHAUST), (2.0 * EXHAUST, 2.0 * EXHAUST)):
        answer = solve_phases(*three_phases(*engines), 8)
        assert answer.success
        assert phased_feasibility_report(answer).passed
        assert phased_pontryagin_report(answer).passed
        spent[engines] = answer.summary()["propellant_fraction"]
    low, mixed, high = spent.values()
    # A better engine for the second burn alone saves part of what two would.
    assert high < mixed < low
    # The same flight needs the same delta-v, so each burn follows the rocket
    # equation with its own engine: the mass ratios multiply.
    answer = solve_phases(*three_phases(EXHAUST, 2.0 * EXHAUST), 8)
    burn, _, brake = answer.solutions
    ratio = (burn.x[-1, 2] / burn.x[0, 2]) * (brake.x[-1, 2] / brake.x[0, 2])
    assert 1.0 - ratio == pytest.approx(mixed, rel=1e-9)
    # Each phase's own fraction is of the mass it started with, so those do
    # not add up; its share of the first mass does.
    rows = answer.summary()["phases"]
    shares = [row["flight_propellant_fraction"] for row in rows]
    assert sum(shares) == pytest.approx(mixed, rel=1e-9)
    assert rows[2]["propellant_fraction"] == pytest.approx(shares[2] / burn.x[-1, 2], rel=1e-9)
    assert sum(row["propellant_fraction"] for row in rows) > mixed


def test_a_shared_propellant_budget_is_respected_and_priced() -> None:
    # Least time with a tank too small for the fastest flight: both burns draw
    # on the one tank, and a kilogram more would buy time.
    def fastest(propellant: float | None, pieces: int) -> tuple[object, object]:
        if pieces == 1:
            problem, guess = one_phase()
            tank = Constraint("Propellant on board", lambda x: x[2], lower=1.0 - 0.3)
            problem = problem.replace(cost=Cost.TIME, tf_bounds=(0.5, 4.0), terminal=(tank,))
            answer = solve(problem, guess, mesh=20)
            return answer, pontryagin_report(answer)
        phases, guesses = three_phases(propellant=propellant)
        problems = tuple(p.replace(cost=Cost.TIME, tf_bounds=(0.02, 4.0)) for p in phases.problems)
        answer = solve_phases(Phases(problems, names=phases.names), guesses, 8)
        return answer, phased_pontryagin_report(answer)

    whole, whole_report = fastest(0.3, 1)
    parts, parts_report = fastest(0.3, 3)
    assert whole.success and parts.success  # type: ignore[attr-defined]
    assert whole_report.passed and parts_report.passed, str(parts_report)  # type: ignore[attr-defined]
    last = parts.solutions[-1]  # type: ignore[attr-defined]
    assert last.x[-1, 2] == pytest.approx(0.7, abs=1e-8)
    flight = last.t[-1] - parts.solutions[0].t[0]  # type: ignore[attr-defined]
    assert flight == pytest.approx(whole.t[-1], rel=SAME_OPTIMUM_RTOL)  # type: ignore[attr-defined]
    price = parts_report.price("Brake: Propellant on board")  # type: ignore[attr-defined]
    assert price.active == "at the end"
    assert price.value == pytest.approx(
        whole_report.price("Propellant on board").value,  # type: ignore[attr-defined]
        rel=1e-3,
    )
    # A tank with room to spare changes nothing and costs nothing.
    roomy, roomy_report = fastest(0.9, 3)
    free, _ = fastest(None, 3)
    assert roomy.cost == pytest.approx(free.cost, rel=SAME_OPTIMUM_RTOL)  # type: ignore[attr-defined]
    assert roomy_report.price("Brake: Propellant on board").value == 0.0  # type: ignore[attr-defined]


def test_a_condition_at_a_junction_is_met_and_costs_propellant(phased: object) -> None:
    # Pass a point at a set speed where the coast ends: faster than the free
    # flight coasts, so the first burn must be harder.
    phases, guesses = three_phases()
    free_speed = float(phased.solutions[1].x[-1, 1])  # type: ignore[attr-defined]
    waypoint = Constraint(
        "Speed at the waypoint", lambda x: x[1], lower=1.2 * free_speed, upper=1.2 * free_speed
    )
    problems = list(phases.problems)
    problems[1] = problems[1].replace(terminal=(waypoint,))
    held = Phases(tuple(problems), names=phases.names, total_time=phases.total_time)
    answer = solve_phases(held, guesses, 8)
    assert answer.success
    assert answer.solutions[1].x[-1, 1] == pytest.approx(1.2 * free_speed, abs=1e-9)
    assert answer.cost > phased.cost * (1.0 + 1e-3)  # type: ignore[attr-defined]
    flown = phased_feasibility_report(answer)
    assert flown.passed and flown["Coast: Speed at the waypoint: margin at the end"].passed
    report = phased_pontryagin_report(answer)
    assert report.passed, str(report)
    assert report.price("Coast: Speed at the waypoint").value > 0.0
    # The costate steps at the junction by the condition's multiplier.
    coast, brake = answer.solutions[1:]
    step = brake.duals.costate_before[0] - coast.duals.costate_before[-1]
    np.testing.assert_allclose(step, [0.0, -coast.duals.terminal[0], 0.0], atol=1e-7)


def test_a_link_can_change_the_state() -> None:
    # A tank of 5% of the initial mass is dropped before the braking burn.
    phases, guesses = three_phases()
    drop = Link("Drop the tank", lambda x: [x[0], x[1], x[2] - 0.05])
    staged = Phases(
        phases.problems,
        links=(Link(), drop),
        names=phases.names,
        total_time=phases.total_time,
    )
    answer = solve_phases(staged, guesses, 8)
    assert answer.success
    coast, brake = answer.solutions[1:]
    assert brake.x[0, 2] == pytest.approx(coast.x[-1, 2] - 0.05, abs=1e-10)
    assert phased_feasibility_report(answer).passed
    assert phased_pontryagin_report(answer).passed
    # A lighter vehicle brakes on less propellant.
    plain = solve_phases(phases, guesses, 8)
    assert np.ptp(brake.x[:, 2]) < np.ptp(plain.solutions[2].x[:, 2])
    # A component the link leaves alone starts at the later problem's own value.
    reset = Link("New vehicle", lambda x: [x[0], x[1], None])
    fresh = solve_phases(
        Phases(phases.problems, links=(Link(), reset), names=phases.names), guesses, 8
    )
    assert fresh.success and fresh.solutions[2].x[0, 2] == pytest.approx(1.0, abs=1e-12)
    assert phases.carried(0, [1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    assert staged.carried(1, [1.0, 2.0, 3.0]) == pytest.approx([1.0, 2.0, 2.95])


def test_results_come_as_plain_data_and_restart_a_solve(phased: object) -> None:
    summary = phased.summary()  # type: ignore[attr-defined]
    assert summary["converged"] and summary["flight_days"] > 0.0
    assert [phase["name"] for phase in summary["phases"]] == ["Burn", "Coast", "Brake"]
    rows = phased.rows()  # type: ignore[attr-defined]
    assert rows[0]["phase"] == "Burn" and rows[-1]["phase"] == "Brake"
    days = [row["t_days"] for row in rows]
    assert days == sorted(days) and days[-1] == pytest.approx(summary["flight_days"])
    assert phased.t.size == len(rows)  # type: ignore[attr-defined]
    # Its own answer, on its own meshes, is where a new solve already stands.
    meshes = [solution.mesh for solution in phased.solutions]  # type: ignore[attr-defined]
    again = solve_phases_on_mesh(
        phased.phases,  # type: ignore[attr-defined]
        phased.as_guess(),  # type: ignore[attr-defined]
        meshes,
        warm_start=True,
    )
    assert again.success and again.cost == pytest.approx(phased.cost, rel=1e-6)  # type: ignore[attr-defined]


def test_time_limit_and_progress() -> None:
    phases, guesses = three_phases()
    seen: list[ProgressUpdate] = []
    answer = solve_phases(phases, guesses, 8, progress=seen.append, max_refinements=1)
    assert answer.success and len(seen) == 2 and seen[-1].fraction == 1.0
    hurried = solve_phases(phases, guesses, 8, max_seconds=1e-3)
    assert not hurried.success and hurried.status == TIMED_OUT


def test_bad_definitions_are_refused() -> None:
    phases, guesses = three_phases()
    with pytest.raises(ValueError, match="at least one"):
        Phases(())
    with pytest.raises(ValueError, match="links"):
        Phases(phases.problems, links=(Link(),))
    with pytest.raises(ValueError, match="name"):
        Phases(phases.problems, names=("a", "a", "b"))
    with pytest.raises(ValueError, match="total_time"):
        Phases(phases.problems, total_time=(2.0, 1.0))
    with pytest.raises(ValueError, match="departure window"):
        Phases((phases.problems[0], phases.problems[1].replace(departure_window=(0.0, 1.0))))
    whole, _ = one_phase()
    planar = whole.replace(model=DoubleIntegrator(), x0=[0.0, 0.0], xf=None)
    with pytest.raises(ValueError, match="give the link a function"):
        Phases((whole, planar))
    with pytest.raises(ValueError, match="guesses"):
        solve_phases_on_mesh(phases, guesses[:2])
    with pytest.raises(ValueError, match="meshes"):
        solve_phases_on_mesh(phases, guesses, [5, 5])
    with pytest.raises(ValueError, match="'auto'"):
        solve_phases_on_mesh(phases, guesses, 5, scaling="yes")
    with pytest.raises(ValueError, match="expected 3"):
        short = Link("Short", lambda x: [x[0], x[1]])
        solve_phases_on_mesh(Phases(phases.problems, links=(short, Link())), guesses, 5)
