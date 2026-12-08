"""Other nonlinear programming engines behind the same solve."""

from dataclasses import dataclass, replace

import casadi as ca
import numpy as np
import pytest

from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    Problem,
    burn_coast_guess,
    collocation,
    solve,
)
from orbitect.optimize.collocation import ENGINES, TIMED_OUT, _in_ipopts_words, solve_on_mesh
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator, FreeParticle, Saddle

# SLEQP comes with CasADi's own builds, but not with every one.
needs_sleqp = pytest.mark.skipif(
    not ca.has_nlpsol("sleqp"), reason="this build of CasADi does not include SLEQP"
)
OTHERS = [pytest.param("sleqp", marks=needs_sleqp), "scp"]


@dataclass(frozen=True)
class Hilltop:
    """A mass on a hilltop with nothing pushing: x'' = x. A ballistic model."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [1.0, 0.0]])

    def equations(self, t, x):
        return x[1], x[0]


def ridge(mass: bool) -> tuple[Problem, Guess]:
    """A long, cheap flight that rides unstable dynamics: one small push, then the hill."""
    model = ThrustWithMass(Hilltop(), 2.0, thrusters="per_axis") if mass else Saddle()
    problem = Problem(
        model=model,
        x0=[1e-3, 0.0, 1.0] if mass else [1e-3, 0.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(1.0, 6.0),
        terminal=(Constraint("Off the ridge", lambda x: x[0], lower=1.0, tolerance=1e-4),),
    )
    return problem, burn_coast_guess(problem)


def dash(mass: bool) -> tuple[Problem, Guess]:
    """A direct, high-thrust flight: a hard push at the start, then a coast past a line."""
    model = (
        ThrustWithMass(FreeParticle(), 4.0, thrusters="per_axis") if mass else DoubleIntegrator()
    )
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 1.0] if mass else [0.0, 0.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-2.0],
        control_upper=[2.0],
        tf_bounds=(2.0, 2.0),
        terminal=(Constraint("Past the line", lambda x: x[0], lower=1.0, tolerance=1e-4),),
    )
    t = np.linspace(0.0, 2.0, 21)
    x = np.zeros((21, model.state_dim))
    x[:, 0], x[:, 1] = 0.25 * t * t, 0.5 * t
    if mass:
        x[:, 2] = 1.0
    return problem, Guess(t, x, 0.5 * np.ones((21, 1)))


@pytest.mark.parametrize("engine", OTHERS)
@pytest.mark.parametrize("pose", [ridge, dash], ids=["rides the dynamics", "direct"])
@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_another_engine_finds_ipopts_answer(engine: str, pose, mass: bool) -> None:
    problem, guess = pose(mass)
    first = solve(problem, guess)
    second = solve(problem, guess, engine=engine)
    assert first.success and second.success
    assert second.status == "Solve_Succeeded"
    # Two engines, one program: the same cost to what the refined meshes allow.
    assert second.cost == pytest.approx(first.cost, rel=1e-4)
    assert feasibility_report(second).passed
    report = pontryagin_report(second)
    assert report.passed, str(report)


@pytest.mark.parametrize("engine", OTHERS)
def test_every_engine_returns_the_same_costates_and_prices(engine: str) -> None:
    # Rest to rest on the least thrust energy, with the thrust held to 4.5 so
    # that it rides its limit at both ends. On one mesh the two engines solve
    # the same program, so costates and the multipliers of the limit agree.
    problem = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        xf=[1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-4.5],
        control_upper=[4.5],
        tf_bounds=(1.0, 1.0),
    )
    t = np.linspace(0.0, 1.0, 21)
    guess = Guess(t, np.column_stack([t, np.ones(21)]), np.zeros((21, 1)))
    first = solve_on_mesh(problem, guess, 40)
    second = solve_on_mesh(problem, guess, 40, engine=engine)
    assert first.success and second.success
    assert second.cost == pytest.approx(first.cost, rel=1e-7)
    assert first.duals is not None and second.duals is not None
    np.testing.assert_allclose(second.duals.costate_before, first.duals.costate_before, atol=1e-5)
    np.testing.assert_allclose(second.duals.control, first.duals.control, atol=1e-5)
    assert second.duals.flight_time == pytest.approx(first.duals.flight_time, abs=1e-5)
    assert second.duals.control[0, 0] > 0.01  # on the upper limit at the start


@needs_sleqp
def test_a_solve_ipopt_does_not_finish_is_retried_by_the_other_engine(monkeypatch) -> None:
    problem, guess = dash(False)
    real = collocation._solve_program
    used = []

    def ipopt_gives_up(*args, **settings):
        used.append(settings["engine"])
        values, lam_w, lam_g, status, iterations = real(*args, **settings)
        if settings["engine"] == "ipopt":
            return values, lam_w, lam_g, "Restoration_Failed", iterations
        return values, lam_w, lam_g, status, iterations

    monkeypatch.setattr(collocation, "_solve_program", ipopt_gives_up)
    alone = solve_on_mesh(problem, guess, 40)
    assert not alone.success and alone.status == "Restoration_Failed"
    used.clear()
    both = solve_on_mesh(problem, guess, 40, engine=("ipopt", "sleqp"))
    assert used == ["ipopt", "sleqp"]
    assert both.success
    assert both.status == "Solve_Succeeded (sleqp, after ipopt: Restoration_Failed)"
    assert feasibility_report(both).passed
    # Through the refining solve too: every mesh pass is retried as needed.
    refined = solve(problem, guess, engine=("ipopt", "sleqp"))
    assert refined.success and "sleqp, after ipopt" in refined.status


@needs_sleqp
def test_the_second_engine_is_not_called_when_the_first_converges(monkeypatch) -> None:
    problem, guess = dash(False)
    real = collocation._solve_program
    used = []

    def watched(*args, **settings):
        used.append(settings["engine"])
        return real(*args, **settings)

    monkeypatch.setattr(collocation, "_solve_program", watched)
    answer = solve_on_mesh(problem, guess, 40, engine=("ipopt", "sleqp"))
    assert used == ["ipopt"] and answer.status == "Solve_Succeeded"
    used.clear()
    other_way = solve_on_mesh(problem, guess, 40, engine=("sleqp", "ipopt"))
    assert used == ["sleqp"] and other_way.success


@needs_sleqp
def test_when_every_engine_fails_the_first_answer_is_returned(monkeypatch) -> None:
    problem, guess = dash(False)
    real = collocation._solve_program

    def nobody_finishes(*args, **settings):
        values, lam_w, lam_g, _, iterations = real(*args, **settings)
        return values, lam_w, lam_g, "Infeasible_Problem_Detected", iterations

    monkeypatch.setattr(collocation, "_solve_program", nobody_finishes)
    answer = solve_on_mesh(problem, guess, 40, engine=("ipopt", "sleqp"))
    assert not answer.success and answer.status == "Infeasible_Problem_Detected"


@needs_sleqp
def test_an_engine_that_breaks_down_is_passed_over_when_there_is_another(monkeypatch) -> None:
    problem, guess = dash(False)
    real = collocation._solve_program

    def sleqp_breaks(*args, **settings):
        if settings["engine"] == "sleqp":
            raise collocation.SolverError("SLEQP error")
        return real(*args, **settings)

    monkeypatch.setattr(collocation, "_solve_program", sleqp_breaks)
    answer = solve_on_mesh(problem, guess, 40, engine=("sleqp", "ipopt"))
    assert answer.success
    assert answer.status == "Solve_Succeeded (ipopt, after sleqp: broke down (SLEQP error))"
    # Alone, or with nothing left to try, a breakdown is an error.
    with pytest.raises(collocation.SolverError, match="SLEQP error"):
        solve_on_mesh(problem, guess, 40, engine="sleqp")

    def all_break(*args, **settings):
        raise collocation.SolverError("no luck")

    monkeypatch.setattr(collocation, "_solve_program", all_break)
    with pytest.raises(collocation.SolverError, match="every engine broke down"):
        solve_on_mesh(problem, guess, 40, engine=("ipopt", "sleqp"))


@needs_sleqp
def test_engine_statuses_are_read_in_one_vocabulary() -> None:
    assert _in_ipopts_words("optimal") == "Solve_Succeeded"
    assert _in_ipopts_words("iteration limit") == "Maximum_Iterations_Exceeded"
    assert _in_ipopts_words("time limit") == TIMED_OUT
    assert _in_ipopts_words("abort") == "Not_Solved (abort)"
    assert ENGINES == ("ipopt", "sleqp", "scp")
    # An iteration limit ends a trust-region solve as it ends IPOPT's.
    problem, guess = ridge(False)
    cut = solve_on_mesh(problem, guess, 30, engine="sleqp", max_iter=1)
    assert not cut.success and cut.status == "Maximum_Iterations_Exceeded"


def test_sequential_convex_programming_stops_at_its_limits() -> None:
    problem, guess = ridge(False)
    cut = solve_on_mesh(problem, guess, 30, engine="scp", max_iter=1)
    assert not cut.success and cut.status == "Maximum_Iterations_Exceeded"
    assert cut.iterations == 1
    late = solve_on_mesh(problem, guess, 30, engine="scp", max_seconds=1e-9)
    assert not late.success and late.status == TIMED_OUT


def test_sequential_convex_programming_takes_a_linear_and_a_curved_cost() -> None:
    # Thruster effort is linear in the unknowns, so each subproblem is a
    # linear program; thrust energy keeps its own convex curvature, and each
    # subproblem is a quadratic one that lands on the answer in a few steps.
    line, start = dash(False)
    effort = solve_on_mesh(line, start, 40, engine="scp")
    assert effort.success and feasibility_report(effort).passed
    energy = replace(line, cost=Cost.CONTROL_ENERGY)
    by_ipopt = solve_on_mesh(energy, start, 40)
    by_steps = solve_on_mesh(energy, start, 40, engine="scp")
    assert by_steps.success
    assert by_steps.cost == pytest.approx(by_ipopt.cost, rel=1e-6)
    assert by_steps.iterations <= 12


def test_sequential_convex_programming_starts_from_an_answer_and_stays() -> None:
    problem, guess = dash(True)
    first = solve_on_mesh(problem, guess, 40)
    again = solve_on_mesh(problem, first.as_guess(), 40, engine="scp")
    assert again.success and again.iterations <= 3
    assert again.cost == pytest.approx(first.cost, rel=1e-6)


def test_an_unknown_engine_is_refused() -> None:
    problem, guess = dash(False)
    with pytest.raises(ValueError, match="engine must be one or more of"):
        solve_on_mesh(problem, guess, 10, engine="snopt")
    with pytest.raises(ValueError, match="engine must be one or more of"):
        solve_on_mesh(problem, guess, 10, engine=())
    with pytest.raises(ValueError, match="engine must be one or more of"):
        solve(problem, guess, engine=("ipopt", "worhp"))


@needs_sleqp
def test_the_reference_escape_on_a_coarse_mesh_by_both_engines() -> None:
    # 60 intervals, about 700 unknowns: within what the trust-region engine
    # takes. Two engines, one program; they stop within a part in a thousand
    # of each other in cost.
    problem = escape_problem()
    guess = burn_coast_guess(problem)
    first = solve_on_mesh(problem, guess, 60)
    second = solve_on_mesh(problem, guess, 60, engine="sleqp", max_seconds=120.0)
    assert first.success and second.success
    assert second.cost == pytest.approx(first.cost, rel=2e-3)
    assert second.duals is not None and np.all(np.isfinite(second.duals.costate))


def test_sequential_convex_programming_on_the_reference_escape() -> None:
    # Three-body dynamics, 60 intervals. From a cold start the convex steps
    # creep along the valley: hundreds of them, to a stationary point within
    # a percent of IPOPT's. From IPOPT's answer one step confirms it, with the
    # same costates.
    problem = escape_problem()
    first = solve_on_mesh(problem, burn_coast_guess(problem), 60)
    cold = solve_on_mesh(problem, burn_coast_guess(problem), 60, engine="scp", max_seconds=120.0)
    assert first.success and cold.success
    assert cold.iterations > 100
    assert first.cost <= cold.cost * (1 + 1e-6) and cold.cost < 1.01 * first.cost
    again = solve_on_mesh(problem, first.as_guess(), 60, engine="scp", max_seconds=60.0)
    assert again.success and again.iterations <= 3
    assert again.cost == pytest.approx(first.cost, rel=1e-5)
    assert first.duals is not None and again.duals is not None
    np.testing.assert_allclose(again.duals.costate, first.duals.costate, atol=1e-4)
