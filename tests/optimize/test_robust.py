"""Robust optimal control by scenarios: one plan held to every case."""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.models.scenarios import Case, Cases
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Problem, solve
from orbitect.optimize.robust import (
    Certificate,
    Uncertainty,
    certify,
    fly_case,
    robust_problem,
    solve_robust,
    tightened,
)
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator, FreeParticle, Saddle

# --- A long, cheap flight that rides unstable dynamics ---------------------------------
# A mass just off the top of a hill, x'' = x + u, must be a unit distance down
# the near side within six time units. One small push at the start does it,
# and the hill does the rest, so a push 5 percent weak arrives 4 percent short.


@dataclass(frozen=True)
class Hilltop:
    """The hill with nothing pushing: x'' = x. A ballistic model to add thrust to."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [1.0, 0.0]])

    def equations(self, t, x):
        return x[1], x[0]


def ridge(mass: bool = False) -> Problem:
    model = ThrustWithMass(Hilltop(), 2.0, thrusters="per_axis") if mass else Saddle()
    return Problem(
        model=model,
        x0=[1e-3, 0.0, 1.0] if mass else [1e-3, 0.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(1.0, 6.0),
        terminal=(Constraint("Off the ridge", lambda x: x[0], lower=1.0, tolerance=1e-4),),
    )


SPREAD = Uncertainty(thrust=0.05, delay=0.05)


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_a_plan_that_rides_the_hill_is_made_to_survive_a_weak_engine(mass: bool) -> None:
    problem = ridge(mass)
    result = solve_robust(problem, SPREAD, seed=0, search=8, test=16)
    assert result.complete and result.passed
    # As planned, the flight arrives with nothing to spare: a weak engine or a
    # late start leaves it short, and close to half the test cases fail.
    nominal = result.nominal_certificate
    assert not nominal.passed
    assert 0.2 < len(nominal.failures) / len(nominal.flights) < 0.8
    assert nominal.worst.worst == "Off the ridge"
    # The robust plan arrives in every one, and the weakest engine with the
    # latest start sits on the limit.
    assert result.certificate.passed
    assert result.certificate.worst.violation < 1.0
    # A 5 percent weak engine needs a push 1 / 0.95 as large, and a start 0.05
    # late loses that much growth: about 5 percent each.
    assert 0.05 < result.price_fraction < 0.13
    assert result.plan.cost == pytest.approx(result.planned_cost)
    assert result.plan.cost == pytest.approx(result.nominal.cost * (1.0 + result.price_fraction))
    # The plan came from the solve for all cases at once, which was cheaper
    # than the plan found by drawing the limit in, and no limit stays drawn in.
    assert result.method == "cases" and result.stacked is not None and not result.margins
    assert [entry["stage"] for entry in result.rounds] == ["margins", "cases"]
    assert result.rounds[1]["cost"] < result.rounds[0]["cost"] or mass
    # The plan flies as planned, and both reports read the stacked answer
    # like any other.
    assert feasibility_report(result.plan).passed
    assert feasibility_report(result.stacked).passed
    optimality = pontryagin_report(result.stacked)
    assert optimality.passed, str(optimality)
    # The case found is the one whose arrival binds; the plan itself has room.
    worst = [p for p in optimality.prices if p.name.startswith("Off the ridge (Worst case")]
    assert worst and max(p.value for p in worst) > 0.0
    assert optimality.price("Off the ridge (As planned)").value == 0.0


def test_the_same_seed_repeats_a_robust_solve() -> None:
    problem = ridge()
    first = solve_robust(problem, SPREAD, seed=3, search=4, test=6)
    again = solve_robust(problem, SPREAD, seed=3, search=4, test=6, nominal=first.nominal)
    assert [case.thrust for case in first.cases] == [case.thrust for case in again.cases]
    assert first.plan.cost == pytest.approx(again.plan.cost, rel=1e-9)
    assert [f.case.thrust for f in first.certificate.flights] == [
        f.case.thrust for f in again.certificate.flights
    ]


def test_what_to_minimize_is_a_choice_when_the_vehicle_carries_its_mass() -> None:
    problem = ridge(mass=True)
    cases = [Case(), Case("Weak", thrust=0.95), Case("Strong", thrust=1.05)]
    answers = {}
    guess = None
    for objective in ("nominal", "average", "spread", "worst"):
        stacked = robust_problem(problem, cases, objective=objective)
        if guess is None:
            plan = solve(problem, _push_guess(problem))
            stack = stacked.model
            states = stack.stack(np.stack([plan.x] * 3, axis=1))
            guess = Guess(plan.t, states, plan.u)
        answer = solve(stacked, guess)
        assert answer.success, (objective, answer.status)
        assert feasibility_report(answer).passed
        masses = answer.problem.model.unstack(answer.x[-1])[:, 2]
        answers[objective] = 1.0 - masses
    # Every case of every answer arrives; what differs is who pays. The strong
    # engine spends most (it delivers, and burns, 5 percent more than commanded).
    for spent in answers.values():
        assert spent[2] > spent[0] > spent[1] > 0.0
    # Minimizing the average spends no more on average than minimizing the
    # plan's own propellant, and minimizing the dearest cases no more at worst.
    # Here each case spends the commanded amount times its thrust factor, so
    # the four choices pick one plan, and they agree to what the mesh moves.
    mesh = 1e-3
    assert answers["average"].mean() <= answers["nominal"].mean() * (1.0 + mesh)
    assert answers["worst"].max() <= answers["nominal"].max() * (1.0 + mesh)
    assert answers["spread"].std() <= answers["average"].std() * (1.0 + mesh)
    for spent in answers.values():
        np.testing.assert_allclose(spent, answers["nominal"], rtol=mesh)
        assert spent[2] / spent[0] == pytest.approx(1.05, rel=mesh)


def _push_guess(problem: Problem) -> Guess:
    from orbitect.optimize import burn_coast_guess

    return burn_coast_guess(problem)


# --- A direct, high-thrust flight ------------------------------------------------------
# A cart starts at rest and must be past a unit distance, still moving, after
# two time units: a hard push at the start, then a coast. An engine that drops
# out during the push leaves the cart short.


def dash(mass: bool = False) -> Problem:
    model = (
        ThrustWithMass(FreeParticle(), 4.0, thrusters="per_axis") if mass else DoubleIntegrator()
    )
    return Problem(
        model=model,
        x0=[0.0, 0.0, 1.0] if mass else [0.0, 0.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-2.0],
        control_upper=[2.0],
        tf_bounds=(2.0, 2.0),
        terminal=(Constraint("Past the line", lambda x: x[0], lower=1.0, tolerance=1e-4),),
    )


def dash_guess(problem: Problem) -> Guess:
    t = np.linspace(0.0, 2.0, 21)
    x = np.zeros((21, problem.model.state_dim))
    x[:, 0], x[:, 1] = 0.25 * t * t, 0.5 * t
    if x.shape[1] == 3:
        x[:, 2] = 1.0
    return Guess(t, x, 0.5 * np.ones((21, 1)))


@pytest.mark.slow
@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_a_dash_is_made_to_survive_an_engine_that_drops_out(mass: bool) -> None:
    problem = dash(mass)
    # The engine may be out for 0.05 time units at any time during the push,
    # which as planned lasts 0.27.
    spread = Uncertainty(outage=0.05)
    result = solve_robust(problem, spread, dash_guess(problem), seed=0, search=12, test=20)
    if not mass:
        # Full thrust for a time T with 4 T - T^2 = 1, at 2 a time unit.
        assert result.nominal.cost == pytest.approx(2.0 * (2.0 - math.sqrt(3.0)), rel=1e-3)
    assert not result.nominal_certificate.passed
    assert result.complete and result.passed
    # An outage can begin at any instant, and a plan held to a few of them
    # thrusts around those it was shown: the solve for all cases at once keeps
    # finding new ones. The plan that survives is the one with the line drawn
    # in, by a fifth of a unit or so: what an outage at the worst moment costs.
    assert result.method == "margins" and result.stacked is None
    assert 0.1 < result.margins["Past the line"] < 0.3
    assert any(entry["stage"] == "cases" for entry in result.rounds)
    # The engine can lose 0.05 of its push of 0.27: the plan carries 15 to 30
    # percent more than the plan with nothing held back.
    assert 0.15 < result.price_fraction < 0.30
    assert feasibility_report(result.plan).passed
    summary = result.summary()
    assert summary["robust_cases_passed"] == summary["test_cases"]
    assert summary["nominal_cases_passed"] < summary["test_cases"]
    assert summary["limits_drawn_in"] == ["Past the line"] and summary["method"] == "margins"
    if mass:
        assert summary["robust_propellant_fraction"] > summary["nominal_propellant_fraction"]
    else:
        assert summary["robust_propellant_fraction"] is None


# --- The pieces ---------------------------------------------------------------------------


def test_a_late_start_is_a_start_further_along_the_unpowered_path() -> None:
    problem = ridge()
    stacked = robust_problem(problem, [Case(), Case("Late", delay=0.3)])
    stack = stacked.model
    assert isinstance(stack, Cases)
    starts = stack.unstack(stacked.x0)
    np.testing.assert_allclose(starts[0], problem.x0)
    # Unpowered, the mass slides as cosh and sinh.
    np.testing.assert_allclose(
        starts[1], 1e-3 * np.array([math.cosh(0.3), math.sinh(0.3)]), rtol=1e-9
    )
    assert [c.name for c in stacked.terminal] == [
        "Off the ridge (As planned)",
        "Off the ridge (Late)",
    ]
    point = stack.stack(np.array([[2.0, 0.0], [0.5, 0.0]]))
    assert [float(c.margin(point)) for c in stacked.terminal] == pytest.approx([1.0, -0.5])
    assert [float(c.value(point)) for c in stacked.terminal] == pytest.approx([2.0, 0.5])


def test_what_a_robust_problem_cannot_hold_is_refused() -> None:
    problem = ridge()
    with pytest.raises(ValueError, match="objective must be one of"):
        robust_problem(problem, [Case()], objective="cheapest")
    with pytest.raises(ValueError, match="needs a vehicle that carries its mass"):
        robust_problem(problem, [Case()], objective="average")
    with pytest.raises(ValueError, match="same final state"):
        robust_problem(problem.replace(terminal=(), xf=[1.0, np.nan]), [Case()])
    with pytest.raises(ValueError, match="fixed state"):
        robust_problem(problem.replace(departure_window=(0.0, 1.0)), [Case()])
    with pytest.raises(ValueError, match="max_rounds"):
        solve_robust(problem, SPREAD, max_rounds=0)
    with pytest.raises(ValueError, match="slack"):
        solve_robust(problem, SPREAD, slack=0.5)
    with pytest.raises(ValueError, match="needs a vehicle that carries its mass"):
        solve_robust(problem, SPREAD, objective="worst")
    for wrong in ({"thrust": -0.1}, {"thrust": 1.0}, {"outage": math.nan}):
        with pytest.raises(ValueError):
            Uncertainty(**wrong)


def test_the_spread_in_engineering_units_and_its_cases() -> None:
    spread = Uncertainty.from_units(
        thrust_percent=2.0, pointing_deg=1.0, delay_hours=6.0, outage_hours=12.0
    )
    hour = float(units.days_to_nd(1.0 / 24.0))
    assert spread.thrust == pytest.approx(0.02) and spread.pointing == pytest.approx(
        math.radians(1.0)
    )
    assert spread.delay == pytest.approx(6.0 * hour) and spread.outage == pytest.approx(
        12.0 * hour
    )
    corners = spread.corners((0.0, 2.0))
    names = [case.name for case in corners]
    assert names[:2] == ["Thrust high", "Thrust low"]
    assert sum(name.startswith("Pointing off") for name in names) == 6
    # Outages are laid half a length apart across the burn, sixteen at most.
    assert sum(name.startswith("Engine out") for name in names) == 16
    assert len(Uncertainty(outage=0.5).corners((0.0, 2.0))) == 7
    assert "Late start, thrust low" in names
    # Outages fit inside the stretch where the plan thrusts.
    outages = [case.outage for case in corners if case.outage is not None]
    assert outages[0][0] == 0.0 and outages[-1][0] + outages[-1][1] == pytest.approx(2.0)
    # With one control component there is nothing to point.
    assert not any(case.pointing for case in spread.corners((0.0, 2.0), control_dim=1))
    drawn = spread.sample(np.random.default_rng(0), 200, (0.0, 2.0))
    assert all(0.98 <= case.thrust <= 1.02 for case in drawn)
    assert all(np.linalg.norm(case.pointing) <= spread.pointing * (1 + 1e-12) for case in drawn)
    assert all(0.0 <= case.delay <= spread.delay for case in drawn)
    assert 60 < sum(case.outage is not None for case in drawn) < 140
    again = spread.sample(np.random.default_rng(0), 200, (0.0, 2.0))
    assert [case.thrust for case in drawn] == [case.thrust for case in again]
    assert Uncertainty().corners((0.0, 1.0)) == []


def test_a_certificate_flies_every_case_and_says_which_break() -> None:
    problem = dash()
    plan = solve(problem, dash_guess(problem))
    assert plan.success
    # As planned the cart just makes it; the flight matches the solver's.
    flown = fly_case(problem, plan, Case())
    assert flown.passed and abs(flown.margins["Past the line"]) < 1e-4
    np.testing.assert_allclose(flown.end, plan.x[-1], atol=1e-6)
    assert flown.propellant_fraction is None
    cases = [Case(), Case("Strong", thrust=1.02), Case("Weak", thrust=0.98)]
    updates: list[ProgressUpdate] = []
    certificate = certify(problem, plan, cases, progress=updates.append)
    assert isinstance(certificate, Certificate)
    assert [flight.passed for flight in certificate.flights] == [True, True, False]
    assert not certificate.passed and [f.case.name for f in certificate.failures] == ["Weak"]
    assert certificate.worst.case.name == "Weak" and certificate.worst.violation > 1.0
    # 2 percent less push over the same flight: 2 percent short of a unit distance.
    assert certificate.worst.margins["Past the line"] == pytest.approx(-0.02, rel=1e-2)
    summary = certificate.summary()
    assert summary["cases"] == 3 and summary["passed"] == 2 and not summary["all_passed"]
    assert summary["worst_case"] == "Weak" and summary["worst_limit"] == "Past the line"
    rows = certificate.rows()
    assert rows[2]["thrust_percent"] == pytest.approx(-2.0) and rows[2]["passed"] is False
    assert "margin: Past the line" in rows[0]
    assert [u.done for u in updates] == [1, 2, 3] and "breaks Past the line" in updates[2].message
    assert "2 of 3 cases keep every limit" in str(certificate)


def test_a_result_is_plain_data_with_both_plans_side_by_side() -> None:
    problem = ridge()
    updates: list[ProgressUpdate] = []
    result = solve_robust(problem, SPREAD, seed=0, search=8, test=10, progress=updates.append)
    summary = result.summary()
    assert summary["passed"] and summary["objective"] == "nominal"
    assert summary["robust_delta_v_ms"] > summary["nominal_delta_v_ms"]
    assert summary["price_percent"] == pytest.approx(100.0 * result.price_fraction)
    assert summary["test_cases"] == len(result.rows()) == 16
    assert {"case", "passed", "nominal_passed", "violation", "nominal_violation"} <= set(
        result.rows()[0]
    )
    assert summary["robust_smallest_margins"]["Off the ridge"] >= -1e-4
    assert summary["nominal_smallest_margins"]["Off the ridge"] < -1e-3
    assert result.rounds[-1]["worst_violation"] <= 1.0
    assert summary["method"] == "cases" and summary["limits_drawn_in"] == []
    assert {entry["stage"] for entry in result.rounds} == {"margins", "cases"}
    assert "the plan as planned" in updates[0].message
    text = str(result)
    assert text.startswith("PASS") and "Nominal plan" in text and "Robust plan" in text


def test_a_spread_that_breaks_nothing_returns_the_plan_itself() -> None:
    # No error at all: the nominal plan passes, and the robust plan is the same plan.
    problem = dash()
    result = solve_robust(
        problem, Uncertainty(), dash_guess(problem), seed=0, search=2, test=3, max_rounds=2
    )
    assert result.passed and result.nominal_certificate.passed
    assert result.price == 0.0 and result.plan is result.nominal
    assert result.method == "nominal" and result.stacked is None and result.rounds == ()
    assert len(result.cases) == 1 and "already survives" in str(result)


def test_limits_can_be_drawn_in_and_are_still_measured_from_where_they_were() -> None:
    problem = dash()
    line = problem.terminal[0]
    tighter = tightened(problem, {"Past the line": 0.2})
    drawn = tighter.terminal[0]
    assert drawn.lower == pytest.approx(1.2) and drawn.name == line.name
    # A state past the old line and short of the new one: the margin still
    # reads from the old line, so a report on the tighter problem reads as
    # one on the problem itself.
    assert float(drawn.margin(np.array([1.1, 0.0]))) == pytest.approx(0.1)
    assert tightened(problem, None) is problem and tightened(problem, {}) is problem
    assert tightened(problem, {"Something else": 1.0}).terminal[0].lower == 1.0
    # An equality has no room to draw in.
    exact = problem.replace(terminal=(Constraint("Exact", lambda x: x[0], lower=1.0, upper=1.0),))
    assert tightened(exact, {"Exact": 0.5}).terminal[0].lower == 1.0
    # The plan solved against the tighter line passes it with room to spare.
    plan = solve(tighter, dash_guess(problem))
    flown = fly_case(problem, plan, Case())
    assert flown.passed and flown.margins["Past the line"] == pytest.approx(0.2, abs=1e-3)
    assert flown.shortfalls == {}
    weak = fly_case(problem, solve(problem, dash_guess(problem)), Case("Weak", thrust=0.9))
    assert weak.shortfalls["Past the line"] == pytest.approx(0.1, rel=1e-2)


def test_with_no_cases_allowed_the_answer_is_the_plan_with_its_limits_drawn_in() -> None:
    problem = ridge()
    result = solve_robust(problem, SPREAD, seed=0, search=8, test=10, max_cases=0)
    assert result.passed and result.method == "margins" and result.stacked is None
    assert result.margins["Off the ridge"] > 0.0
    assert all(entry["stage"] == "margins" for entry in result.rounds)
    # It survives, and costs a little more than the plan held to the worst cases.
    both = solve_robust(problem, SPREAD, seed=0, search=8, test=10, nominal=result.nominal)
    assert both.method == "cases" and both.plan.cost < result.plan.cost


# --- The reference escape -----------------------------------------------------------------


@pytest.mark.slow
def test_the_reference_escape_is_made_to_survive_thrust_and_pointing_errors() -> None:
    # The gate's transfer at a smaller budget: an engine 1 percent off,
    # pointing half a degree off and a start up to an hour late. The limits
    # are drawn in; the solve for all cases at once is left out, since on
    # this flight it takes a quarter of an hour and does not improve the plan.
    problem = escape_problem()
    spread = Uncertainty.from_units(thrust_percent=1.0, pointing_deg=0.5, delay_hours=1.0)
    result = solve_robust(problem, spread, seed=0, search=16, test=24, max_cases=0)
    assert result.nominal.delta_v_ms == pytest.approx(264.6, abs=0.3)
    # As planned the flight grazes the keepout sphere and arrives at the last
    # moment: hardly any case survives.
    nominal = result.nominal_certificate.summary()
    assert nominal["passed"] < 0.2 * nominal["cases"]
    assert nominal["smallest_margins"]["Lunar keepout"] < -1000.0
    assert result.complete and result.passed and result.method == "margins"
    assert set(result.margins) == {"Lunar keepout", "Final distance from barycenter"}
    # The price of surviving every case: between 4 and 12 percent.
    assert 0.04 < result.price_fraction < 0.12
    assert result.plan.delta_v_ms == pytest.approx(274.5, abs=3.0)
    assert feasibility_report(result.plan).passed
    assert result.certificate.summary()["smallest_margins"]["Lunar keepout"] > 0.0
