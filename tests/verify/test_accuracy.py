"""Accuracy report: where the discretization error is, and whether to raise the order or split."""

from itertools import pairwise

import numpy as np
import pytest

from orbitect.optimize import Cost, Guess, Problem, solve
from orbitect.optimize.collocation import solve_on_mesh
from orbitect.optimize.refine import interval_errors
from orbitect.verify.accuracy import RefinementLog, accuracy_report

from toy_models import DoubleIntegrator, Oscillator, Saddle

METHODS = ["hermite_simpson", "radau", "birkhoff"]
# Order the largest error falls with for each transcription at degree 3: 5 for
# Hermite-Simpson's cubic, and one above the stated orders for Radau (2K - 1)
# and Birkhoff (2K), measured as the error at an interval's end.
ORDER = {"hermite_simpson": 5.0, "radau": 6.0, "birkhoff": 7.0}


def smooth_problem() -> tuple[Problem, Guess]:
    """A spring brought to rest in fixed time on the least energy: a smooth answer."""
    problem = Problem(
        model=Oscillator(),
        x0=np.array([1.0, 0.0]),
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.array([-10.0]),
        control_upper=np.array([10.0]),
        tf_bounds=(3.0, 3.0),
        xf=np.array([0.0, 0.0]),
    )
    return problem, Guess(
        np.array([0.0, 3.0]), np.array([[1.0, 0.0], [0.0, 0.0]]), np.zeros((2, 1))
    )


def bang_bang_problem() -> tuple[Problem, Guess]:
    """Least time across a hilltop, x'' = x + u with |u| <= 2: full one way, then the other."""
    problem = Problem(
        model=Saddle(),
        x0=np.zeros(2),
        cost=Cost.TIME,
        control_lower=np.array([-2.0]),
        control_upper=np.array([2.0]),
        tf_bounds=(0.2, 10.0),
        xf=np.array([0.5, 0.0]),
    )
    t = np.linspace(0.0, 1.5, 20)
    return problem, Guess(t, np.c_[t / 3.0, np.zeros(20)], np.zeros((20, 1)))


@pytest.mark.parametrize("method", METHODS)
def test_a_smooth_answer_needs_a_higher_order_not_a_split(method: str) -> None:
    problem, guess = smooth_problem()
    coarse = solve_on_mesh(problem, guess, 4, method=method, degree=3)
    report = accuracy_report(coarse, method=method)
    assert not report.passed
    assert report.to_split == () and len(report.to_raise) == 4
    # The same measure the refinement uses.
    np.testing.assert_allclose([i.error for i in report.intervals], interval_errors(coarse))
    assert report.summary()["largest_error"] == pytest.approx(interval_errors(coarse).max())


@pytest.mark.parametrize("method", METHODS)
def test_each_pass_is_logged_and_the_error_falls_at_the_methods_order(method: str) -> None:
    problem, guess = smooth_problem()
    log = RefinementLog()
    solution = solve(problem, guess, 4, method=method, degree=3, callback=log, mesh_tol=1e-11)
    report = accuracy_report(solution, log, method=method, tolerance=1e-11)
    assert report.passed, str(report)
    rows = report.pass_rows()
    assert len(rows) >= 2
    assert all(a["intervals"] < b["intervals"] for a, b in pairwise(rows))
    assert all(a["elapsed_s"] < b["elapsed_s"] for a, b in pairwise(rows))
    first = report.observed_orders()[0]
    assert first == pytest.approx(ORDER[method], abs=0.6)
    assert np.isnan(rows[0]["observed_order"])


@pytest.mark.parametrize("method", METHODS)
def test_a_switch_is_where_the_error_is_and_is_marked_for_a_split(method: str) -> None:
    problem, guess = bang_bang_problem()
    coarse = solve_on_mesh(problem, guess, 9, method=method, degree=3)
    report = accuracy_report(coarse, method=method)
    assert not report.passed
    worst = report.worst
    assert worst.switch and worst.advice == "split at the switch"
    assert worst.index in report.to_split
    assert report.summary()["worst_is_switch"]
    # Refined, the switch sits in a short interval and every interval is accurate.
    refined = accuracy_report(solve(problem, guess, 9, method=method, degree=3), method=method)
    assert refined.passed, str(refined)
    assert all(i.width <= 1e-3 for i in refined.intervals if i.switch)


def test_a_switch_that_the_state_error_cannot_see_is_still_marked() -> None:
    # On a double integrator the cubic follows the solver's ramped control
    # exactly, so the state error is at rounding level even across the switch.
    # The ramp itself is the error, so the wide switch interval is marked.
    problem = Problem(
        model=DoubleIntegrator(),
        x0=np.zeros(2),
        cost=Cost.TIME,
        control_lower=np.array([-1.0]),
        control_upper=np.array([1.0]),
        tf_bounds=(0.5, 5.0),
        xf=np.array([1.0, 0.0]),
    )
    guess = Guess(np.array([0.0, 2.5]), np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros((2, 1)))
    coarse = solve_on_mesh(problem, guess, 9)
    report = accuracy_report(coarse)
    assert report.largest_error < 1e-9
    assert not report.passed and report.to_split
    assert coarse.tf > 2.0 + 1e-3  # the exact least time is 2


def test_rows_summary_and_settings() -> None:
    problem, guess = smooth_problem()
    report = accuracy_report(solve_on_mesh(problem, guess, 4), method="hermite_simpson")
    row = report.rows()[0]
    assert set(row) == {
        "interval",
        "start_days",
        "end_days",
        "error",
        "position_km",
        "velocity_ms",
        "switch",
        "width_fraction",
        "advice",
    }
    assert report.rows()[-1]["end_days"] == pytest.approx(3.0 * 382981.289129055 / 86400.0)
    summary = report.summary()
    assert summary["method"] == "hermite_simpson" and summary["passes"] == 0
    assert report.pass_rows() == [] and report.observed_orders() == []
    assert "raise the order" in str(report)
    with pytest.raises(ValueError, match="tolerance"):
        accuracy_report(solve_on_mesh(problem, guess, 4), tolerance=0.0)


@pytest.mark.slow
@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_the_escape_is_accurate_everywhere_and_its_switches_are_pinned(mass: bool) -> None:
    from orbitect.optimize import burn_coast_guess
    from orbitect.verify.benchmarks import escape_problem

    problem = escape_problem(**({"exhaust_velocity_ms": 3000.0} if mass else {}))
    log = RefinementLog()
    method = "radau" if mass else "hermite_simpson"
    solution = solve(problem, burn_coast_guess(problem), 30, method=method, callback=log)
    report = accuracy_report(solution, log, method=method)
    assert report.passed, str(report)
    # Bang-off-bang thrust: each switch sits in a short interval.
    switches = [i for i in report.intervals if i.switch]
    assert switches and all(i.width <= 1e-3 for i in switches)
    assert len(report.passes) >= 2
    assert report.pass_rows()[-1]["intervals"] == len(report.intervals)
