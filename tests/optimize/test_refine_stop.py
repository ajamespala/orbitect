"""When mesh refinement stops short of its tolerance, and that it says why."""

from dataclasses import replace

import numpy as np
import pytest

import orbitect.optimize.refine as refine_module
from orbitect.optimize import Cost, Guess, Problem, solve
from orbitect.optimize.collocation import TIMED_OUT
from orbitect.optimize.refine import _hopeless
from orbitect.verify.accuracy import RefinementLog, accuracy_report

from toy_models import Oscillator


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


# --- The rule ----------------------------------------------------------------------


def test_an_error_falling_at_the_methods_order_keeps_refining() -> None:
    # Hermite-Simpson's fifth order: 4 times the points, 1,000 times less error.
    assert _hopeless([(60, 1e-5), (240, 1e-8)], 1e-9, 5000) == ""
    # One pass is not enough to measure a rate.
    assert _hopeless([(60, 1e-5)], 1e-9, 5000) == ""


def test_an_order_collapsed_near_one_stops_and_says_why() -> None:
    # The case that ran for half an hour: 60 to 225 intervals took the largest
    # error from 3.3e-6 only to 7.8e-7, an order of about 1.1.
    reason = _hopeless([(60, 3.3e-6), (225, 7.8e-7)], 1e-9, 5000)
    assert reason.startswith("Mesh refinement stopped on 225 intervals")
    assert "an order of 1.1" in reason and "max_intervals (5000)" in reason
    # The same rate would be worth following with room for the mesh it needs.
    assert _hopeless([(60, 3.3e-6), (225, 7.8e-7)], 1e-6, 5000) == ""


def test_an_error_that_does_not_fall_stops() -> None:
    reason = _hopeless([(60, 1e-6), (200, 2e-6)], 1e-9, 5000)
    assert "did not fall" in reason


# --- On a solve ----------------------------------------------------------------------


def test_a_smooth_answer_still_refines_to_its_tolerance() -> None:
    problem, guess = smooth_problem()
    log = RefinementLog()
    solution = solve(problem, guess, 4, mesh_tol=1e-11, callback=log)
    assert solution.success and solution.refinement == ""
    report = accuracy_report(solution, log, tolerance=1e-11)
    assert report.passed and report.stopped == ""
    assert len(log.passes) >= 3


def test_a_refinement_pass_that_fails_keeps_the_answer_before_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, guess = smooth_problem()
    real = refine_module.solve_on_mesh
    calls = {"n": 0}

    def fails_after_the_first(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        result = real(*args, **kwargs)
        return result if calls["n"] == 1 else replace(result, success=False, status="Failed")

    monkeypatch.setattr(refine_module, "solve_on_mesh", fails_after_the_first)
    solution = solve(problem, guess, 4, mesh_tol=1e-11)
    # The first answer converged on 4 intervals: it comes back, marked.
    assert solution.success and solution.mesh.size - 1 == 4
    assert "did not converge (Failed)" in solution.refinement
    assert solution.summary()["refinement"] == solution.refinement
    assert "did not converge" in str(accuracy_report(solution))


def test_time_running_out_in_a_pass_returns_the_last_converged_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem, guess = smooth_problem()
    real = refine_module.solve_on_mesh
    first = {}

    def times_out_after_the_first(*args, **kwargs):  # type: ignore[no-untyped-def]
        result = real(*args, **kwargs)
        if not first:
            first["answer"] = result
            return result
        return replace(result, success=False, status=TIMED_OUT, x=result.x * np.nan)

    monkeypatch.setattr(refine_module, "solve_on_mesh", times_out_after_the_first)
    solution = solve(problem, guess, 4, mesh_tol=1e-11)
    assert not solution.success and solution.status == TIMED_OUT
    # Not the unfinished pass: the converged answer on the coarser mesh.
    np.testing.assert_array_equal(solution.x, first["answer"].x)
    assert "Time ran out while refining from 4" in solution.refinement


def test_stop_early_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # A rule that always says stop, to show the setting reaches it.
    monkeypatch.setattr(refine_module, "_hopeless", lambda *args: "stop")
    problem, guess = smooth_problem()
    assert solve(problem, guess, 4, mesh_tol=1e-11).refinement == "stop"
    assert solve(problem, guess, 4, mesh_tol=1e-11, stop_early=False).refinement == ""
