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
    assert _hopeless([(60, 1e-5, 1.0), (240, 1e-8, 1.0)], 1e-9, 5000) == ""
    # One pass is not enough to measure a rate.
    assert _hopeless([(60, 1e-5, 1.0)], 1e-9, 5000) == ""


def test_an_order_collapsed_near_one_stops_and_says_why() -> None:
    # An error that falls at an order near one on a settled answer: 60 to 225
    # intervals take it from 3.3e-6 only to 7.8e-7.
    reason = _hopeless([(60, 3.3e-6, 1.0), (225, 7.8e-7, 1.0)], 1e-9, 5000)
    assert reason.startswith("Mesh refinement stopped on 225 intervals")
    assert "an order of 1.1" in reason and "max_intervals (5000)" in reason
    # The same rate would be worth following with room for the mesh it needs.
    assert _hopeless([(60, 3.3e-6, 1.0), (225, 7.8e-7, 1.0)], 1e-6, 5000) == ""


def test_an_error_that_does_not_fall_stops() -> None:
    reason = _hopeless([(60, 1e-6, 1.0), (200, 2e-6, 1.0)], 1e-9, 5000)
    assert "did not fall" in reason
    # Within a hundred times the tolerance it is not judged.
    assert _hopeless([(60, 1e-8, 1.0), (200, 2e-8, 1.0)], 1e-9, 5000) == ""


def test_on_a_mesh_that_does_not_yet_resolve_the_trajectory_the_rate_is_not_trusted() -> None:
    # A pass whose answer is still far from flying says nothing about what
    # more points would do: refining once more is how such answers recover.
    assert _hopeless([(60, 1e-3, 1.0), (200, 0.9, 1.0)], 1e-9, 5000) == ""
    assert _hopeless([(60, 3e-4, 1.0), (225, 7.8e-5, 1.0)], 1e-9, 5000) == ""


def test_an_answer_that_moved_between_passes_is_not_judged() -> None:
    # The electric escape at 120 days: the same errors as above, but the cost
    # moved by 7e-4 between the passes, to a trajectory nearer the Moon. Each
    # trajectory errs at fifth order on its own; the rate across them is not one.
    assert _hopeless([(60, 3.3e-6, -0.928598), (225, 7.8e-7, -0.929250)], 1e-9, 5000) == ""


def test_a_pass_that_only_narrowed_a_switch_is_not_judged() -> None:
    # Already within the tolerance, refined to pin a thrust switch down: its
    # error rising a little to just over says nothing about the rate.
    assert _hopeless([(40, 3e-11, 1.0), (48, 1.1e-9, 1.0)], 1e-9, 5000) == ""
    # Nor is a mesh that is nearly there: the escape at constant power went
    # from 4.1e-9 to 5.9e-9 on its way to the tolerance.
    assert _hopeless([(237, 4.1e-9, 1.0), (292, 5.9e-9, 1.0)], 1e-9, 5000) == ""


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


def test_an_answer_that_is_no_trajectory_is_not_returned_when_refining_it_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every answer misses its intervals by far more than 1e-2: it is no
    # trajectory, and every refinement pass from it fails. Refinement then
    # solves once more from the guess, cold, and when the pass from that fails
    # too it reports no trajectory instead of returning the answer it held.
    problem, guess = smooth_problem()
    calls: list[str] = []
    solve_on_mesh = refine_module.solve_on_mesh

    def from_the_guess_only(
        given: object, start: object, *args: object, **kwargs: object
    ) -> object:
        result = solve_on_mesh(given, start, *args, **kwargs)  # type: ignore[arg-type]
        if start is guess:
            calls.append("guess")
            return result
        calls.append("pass")
        return replace(result, success=False, status="forced")  # type: ignore[type-var]

    def unresolved(solution: object, **_: object) -> tuple[np.ndarray, np.ndarray]:
        size = solution.mesh.size - 1  # type: ignore[attr-defined]
        return np.full(size, 1.0), np.zeros(size)

    monkeypatch.setattr(refine_module, "solve_on_mesh", from_the_guess_only)
    monkeypatch.setattr(refine_module, "inspect_intervals", unresolved)
    monkeypatch.setattr(refine_module, "_close_pass_points", lambda s, e: np.zeros(0))
    solution = solve(problem, guess, mesh=20)
    assert not solution.success and solution.status == refine_module.UNFLOWN
    assert solution.refinement.startswith("No trajectory found")
    # The first solve, a pass warm and cold, the guess again, a pass warm and cold.
    assert calls == ["guess", "pass", "pass", "guess", "pass", "pass"]


def test_an_answer_that_is_no_trajectory_is_not_returned_when_refinement_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Out of refinements, an answer that is no trajectory is reported as none.
    problem, guess = smooth_problem()

    def unresolved(solution: object, **_: object) -> tuple[np.ndarray, np.ndarray]:
        size = solution.mesh.size - 1  # type: ignore[attr-defined]
        return np.full(size, 1.0), np.zeros(size)

    monkeypatch.setattr(refine_module, "inspect_intervals", unresolved)
    solution = solve(problem, guess, mesh=20, max_refinements=0)
    assert not solution.success and solution.status == refine_module.UNFLOWN


def test_stop_early_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # A rule that always says stop, to show the setting reaches it.
    monkeypatch.setattr(refine_module, "_hopeless", lambda *args: "stop")
    problem, guess = smooth_problem()
    assert solve(problem, guess, 4, mesh_tol=1e-11).refinement == "stop"
    assert solve(problem, guess, 4, mesh_tol=1e-11, stop_early=False).refinement == ""


# --- The case that ran on for half an hour ---------------------------------------------


@pytest.mark.slow
def test_the_120_day_electric_escape_refines_to_its_tolerance() -> None:
    # The electric engine on the reference escape: 1.41 N, 3 kW at 60%, 120 days,
    # its exhaust velocity held below 29,420 m/s, from the answer with no
    # ceiling. Refinement once stalled here: every warm-started pass began with
    # its multipliers at zero, cost as much as a cold start, and the pass to
    # 733 intervals ran past half an hour. With the multipliers estimated, it
    # refines to about 900 intervals in about three minutes, and the answer is
    # accurate and flies clear of the keepout sphere.
    from pathlib import Path

    from orbitect.verify.benchmarks import escape_problem
    from orbitect.verify.feasibility import feasibility_report

    stored = np.load(Path(__file__).resolve().parents[1] / "data" / "refine_stop_start.npz")
    guess = Guess(stored["t"], stored["x"], stored["u"])
    problem = escape_problem(
        a_max_ms2=1.41e-3,
        max_days=120.0,
        power_w=3000.0,
        efficiency=0.6,
        initial_mass_kg=1000.0,
        propellant_kg=200.0,
        exhaust_velocity_range_ms=(0.8 * 2.0 * 0.6 * 3000.0 / 1.41, 29420.0),
    )
    log = RefinementLog()
    solution = solve(problem, guess, callback=log, max_seconds=900)
    assert solution.success, solution.status
    assert solution.refinement == ""
    assert solution.delta_v_ms == pytest.approx(251.1, abs=0.5)
    assert accuracy_report(solution, log).passed
    feasible = feasibility_report(solution)
    assert feasible.passed, str(feasible)
