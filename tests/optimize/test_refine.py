"""Mesh refinement: measured interval errors and where nodes get added."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize.collocation import TIMED_OUT, Guess, Solution, solve_on_mesh
from orbitect.optimize.problem import Constraint, Cost, Problem
from orbitect.optimize.refine import (
    inspect_intervals,
    interval_errors,
    refine_mesh,
    solve,
    switch_intervals,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate

from toy_models import DoubleIntegrator, rest_to_rest_guess

CR = CR3BP(EARTH_MOON.mu)
HALO = load_orbit("halo_l2_southern")


def rest_to_rest(cost: Cost, tf_bounds: tuple[float, float], **overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "xf": [1.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": tf_bounds,
    }
    return Problem(**(settings | overrides))


def ballistic_problem(tf: float) -> tuple[Problem, Guess]:
    """A stretch of the halo with thrust locked off, and a propagated guess."""
    p = Problem(
        model=AccelerationControl(CR),
        x0=HALO.x0,
        cost=Cost.CONTROL_ENERGY,
        control_lower=np.zeros(3),
        control_upper=np.zeros(3),
        tf_bounds=(tf, tf),
    )
    t = np.linspace(0.0, tf, 41)
    start = propagate(CR, HALO.x0, (0.0, tf), t_eval=t)
    return p, Guess(t, start.x, np.zeros((t.size, 3)))


# --- Measuring ---------------------------------------------------------------------


def test_interval_errors_shrink_at_fifth_order() -> None:
    # Hermite-Simpson's local error is O(h^5): halving every interval divides the
    # largest interval error by 32.
    p, guess = ballistic_problem(HALO.period / 4.0)
    coarse = interval_errors(solve_on_mesh(p, guess, mesh=10, tol=1e-12))
    fine = interval_errors(solve_on_mesh(p, guess, mesh=20, tol=1e-12))
    assert coarse.shape == (10,) and fine.shape == (20,)
    assert 24.0 < coarse.max() / fine.max() < 40.0


def test_interval_errors_vanish_when_the_discretization_is_exact() -> None:
    # A cubic state under a linear control is represented exactly.
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    sol = solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=6)
    errors, violations = inspect_intervals(sol)
    assert errors.max() < 1e-12
    np.testing.assert_array_equal(violations, 0.0)


def test_violations_measure_what_happens_between_nodes() -> None:
    # u ramps +1 to -1 over [0, 2]: v = t - t^2 / 2 peaks at 0.5 mid-interval while
    # both nodes have v = 0. A speed limit of 0.4 with tolerance 0.02 is therefore
    # broken by 0.1 between the nodes, five tolerances.
    limit = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.4, tolerance=0.02)
    p = rest_to_rest(Cost.L1_CONTROL, (2.0, 2.0), xf=None, path=[limit])
    t = np.array([0.0, 2.0])
    x = np.array([[0.0, 0.0], [2.0 / 3.0, 0.0]])
    sol = Solution(p, t, x, np.array([[1.0], [-1.0]]), 0.0, True, "manual", 0)
    errors, violations = inspect_intervals(sol, samples=4)
    assert errors[0] < 1e-13
    assert violations[0] == pytest.approx(5.0, rel=1e-12)


def test_switch_intervals_flag_large_control_changes() -> None:
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    t = np.linspace(0.0, 3.0, 6)
    u = np.array([[1.0], [1.0], [0.05], [0.0], [-0.09], [-1.0]])
    sol = Solution(p, t, np.zeros((6, 2)), u, 0.0, True, "manual", 0)
    # The allowed range is 2, so a change above 0.1 counts as a switch.
    np.testing.assert_array_equal(switch_intervals(sol), [False, True, False, False, True])


# --- Refining ----------------------------------------------------------------------


def test_refine_mesh_cuts_by_the_fifth_root_of_the_error_ratio() -> None:
    mesh = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    # Ratios to tol: 0.5 (keep), 2 (-> 2 pieces), 40 (40^0.2 = 2.09 -> 3), 1e6 (capped at 4).
    refined = refine_mesh(mesh, np.array([0.5, 2.0, 40.0, 1e6]) * 1e-9, 1e-9)
    expected = np.concatenate(
        [
            [0.0, 0.25],
            [0.375, 0.5],
            0.5 + 0.25 * np.arange(1, 4) / 3,
            0.75 + 0.0625 * np.arange(1, 5),
        ]
    )
    np.testing.assert_allclose(refined, expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(refine_mesh(mesh, np.zeros(4), 1e-9), mesh)


def test_refine_mesh_cuts_by_the_square_root_of_the_violation() -> None:
    mesh = np.array([0.0, 0.5, 1.0])
    refined = refine_mesh(mesh, np.zeros(2), 1e-9, violations=[0.9, 7.0])
    # 0.9 tolerances is acceptable; 7 needs ceil(sqrt(7)) = 3 pieces.
    np.testing.assert_allclose(refined, [0.0, 0.5, 4 / 6, 5 / 6, 1.0], rtol=0, atol=1e-15)


def test_refine_mesh_narrows_switches_until_resolved() -> None:
    mesh = np.linspace(0.0, 1.0, 6)
    switches = [False, False, True, False, False]
    refined = refine_mesh(mesh, np.zeros(5), 1.0, switches=switches, switch_resolution=0.1)
    # The switch interval and both neighbors are cut in three; the rest are kept.
    assert refined.size == 6 + 3 * 2
    np.testing.assert_allclose(np.diff(refined)[1:10], 0.2 / 3, rtol=0, atol=1e-15)
    # Already narrower than the resolution: nothing to do.
    same = refine_mesh(mesh, np.zeros(5), 1.0, switches=switches, switch_resolution=0.25)
    np.testing.assert_array_equal(same, mesh)


def test_refine_mesh_validates_inputs() -> None:
    mesh = np.linspace(0.0, 1.0, 4)
    with pytest.raises(ValueError, match="errors must have shape"):
        refine_mesh(mesh, np.zeros(4), 1e-9)
    with pytest.raises(ValueError, match="tol must be positive"):
        refine_mesh(mesh, np.zeros(3), 0.0)
    with pytest.raises(ValueError, match="violations must have shape"):
        refine_mesh(mesh, np.zeros(3), 1e-9, violations=np.zeros(2))


# --- Solving with refinement -------------------------------------------------------


def test_solve_refines_until_every_interval_meets_the_tolerance() -> None:
    tf = HALO.period / 2.0
    p, guess = ballistic_problem(tf)
    history: list[tuple[int, float]] = []
    sol = solve(
        p,
        guess,
        mesh=6,
        mesh_tol=1e-9,
        tol=1e-12,
        callback=lambda s, e: history.append((s.t.size, e)),
    )
    assert sol.success, sol.status
    assert interval_errors(sol).max() <= 1e-9
    # It started far too coarse for the pass by the Moon and kept adding nodes.
    assert history[0][1] > 1e-6 and len(history) >= 2
    assert [n for n, _ in history] == sorted(n for n, _ in history)
    assert history[-1][1] <= 1e-9
    # Meeting the interval tolerance makes the whole arc accurate. The arc ends at
    # perilune, where the dynamics amplify the accumulated 1e-9 errors about a
    # thousandfold, so the end state matches the propagator to 1e-5, not 1e-9.
    truth = propagate(CR, HALO.x0, (0.0, tf))
    assert np.abs(sol.x[-1] - truth.x[-1]).max() < 1e-5


def test_solve_sharpens_thrust_switches() -> None:
    # Minimum fuel, rest to rest: the exact cost is 3 - sqrt(5). On a fixed mesh
    # the switches ramp over a full interval; refinement narrows each ramp to less
    # than 1/1000 of the flight time and the cost error falls with its square.
    exact = 3.0 - math.sqrt(5.0)
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    guess = Guess(*rest_to_rest_guess(3.0))
    fixed = solve_on_mesh(p, guess, mesh=30)
    sol = solve(p, guess, mesh=30, switch_resolution=1e-3)
    assert fixed.success and sol.success
    switches = switch_intervals(sol)
    assert switches.any() and np.diff(sol.mesh)[switches].max() <= 1e-3
    assert abs(fixed.cost - exact) > 1e-4
    assert abs(sol.cost - exact) < 1e-5
    assert sol.cost >= exact - 1e-7


def test_solve_refines_a_constraint_broken_between_nodes() -> None:
    # Fastest move with a speed limit: on a coarse mesh the speed overshoots the
    # limit between nodes where the control ramps. Refinement must bring the flown
    # path within the constraint's tolerance.
    limit = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.5, tolerance=1e-6)
    p = rest_to_rest(Cost.TIME, (0.5, 10.0), path=[limit])
    guess = Guess(*rest_to_rest_guess(3.0))
    coarse = solve_on_mesh(p, guess, mesh=7)
    assert inspect_intervals(coarse)[1].max() > 1.0
    sol = solve(p, guess, mesh=7)
    assert sol.success, sol.status
    assert inspect_intervals(sol)[1].max() <= 1.0
    assert sol.tf == pytest.approx(2.5, abs=1e-4)


def test_solve_retries_a_failed_warm_start_from_a_cold_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Make every warm-started solve report failure. The refinement must then try
    # a warm start from the values alone, then a cold start from the same point,
    # and still finish.
    from orbitect.optimize import refine

    calls: list[bool | str] = []

    def flaky(*args: object, warm_start: bool | str = False, **kwargs: object) -> Solution:
        calls.append(warm_start)
        result = solve_on_mesh(*args, warm_start=warm_start, **kwargs)  # type: ignore[arg-type]
        if warm_start:
            return Solution(
                result.problem, result.t, result.x, result.u, result.cost, False, "forced", 0
            )
        return result

    monkeypatch.setattr(refine, "solve_on_mesh", flaky)
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    sol = solve(p, Guess(*rest_to_rest_guess(3.0)), mesh=30)
    assert sol.success and sol.status != "forced"
    assert abs(sol.cost - (3.0 - math.sqrt(5.0))) < 1e-5
    # First solve cold, then each refinement tried warm, from the values alone,
    # and cold.
    assert calls[0] is False and len(calls) > 1 and (len(calls) - 1) % 3 == 0
    assert calls[1:] == [True, "values", False] * ((len(calls) - 1) // 3)


def test_time_limit_stops_a_fixed_mesh_solve() -> None:
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    guess = Guess(*rest_to_rest_guess(3.0))
    # Far too short for even one iteration.
    stopped = solve_on_mesh(p, guess, mesh=400, max_seconds=1e-6)
    assert not stopped.success and stopped.status == TIMED_OUT
    # With time to spare the same call converges, and no limit is the default.
    assert solve_on_mesh(p, guess, mesh=400, max_seconds=60.0).success
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="max_seconds must be positive"):
            solve_on_mesh(p, guess, mesh=10, max_seconds=bad)


def test_time_limit_covers_the_refinements(monkeypatch: pytest.MonkeyPatch) -> None:
    # Let the first solve finish, then run the clock out before the refinement:
    # the answer so far is on a mesh that still needed refining, so it is not
    # returned as a success.
    from orbitect.optimize import refine

    clock = {"now": 0.0}
    limits: list[float | None] = []

    def timed(*args: object, max_seconds: float | None = None, **kwargs: object) -> Solution:
        limits.append(max_seconds)
        result = solve_on_mesh(*args, **kwargs)  # type: ignore[arg-type]
        clock["now"] += 7.0
        return result

    monkeypatch.setattr(refine, "solve_on_mesh", timed)
    monkeypatch.setattr(refine.time, "monotonic", lambda: clock["now"])
    p = rest_to_rest(Cost.L1_CONTROL, (3.0, 3.0))
    guess = Guess(*rest_to_rest_guess(3.0))
    sol = solve(p, guess, mesh=30, max_seconds=10.0)
    assert not sol.success and sol.status == TIMED_OUT
    # Each solve was handed what was left of the limit: 10 s, then 3 s, then none.
    assert limits == [10.0, 3.0]
    # Without a limit nothing is passed down and the solve finishes.
    limits.clear()
    assert solve(p, guess, mesh=30).success
    assert set(limits) == {None}


def test_solve_returns_a_failed_solve_without_refining() -> None:
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0))  # infeasible: needs |u| > 1
    calls: list[int] = []
    sol = solve(
        p,
        Guess(*rest_to_rest_guess(1.0)),
        mesh=10,
        max_iter=200,
        callback=lambda s, e: calls.append(1),
    )
    assert not sol.success
    assert calls == []


def test_an_answer_the_propagator_cannot_fly_is_returned_as_no_answer(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # A converged answer whose flight breaks down between its nodes, as a solve
    # far from its true answer can give: the integrator stops with "required
    # step size is less than spacing between numbers". Refinement stops there
    # and the answer comes back marked, instead of the error taking the call down.
    import orbitect.optimize.refine as refine
    from orbitect.propagate.propagator import PropagationError

    def broken(*args: object, **kwargs: object) -> object:
        raise PropagationError("integration failed: required step size too small")

    problem = rest_to_rest(Cost.CONTROL_ENERGY, (3.0, 3.0))
    monkeypatch.setattr(refine, "propagate_pieces", broken)
    answer = solve(problem, Guess(*rest_to_rest_guess(3.0)), mesh=10)
    assert not answer.success and answer.status == refine.UNFLOWN
    # The solver's own answer is still there, for a look or a new start.
    assert answer.x.shape[1] == 2 and np.isfinite(answer.cost)
    # With several starts an unflyable run is not counted as one that flies.
    assert refine._flies(answer) is False
