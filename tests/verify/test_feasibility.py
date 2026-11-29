"""The feasibility report: fly the control, then check the flown trajectory."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.problem import Constraint, Cost, Problem, outside_sphere
from orbitect.optimize.refine import solve
from orbitect.propagate import propagate_control
from orbitect.verify.feasibility import feasibility_report

from toy_models import DoubleIntegrator, PlanarIntegrator

LU_KM = EARTH_MOON.LU_km
VU_MS = EARTH_MOON.VU_kms * 1e3


def ramp_problem(**overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "cost": Cost.L1_CONTROL,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (2.0, 2.0),
    }
    return Problem(**(settings | overrides))


def ramp_solution(problem: Problem, x_offset: np.ndarray | None = None) -> Solution:
    """Control ramping +1 to -1 over [0, 2] with the exact states at three nodes.

    v = t - t^2 / 2 and x = t^2 / 2 - t^3 / 6: the nodes at t = 0, 1, 2 are
    (0, 0), (1/3, 1/2) and (2/3, 0). ``x_offset`` shifts the solver's states to
    imitate a solver that is wrong by a known amount.
    """
    t = np.array([0.0, 1.0, 2.0])
    x = np.array([[0.0, 0.0], [1 / 3, 1 / 2], [2 / 3, 0.0]])
    if x_offset is not None:
        x = x + x_offset
    u = np.array([[1.0], [0.0], [-1.0]])
    return Solution(problem, t, x, u, 2.0, True, "manual", 0)


def test_exact_solution_passes_every_check() -> None:
    report = feasibility_report(ramp_solution(ramp_problem()))
    assert report.passed
    assert [c.name for c in report.checks] == [
        "Initial state error",
        "Control bounds: smallest margin [m/s^2]",
        "Average position error [km]",
        "Average velocity error [m/s]",
        "Endpoint position error [km]",
        "Endpoint velocity error [m/s]",
    ]
    assert report["Initial state error"].value == 0.0
    assert report["Control bounds"].value == 0.0  # the control sits on its bounds
    for name in ("Average position", "Average velocity", "Endpoint position", "Endpoint velocity"):
        assert report[name].value < 1e-7  # km and m/s: round-off times the unit scale
    assert report.x.shape == (9, 2) and report.t[-1] == 2.0
    with pytest.raises(KeyError):
        report["no such check"]


def test_state_errors_are_measured_against_the_flown_trajectory() -> None:
    # Shift the solver's states after the start by 3e-5 in position and 4e-5 in
    # velocity. The flown trajectory is unchanged, so the errors are those shifts:
    # two of three nodes on average, the full shift at the end.
    offset = np.array([[0.0, 0.0], [3e-5, 4e-5], [3e-5, 4e-5]])
    report = feasibility_report(ramp_solution(ramp_problem(), offset))
    assert report["Average position"].value == pytest.approx(2e-5 * LU_KM, rel=1e-9)
    assert report["Endpoint position"].value == pytest.approx(3e-5 * LU_KM, rel=1e-9)
    assert report["Average velocity"].value == pytest.approx(4e-5 * 2 / 3 * VU_MS, rel=1e-9)
    assert report["Endpoint velocity"].value == pytest.approx(4e-5 * VU_MS, rel=1e-9)
    np.testing.assert_allclose(
        report.position_error_km, [0, 3e-5 * LU_KM, 3e-5 * LU_KM], rtol=1e-9
    )
    assert report.passed  # all within the default 1e-4 limits
    assert report["Average position"].desired == f"<= {1e-4 * LU_KM:.3g}"

    tight = feasibility_report(ramp_solution(ramp_problem(), offset), position_tol=2.5e-5)
    assert not tight.passed
    assert tight["Average position"].passed and not tight["Endpoint position"].passed
    assert tight["Endpoint velocity"].passed


def test_path_constraint_is_checked_between_nodes() -> None:
    # The speed peaks at 0.5 at t = 1. Hide that node from the solver's mesh: with
    # nodes at 0 and 2 only, both have v = 0, and only the flown path shows the peak.
    limit = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.4)
    problem = ramp_problem(path=[limit])
    t = np.array([0.0, 2.0])
    x = np.array([[0.0, 0.0], [2 / 3, 0.0]])
    sol = Solution(problem, t, x, np.array([[1.0], [-1.0]]), 2.0, True, "manual", 0)
    assert np.all(limit.margin(sol.x) > 0.0)  # fine at the nodes
    report = feasibility_report(sol)
    check = report["Speed limit: smallest margin"]
    assert check.value == pytest.approx(-0.1, abs=1e-12)
    assert not check.passed and not report.passed
    # A looser limit passes, and a violation inside the tolerance is accepted.
    loose = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.6)
    assert feasibility_report(
        Solution(ramp_problem(path=[loose]), t, x, sol.u, 2.0, True, "", 0)
    ).passed
    edge = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.4, tolerance=0.11)
    assert feasibility_report(
        Solution(ramp_problem(path=[edge]), t, x, sol.u, 2.0, True, "", 0)
    ).passed


def test_terminal_constraint_is_checked_on_the_flown_end_state() -> None:
    # The flown end position is 2/3. A solver state that claims 0.7 does not help.
    reach = Constraint("Reach", lambda x: x[0], lower=0.7, margin_unit="LU")
    offset = np.array([[0.0, 0.0], [0.0, 0.0], [0.7 - 2 / 3, 0.0]])
    report = feasibility_report(
        ramp_solution(ramp_problem(terminal=[reach]), offset), position_tol=1.0
    )
    check = report["Reach: margin at the end [LU]"]
    assert check.value == pytest.approx(2 / 3 - 0.7, abs=1e-12)
    assert not check.passed and not report.passed
    met = Constraint("Reach", lambda x: x[0], lower=0.6)
    passing = feasibility_report(ramp_solution(ramp_problem(terminal=[met])))
    assert passing.passed
    # A constraint with no margin unit is labeled without empty brackets.
    assert passing["Reach"].name == "Reach: margin at the end"
    assert passing["Reach"].desired == ">= -1e-06"


def test_control_outside_its_bounds_fails() -> None:
    problem = ramp_problem()
    sol = ramp_solution(problem)
    over = Solution(problem, sol.t, sol.x, sol.u * 1.01, 2.0, True, "manual", 0)
    report = feasibility_report(over, position_tol=1.0, velocity_tol=1.0)
    check = report["Control bounds"]
    assert not check.passed
    assert check.value == pytest.approx(-0.01 * EARTH_MOON.AU_kms2 * 1e3, rel=1e-9)


def test_thrust_magnitude_limit_is_checked() -> None:
    # Both axes at 0.8: inside the per-axis bounds of 1, but the magnitude is 1.13.
    model = PlanarIntegrator()
    settings: dict = {
        "model": model,
        "x0": np.zeros(4),
        "cost": Cost.DELTA_V,
        "control_lower": [-1.0, -1.0],
        "control_upper": [1.0, 1.0],
        "tf_bounds": (1.0, 1.0),
    }
    t = np.array([0.0, 1.0])
    u = np.full((2, 2), 0.8)
    x = propagate_control(model, np.zeros(4), t, u)[1]
    loose = Solution(Problem(**settings, control_norm_max=1.2), t, x, u, 0.0, True, "manual", 0)
    tight = Solution(Problem(**settings, control_norm_max=1.0), t, x, u, 0.0, True, "manual", 0)
    row = "Thrust magnitude: smallest margin"
    assert feasibility_report(loose).passed
    to_ms2 = EARTH_MOON.AU_kms2 * 1e3
    assert feasibility_report(loose)[row].value == pytest.approx(
        (1.2 - 0.8 * math.sqrt(2.0)) * to_ms2, rel=1e-9
    )
    report = feasibility_report(tight)
    assert not report[row].passed and not report.passed
    assert report["Control bounds"].passed
    # No such row when the problem has no magnitude limit.
    free = Solution(Problem(**settings), t, x, u, 0.0, True, "manual", 0)
    with pytest.raises(KeyError):
        feasibility_report(free)[row]


def test_wrong_initial_state_fails() -> None:
    offset = np.array([[1e-6, 0.0], [0.0, 0.0], [0.0, 0.0]])
    report = feasibility_report(ramp_solution(ramp_problem(), offset))
    assert not report["Initial state error"].passed
    assert report["Initial state error"].value == pytest.approx(1e-6)


def test_report_prints_as_a_table_with_a_verdict() -> None:
    limit = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.4, margin_unit="VU")
    good = str(feasibility_report(ramp_solution(ramp_problem())))
    lines = good.splitlines()
    assert lines[0].split() == ["Test", "Desired", "Value", "Status"]
    assert set(lines[1]) == {"-"}
    assert all(line.endswith("pass") for line in lines[2:-2])
    assert lines[-1] == "PASS: the trajectory can be flown"
    bad = str(feasibility_report(ramp_solution(ramp_problem(path=[limit]))))
    assert "Speed limit: smallest margin [VU]" in bad and "FAIL" in bad
    assert bad.splitlines()[-1].startswith("FAIL")


def test_solved_problem_passes_its_own_report() -> None:
    # End to end on the real model: a 1.7-day minimum-fuel hop from the halo's
    # apolune that must end at least 0.08 length units from where it started.
    # Coasting covers only 0.054, so thrust is needed. Solve with refinement, then fly.
    cr = CR3BP(EARTH_MOON.mu)
    model = AccelerationControl(cr)
    x0 = np.array([1.02, 0.0, -0.18, 0.0, -0.09, 0.0])
    tf = 0.4
    away = outside_sphere("Distance from start", x0[:3], 0.08, scales=EARTH_MOON)
    problem = Problem(
        model=model,
        x0=x0,
        cost=Cost.L1_CONTROL,
        control_lower=-0.4 * np.ones(3),
        control_upper=0.4 * np.ones(3),
        tf_bounds=(tf, tf),
        terminal=[away],
    )
    t = np.linspace(0.0, tf, 21)
    u = np.tile([0.0, -0.3, 0.0], (21, 1))
    guess = Guess(t, propagate_control(model, x0, t, u)[1], u)
    sol = solve(problem, guess, mesh=20)
    assert sol.success, sol.status
    report = feasibility_report(sol)
    assert report.passed, str(report)
    # The terminal constraint shapes the optimum, so it is met with no margin to
    # spare: within its tolerance of zero on the flown trajectory.
    assert abs(report["Distance from start"].value) <= away.tolerance
    assert report["Endpoint position"].value < 0.1  # km
    assert 0.0 < sol.control_l1 < 0.4 * 3 * tf
