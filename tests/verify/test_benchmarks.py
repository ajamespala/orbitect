"""MOONSET Part 1 re-solved with open solvers: the Phase 2 gate."""

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.thrust import propellant_mass
from orbitect.optimize import Cost, Solution, burn_coast_guess, solve
from orbitect.orbits.catalog import load_orbit
from orbitect.verify.benchmarks import MOONSET_PART1, moonset_problem
from orbitect.verify.feasibility import FeasibilityReport, feasibility_report

from tolerances import THESIS_5SIG_RTOL

DAY = float(units.days_to_nd(1.0))


@pytest.fixture(scope="module")
def solution() -> Solution:
    problem = moonset_problem()
    return solve(problem, burn_coast_guess(problem))


@pytest.fixture(scope="module")
def report(solution: Solution) -> FeasibilityReport:
    return feasibility_report(solution)


def test_problem_parameters_match_thesis_table_3_1() -> None:
    p = moonset_problem()
    keepout, disposed = p.path[0], p.terminal[0]
    # Scaled values quoted to 5 significant figures.
    np.testing.assert_allclose(p.control_upper, 3.7637e-1, rtol=THESIS_5SIG_RTOL)
    np.testing.assert_array_equal(p.control_lower, -p.control_upper)
    # The solver's form of a sphere constraint is |r - c|^2 - R^2, so its value at
    # the center is -R^2.
    moon = [1.0 - EARTH_MOON.mu, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert np.sqrt(-keepout.value(moon)) == pytest.approx(1.5938e-1, rel=THESIS_5SIG_RTOL)
    assert np.sqrt(-disposed.value(np.zeros(6))) == pytest.approx(3.8491, rel=THESIS_5SIG_RTOL)
    np.testing.assert_array_equal(p.x0, load_orbit("halo_l2_southern").x0)
    assert p.cost is Cost.L1_CONTROL and p.xf is None
    # The start, at apolune, is outside the keepout sphere by about 8,500 km.
    assert keepout.margin(p.x0) == pytest.approx(70_622.0 - 62_112.0, abs=5.0)
    assert moonset_problem(keepout_km=None).path == ()


def test_gate_delta_v_within_5_percent_of_the_thesis(solution: Solution) -> None:
    assert solution.success, solution.status
    assert solution.delta_v_ms == pytest.approx(MOONSET_PART1.delta_v_ms, rel=0.05)
    # In fact both the delta-v and the minimized cost agree to better than 1 percent.
    assert solution.delta_v_ms == pytest.approx(MOONSET_PART1.delta_v_ms, rel=0.01)
    assert solution.cost == pytest.approx(MOONSET_PART1.cost, rel=0.01)
    assert solution.control_l1 == pytest.approx(solution.cost, rel=1e-4)
    # The open solver's optimum is no worse than the published one.
    assert solution.cost <= MOONSET_PART1.cost


def test_gate_every_constraint_met_on_the_flown_trajectory(report: FeasibilityReport) -> None:
    assert report.passed, str(report)
    names = [check.name for check in report.checks]
    assert names == [
        "Initial state error",
        "Final distance from barycenter: margin at the end [km]",
        "Control bounds: smallest margin [m/s^2]",
        "Lunar keepout: smallest margin [km]",
        "Average position error [km]",
        "Average velocity error [m/s]",
        "Endpoint position error [km]",
        "Endpoint velocity error [m/s]",
    ]
    # The keepout sphere shapes the optimum: the flown path grazes it.
    assert abs(report["Lunar keepout"].value) < 1.0  # km, on a 62,112 km sphere


def test_gate_flown_position_error_beats_the_thesis(report: FeasibilityReport) -> None:
    assert report["Average position error"].value <= MOONSET_PART1.average_position_error_km
    assert report["Endpoint position error"].value <= MOONSET_PART1.endpoint_position_error_km
    # By a wide margin: under a kilometer over 1.5 million.
    assert report["Average position error"].value < 1.0
    assert report["Endpoint position error"].value < 1.0


def test_solution_has_the_thesis_structure(solution: Solution) -> None:
    # One burn at the start, on +x and -z, then a ballistic flight (thesis Figure
    # 3.5); about 43 days to reach 1.5 million km.
    a_max = solution.problem.control_upper[0]
    burning = np.any(np.abs(solution.u) > 1e-3 * a_max, axis=1)
    assert burning[0]
    assert solution.t[burning][-1] < 3.0 * DAY
    assert np.abs(solution.u[:, 1]).max() < 1e-3 * a_max
    assert np.all(solution.u[:, 0] > -1e-3 * a_max)
    assert np.all(solution.u[:, 2] < 1e-3 * a_max)
    assert 40.0 < solution.duration_days < 46.0
    # Bang-off-bang: nearly every node is at a bound or at zero.
    level = np.abs(solution.u) / a_max
    assert np.mean((level < 1e-3) | (level > 1.0 - 1e-3)) > 0.97


def test_propellant_matches_the_thesis(solution: Solution) -> None:
    # 1,000 kg at 3,000 m/s exhaust velocity: the thesis gives 84.4 kg.
    assert propellant_mass(solution.delta_v_ms, 1000.0, 3000.0) == pytest.approx(
        MOONSET_PART1.propellant_kg, rel=0.01
    )
