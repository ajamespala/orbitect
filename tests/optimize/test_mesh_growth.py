"""Mesh refinement grows the mesh by at most a set factor per pass."""

from itertools import pairwise

import numpy as np

from orbitect.optimize import Cost, Guess, Problem, solve
from orbitect.optimize.refine import refine_mesh
from orbitect.verify.accuracy import RefinementLog

from toy_models import Oscillator


def test_error_cuts_are_halved_when_the_mesh_would_grow_more() -> None:
    mesh = np.linspace(0.0, 1.0, 11)
    errors = np.full(10, 1e-3)  # far over the tolerance: four pieces each
    assert refine_mesh(mesh, errors, 1e-9).size - 1 == 40
    assert refine_mesh(mesh, errors, 1e-9, max_growth=2.0).size - 1 == 20
    # A few intervals over: the cap does not bind, and each is cut in four.
    few = np.where(np.arange(10) < 2, 1e-3, 1e-12)
    assert refine_mesh(mesh, few, 1e-9, max_growth=2.0).size - 1 == 16


def test_cuts_for_switches_and_path_constraints_are_not_limited() -> None:
    mesh = np.linspace(0.0, 1.0, 11)
    errors = np.full(10, 1e-3)
    violations = np.zeros(10)
    violations[4] = 9.0  # three pieces for a violation nine times its tolerance
    switches = np.zeros(10, dtype=bool)
    switches[7] = True  # the switch interval and its neighbours in three
    refined = refine_mesh(
        mesh,
        errors,
        1e-9,
        violations=violations,
        switches=switches,
        switch_resolution=0.0,
        max_growth=2.0,
    )
    widths = np.diff(refined)
    assert np.isclose(widths, 0.1 / 3).sum() == 3 * 4  # intervals 4, 6, 7 and 8
    assert np.isclose(widths, 0.1 / 2).sum() == 2 * 6  # the rest halved


def oscillator() -> tuple[Problem, Guess]:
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


def test_solve_doubles_the_mesh_at_most_by_default_and_still_reaches_its_tolerance() -> None:
    problem, guess = oscillator()
    log = RefinementLog()
    capped = solve(problem, guess, 4, mesh_tol=1e-11, callback=log)
    sizes = [p.intervals for p in log.passes]
    assert all(b <= 2 * a for a, b in pairwise(sizes))
    assert capped.success and capped.refinement == "" and log.passes[-1].error <= 1e-11
    # Without the cap the first refinement cuts every interval in four.
    log = RefinementLog()
    solve(problem, guess, 4, mesh_tol=1e-11, callback=log, max_growth=None)
    assert log.passes[1].intervals == 16
