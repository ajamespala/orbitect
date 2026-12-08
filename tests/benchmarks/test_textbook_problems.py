"""Textbook problems: closed forms, and solves that reach them with both reports passing."""

import math

import numpy as np
import pytest

from orbitect.benchmarks.textbook import (
    brachistochrone,
    brachistochrone_time,
    bryson_denham,
    bryson_denham_cost,
    goddard,
    hypersensitive,
    hypersensitive_limit,
)
from orbitect.optimize import solve
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report


def checked(posed, method: str = "hermite_simpson"):
    solution = solve(posed.problem, posed.guess, posed.mesh, method=method)
    assert solution.success, solution.status
    assert feasibility_report(solution).passed
    return solution


# --- Closed forms -------------------------------------------------------------------


def test_bryson_denham_cost_is_continuous_across_its_three_regimes() -> None:
    assert bryson_denham_cost(1.0 / 9.0) == pytest.approx(4.0)
    for edge in (1.0 / 6.0, 0.25):
        assert bryson_denham_cost(edge - 1e-12) == pytest.approx(bryson_denham_cost(edge + 1e-12))
    assert bryson_denham_cost(0.5) == 2.0
    with pytest.raises(ValueError):
        bryson_denham_cost(0.0)


def test_brachistochrone_time_is_the_cycloid_through_the_end_point() -> None:
    # A straight chute to (x, y) takes sqrt(2 (x^2 + y^2) / (g y)); the cycloid
    # to a point far below and a little ahead is barely faster.
    chute = math.sqrt(2.0 * (1e-6 + 1.0))
    assert brachistochrone_time(1e-3, 1.0) == pytest.approx(chute, rel=1e-5)
    assert brachistochrone_time(1e-3, 1.0) < chute
    assert brachistochrone_time() < math.sqrt(2.0 * 1.36 / 0.6)
    # To a point level with the start the cycloid turns half way: pi sqrt(R / g).
    assert brachistochrone_time(math.pi, 2.0 - 1e-9) == pytest.approx(math.pi, rel=1e-6)


def test_hypersensitive_limit_is_the_published_value() -> None:
    # Two boundary layers from the Hamilton-Jacobi-Bellman equation. The
    # published 3.3620559 is 3e-7 below this.
    assert hypersensitive_limit() == pytest.approx(3.3620569049, abs=1e-9)
    assert hypersensitive_limit() == pytest.approx(3.3620559, rel=1e-6)
    # Leaving 1.5 and arriving at 1 is far cheaper: the hard way is uphill at the end.
    assert hypersensitive_limit(1.5, 1.0) == pytest.approx(1.33081, abs=1e-5)


# --- Solves ---------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [1.0 / 9.0, 0.2, 0.3], ids=["rides", "touches", "free"])
def test_bryson_denham_reaches_its_closed_form(limit: float) -> None:
    solution = checked(bryson_denham(limit))
    assert solution.cost == pytest.approx(bryson_denham_cost(limit), rel=1e-6)
    assert np.max(solution.x[:, 0]) <= limit + 1e-6
    report = pontryagin_report(solution)
    assert report.passed, str(report)
    # The wall has a price only when the path reaches it.
    assert (report.price("Position limit").value > 0.0) == (limit < 0.25)


def test_brachistochrone_converges_on_the_cycloid() -> None:
    solution = checked(brachistochrone())
    assert solution.tf == pytest.approx(brachistochrone_time(), rel=5e-5)
    assert pontryagin_report(solution).passed
    # The direction is a unit vector all the way.
    np.testing.assert_allclose(np.linalg.norm(solution.u[1:], axis=1), 1.0, atol=1e-6)


def test_goddard_reaches_the_published_altitude_with_a_singular_arc() -> None:
    solution = checked(goddard())
    assert solution.x[-1, 0] == pytest.approx(1.01283, abs=1e-5)
    assert pontryagin_report(solution).passed
    # Full thrust, then a stretch strictly between off and full, then off.
    thrust = solution.u[:, 0] / 3.5
    assert thrust[0] == pytest.approx(1.0, abs=1e-4)
    assert np.any((thrust > 0.05) & (thrust < 0.95))
    assert thrust[-1] == pytest.approx(0.0, abs=1e-4)


def test_hypersensitive_reaches_its_limit_on_a_graded_mesh() -> None:
    # A shorter flight than the benchmark's 10,000, with the same two layers.
    solution = checked(hypersensitive(100.0), method="radau")
    assert solution.x[-1, 1] == pytest.approx(hypersensitive_limit(), rel=1e-8)
    # Its cost is carried as a state, which puts a square of the control in
    # the dynamics; the Pontryagin report covers that.
    report = pontryagin_report(solution)
    assert report.passed, str(report)
    with pytest.raises(ValueError):
        hypersensitive(1.0)
