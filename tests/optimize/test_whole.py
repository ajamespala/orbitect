"""Constants that must be whole numbers, by branch and bound."""

import numpy as np
import pytest
from sizing_problem import sizing_guess, sizing_problem

from orbitect.core.progress import ProgressUpdate
from orbitect.optimize import solve, solve_whole
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report


def whole_problem(lowest: float = 1.0, highest: float = 12.0) -> object:
    problem = sizing_problem(lowest, highest, nominal=min(max(3.0, lowest), highest))
    return problem.replace(whole=(problem.model.index("Exhaust velocity"),))


def spent(solution: object) -> float:
    return float(1.0 - solution.x[-1, 2])  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def search() -> object:
    problem = whole_problem()
    seen: list[ProgressUpdate] = []
    found = solve_whole(problem, sizing_guess(problem), 20, progress=seen.append)  # type: ignore[arg-type]
    return found, seen


def test_the_best_whole_value_is_found_and_checked(search: tuple) -> None:
    found, seen = search
    assert found.success and found.complete
    answer = found.solution
    value = float(answer.x[0, 3])
    assert abs(value - round(value)) < 1e-6
    # The relaxed optimum is near 9.6, so the answer is 9 or 10: whichever is
    # cheaper when each is solved on its own.
    fixed = {}
    for candidate in (9.0, 10.0):
        problem = sizing_problem(candidate, candidate)
        fixed[candidate] = spent(solve(problem, sizing_guess(problem), mesh=20))
    best = min(fixed, key=fixed.get)  # type: ignore[arg-type]
    assert round(value) == best
    assert spent(answer) == pytest.approx(fixed[best], rel=1e-5)
    # Whole numbers cost something over the relaxed answer, and never less.
    assert found.relaxed.cost < answer.cost
    assert feasibility_report(answer).passed
    assert pontryagin_report(answer).passed
    assert len(seen) == len(found.branches)


def test_the_search_is_reported_as_plain_data(search: tuple) -> None:
    found, _ = search
    summary = found.summary()
    assert summary["found"] and summary["complete"]
    assert summary["values"] == [round(float(found.solution.x[0, 3]))]
    assert summary["rounding_cost"] == pytest.approx(found.solution.cost - found.relaxed.cost)
    assert summary["problems_solved"] == len(found.rows())
    kinds = [row["kept"] for row in found.rows()]
    # The first problem is the relaxed one, which is split.
    assert found.rows()[0]["cost"] == pytest.approx(found.relaxed.cost)
    assert kinds[0] == "split" and "whole" in kinds
    assert set(kinds) <= {"whole", "split", "dearer", "failed"}
    for row in found.rows():
        (low, high), value = row["bounds"][0], row["values"][0]
        assert low - 1e-6 <= value <= high + 1e-6


def test_a_relaxed_answer_that_is_whole_needs_no_branching() -> None:
    # With 8 the highest allowed, the relaxed answer sits on that bound.
    problem = whole_problem(1.0, 8.0)
    found = solve_whole(problem, sizing_guess(problem), 20)  # type: ignore[arg-type]
    assert found.success and len(found.branches) == 1 and found.branches[0]["kept"] == "whole"
    assert found.solution.x[0, 3] == pytest.approx(8.0, abs=1e-6)


def test_limits_end_the_search_and_say_so() -> None:
    problem = whole_problem()
    guess = sizing_guess(problem)  # type: ignore[arg-type]
    cut = solve_whole(problem, guess, 20, max_problems=1)  # type: ignore[arg-type]
    assert not cut.complete and not cut.success and len(cut.branches) == 1
    assert cut.summary()["found"] is False
    hurried = solve_whole(problem, guess, 20, max_seconds=1e-3)  # type: ignore[arg-type]
    assert not hurried.success
    with pytest.raises(ValueError, match="marks no"):
        solve_whole(problem.replace(whole=()), guess, 20)  # type: ignore[attr-defined]
    # Bounds with no whole number between them leave nothing to find.
    empty = whole_problem(9.2, 9.8)
    nothing = solve_whole(empty, sizing_guess(empty), 20)  # type: ignore[arg-type]
    assert nothing.solution is None and nothing.complete and not nothing.success
    assert np.isfinite(nothing.relaxed.cost)
