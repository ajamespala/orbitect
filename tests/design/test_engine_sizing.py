"""Sizing an engine: fixed levels, a bracketed free solve and a check on both sides."""

import numpy as np
import pytest
from sizing_problem import sizing_guess, sizing_problem

from orbitect.apps.sizing import size_constant
from orbitect.core.progress import ProgressUpdate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

LEVELS = (2.0, 6.0, 11.0)


def seed_for(problem):  # type: ignore[no-untyped-def]
    def seed(value: float):  # type: ignore[no-untyped-def]
        guess = sizing_guess(problem)
        guess.x[:, 3] = value
        return guess

    return seed


@pytest.fixture(scope="module")
def trade():  # type: ignore[no-untyped-def]
    # A short, direct move with an engine at fixed power: its exhaust velocity
    # free between 0.5 and 12, the least propellant near 9.5.
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    return size_constant(
        problem,
        "Exhaust velocity",
        LEVELS,
        seed_for(problem),
        mesh=20,
        unit="units",
        factor=1.0,
        initial_mass_kg=100.0,
    )


def test_the_choice_is_bracketed_and_confirmed_on_both_sides(trade) -> None:  # type: ignore[no-untyped-def]
    summary = trade.summary()
    assert summary["check"] == "pass" and summary["confirmed"] and summary["complete"]
    # At 11 the thrust, 10/11, is too low to arrive in time: that level has no
    # answer and says so. The best of the others is 6, bracketed by 2 and 11,
    # and the free solve lands inside, not on a bound.
    assert not trade.levels[2].converged and np.isnan(trade.rows()[2]["propellant_kg"])
    assert summary["best_fixed"] == 6.0
    assert (summary["bracket_low"], summary["bracket_high"]) == (2.0, 11.0)
    assert 9.0 < summary["chosen"] < 10.0 and not summary["on_edge"]
    assert summary["propellant_fraction"] < summary["best_fixed_propellant_fraction"]
    assert summary["propellant_kg"] == pytest.approx(100.0 * summary["propellant_fraction"])
    roles = [row["role"] for row in trade.rows()]
    assert roles == ["level", "level", "level", "free", "below", "above"]
    free = trade.free.solution
    assert feasibility_report(free).passed
    assert pontryagin_report(free).passed


def test_rows_carry_units_and_the_confirming_solves_sit_either_side(trade) -> None:  # type: ignore[no-untyped-def]
    rows = trade.rows()
    chosen = trade.summary()["chosen"]
    below, above = rows[-2], rows[-1]
    assert below["value"] == pytest.approx(0.97 * chosen) and above["value"] == pytest.approx(
        1.03 * chosen
    )
    assert below["propellant_kg"] > rows[3]["propellant_kg"] < above["propellant_kg"]
    assert all(row["unit"] == "units" for row in rows)
    assert [row["converged"] for row in rows] == [True, True, False, True, True, True]
    assert {"value", "propellant_fraction", "propellant_kg", "flight_days"} <= set(rows[0])


def test_a_seed_that_fails_falls_back_to_the_nearest_answer() -> None:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    good = seed_for(problem)

    def seed(value: float):  # type: ignore[no-untyped-def]
        if value > 5.0:
            raise ValueError("no guess here")
        return good(value)

    trade = size_constant(problem, "Exhaust velocity", LEVELS, seed, mesh=20)
    rows = trade.rows()
    assert [row["seeded_from"] for row in rows[:3]] == ["seed", "2", "6"]
    assert rows[1]["converged"]
    assert trade.confirmed


def test_progress_and_time_limit() -> None:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    updates: list[ProgressUpdate] = []
    size_constant(
        problem, "Exhaust velocity", LEVELS, seed_for(problem), mesh=20, progress=updates.append
    )
    assert [u.done for u in updates] == [1, 2, 3, 4, 5, 6]
    assert updates[0].total == 6 and "solved at 2" in updates[0].message
    short = size_constant(
        problem, "Exhaust velocity", LEVELS, seed_for(problem), mesh=20, max_seconds=1e-3
    )
    assert not short.complete and short.summary()["check"] == "fail"
    assert np.isnan(short.summary()["chosen"])


def test_bad_settings_are_refused() -> None:
    problem = sizing_problem(0.5, 12.0, nominal=3.0)
    seed = seed_for(problem)
    with pytest.raises(ValueError, match="at least two"):
        size_constant(problem, "Exhaust velocity", [3.0], seed)
    with pytest.raises(ValueError, match="start bounds"):
        size_constant(problem, "Exhaust velocity", [3.0, 20.0], seed)
    with pytest.raises(ValueError, match="Extended"):
        size_constant(problem, "Thrust", [3.0, 4.0], seed)
    inner = problem.model.inner  # type: ignore[attr-defined]
    plain = problem.replace(
        model=inner, x0=problem.x0[:3], xf=problem.xf[:3], start_lower=None, start_upper=None
    )
    with pytest.raises(ValueError, match="Extended"):
        size_constant(plain, "Exhaust velocity", [3.0, 4.0], seed)


@pytest.mark.slow
def test_gate_the_exhaust_velocity_on_the_escape_is_confirmed_on_both_sides() -> None:
    # The reference escape with an engine of fixed jet power, as in the docs.
    from orbitect.apps.sizing import escape_sizing_problem, escape_sizing_seed
    from orbitect.core import units

    to_nd = float(units.velocity_to_nd(1e-3))
    problem = escape_sizing_problem(exhaust_velocity_range_ms=(2000.0, 6000.0))
    trade = size_constant(
        problem,
        "Exhaust velocity",
        [v * to_nd for v in (2700.0, 3300.0, 4000.0)],
        escape_sizing_seed(problem),
        unit="m/s",
        factor=1.0 / to_nd,
        initial_mass_kg=1000.0,
    )
    summary = trade.summary()
    assert summary["check"] == "pass", trade.rows()
    fixed = [row["propellant_kg"] for row in trade.rows()[:3]]
    assert fixed == pytest.approx([105.65, 102.55, 106.16], abs=0.1)
    assert 3100.0 < summary["chosen"] < 3300.0
    assert summary["propellant_kg"] == pytest.approx(102.35, abs=0.1)
    free = trade.free.solution  # type: ignore[union-attr]
    assert feasibility_report(free).passed
    report = pontryagin_report(free)
    assert report.passed, str(report)
