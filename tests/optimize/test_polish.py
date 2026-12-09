"""Polishing a collocation answer by multiple shooting, so that it flies to its end."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from orbitect.apps.missions import Mission, _misses_only_its_end
from orbitect.optimize import Guess, Solution, polish_by_shooting, solve
from orbitect.verify.feasibility import feasibility_report


def _report(*rows: tuple[str, bool]) -> Any:
    return SimpleNamespace(checks=[SimpleNamespace(name=n, passed=p) for n, p in rows])


def test_only_a_miss_at_the_end_calls_for_a_polish() -> None:
    end = "Final distance from barycenter: margin at the end [km]"
    assert _misses_only_its_end(
        _report((end, False), ("Lunar keepout: smallest margin [km]", True))
    )
    # A miss along the way is not one shooting is asked to mend, nor is a pass.
    assert not _misses_only_its_end(
        _report((end, False), ("Lunar keepout: smallest margin [km]", False))
    )
    assert not _misses_only_its_end(_report((end, True)))


def test_the_number_of_arcs_must_be_positive() -> None:
    with pytest.raises(ValueError, match="arcs must be at least 1"):
        polish_by_shooting(cast(Solution, None), arcs=0)


@pytest.mark.slow
def test_a_long_departure_that_misses_its_end_flies_once_polished() -> None:
    # Leaving a low lunar orbit with a 1,800 km zone, from a stored starting
    # answer: collocation refines to an answer accurate on every interval to
    # 1e-9, 302.9 m/s over 40 days, that misses its final distance by 0.8 km
    # when flown; the allowance is 0.39 km. Shooting on 30 arcs flies every arc
    # and passes, for 304.9 m/s: the thrust is held on each arc, which costs a
    # little. About three minutes.
    mission = Mission(start="low_prograde_eastern", keepout_km=1800.0)
    problem = mission.problem(
        close_corridor=False, free_departure=False, variant=False, tank=mission.carries_mass
    )
    stored = np.load(
        Path(__file__).resolve().parents[1] / "data" / "low_orbit_departure_start.npz"
    )
    start = Guess(stored["t"], stored["x"], stored["u"])
    answer = solve(problem, start, mesh=stored["mesh"], warm_start=True)
    assert answer.success and answer.refinement == ""
    assert answer.delta_v_ms == pytest.approx(302.9, abs=1.0)
    report = feasibility_report(answer)
    assert not report.passed and _misses_only_its_end(report)

    polished = polish_by_shooting(answer)
    assert feasibility_report(polished).passed
    assert polished.delta_v_ms == pytest.approx(304.9, abs=1.0)
