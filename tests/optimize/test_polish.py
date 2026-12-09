"""Polishing a collocation answer by multiple shooting, so that it flies to its end."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from orbitect.apps.missions import Mission, _misses_only_its_end
from orbitect.optimize import Guess, Solution, polish_by_shooting, solve_on_mesh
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
    # Leaving a low lunar orbit with a 1,800 km zone: a stored answer, 302.9 m/s
    # over 40 days on 758 intervals, accurate on every interval to 1e-9. Flown,
    # it ends within a kilometre of its final distance, either side of the
    # 0.39 km allowance by the last digits of the solve, so when to polish is
    # tested on its own above. Shooting on 30 arcs flies every arc and passes,
    # for 304.9 m/s: the thrust is held on each arc, which costs a little. About
    # two minutes; both solves are bounded in time.
    mission = Mission(start="low_prograde_eastern", keepout_km=1800.0)
    problem = mission.problem(
        close_corridor=False, free_departure=False, variant=False, tank=mission.carries_mass
    )
    stored = np.load(
        Path(__file__).resolve().parents[1] / "data" / "low_orbit_departure_answer.npz"
    )
    answer = solve_on_mesh(
        problem,
        Guess(stored["t"], stored["x"], stored["u"]),
        stored["mesh"],
        warm_start=True,
        max_seconds=300.0,
    )
    assert answer.success
    assert answer.delta_v_ms == pytest.approx(302.9, abs=1.0)

    polished = polish_by_shooting(answer, max_seconds=600.0)
    assert feasibility_report(polished).passed
    assert polished.delta_v_ms == pytest.approx(304.9, abs=1.0)
