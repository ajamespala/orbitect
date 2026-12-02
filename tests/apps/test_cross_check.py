"""The indirect cross-check of a direct answer: agreement, or why it does not apply."""

import numpy as np
import pytest

from orbitect.apps.documents import solve_document
from orbitect.apps.missions import CrossCheck, Mission, MissionResult, cross_check
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Cost, Guess, Problem, solve
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate


def short_transfer() -> tuple[Problem, Guess]:
    """The guide's short transfer off the halo, with a thruster on each axis."""
    model = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    times = np.linspace(0.0, 0.4, 25)
    coast = propagate(model, halo.x0, (0.0, 0.4), t_eval=times)
    problem = Problem(
        model=AccelerationControl(model),
        x0=halo.x0,
        xf=coast.x[-1] + [0.02, -0.01, 0.015, 0.03, 0.02, -0.01],
        cost=Cost.L1_CONTROL,
        control_lower=-0.6 * np.ones(3),
        control_upper=0.6 * np.ones(3),
        tf_bounds=(0.4, 0.4),
    )
    return problem, Guess(times, coast.x, np.zeros((25, 3)))


def test_the_indirect_method_agrees_with_the_direct_one_where_it_applies() -> None:
    problem, drift = short_transfer()
    direct = solve(problem, solve(problem.with_cost(Cost.CONTROL_ENERGY), drift).as_guess())
    checked = cross_check(direct)
    assert checked.ran and checked.agrees, checked.note
    assert checked.indirect_cost == pytest.approx(checked.direct_cost, rel=1e-3)
    assert checked.note.startswith("The indirect method agrees with the direct one")


def test_a_trajectory_on_the_keep_out_zone_is_out_of_its_reach(result: MissionResult) -> None:
    checked = cross_check(result.solution)
    assert not checked.ran and not checked.agrees
    assert checked.note.startswith("Not applicable:")
    assert "Lunar keepout" in checked.note


def test_the_solve_document_carries_the_cross_check(result: MissionResult) -> None:
    assert solve_document(result)["cross_check"] is None
    checked = CrossCheck(True, True, 1.0, 1.0001, "The indirect method agrees.")
    asked = MissionResult(
        Mission(cross_check=True), result.solution, result.report, result.optimality, checked
    )
    block = solve_document(asked)["cross_check"]
    assert block == {
        "ran": True,
        "agrees": True,
        "direct_cost_nd": 1.0,
        "indirect_cost_nd": 1.0001,
        "note": "The indirect method agrees.",
    }
    assert solve_document(asked)["request"]["options"]["cross_check"] is True
