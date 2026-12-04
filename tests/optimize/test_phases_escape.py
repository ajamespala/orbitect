"""Several phases on the reference escape: a burn, a coast and a second engine on one tank."""

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import (
    Constraint,
    Guess,
    Phases,
    Solution,
    burn_coast_guess,
    solve,
    solve_phases,
)
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report

DAY = float(units.days_to_nd(1.0))
TO_MS = 1e3 * float(units.velocity_to_kms(1.0))


def staged(
    one: Solution, second_exhaust_ms: float, second_thrust: float, tank: float | None = None
) -> tuple[Phases, list[Guess]]:
    """Split the one-phase escape into a burn, a coast and a burn on another engine.

    The first engine is the reference vehicle's. The second has the exhaust
    velocity given and ``second_thrust`` times the first one's thrust. Each
    phase's guess is the one-phase answer over its stretch. The phases' fuel
    costs are weighted by one over their exhaust velocities, so their sum is
    the propellant of the whole flight.
    """
    plain = one.problem
    limit = float(plain.control_upper[0])
    exhaust = plain.model.exhaust_velocity  # type: ignore[attr-defined]
    burning = np.flatnonzero(np.abs(one.u).sum(axis=1) > 1e-3 * limit)
    off = float(one.t[burning[-1]])
    cuts = [0.0, 1.05 * off, 0.5 * (off + one.t[-1]), float(one.t[-1])]
    exhausts = [exhaust, exhaust, second_exhaust_ms / TO_MS]
    thrusts = [1.0, 0.0, second_thrust]
    problems, guesses = [], []
    for k in range(3):
        t = np.linspace(cuts[k], cuts[k + 1], 41)
        x = np.column_stack([np.interp(t, one.t, one.x[:, j]) for j in range(7)])
        u = np.column_stack([np.interp(t, one.t, one.u[:, j]) for j in range(3)])
        bound = limit * thrusts[k] * np.ones(3)
        last = k == 2
        terminal = plain.terminal if last else ()
        if last and tank is not None:
            on_board = Constraint("Propellant on board", lambda x: x[6], lower=1.0 - tank)
            terminal = (*terminal, on_board)
        problems.append(
            plain.replace(
                model=ThrustWithMass(CR3BP(EARTH_MOON.mu), exhausts[k], "per_axis"),
                x0=x[0],
                control_lower=-bound,
                control_upper=bound,
                # Each phase's own duration, kept away from zero.
                tf_bounds=(0.5 * DAY, 60.0 * DAY),
                terminal=terminal,
            )
        )
        guesses.append(Guess(t, x, np.clip(u, -bound, bound)))
    phases = Phases(
        tuple(problems),
        names=("Chemical burn", "Coast", "Electric burn"),
        weights=tuple(1.0 / value for value in exhausts),
    )
    return phases, guesses


@pytest.fixture(scope="module")
def one_phase() -> Solution:
    plain = escape_problem(exhaust_velocity_ms=3000.0)
    return solve(plain, burn_coast_guess(plain), mesh=30, method="radau")


@pytest.mark.slow
def test_three_phases_with_one_engine_are_the_one_phase_escape(one_phase: Solution) -> None:
    # 102.9 kg of 1,000 at 3,000 m/s as one problem. Split into a burn, a coast
    # and a second burn on the same engine, it is the same flight.
    assert one_phase.success
    answer = solve_phases(*staged(one_phase, 3000.0, 1.0), 12, method="radau")
    assert answer.success
    spent = 1000.0 * answer.summary()["propellant_fraction"]
    # Two posings of one optimum, each on its own refined mesh.
    assert spent == pytest.approx(1000.0 * one_phase.propellant_fraction, rel=1e-3)
    assert spent == pytest.approx(102.9, abs=0.2)
    # The weighted sum of the phases' costs is that propellant fraction.
    assert answer.cost == pytest.approx(answer.summary()["propellant_fraction"], rel=1e-6)
    assert answer.duration_days == pytest.approx(one_phase.duration_days, abs=0.5)
    burn, coast, last = answer.solutions
    assert np.all(coast.u == 0.0)
    assert last.x[0, 6] == pytest.approx(burn.x[-1, 6], abs=1e-9)
    assert phased_feasibility_report(answer).passed
    report = phased_pontryagin_report(answer)
    assert report.passed, str(report)
    assert len(report.junctions) == 2


@pytest.mark.slow
def test_gate_two_engines_a_coast_and_one_tank_on_the_escape(one_phase: Solution) -> None:
    # A chemical engine, a coast, then an electric engine with a fifth of the
    # thrust at 20,000 m/s, drawing on one tank of 150 kg.
    phases, guesses = staged(one_phase, 20000.0, 0.2, tank=0.15)
    answer = solve_phases(phases, guesses, 12, method="radau", switch_resolution=3e-4)
    assert answer.success
    chemical, coast, electric = answer.solutions
    used = [1000.0 * (solution.x[0, 6] - solution.x[-1, 6]) for solution in answer.solutions]
    total = 1000.0 * answer.summary()["propellant_fraction"]
    assert sum(used) == pytest.approx(total, rel=1e-9)
    # The numbers the summary gives per phase add up to the flight's: 96.1 kg
    # chemical and 3.3 kg electric. The electric phase's own fraction is of
    # the 904 kg it starts with, 3.7 kg per 1,000, and is not a share of the flight.
    rows = answer.summary()["phases"]
    shares = [1000.0 * row["flight_propellant_fraction"] for row in rows]
    assert shares == pytest.approx(used, abs=1e-9)
    assert rows[2]["propellant_fraction"] > rows[2]["flight_propellant_fraction"]
    # The strong engine still does the work that has to be done at once, the
    # weak one saves a few kilograms over the long way out, and together they
    # spend less than the chemical engine alone.
    assert used[0] > 90.0 and used[1] == pytest.approx(0.0, abs=1e-9) and 1.0 < used[2] < 10.0
    assert total < 1000.0 * one_phase.propellant_fraction - 1.0
    assert total == pytest.approx(99.5, abs=1.0)
    # One tank: the mass is carried across both junctions.
    assert coast.x[0, 6] == pytest.approx(chemical.x[-1, 6], abs=1e-9)
    assert electric.x[0, 6] == pytest.approx(coast.x[-1, 6], abs=1e-9)
    flown = phased_feasibility_report(answer)
    assert flown.passed, str(flown)
    assert flown["Electric burn: Propellant on board: margin at the end"].passed
    report = phased_pontryagin_report(answer)
    assert report.passed, str(report)
    # The tank has room to spare, so it costs nothing.
    price = report.price("Electric burn: Propellant on board")
    assert price.active == "no" and price.value == 0.0
