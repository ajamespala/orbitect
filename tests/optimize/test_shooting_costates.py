"""Costates of a multiple-shooting answer, read from its multipliers.

Each test sets them beside a closed form or beside collocation's costates for
the same problem, and runs the Pontryagin report on the shooting answer.
"""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.models.thrust import ImpulsiveControl
from orbitect.models.two_body import TwoBody
from orbitect.optimize import Constraint, Cost, Guess, Problem, scan_burns, solve
from orbitect.optimize.multishoot import solve_shooting
from orbitect.propagate import propagate
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

from toy_models import DoubleIntegrator, FreeParticle, FreePlane

MS = float(units.velocity_to_nd(1e-3))
L, T = 1.0, 3.0
R = 1.5
HALF_ORBIT = math.pi * (0.5 * (1.0 + R)) ** 1.5


def hop(cost: Cost) -> tuple[Problem, Guess]:
    """A hop of length L in time T in free space, rest to rest: a burn at each end."""
    problem = Problem(
        model=ImpulsiveControl(FreeParticle()),
        x0=[0.0, 0.0],
        xf=[L, 0.0],
        cost=cost,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(T, T),
    )
    t = np.linspace(0.0, T, 11)
    return problem, Guess(t, np.column_stack([L * t / T, np.zeros(11)]), np.zeros((11, 1)))


@pytest.mark.parametrize("cost", [Cost.DELTA_V, Cost.L1_CONTROL], ids=["one engine", "per axis"])
def test_costates_of_a_hop_match_their_closed_form(cost: Cost) -> None:
    # The cost is 2 L / T. Moving the start forward by d shortens the hop:
    # dJ/dx0 = -2 / T. A velocity v at the start is a burn not needed:
    # dJ/dv0 = -1 on leaving, and the primer vector runs straight from one burn
    # to the other, so the velocity costate is -1 + 2 t / T. A longer flight is
    # cheaper by 2 L / T^2 per unit of time, the price of the fixed flight time.
    problem, guess = hop(cost)
    sol = solve_shooting(problem, guess, np.linspace(0.0, 1.0, 5))
    duals = sol.duals
    assert sol.success and duals is not None
    expected = np.column_stack([np.full(5, -2.0 / T), -1.0 + 2.0 * sol.t / T])
    np.testing.assert_allclose(duals.costate_before, expected, atol=1e-8)
    np.testing.assert_allclose(duals.costate_after, expected, atol=1e-8)
    np.testing.assert_allclose(duals.final_state, [-2.0 / T, 1.0], atol=1e-8)
    # Less the small price on flight time, which is part of what was minimized.
    saving = 2.0 * L / T**2 - problem.time_tiebreak
    assert duals.flight_time == pytest.approx(saving, abs=1e-8)
    assert duals.impulse is not None and not duals.impulse.any()
    # Collocation's multipliers for the same problem say the same.
    other = solve(problem, guess, mesh=4).duals
    assert other is not None
    np.testing.assert_allclose(
        duals.costate_before[[0, -1]], other.costate_before[[0, -1]], atol=1e-6
    )
    assert duals.flight_time == pytest.approx(other.flight_time, abs=1e-6)
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    assert report["Costate equation: largest mismatch over an interval"].value < 1e-9


def hohmann() -> tuple[Problem, Guess]:
    """Circular orbit of radius 1 to radius R in half a transfer orbit, the end an orbit."""
    x0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    orbit = [
        ("Radius", lambda x: x[0] ** 2 + x[1] ** 2 + x[2] ** 2, R**2),
        ("Radial speed", lambda x: x[0] * x[3] + x[1] * x[4] + x[2] * x[5], 0.0),
        ("Speed", lambda x: x[3] ** 2 + x[4] ** 2 + x[5] ** 2, 1.0 / R),
    ]
    problem = Problem(
        model=ImpulsiveControl(TwoBody()),
        x0=x0,
        cost=Cost.DELTA_V,
        control_lower=-np.ones(3),
        control_upper=np.ones(3),
        terminal=[Constraint(name, g, lower=at, upper=at) for name, g, at in orbit],
        tf_bounds=(HALF_ORBIT, HALF_ORBIT),
    )
    t = np.linspace(0.0, HALF_ORBIT, 41)
    coast = propagate(TwoBody(), x0, (0.0, HALF_ORBIT), t_eval=t)
    return problem, Guess(t, coast.x, np.zeros((41, 3)))


def test_costates_of_a_hohmann_transfer_match_collocations() -> None:
    problem, guess = hohmann()
    sol = solve_shooting(problem, guess, np.linspace(0.0, 1.0, 5))
    duals = sol.duals
    assert sol.success and duals is not None
    other = solve(problem, guess, mesh=30, method="radau")
    assert other.success and other.duals is not None
    assert sol.cost == pytest.approx(other.cost, abs=1e-6)
    # By symmetry about the line through both burns, two costates vanish at
    # each end: that of the along-track position and that of the radial
    # velocity. Shooting's are zero to rounding.
    for node in (0, -1):
        assert abs(duals.costate_before[node, 1]) < 1e-6
        assert abs(duals.costate_before[node, 3]) < 1e-6
    # Two discretizations of one problem agree, to the accuracy of the less
    # accurate one, which is collocation: its two costates that should vanish
    # come out at 4e-6 on one machine and 4e-5 on another, because its mesh
    # can only place a burn at a node and its solve stops at a tolerance on a
    # cost that is flat in the burn's timing. So the two are compared to 2e-4,
    # at both ends, and so are the prices of the three end conditions and of
    # the fixed flight time.
    for node in (0, -1):
        np.testing.assert_allclose(
            duals.costate_before[node], other.duals.costate_before[node], atol=2e-4
        )
    np.testing.assert_allclose(duals.terminal, other.duals.terminal, atol=2e-4)
    assert duals.flight_time == pytest.approx(other.duals.flight_time, abs=2e-4)
    # Lawden: the primer vector, minus the velocity costate, has unit length at
    # each burn and points along it.
    (_, leave), (_, arrive) = sol.burns()
    primer_start, primer_end = -duals.costate_before[0, 3:], -duals.costate_before[-1, 3:]
    np.testing.assert_allclose(primer_start, leave / np.linalg.norm(leave), atol=1e-6)
    np.testing.assert_allclose(primer_end, arrive / np.linalg.norm(arrive), atol=1e-6)
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    assert [check.name for check in report.checks] == [
        check.name for check in pontryagin_report(other).checks
    ]


def test_the_report_fails_a_shooting_answer_whose_burn_is_held_at_the_wrong_time() -> None:
    # The same transfer with only the two end nodes to burn at, and a flight a
    # fifth too long: the second burn can no longer be where it belongs. The
    # arcs join and the answer flies, but it is not the optimum of the problem
    # with the time free: the flight time carries a price while it is nowhere
    # near a limit, and the report says so.
    problem, guess = hohmann()
    long = 1.2 * HALF_ORBIT
    stretched = Guess(guess.t * 1.2, guess.x, guess.u)
    held = solve_shooting(problem.replace(tf_bounds=(long, long)), stretched, [0.0, 1.0])
    assert held.duals is not None and feasibility_report(held).passed
    free = type(held)(**{**held.__dict__, "problem": problem.replace(tf_bounds=(1.0, 2 * long))})
    report = pontryagin_report(free)
    assert not report.passed
    failed = [check.name for check in report.checks if not check.passed]
    # The primer vector passes unit length between the two burns, where a burn
    # would pay, and the flight time carries a price far from either limit.
    assert failed == [
        "Thrust law: largest gap to the best allowed control",
        "Complementarity: largest price times distance from its limit",
    ]
    # The price is the flight time's: a shorter flight would be cheaper.
    assert held.duals.flight_time < -1e-3


def test_costates_under_a_thrust_held_over_each_arc_approach_the_continuous_ones() -> None:
    # Rest to rest over a unit distance in unit time on the least thrust
    # energy: u = 6 - 12 t, with costates -12 for the position and -6 + 12 t
    # for the velocity. A thrust held over each of 40 arcs is a staircase
    # under that line, and its costates are the line's to the width of a step.
    problem = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        xf=[1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-10.0],
        control_upper=[10.0],
        tf_bounds=(1.0, 1.0),
    )
    t = np.linspace(0.0, 1.0, 41)
    guess = Guess(t, np.column_stack([t, np.ones(41)]), np.zeros((41, 1)))
    sol = solve_shooting(problem, guess, t)
    duals = sol.duals
    assert sol.success and duals is not None
    np.testing.assert_allclose(duals.costate_before[:, 0], -12.0, rtol=2e-3)
    np.testing.assert_allclose(duals.costate_before[:, 1], -6.0 + 12.0 * sol.t, atol=0.02)
    assert not duals.control.any()  # the thrust never reaches its limit
    other = solve(problem, guess, mesh=40).duals
    assert other is not None
    np.testing.assert_allclose(duals.costate_before, other.costate_before, atol=0.02)


def test_a_thrust_limit_is_priced_as_collocation_prices_it() -> None:
    # The same flight with the thrust held to 4: it sits on the limit at both
    # ends. Loosening the limit for the whole flight saves the sum of the
    # multipliers, whichever way the flight is discretized.
    problem = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        xf=[1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-4.5],
        control_upper=[4.5],
        tf_bounds=(1.0, 1.0),
    )
    t = np.linspace(0.0, 1.0, 81)
    guess = Guess(t, np.column_stack([t, np.ones(81)]), np.zeros((81, 1)))
    sol = solve_shooting(problem, guess, t)
    other = solve(problem, guess, mesh=80)
    assert sol.success and sol.duals is not None and other.duals is not None
    assert sol.cost == pytest.approx(other.cost, rel=2e-3)
    ours, theirs = sol.duals.control[:, 0], other.duals.control[:, 0]
    # Positive on the upper limit at the start, negative on the lower at the end.
    assert ours[0] > 0.0 > ours[-2]
    assert ours[ours > 0.0].sum() == pytest.approx(theirs[theirs > 1e-6].sum(), rel=0.05)
    assert ours[ours < 0.0].sum() == pytest.approx(theirs[theirs < -1e-6].sum(), rel=0.05)
    np.testing.assert_allclose(sol.duals.costate_before, other.duals.costate_before, atol=0.05)


def test_a_start_the_solver_chose_meets_its_own_condition() -> None:
    # A hop to (1, 0.5) from anywhere on the line x = 0 between heights -1 and
    # 1. The best start is level with the target, inside its bounds, so the
    # costate of the height must vanish there. With the bounds drawn in to
    # 0.2 the start sits on the upper one, and the bound has a price.
    def problem(top: float) -> Problem:
        return Problem(
            model=ImpulsiveControl(FreePlane()),
            x0=[0.0, 0.0, 0.0, 0.0],
            xf=[1.0, 0.5, 0.0, 0.0],
            cost=Cost.DELTA_V,
            control_lower=[-5.0, -5.0],
            control_upper=[5.0, 5.0],
            tf_bounds=(T, T),
            start_lower=[np.nan, -1.0, np.nan, np.nan],
            start_upper=[np.nan, top, np.nan, np.nan],
        )

    t = np.linspace(0.0, T, 11)
    guess = Guess(t, np.column_stack([t / T, 0.1 * t / T, 0.0 * t, 0.0 * t]), np.zeros((11, 2)))
    mesh = [0.0, 0.25, 0.5, 0.75, 1.0]
    roomy = solve_shooting(problem(1.0), guess, mesh)
    assert roomy.success and roomy.duals is not None
    assert roomy.x[0, 1] == pytest.approx(0.5, abs=1e-7)
    assert roomy.duals.costate_after[0, 1] == pytest.approx(0.0, abs=1e-7)
    assert roomy.duals.start is not None and roomy.duals.start[1] == pytest.approx(0.0, abs=1e-9)
    report = pontryagin_report(roomy)
    assert report.passed, str(report)
    assert report["Transversality: values chosen at the start"].passed
    tight = solve_shooting(problem(0.2), guess, mesh)
    assert tight.success and tight.duals is not None
    assert tight.x[0, 1] == pytest.approx(0.2, abs=1e-9)
    # The cost is 2 |d| / T with d the displacement (1, 0.3): raising the start
    # by dy shortens it, dJ/dy = -(2 / T) 0.3 / |d|, and the multiplier of an
    # upper bound is minus that.
    slope = 2.0 / T * 0.3 / math.hypot(1.0, 0.3)
    assert tight.duals.start is not None and tight.duals.start[1] == pytest.approx(slope, rel=1e-6)
    tight_report = pontryagin_report(tight)
    assert tight_report.passed, str(tight_report)
    other = solve(problem(0.2), guess, 8).duals
    assert other is not None and other.start is not None
    assert tight.duals.start[1] == pytest.approx(other.start[1], rel=1e-5)


def test_an_answer_whose_arcs_do_not_join_has_no_costates() -> None:
    problem, guess = hohmann()
    sol = solve_shooting(problem, guess, np.linspace(0.0, 1.0, 5), max_iterations=1, passes=1)
    assert not sol.success
    if sol.infeasibility > 1e-9:
        assert sol.duals is None
        with pytest.raises(ValueError, match="no multipliers"):
            pontryagin_report(sol)


@pytest.fixture(scope="module")
def direct_guess() -> Guess:
    scan = scan_burns(
        escape_problem(max_days=60.0),
        np.array([250.0, 275.0, 300.0]) * MS,
        [0.0],
        directions=[[1, 0, -1], [1, 0, 0], [0, 0, -1]],
    )
    return scan.guess(scan.cheapest())


@pytest.mark.slow
@pytest.mark.parametrize("keepout", [True, False], ids=["keepout sphere", "no keepout"])
def test_the_direct_exit_by_shooting_passes_the_pontryagin_report(
    direct_guess: Guess, keepout: bool
) -> None:
    limits = {} if keepout else {"keepout_km": None}
    problem = escape_problem(max_days=60.0, impulsive=True, single_thruster=True, **limits)
    sol = solve_shooting(problem, direct_guess)
    assert sol.success and sol.duals is not None
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    # One burn at the start, along the primer vector, which has unit length there.
    ((_, change),) = sol.burns()
    primer = -sol.duals.costate_before[0, 3:6]
    np.testing.assert_allclose(primer, change / np.linalg.norm(change), atol=1e-5)
    sphere = report.price("Lunar keepout" if keepout else "Moon surface")
    if keepout:
        # The path touches the sphere between two nodes, where the solver added
        # points; the kicks the costate takes there are what price the sphere.
        assert sol.duals.path_stops and sphere.value > 0.0
        assert sphere.active.startswith("day 5")
    else:
        assert not sol.duals.path_stops and sphere.value == 0.0
