"""The burn scan: one burn at many places, flown through the propagator."""

import itertools
import math
import time

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.optimize import (
    Constraint,
    Cost,
    Problem,
    ScanError,
    scan_burns,
    solve,
)
from orbitect.optimize.scan import _RAMP
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate_control
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.propagation import monodromy

from toy_models import DoubleIntegrator, Oscillator, PlanarIntegrator, Saddle

REACH = Constraint("reach", lambda x: x[0], lower=1.0)


def drift_problem(**overrides: object) -> Problem:
    """Drifting right at speed 0.2 from x = 0; the goal is x >= 1. |u| <= 1."""
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.2],
        "cost": Cost.DELTA_V,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (0.5, 4.0),
        "terminal": [REACH],
    }
    return Problem(**(settings | overrides))


def arrival_time(wait: float, dv: float, speed: float = 0.2) -> float:
    """When the drifting mass reaches x = 1 after a burn of size dv along its motion.

    The thrust ramps up, holds at 1 and ramps down symmetrically, so the burn acts
    like an instant push at its midpoint for the purpose of where the mass ends up.
    """
    burn = dv / (1.0 - _RAMP)
    middle = wait + burn / 2.0
    return middle + (1.0 - speed * middle) / (speed + dv)


# --- What a scan reports -----------------------------------------------------------


def test_scan_finds_which_burns_arrive_and_when() -> None:
    # Without a burn the mass needs 5 time units, and only 4 are allowed. A push
    # along its motion gets it there sooner; a push against it never does.
    scan = scan_burns(drift_problem(), delta_vs=[0.05, 0.1, 0.4], waits=[0.0, 1.0])
    assert len(scan.candidates) == 2 * 2 * 3  # waits x (along, against) x sizes
    assert scan.max_flight_time == 4.0
    for c in scan.candidates:
        forward = c.direction[0] > 0.0
        assert c.thrust == 1.0
        assert c.burn_time == pytest.approx(c.delta_v / (1.0 - _RAMP), rel=1e-15)
        if forward and arrival_time(c.wait, c.delta_v) <= 4.0:
            assert c.reached and c.outcome == "reached"
            assert c.flight_time == pytest.approx(arrival_time(c.wait, c.delta_v), abs=1e-8)
        else:
            assert not c.reached and c.outcome == "timeout"
            assert c.flight_time == pytest.approx(4.0, abs=1e-12)
    # 0.05 from the start arrives at 4.01, just too late; from t = 1 it is later still.
    assert [c.delta_v for c in scan.arrivals()] == [0.1, 0.1, 0.4, 0.4]
    assert all(c.direction[0] > 0.0 for c in scan.arrivals())


def test_cheapest_and_frontier_trade_delta_v_for_time() -> None:
    scan = scan_burns(drift_problem(), delta_vs=[0.1, 0.2, 0.4], waits=[0.0, 1.0])
    cheapest = scan.cheapest()
    assert (cheapest.delta_v, cheapest.wait) == (0.1, 0.0)  # smallest burn, earliest start
    # Asking for a faster arrival costs more.
    quick = scan.cheapest(max_flight_time=2.5)
    assert quick.delta_v == 0.4 and quick.flight_time <= 2.5
    with pytest.raises(ScanError, match="no candidate"):
        scan.cheapest(max_flight_time=0.5)
    # Along the frontier each step up in delta-v buys a shorter flight.
    frontier = scan.frontier()
    assert [c.delta_v for c in frontier] == [0.1, 0.2, 0.4]
    times = [c.flight_time for c in frontier]
    assert times == sorted(times, reverse=True)
    assert all(c.wait == 0.0 for c in frontier)  # burning later is never better here


def test_a_broken_path_constraint_is_named() -> None:
    limit = Constraint("speed limit", lambda x: x[1], lower=-math.inf, upper=0.5)
    scan = scan_burns(drift_problem(path=[limit]), delta_vs=[0.2, 0.4], waits=[0.0])
    by_size = {(c.delta_v, c.direction[0] > 0.0): c for c in scan.candidates}
    assert by_size[(0.2, True)].reached  # tops out at 0.4
    over = by_size[(0.4, True)]  # would reach 0.6
    assert not over.reached and over.outcome == "speed limit"
    # It stopped when the speed crossed the limit, partway through the burn.
    assert over.flight_time < over.burn_time


def test_results_come_in_engineering_units_and_as_a_table() -> None:
    scan = scan_burns(drift_problem(), delta_vs=[0.1, 0.4], waits=[0.0, 1.0])
    rows = scan.rows()
    assert [row["outcome"] for row in rows] == ["reached"] * len(scan.arrivals())
    first, c = rows[0], scan.cheapest()
    assert first["delta_v_ms"] == pytest.approx(0.1 * EARTH_MOON.VU_kms * 1e3, rel=1e-12)
    assert first["flight_days"] == pytest.approx(float(units.time_to_days(c.flight_time)))
    assert first["burn_start_days"] == 0.0 and first["direction"] == (1.0,)
    assert first["burn_hours"] == pytest.approx(24.0 * float(units.time_to_days(c.burn_time)))
    assert len(scan.rows(scan.candidates)) == len(scan.candidates)
    text = str(scan).splitlines()
    assert text[0] == f"{len(scan.arrivals())} of {len(scan.candidates)} candidates reach the goal"
    assert text[1].split() == ["delta-v", "[m/s]", "burn", "starts", "[d]", "arrives", "[d]"]
    assert len(text) == 2 + len(scan.frontier())


# --- Where and how hard it burns ---------------------------------------------------


def test_burning_where_the_motion_is_fastest_is_what_works() -> None:
    # A unit spring circling at amplitude 1 must reach amplitude 1.2. A push adds
    # energy at the rate force times speed, so it works as the mass passes through
    # the middle (a quarter turn after the start) and not at the ends of its swing.
    goal = Constraint("amplitude", lambda x: x[0] * x[0] + x[1] * x[1], lower=1.2**2)
    problem = Problem(
        model=Oscillator(),
        x0=[1.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(0.1, 7.0),
        terminal=[goal],
    )
    waits = [0.3, math.pi / 2 - 0.125, math.pi, 3 * math.pi / 2 - 0.125]
    scan = scan_burns(problem, delta_vs=[0.1, 0.25], waits=waits)
    reached = {(round(c.wait, 3), c.delta_v) for c in scan.arrivals()}
    # Only the larger burn, and only around the two passes through the middle.
    assert reached == {(round(waits[1], 3), 0.25), (round(waits[3], 3), 0.25)}
    # A burn of 0.1 cannot do it anywhere: it adds at most 0.1 x 1.1 of energy.
    assert not any(c.reached for c in scan.candidates if c.delta_v == 0.1)
    # At the turning point the mass is at rest, so there is no velocity to burn along.
    at_rest = scan_burns(problem, delta_vs=[0.25], waits=[0.0])
    assert at_rest.candidates == ()
    # Explicit directions work there, and still do not reach the goal.
    pushed = scan_burns(problem, delta_vs=[0.25], waits=[0.0], directions=[[1.0], [-1.0]])
    assert len(pushed.candidates) == 2 and not pushed.arrivals()


def test_thrust_is_the_most_the_limits_allow_in_each_direction() -> None:
    goal = Constraint("reach", lambda x: x[0] + x[1], lower=1.0)
    settings: dict = {
        "model": PlanarIntegrator(),
        "x0": np.zeros(4),
        "cost": Cost.DELTA_V,
        "control_lower": [-1.0, -0.5],
        "control_upper": [1.0, 2.0],
        "tf_bounds": (0.5, 20.0),
        "terminal": [goal],
    }
    directions = [[1.0, 0.0], [1.0, 1.0], [0.0, -3.0]]
    boxed = scan_burns(Problem(**settings), [0.2], [0.0], directions=directions)
    # Along x the limit is 1. On the diagonal the x limit binds first: 1.41. Down y: 0.5.
    assert [c.thrust for c in boxed.candidates] == pytest.approx([1.0, math.sqrt(2.0), 0.5])
    np.testing.assert_allclose(boxed.candidates[1].direction, [math.sqrt(0.5)] * 2)
    np.testing.assert_allclose(boxed.candidates[1].control, [1.0, 1.0])
    # One engine limited to magnitude 0.8 gives 0.8 everywhere it is allowed.
    single = scan_burns(
        Problem(**settings, control_norm_max=0.8), [0.2], [0.0], directions=directions
    )
    assert [c.thrust for c in single.candidates] == pytest.approx([0.8, 0.8, 0.5])


def test_a_departure_window_moves_the_start_instead_of_coasting() -> None:
    # With a window the trajectory begins at the burn, so the flight is shorter by
    # the wait, and waits outside the window are refused.
    fixed = scan_burns(drift_problem(), [0.4], [1.0])
    free = scan_burns(drift_problem(departure_window=(-1.0, 2.0)), [0.4], [1.0, -1.0])
    by_wait = {c.wait: c for c in free.arrivals()}
    assert by_wait[1.0].flight_time == pytest.approx(fixed.cheapest().flight_time - 1.0, abs=1e-8)
    # Starting one time unit earlier, from x = -0.2, takes a little longer.
    assert by_wait[-1.0].flight_time > by_wait[1.0].flight_time
    with pytest.raises(ValueError, match="departure window"):
        scan_burns(drift_problem(departure_window=(-1.0, 2.0)), [0.4], [2.5])
    with pytest.raises(ValueError, match="negative"):
        scan_burns(drift_problem(), [0.4], [-0.5])


# --- Seeding the optimizer ---------------------------------------------------------


def test_guess_reproduces_the_candidate_and_seeds_a_solve() -> None:
    problem = drift_problem()
    scan = scan_burns(problem, delta_vs=[0.1, 0.4], waits=[0.0, 1.0])
    candidate = scan.cheapest(max_flight_time=2.5)
    guess = scan.guess(candidate)
    # The guess obeys the dynamics under its own piecewise-linear control...
    _, flown = propagate_control(problem.model, problem.x0, guess.t, guess.u)
    np.testing.assert_allclose(flown, guess.x, rtol=0, atol=1e-10)
    # ...ends at the goal, at the time the scan reported...
    assert guess.x[-1, 0] == pytest.approx(1.0, abs=1e-9)
    assert guess.t[-1] == pytest.approx(candidate.flight_time, abs=1e-8)
    # ...and delivers the candidate's delta-v within the thrust limit.
    assert np.abs(guess.u).max() == pytest.approx(1.0, rel=1e-12)
    assert np.trapezoid(np.abs(guess.u[:, 0]), guess.t) == pytest.approx(0.4, rel=1e-9)
    assert guess.mesh[0] == 0.0 and guess.mesh[-1] == 1.0 and np.all(np.diff(guess.mesh) > 0)

    # Started from it, the optimizer finds the cheapest way to arrive within 4: a
    # full-thrust burn of length d at the very start, then a coast. The burn covers
    # 0.2 d + d^2 / 2 and the coast (0.2 + d)(4 - d), which sum to 1 when
    # d^2 - 8 d + 0.4 = 0, so d = 4 - sqrt(15.6).
    d = 4.0 - math.sqrt(15.6)
    sol = solve(problem, guess, mesh=guess.mesh)
    assert sol.success, sol.status
    assert sol.delta_v == pytest.approx(d, abs=1e-4)
    # The scan's cheapest arrival is an upper bound on the optimum, as it must be.
    assert sol.delta_v <= scan.cheapest().delta_v


def test_guess_refuses_a_candidate_that_did_not_arrive() -> None:
    scan = scan_burns(drift_problem(), delta_vs=[0.02], waits=[0.0])
    late = scan.candidates[0]
    assert not late.reached
    with pytest.raises(ScanError, match="does not arrive"):
        scan.guess(late)
    with pytest.raises(ValueError, match="refine"):
        scan.guess(late, refine=0)


# --- Shrinking a burn that arrives ----------------------------------------------------


def test_refine_shrinks_a_burn_to_the_least_that_still_arrives() -> None:
    # The scan's grid stops at 0.1. The least burn that arrives by t = 4 from the
    # start is where the arrival time, known in closed form, equals 4.
    scan = scan_burns(drift_problem(), delta_vs=[0.1, 0.2, 0.4], waits=[0.0, 1.0])
    low, high = 0.01, 0.1
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (low, middle) if arrival_time(0.0, middle) <= 4.0 else (middle, high)
    least = high
    refined = scan.refine(scan.cheapest(), min_gain=0.005)
    assert refined.reached and refined.flight_time <= 4.0
    assert least <= refined.delta_v < least * 1.005
    assert refined.wait == 0.0
    assert refined.flight_time == pytest.approx(arrival_time(0.0, refined.delta_v), abs=1e-8)
    # A coarser search stops sooner and never does worse than its start.
    assert least < scan.refine(scan.cheapest(), min_gain=0.2).delta_v <= 0.1
    # What it returns is a candidate like any other: it seeds a guess.
    guess = scan.guess(refined)
    assert guess.t[-1] == pytest.approx(refined.flight_time, abs=1e-8)


def test_refine_moves_a_burn_to_where_it_works_best() -> None:
    # A unit spring circling at amplitude 1 must reach 1.2. An instant push at the
    # pass through the middle, where the speed is 1, needs 0.2. A burn that starts
    # half a time unit early needs more until it is moved toward the pass.
    goal = Constraint("amplitude", lambda x: x[0] * x[0] + x[1] * x[1], lower=1.2**2)
    problem = Problem(
        model=Oscillator(),
        x0=[1.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(0.1, 7.0),
        terminal=[goal],
    )
    early = math.pi / 2 - 0.5
    scan = scan_burns(problem, delta_vs=[0.25], waits=[early])
    stuck = scan.refine(scan.cheapest(), min_gain=0.005, time_step=1e-9)
    refined = scan.refine(scan.cheapest(), min_gain=0.005)
    assert 0.2 < refined.delta_v < 0.205 < stuck.delta_v
    middle = refined.wait + 0.5 * refined.burn_time
    assert early < refined.wait and abs(middle - math.pi / 2) < 0.2


def test_refine_turns_a_burn_toward_the_goal() -> None:
    # From rest in the plane, reach x = 1 within 10 time units. A burn on the
    # diagonal wastes its y half; turned along x, a burn of length d covers
    # d (10 - d / 2), which is 1 when d = 10 - sqrt(98).
    reach = Constraint("reach", lambda x: x[0], lower=1.0)
    problem = Problem(
        model=PlanarIntegrator(),
        x0=np.zeros(4),
        cost=Cost.DELTA_V,
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        control_norm_max=1.0,
        tf_bounds=(0.5, 10.0),
        terminal=[reach],
    )
    scan = scan_burns(problem, [0.3], [0.0], directions=[[1.0, 1.0]])
    refined = scan.refine(scan.cheapest(), min_gain=0.005)
    least = 10.0 - math.sqrt(98.0)
    assert least < refined.delta_v < least * 1.01
    assert refined.direction[0] > 0.999
    assert np.linalg.norm(refined.direction) == pytest.approx(1.0, abs=1e-14)
    assert refined.thrust == pytest.approx(1.0, abs=1e-14)


def test_the_trade_of_an_unstable_start_falls_at_the_rate_it_grows() -> None:
    # A mass balanced on a hilltop: a push of dv puts it at dv sinh(t), so the
    # least push that carries it to x = 1 by time T is 1 / sinh(T). Each time unit
    # of patience cuts the burn by e. No burn is the smallest: the answer is a curve.
    away = Constraint("away", lambda x: x[0], lower=1.0)
    problem = Problem(
        model=Saddle(),
        x0=[0.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(0.5, 8.0),
        terminal=[away],
    )
    scan = scan_burns(problem, [0.5], [0.0], directions=[[1.0]])
    limits = [4.0, 5.0, 6.0, 7.0, 8.0, 0.1]
    trade = scan.trade(limits, min_gain=0.005)
    # The burn of 0.5 takes 1.6 time units, so the limit of 0.1 has no entry.
    assert len(trade) == 5
    for limit, best in zip(limits, trade, strict=False):
        assert best.reached and best.flight_time <= limit
        # The burn lasts dv, so it acts like a push at its middle.
        least = 1.0 / math.sinh(limit - 0.5 * best.burn_time)
        assert least * 0.999 < best.delta_v < least * 1.01
    sizes = [best.delta_v for best in trade]
    np.testing.assert_allclose(np.divide(sizes[:-1], sizes[1:]), math.e, rtol=0.02)
    # The table reads from the shortest flight to the longest, the burn falling.
    rows = scan.rows(trade)
    assert [row["delta_v_ms"] for row in rows] == pytest.approx(
        [1e3 * float(units.velocity_to_kms(dv)) for dv in sizes], rel=1e-12
    )
    assert np.all(np.diff([row["flight_days"] for row in rows]) > 0.0)


def test_a_longer_limit_never_gets_a_larger_burn() -> None:
    scan = scan_burns(drift_problem(), delta_vs=[0.4], waits=[0.0, 1.0])
    limits = [4.0, 2.0, 3.0, 0.2]
    trade = scan.trade(limits, min_gain=0.005)
    # In the order asked for, less the limit nothing meets.
    assert len(trade) == 3
    assert all(best.flight_time <= limit for limit, best in zip(limits, trade, strict=False))
    assert trade[1].delta_v > trade[2].delta_v > trade[0].delta_v
    # The scan offers only 0.4. Each limit is refined from that and from the answer
    # to the limit before, and all three end at their own least burn.
    for limit, best in zip(limits, trade, strict=False):
        assert best.flight_time == pytest.approx(arrival_time(0.0, best.delta_v), abs=1e-8)
        assert best.flight_time > limit - 0.05


def test_refine_refuses_what_it_cannot_start_from() -> None:
    scan = scan_burns(drift_problem(), delta_vs=[0.02, 0.4], waits=[0.0])
    late, arrives = scan.candidates[0], scan.cheapest()
    assert not late.reached
    with pytest.raises(ScanError, match="does not arrive"):
        scan.refine(late)
    # It arrives within 4, but not within 1.
    with pytest.raises(ScanError, match="does not arrive"):
        scan.refine(arrives, max_flight_time=1.0)
    for bad in ({"shrink": 1.0}, {"shrink": 0.0}, {"min_gain": 0.0}, {"min_gain": 1.0}):
        with pytest.raises(ValueError, match="between 0 and 1"):
            scan.refine(arrives, **bad)
    # One trial is the candidate itself, flown again.
    same = scan.refine(arrives, max_trials=1)
    assert same.delta_v == arrives.delta_v and same.wait == arrives.wait


def test_inputs_are_validated() -> None:
    p = drift_problem()
    with pytest.raises(ValueError, match="terminal constraint"):
        scan_burns(drift_problem(terminal=[]), [0.1], [0.0])
    with pytest.raises(ValueError, match="fixed final state"):
        scan_burns(drift_problem(xf=[1.0, 0.0]), [0.1], [0.0])
    for bad in ([], [0.0], [-0.1]):
        with pytest.raises(ValueError, match="delta_vs"):
            scan_burns(p, bad, [0.0])
    with pytest.raises(ValueError, match="max_flight_time"):
        scan_burns(p, [0.1], [0.0], max_flight_time=0.0)
    with pytest.raises(ValueError, match="directions"):
        scan_burns(p, [0.1], [0.0], directions=[[1.0, 0.0]])
    with pytest.raises(ValueError, match="directions"):
        scan_burns(p, [0.1], [0.0], directions=[[0.0]])
    with pytest.raises(ValueError, match="directions"):
        scan_burns(p, [0.1], [0.0], directions="prograde")  # type: ignore[arg-type]


# --- On the real model --------------------------------------------------------------


def test_small_burns_leave_the_halo_when_given_time_and_no_keepout_sphere() -> None:
    # The halo is slightly unstable and its Jacobi constant already leaves the L2
    # corridor open, so a nudge of a few m/s is enough to drift out, provided the
    # spacecraft may keep passing close to the Moon for a few more revolutions.
    # With the 62,112 km keepout sphere those same burns all end at the sphere.
    ms = float(units.velocity_to_nd(1e-3))
    day = float(units.days_to_nd(1.0))
    waits = np.array([2.01, 2.81, 3.22, 3.62]) * day
    open_problem = escape_problem(keepout_km=None, max_days=80.0)
    scan = scan_burns(open_problem, delta_vs=np.array([5.0, 10.0]) * ms, waits=waits)
    arrivals = scan.rows()
    assert arrivals, str(scan)
    assert min(row["delta_v_ms"] for row in arrivals) == pytest.approx(5.0)
    assert all(40.0 < row["flight_days"] <= 80.0 for row in arrivals)
    # Flown tightly, the cheapest still arrives, never touching the Moon or Earth.
    guess = scan.guess(scan.cheapest())
    assert all(np.all(c.margin(guess.x) > 0.0) for c in open_problem.path)
    assert open_problem.terminal[0].margin(guess.x[-1]) == pytest.approx(0.0, abs=1.0)  # km
    # Its cost is hundreds of times below the reference's no-keepout answer of 0.2426.
    cost = float(np.trapezoid(np.abs(guess.u).sum(axis=1), guess.t))
    assert cost < 0.2426 / 40.0

    walled = scan_burns(escape_problem(max_days=80.0), np.array([5.0, 10.0]) * ms, waits[:1])
    assert not walled.arrivals()
    assert {c.outcome for c in walled.candidates} == {"Lunar keepout"}


def test_scan_seeds_the_standard_escape_solve() -> None:
    # Scan a few burn directions from apolune, seed the optimizer with the
    # cheapest arrival, and get the benchmark answer.
    ms = float(units.velocity_to_nd(1e-3))
    problem = escape_problem(max_days=60.0)
    scan = scan_burns(
        problem,
        delta_vs=np.array([250.0, 275.0, 300.0]) * ms,
        waits=[0.0],
        directions=[[1, 0, -1], [1, 0, 0], [0, 0, -1]],
    )
    seed = scan.cheapest()
    np.testing.assert_allclose(seed.direction, [math.sqrt(0.5), 0.0, -math.sqrt(0.5)])
    sol = solve(problem, scan.guess(seed))
    assert sol.success, sol.status
    assert feasibility_report(sol).passed
    assert sol.cost == pytest.approx(0.3311, rel=0.01)
    # The optimum can only improve on the unoptimized seed.
    assert sol.control_l1 <= np.abs(seed.control).sum() * seed.delta_v / seed.thrust


def test_the_low_energy_route_is_stated_in_kilograms_and_needs_no_keepout_sphere() -> None:
    # Test both ends: the vehicle's mass on a very-low-delta-v flight, not only on
    # a direct exit. One 1 N engine on 1,000 kg at 3,000 m/s gives a nudge of
    # 0.5 m/s and then coasts for months on the halo's own instability. That
    # spends a sixth of a kilogram, where a direct exit spends tens.
    ms = float(units.velocity_to_nd(1e-3))
    period = load_orbit("halo_l2_southern").period
    waits = np.linspace(0.0, period, 16, endpoint=False)
    vehicle = {"single_thruster": True, "exhaust_velocity_ms": 3000.0, "max_days": 150.0}
    nudges = scan_burns(escape_problem(keepout_km=None, **vehicle), [0.5 * ms], waits)
    best = nudges.cheapest()
    flown = nudges.guess(best)
    kilograms = 1000.0 * (1.0 - flown.x[-1, -1])
    assert kilograms == pytest.approx(1000.0 * 0.5 / 3000.0, rel=1e-3)
    assert 60.0 < units.time_to_days(flown.t[-1] - flown.t[0]) < 150.0
    # The scan's 0.5 m/s is only its grid. Allowed the same 150 days, a smaller
    # burn at a slightly different moment still leaves, for less propellant.
    smaller = nudges.refine(best, max_trials=8)
    assert smaller.reached and units.time_to_days(smaller.flight_time) <= 150.0
    assert smaller.delta_v <= 0.75 * best.delta_v
    spent = 1000.0 * (1.0 - nudges.guess(smaller).x[-1, -1])
    assert spent == pytest.approx(kilograms * smaller.delta_v / best.delta_v, rel=1e-3)
    # With the keepout sphere the route is shut: the halo passes inside the
    # sphere on every revolution, so no small nudge can wait for the instability.
    held = scan_burns(escape_problem(**vehicle), [0.5 * ms, 5.0 * ms], waits)
    assert not held.arrivals()
    assert {c.outcome for c in held.candidates} == {"Lunar keepout"}


def test_waiting_longer_buys_a_smaller_burn_at_the_rate_the_halo_is_unstable() -> None:
    # The halo multiplies a small deviation by 1.83 each revolution, so every 24
    # days of patience should cut the burn that starts a departure about tenfold.
    orbit = load_orbit("halo_l2_southern")
    problem = escape_problem(keepout_km=None, max_days=100.0)
    grown = np.abs(
        np.linalg.eigvals(monodromy(problem.model.model, problem.x0, orbit.period))
    ).max()
    assert grown == pytest.approx(1.834, rel=1e-3)
    assert units.time_to_days(orbit.period) / math.log10(grown) == pytest.approx(24.4, abs=0.1)
    # A 5 m/s burn half a revolution in leaves in 56 days. Shrunk by one
    # revolution's growth at a time it leaves later by much the same path, so
    # allowed 100 days, a burn a tenth the size does.
    ms = float(units.velocity_to_nd(1e-3))
    scan = scan_burns(problem, [5.0 * ms], [0.5 * orbit.period])
    start = scan.cheapest()
    assert units.time_to_days(start.flight_time) < 60.0
    limit = float(units.days_to_nd(100.0))
    refined = scan.refine(start, max_flight_time=limit, shrink=1.0 / grown, max_trials=12)
    assert refined.reached and refined.flight_time <= limit
    assert refined.delta_v < 0.2 * start.delta_v
    # The time each tenfold cut costs is the instability's, give or take: the
    # flight is not only the slow departure from the halo.
    waited = units.time_to_days(refined.flight_time - start.flight_time)
    assert 15.0 < waited / math.log10(start.delta_v / refined.delta_v) < 45.0
    # The smaller burn is a trajectory like any other: flown again, it arrives.
    flown = scan.guess(refined)
    assert flown.t[-1] - flown.t[0] == pytest.approx(refined.flight_time, abs=1e-6)


# --- Progress and time limits ------------------------------------------------------


def test_scan_reports_progress_after_every_candidate() -> None:
    seen: list[ProgressUpdate] = []
    scan = scan_burns(
        drift_problem(), delta_vs=[0.05, 0.1, 0.4], waits=[0.0, 1.0], progress=seen.append
    )
    assert scan.complete
    assert [update.done for update in seen] == list(range(1, 13))
    assert all(update.total == 12 for update in seen)
    assert seen[-1].fraction == 1.0
    # The message says how each one ended, as the candidate itself does.
    for update, candidate in zip(seen, scan.candidates, strict=True):
        assert update.message == f"burn {update.done} of 12: {candidate.outcome}"
    assert all(a.elapsed_s <= b.elapsed_s for a, b in itertools.pairwise(seen))


def test_scan_stops_at_its_time_limit_and_says_so() -> None:
    # A limit that has run out before the first candidate: nothing is flown.
    cut = scan_burns(
        drift_problem(), delta_vs=[0.05, 0.1, 0.4], waits=[0.0, 1.0], max_seconds=1e-9
    )
    assert not cut.complete
    assert cut.candidates == ()
    # Stopped part of the way through by a clock that the callback runs down.
    seen: list[ProgressUpdate] = []

    def slow(update: ProgressUpdate) -> None:
        seen.append(update)
        time.sleep(0.02)

    part = scan_burns(
        drift_problem(),
        delta_vs=[0.05, 0.1, 0.4],
        waits=[0.0, 1.0],
        max_seconds=0.05,
        progress=slow,
    )
    assert not part.complete
    assert 0 < len(part.candidates) < 12
    assert len(seen) == len(part.candidates)
    # What it did fly is as good as in a full scan.
    full = scan_burns(drift_problem(), delta_vs=[0.05, 0.1, 0.4], waits=[0.0, 1.0])
    for flown, same in zip(part.candidates, full.candidates, strict=False):
        assert flown.outcome == same.outcome and flown.flight_time == same.flight_time
    with pytest.raises(ValueError, match="max_seconds must be positive"):
        scan_burns(drift_problem(), delta_vs=[0.1], waits=[0.0], max_seconds=0.0)
