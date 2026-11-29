"""A free point of departure along the unpowered path through the start."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, coast_guess, solve
from orbitect.optimize.collocation import _departure_table, solve_on_mesh
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_control
from orbitect.verify.feasibility import feasibility_report

from toy_models import DoubleIntegrator, Oscillator

# Reach an oscillation of amplitude 1.2 from the unit circle, in a flight of fixed
# length 0.25, with least fuel. The force adds energy at the rate u v, so it pays
# to push while the mass is moving fastest: as it passes through x = 0. The flight
# is short enough that the push fills most of it (the energy needed is 0.22 and
# full force for the whole flight gives about 0.26), which pins the best start.
BURN = 0.25
AMPLITUDE = Constraint("amplitude", lambda x: x[0] * x[0] + x[1] * x[1], lower=1.2**2)


def spring_problem(**overrides: object) -> Problem:
    settings: dict = {
        "model": Oscillator(),
        "x0": [1.0, 0.0],
        "cost": Cost.L1_CONTROL,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (BURN, BURN),
        "terminal": [AMPLITUDE],
    }
    return Problem(**(settings | overrides))


def push_guess(problem: Problem, phase: float = 0.0) -> Guess:
    """Push against the spring's motion for the whole flight, from the given phase."""
    start = np.array([math.cos(phase), -math.sin(phase)])
    t = np.linspace(0.0, BURN, 11)
    u = np.full((11, 1), -0.5)
    return Guess(t, propagate_control(problem.model, start, t, u)[1], u, phase)


def test_start_state_follows_the_unpowered_path_both_ways() -> None:
    p = spring_problem()
    for phase in (0.0, 0.7, -1.3, 3.0):
        np.testing.assert_allclose(
            p.start_state(phase), [math.cos(phase), -math.sin(phase)], rtol=0, atol=1e-12
        )
    # A coasting double integrator moves in a straight line: (x, v) = (2 t, 2).
    drift = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 2.0],
        cost=Cost.TIME,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(1.0, 2.0),
    )
    np.testing.assert_allclose(drift.start_state(-0.25), [-0.5, 2.0], rtol=0, atol=1e-13)


def test_departure_window_is_validated() -> None:
    assert spring_problem(departure_window=(-1, 2)).departure_window == (-1.0, 2.0)
    for bad in ((0.5, 1.0), (-1.0, -0.5), (0.0, 0.0), (1.0, -1.0)):
        with pytest.raises(ValueError, match="departure_window"):
            spring_problem(departure_window=bad)


def test_departure_spline_matches_the_propagator_on_the_halo() -> None:
    # Half an orbit either side of apolune, which takes the path down to perilune
    # where it changes fastest. The table follows the propagator's own step sizes,
    # so the spline stays within 1e-9 (0.4 m) of the propagated state throughout.
    halo = load_orbit("halo_l2_southern")
    cr = CR3BP(EARTH_MOON.mu)
    half = 0.5 * halo.period
    p = Problem(
        model=AccelerationControl(cr),
        x0=halo.x0,
        cost=Cost.L1_CONTROL,
        control_lower=-np.ones(3),
        control_upper=np.ones(3),
        tf_bounds=(1.0, 2.0),
        departure_window=(-half, half),
    )
    table = _departure_table(p)
    rng = np.random.default_rng(5)
    for phase in [*rng.uniform(-half, half, 25), -half, 0.0, half]:
        truth = propagate(cr, halo.x0, (0.0, float(phase))).x[-1] if phase else halo.x0
        np.testing.assert_allclose(np.array(table(phase)).ravel(), truth, rtol=0, atol=1e-9)


def test_free_departure_finds_the_best_phase() -> None:
    # Brute force first: solve the fixed-start problem from a sweep of phases
    # around the upward pass through x = 0 (phase pi / 2, where v = -1).
    phases = np.linspace(1.25, 1.65, 9)
    costs = []
    for phase in phases:
        fixed = spring_problem(x0=[math.cos(phase), -math.sin(phase)])
        sol = solve_on_mesh(fixed, push_guess(fixed, phase), mesh=40)
        assert sol.success, (phase, sol.status)
        costs.append(sol.cost)
    best = int(np.argmin(costs))
    assert 0 < best < len(phases) - 1  # the sweep brackets the minimum

    # Now let the solver choose, starting from the worst end of the sweep.
    free = spring_problem(departure_window=(-0.2, 2.5))
    sol = solve(free, push_guess(free, 1.25), mesh=40)
    assert sol.success, sol.status
    assert sol.cost <= min(costs) + 1e-6
    assert max(costs) > sol.cost + 1e-3  # the choice of phase matters
    assert abs(sol.departure_phase - phases[best]) <= phases[1] - phases[0]
    # By symmetry the flight straddles the pass through x = 0: it starts half a
    # flight length before phase pi / 2.
    assert sol.departure_phase == pytest.approx(math.pi / 2 - BURN / 2, abs=0.03)
    # The first state lies on the unpowered path, at the phase the solver reports.
    np.testing.assert_allclose(sol.x[0], free.start_state(sol.departure_phase), atol=1e-9)
    assert sol.t[0] == pytest.approx(sol.departure_phase, abs=1e-12)
    assert sol.t[-1] - sol.t[0] == pytest.approx(BURN, abs=1e-9)
    assert feasibility_report(sol).passed


def test_fixed_start_is_unchanged_and_reports_zero_phase() -> None:
    p = spring_problem(x0=[math.cos(1.3), -math.sin(1.3)])
    sol = solve_on_mesh(p, push_guess(p, 1.3), mesh=40)
    assert sol.success and sol.departure_phase == 0.0
    np.testing.assert_array_equal(sol.x[0], p.x0)
    assert sol.as_guess().phase == 0.0


def test_path_constraints_apply_at_a_free_start() -> None:
    # Unconstrained, the best flight starts at x = cos(pi / 2 - 0.125) = 0.125.
    # Require x <= 0.05 along the whole flight, the start included: the departure
    # must then wait until the unpowered path has come down to 0.05, and it costs
    # more. Phases here are measured from (0, -1), a quarter turn on.
    limit = Constraint("stay left", lambda x: x[0], lower=-math.inf, upper=0.05)
    quarter = {"x0": [0.0, -1.0], "departure_window": (-0.5, 1.0)}
    open_problem = spring_problem(**quarter)
    walled = spring_problem(**quarter, path=[limit])
    guess = push_guess(open_problem, math.pi / 2)
    guess = Guess(guess.t, guess.x, guess.u, 0.0)
    free = solve(open_problem, guess, mesh=40)
    held = solve(walled, guess, mesh=40)
    assert free.success and held.success
    assert free.x[0, 0] == pytest.approx(math.cos(math.pi / 2 - BURN / 2), abs=0.03)
    assert held.x[0, 0] == pytest.approx(0.05, abs=1e-6)
    assert held.departure_phase > free.departure_phase
    assert held.cost > free.cost + 1e-4
    assert np.all(limit.margin(held.x) >= -1e-8)


def test_guess_and_coast_carry_the_departure_phase() -> None:
    free = spring_problem(departure_window=(-0.2, 2.5))
    sol = solve_on_mesh(free, push_guess(free, 1.2), mesh=20)
    assert sol.success
    assert sol.as_guess().phase == sol.departure_phase
    longer = coast_guess(sol, sol.tf + 1.0, points=4)
    assert longer.phase == sol.departure_phase
    np.testing.assert_array_equal(longer.x[0], sol.x[0])


def test_report_checks_the_start_against_the_true_path() -> None:
    free = spring_problem(departure_window=(-0.2, 2.5))
    sol = solve_on_mesh(free, push_guess(free, 1.2), mesh=20)
    assert sol.success
    good = feasibility_report(sol)
    assert good["Initial state error"].passed and good["Initial state error"].value < 1e-9
    # Claim a different phase than the first state belongs to: the flown path then
    # starts somewhere else on the circle and the mismatch shows.
    wrong = Solution(
        free, sol.t, sol.x, sol.u, sol.cost, True, "manual", 0, sol.departure_phase + 0.01
    )
    bad = feasibility_report(wrong)
    assert not bad["Initial state error"].passed
    assert bad["Initial state error"].value == pytest.approx(0.01, rel=0.05)
