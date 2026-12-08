"""Engines that only switch: relax the throttle, round it, then time the switches."""

import math

import numpy as np
import pytest

from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    Problem,
    SwitchedSolution,
    burn_coast_guess,
    solve,
    solve_switching,
    sum_up_rounding,
    switching_phases,
)
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.phased import phased_feasibility_report, phased_pontryagin_report
from orbitect.verify.pontryagin import _minimum_over_controls

from toy_models import GRAVITY, Falling, FallingWithThrust, FreePlane, PlanarIntegrator

THRUST, LENGTH, DURATION, BAND = 2.0, 1.0, 4.0, 0.05


# --- The rounding rule ---------------------------------------------------------------


def test_rounding_never_owes_more_than_one_cell() -> None:
    rng = np.random.default_rng(3)
    level = rng.uniform(0.0, 1.0, size=200)
    lengths = rng.uniform(0.5, 1.5, size=200)
    chosen = sum_up_rounding(np.column_stack([1.0 - level, level]), lengths)
    assert set(chosen) <= {0, 1}
    owed = np.cumsum((level - chosen) * lengths)
    # Sager's bound: the integral of the difference stays within the longest cell.
    assert np.abs(owed).max() <= lengths.max() * (1.0 + 1e-12)


def test_rounding_keeps_an_answer_that_already_switches() -> None:
    level = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    chosen = sum_up_rounding(np.column_stack([1.0 - level, level]), np.ones(6))
    np.testing.assert_array_equal(chosen, level.astype(int))


def test_rounding_between_three_modes_gives_each_its_share() -> None:
    rng = np.random.default_rng(8)
    shares = rng.dirichlet([1.0, 1.0, 1.0], size=300)
    chosen = sum_up_rounding(shares, np.ones(300))
    given = np.column_stack([np.cumsum(chosen == mode) for mode in range(3)])
    # With three modes no mode is ever off by more than two cells.
    assert np.abs(np.cumsum(shares, axis=0) - given).max() <= 2.0


def test_rounding_refuses_shares_that_are_not_shares() -> None:
    with pytest.raises(ValueError, match="add up to one"):
        sum_up_rounding([[0.2, 0.2]], [1.0])
    with pytest.raises(ValueError, match="positive"):
        sum_up_rounding([[0.5, 0.5]], [0.0])


# --- A lowest thrust magnitude -------------------------------------------------------


def _plane(mass: bool, cost: Cost = Cost.DELTA_V, **changes: object) -> tuple[Problem, Guess]:
    """Rest to rest across a plane with nothing else acting, on one engine."""
    model = ThrustWithMass(FreePlane(), 3.0, "single") if mass else PlanarIntegrator()
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 0.0, 0.0, *([1.0] if mass else [])],
        cost=cost,
        control_lower=[-THRUST, -THRUST],
        control_upper=[THRUST, THRUST],
        control_norm_max=THRUST,
        tf_bounds=(2.0, 2.0),
        xf=[LENGTH, 0.5, 0.0, 0.0, *([np.nan] if mass else [])],
    ).replace(**changes)
    t = np.linspace(0.0, 2.0, 21)
    x = np.column_stack(
        [
            LENGTH * t / 2.0,
            0.25 * t,
            np.full(t.size, 0.5),
            np.full(t.size, 0.25),
            *([np.ones(t.size)] if mass else []),
        ]
    )
    u = np.column_stack([np.where(t < 0.5, 1.0, np.where(t > 1.5, -1.0, 0.0)), np.zeros(t.size)])
    return problem, Guess(t, x, u)


def test_a_lowest_magnitude_needs_a_highest_and_one_engine() -> None:
    problem, _ = _plane(False)
    _, guess = _plane(True)
    with pytest.raises(ValueError, match="control_norm_max at least as large"):
        problem.replace(control_norm_min=3.0)
    with pytest.raises(ValueError, match="control_norm_max at least as large"):
        problem.replace(control_norm_max=None, control_norm_min=1.0)
    per_axis = Problem(
        model=ThrustWithMass(FreePlane(), 3.0, "per_axis"),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-THRUST, -THRUST],
        control_upper=[THRUST, THRUST],
        control_norm_max=THRUST,
        control_norm_min=1.0,
        tf_bounds=(2.0, 2.0),
    )
    with pytest.raises(ValueError, match="one engine that can point anywhere"):
        solve(per_axis, guess, 10)


@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_an_engine_that_cannot_stop_keeps_its_lowest_thrust(mass: bool) -> None:
    free, guess = _plane(mass)
    held = free.replace(control_norm_min=0.4 * THRUST)
    plain, floored = solve(free, guess, 20), solve(held, guess, 20)
    assert plain.success and floored.success, (plain.status, floored.status)
    sizes = np.linalg.norm(floored.u, axis=1)
    assert sizes.min() == pytest.approx(0.4 * THRUST, rel=1e-6)
    assert np.linalg.norm(plain.u, axis=1).min() < 1e-6
    # Thrust that cannot be turned off must be spent, and then undone.
    assert floored.cost > 1.2 * plain.cost
    report = feasibility_report(floored)
    assert report.passed, str(report)
    assert report["Thrust magnitude: smallest margin above its lowest"].passed


def test_hamiltonian_minimum_with_a_lowest_magnitude_matches_a_search() -> None:
    problem, _ = _plane(False, control_norm_min=0.5 * THRUST)
    rng = np.random.default_rng(11)
    q = rng.normal(scale=1.5, size=(30, 2))
    angle = np.linspace(0.0, 2.0 * np.pi, 721)
    radius = np.linspace(0.5 * THRUST, THRUST, 201)
    ring = np.array(
        [[r * np.cos(a), r * np.sin(a)] for r in radius for a in angle], dtype=np.float64
    )
    minimum = _minimum_over_controls(problem, q, np.zeros(30))
    for row, value in zip(q, minimum, strict=True):
        searched = float((np.linalg.norm(ring, axis=1) + ring @ row).min())
        assert value <= searched + 1e-9
        assert value == pytest.approx(searched, abs=1e-3)


# --- An answer that already switches -------------------------------------------------


@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_a_fuel_optimum_already_switches_and_keeps_its_cost(mass: bool) -> None:
    problem, guess = _plane(mass)
    answer = solve_switching(problem, guess, 20, cells=20)
    assert answer.success
    assert isinstance(answer, SwitchedSolution)
    # A burn, a coast and a burn: rounding changes nothing and the freed
    # switching times land where the relaxed answer had them.
    np.testing.assert_array_equal(answer.levels, [1.0, 0.0, 1.0])
    assert answer.gap == pytest.approx(0.0, abs=1e-4)
    assert answer.switched is not None
    for level, phase in zip(answer.levels, answer.switched.solutions, strict=True):
        np.testing.assert_allclose(np.linalg.norm(phase.u, axis=1), level * THRUST, atol=1e-9)
    flown = phased_feasibility_report(answer.switched)
    assert flown.passed, str(flown)
    optimal = phased_pontryagin_report(answer.switched)
    assert optimal.passed, str(optimal)
    summary = answer.summary()
    assert summary["converged"] and summary["switches"] == 2
    assert summary["levels"] == [1.0, 0.0, 1.0]
    assert summary["switching_gap"] == answer.gap
    assert answer.rows() == answer.switched.rows()


# --- An answer that throttles: hovering in a band -------------------------------------


def _hover(mass: bool) -> tuple[Problem, Guess]:
    """Cross a plane against gravity without leaving a thin band of height.

    Holding height takes thrust equal to the weight, half of what the engine
    gives: the relaxed answer throttles, and an engine that only switches must
    pulse.
    """
    model = ThrustWithMass(Falling(), 20.0, "single") if mass else FallingWithThrust()
    band = Constraint(
        "Height",
        lambda x: x[1],
        -BAND,
        BAND,
        lambda x: np.minimum(x[..., 1] + BAND, BAND - x[..., 1]),
    )
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 0.0, 0.0, *([1.0] if mass else [])],
        cost=Cost.DELTA_V,
        control_lower=[-THRUST, -THRUST],
        control_upper=[THRUST, THRUST],
        control_norm_max=THRUST,
        tf_bounds=(DURATION, DURATION),
        xf=[LENGTH, 0.0, 0.0, 0.0, *([np.nan] if mass else [])],
        path=(band,),
    )
    t = np.linspace(0.0, DURATION, 41)
    still = np.zeros(t.size)
    x = np.column_stack(
        [
            LENGTH * t / DURATION,
            still,
            np.full(t.size, LENGTH / DURATION),
            still,
            *([np.ones(t.size)] if mass else []),
        ]
    )
    return problem, Guess(t, x, np.column_stack([still, np.full(t.size, GRAVITY)]))


@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_an_on_or_off_engine_hovers_by_pulsing_at_nearly_the_relaxed_cost(mass: bool) -> None:
    problem, guess = _hover(mass)
    coarse = solve_switching(problem, guess, 40, cells=20)
    fine = solve_switching(problem, guess, 40, cells=40)
    assert coarse.success and fine.success
    # The relaxed engine throttles to carry the weight.
    throttle = np.linalg.norm(fine.relaxed.u, axis=1) / THRUST
    assert np.count_nonzero((throttle > 0.2) & (throttle < 0.8)) > 0.5 * throttle.size
    for answer in (coarse, fine):
        assert answer.switched is not None
        assert set(answer.levels) == {0.0, 1.0}
        for level, phase in zip(answer.levels, answer.switched.solutions, strict=True):
            np.testing.assert_allclose(np.linalg.norm(phase.u, axis=1), level * THRUST, atol=1e-9)
        flown = phased_feasibility_report(answer.switched)
        assert flown.passed, str(flown)
        optimal = phased_pontryagin_report(answer.switched)
        assert optimal.passed, str(optimal)
        # The relaxed answer is a lower bound, and switching costs little over it.
        assert answer.gap is not None and -1e-6 < answer.gap < 5e-4
    # A finer grid pulses more often and comes closer to the bound.
    assert fine.levels.size > 1.5 * coarse.levels.size
    assert fine.gap < 0.5 * coarse.gap  # type: ignore[operator]


def test_three_throttle_steps_use_the_middle_one_to_hover() -> None:
    problem, guess = _hover(False)
    relaxed = solve(problem, guess, 40)
    phases, guesses, levels = switching_phases(relaxed, (0.0, 0.5, 1.0), cells=20)
    assert len(phases.problems) == len(guesses) == levels.size
    # The weight is half the engine's thrust, so the half step carries most of it.
    assert set(levels) <= {0.0, 0.5, 1.0}
    assert 0.5 in levels
    held = phases.problems[int(np.flatnonzero(levels == 0.5)[0])]
    assert held.control_norm_min == held.control_norm_max == pytest.approx(0.5 * THRUST)
    coast = phases.problems[int(np.flatnonzero(levels == 0.0)[0])] if 0.0 in levels else None
    if coast is not None:
        np.testing.assert_array_equal(coast.control_upper, 0.0)


# --- Limits and refusals --------------------------------------------------------------


def test_what_cannot_be_rounded_is_refused() -> None:
    problem, guess = _plane(False)
    relaxed = solve(problem, guess, 20)
    with pytest.raises(ValueError, match="increasing fractions"):
        switching_phases(relaxed, (1.0, 0.0))
    with pytest.raises(ValueError, match="increasing fractions"):
        switching_phases(relaxed, (0.0, 1.5))
    energy, _ = _plane(False, cost=Cost.CONTROL_ENERGY)
    with pytest.raises(ValueError, match="thrust energy"):
        solve_switching(energy, guess, 20)
    unlimited, _ = _plane(False, control_norm_max=None)
    with pytest.raises(ValueError, match="limit on the thrust"):
        solve_switching(unlimited, guess, 20)


def test_a_time_limit_stops_between_the_two_solves() -> None:
    problem, guess = _hover(False)
    seen = []
    answer = solve_switching(problem, guess, 40, max_seconds=1e-3, progress=seen.append)
    assert not answer.success
    assert answer.switched is None and answer.gap is None
    assert answer.rows() == []
    assert "switched_cost" not in answer.summary()


# --- The reference escape on one engine that is on or off -----------------------------

ESCAPES = {
    "from apolune": {"a_max_ms2": math.sqrt(2.0) * 1e-3},
    "from a free start": {"free_departure": True},
    "from apolune, with mass": {"a_max_ms2": math.sqrt(2.0) * 1e-3, "exhaust_velocity_ms": 3000.0},
}


@pytest.mark.slow
@pytest.mark.parametrize("case", ESCAPES)
def test_the_escape_on_an_on_or_off_engine_costs_what_the_throttled_one_does(case: str) -> None:
    # A fuel optimum already switches, so the switched flight must come out
    # at the relaxed cost, with the thrust held at the engine's level in
    # every burning phase and both reports passing on the phases.
    reference = escape_problem()
    seed = solve(reference, burn_coast_guess(reference))
    problem = escape_problem(max_days=50.0, single_thruster=True, **ESCAPES[case])
    guess = burn_coast_guess(problem) if "mass" in case else seed.as_guess()
    answer = solve_switching(problem, guess)
    assert answer.success
    assert answer.switched is not None and answer.gap is not None
    # The relaxed answer ramps over a mesh interval at each switch, so the two
    # differ by what its mesh leaves: 2e-5 here, 2e-4 on another machine.
    assert abs(answer.gap) < 1e-3
    assert answer.levels[0] == 1.0 and set(answer.levels) == {0.0, 1.0}
    limit = problem.control_norm_max
    assert limit is not None
    for level, phase in zip(answer.levels, answer.switched.solutions, strict=True):
        np.testing.assert_allclose(np.linalg.norm(phase.u, axis=1), level * limit, atol=1e-12)
    flown = phased_feasibility_report(answer.switched)
    assert flown.passed, str(flown)
    optimal = phased_pontryagin_report(answer.switched)
    assert optimal.passed, str(optimal)
    # The cheaper way out is the free start; the direct one is from apolune.
    expected = {"from apolune": 229.0, "from a free start": 135.9}.get(case)
    if expected is not None:
        assert answer.switched.summary()["delta_v_ms"] == pytest.approx(expected, rel=0.01)
