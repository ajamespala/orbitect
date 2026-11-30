"""Indirect shooting: exact switch times, agreement with the direct methods, and its limits."""

import dataclasses
import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ThrustWithMass
from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    IndirectError,
    Problem,
    Solution,
    solve,
    solve_indirect,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_control
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

from toy_models import DoubleIntegrator, FreeParticle, rest_to_rest_guess

# Least fuel, rest to rest over distance 1 in time 3 with |u| <= 1: burn until tb,
# coast, brake from 3 - tb, with tb = (3 - sqrt(5)) / 2 and cost 2 tb. The velocity
# costate is linear, -1 at the first switch and +1 at the second.
TB = (3.0 - math.sqrt(5.0)) / 2.0
RATE = 2.0 / math.sqrt(5.0)


def rest_to_rest(cost: Cost, **overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "xf": [1.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": (3.0, 3.0),
    }
    return Problem(**(settings | overrides))


def checked(solution: Solution) -> PontryaginReport:
    assert solution.success, solution.status
    assert solution.status == "Indirect_Converged"
    flown = feasibility_report(solution)
    assert flown.passed, str(flown)
    report = pontryagin_report(solution)
    assert report.passed, str(report)
    return report


@pytest.fixture(scope="module")
def direct() -> Solution:
    return solve(rest_to_rest(Cost.L1_CONTROL), Guess(*rest_to_rest_guess(3.0)))


@pytest.fixture(scope="module")
def smooth() -> Solution:
    return solve(rest_to_rest(Cost.CONTROL_ENERGY), Guess(*rest_to_rest_guess(3.0)))


# --- Exact answers ----------------------------------------------------------------


def test_polishing_a_direct_solution_gives_the_exact_bang_off_bang(direct: Solution) -> None:
    # The direct solution resolves each switch to within a narrow mesh interval.
    # Shooting from its costates puts the switches where the costate says.
    polished = solve_indirect(direct.problem, direct)
    report = checked(polished)
    assert polished.cost == pytest.approx(2.0 * TB, abs=1e-12)
    assert abs(direct.cost - 2.0 * TB) > 1e-8
    # A mesh point sits on each switch, and the control jumps there.
    assert polished.knots is not None and not polished.closed
    gaps = np.abs(polished.knot_times[:, None] - np.array([TB, 3.0 - TB])).min(axis=0)
    assert gaps.max() < 1e-10
    np.testing.assert_allclose(polished.control([TB - 1e-6, TB + 1e-6])[:, 0], [1.0, 0.0])
    np.testing.assert_allclose(polished.control([3 - TB - 1e-6, 3 - TB + 1e-6])[:, 0], [0.0, -1.0])
    assert set(np.unique(np.round(polished.u, 12))) == {-1.0, 0.0, 1.0}
    # The costates are the closed-form ones.
    assert polished.duals is not None
    exact = np.column_stack([np.full(polished.t.size, -RATE), -1.0 + RATE * (polished.t - TB)])
    np.testing.assert_allclose(report.costate, exact, atol=1e-10)
    # Every row of the report is at rounding level: nothing is resolved on a mesh.
    assert max(check.value for check in report.checks) < 1e-10
    # The price of thrust is exact too: the cost a (3 - s), s = sqrt(9 - 4 / a),
    # falls by 2 / s - (3 - s) per unit of thrust at a = 1.
    s = math.sqrt(5.0)
    price = (2.0 / s - (3.0 - s)) * EARTH_MOON.VU_kms * 1e3 / (EARTH_MOON.AU_kms2 * 1e6)
    assert report.price("Thrust limit").value == pytest.approx(price, rel=1e-8)


def test_homotopy_from_a_thrust_energy_seed_reaches_the_same_answer(smooth: Solution) -> None:
    # The seed solves the smooth thrust-energy problem. The smoothing is then
    # tightened from thrust energy to the fuel cost, each stage starting from the
    # one before.
    fuel = rest_to_rest(Cost.L1_CONTROL)
    found = solve_indirect(fuel, smooth)
    checked(found)
    assert found.cost == pytest.approx(2.0 * TB, abs=1e-10)
    gaps = np.abs(found.knot_times[:, None] - np.array([TB, 3.0 - TB])).min(axis=0)
    assert gaps.max() < 1e-9


def test_stopping_the_homotopy_early_leaves_a_smooth_thrust(smooth: Solution) -> None:
    # At smoothing 0.2 thrust ramps while the switching function runs from 0.8 to
    # 1.2, so it is neither bang-bang nor as cheap as the fuel optimum.
    partway = solve_indirect(rest_to_rest(Cost.L1_CONTROL), smooth, smoothing=(1.0, 0.5, 0.2))
    assert partway.success, partway.status
    levels = np.abs(partway.u[:, 0])
    assert np.any((levels > 0.05) & (levels < 0.95))
    assert partway.cost > 2.0 * TB + 1e-4
    assert feasibility_report(partway).passed


def test_thrust_energy_needs_no_smoothing(smooth: Solution) -> None:
    # u = clip(-q): a ramp between the limits. The direct answer is already
    # close; shooting confirms it.
    polished = solve_indirect(smooth.problem, smooth)
    checked(polished)
    assert polished.cost == pytest.approx(smooth.cost, rel=1e-6)


# --- A vehicle that carries its mass ----------------------------------------------


def test_rocket_with_mass_matches_the_rocket_equation_exactly() -> None:
    # Gain 0.4 of speed in free space with least propellant: the mass falls to
    # exp(-0.4 / ve). The flight time is free and the end condition is on speed.
    exhaust = 2.0
    model = ThrustWithMass(FreeParticle(), exhaust)
    speed = Constraint("Speed", lambda x: x[1], lower=0.4)
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 1.0],
        cost=Cost.DELTA_V,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(0.5, 3.0),
        terminal=[speed],
    )
    t = np.linspace(0.0, 1.5, 16)
    push = np.full((16, 1), 0.3)
    seed = solve(
        problem, Guess(t, propagate_control(model, problem.x0, t, push)[1], push), mesh=20
    )
    polished = solve_indirect(problem, seed)
    checked(polished)
    assert polished.x[-1, 2] == pytest.approx(math.exp(-0.4 / exhaust), abs=1e-12)
    assert polished.cost == pytest.approx(exhaust * (1.0 - math.exp(-0.4 / exhaust)), abs=1e-10)
    # The direct seed is off by the propellant its solver's slack wastes.
    assert abs(seed.x[-1, 2] - math.exp(-0.4 / exhaust)) > 1e-10
    assert polished.paid is not None
    np.testing.assert_allclose(polished.paid, np.abs(polished.u[:, 0]), atol=1e-15)


# --- The CR3BP: agreement with the direct methods ----------------------------------


def halo_transfer(cost: Cost, **limits: object) -> tuple[Problem, Guess]:
    """A short thrusting leg off the L2 halo to a fixed state."""
    cr = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    tf = 0.4
    t = np.linspace(0.0, tf, 25)
    coast = propagate(cr, halo.x0, (0.0, tf), t_eval=t)
    target = coast.x[-1] + np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.01])
    problem = Problem(
        model=AccelerationControl(cr),
        x0=halo.x0,
        xf=target,
        cost=cost,
        tf_bounds=(tf, tf),
        **limits,
    )
    return problem, Guess(t, coast.x, np.zeros((t.size, 3)))


def test_per_axis_fuel_transfer_agrees_with_direct_collocation() -> None:
    # A thruster on each axis limited to 0.6. The thrust-energy seed is smooth;
    # the homotopy turns it into bang-off-bang thrust on each axis.
    limits = {"control_lower": -0.6 * np.ones(3), "control_upper": 0.6 * np.ones(3)}
    fuel, guess = halo_transfer(Cost.L1_CONTROL, **limits)
    seed = solve(fuel.with_cost(Cost.CONTROL_ENERGY), guess)
    found = solve_indirect(fuel, seed)
    checked(found)
    # Every thruster is either off or full.
    assert set(np.unique(np.round(np.abs(found.u) / 0.6, 9))) == {0.0, 1.0}
    direct = solve(fuel, seed.as_guess())
    assert direct.success, direct.status
    # The direct answer ramps across each switch, which costs it a little.
    assert found.cost == pytest.approx(direct.cost, rel=1e-5)
    assert found.cost < direct.cost
    assert found.duals is not None and direct.duals is not None
    np.testing.assert_allclose(
        found.duals.costate_before[0], direct.duals.costate_before[0], rtol=2e-3
    )
    # Polishing the direct answer lands on the same trajectory at once.
    polished = solve_indirect(fuel, direct)
    checked(polished)
    assert polished.cost == pytest.approx(found.cost, abs=1e-9)
    assert polished.iterations < found.iterations


def test_one_engine_fuel_transfer_agrees_with_direct_collocation() -> None:
    # One engine limited to 0.8 in magnitude, minimizing delta-v: full thrust or
    # none, turning as the primer vector turns.
    limits = {
        "control_lower": -0.8 * np.ones(3),
        "control_upper": 0.8 * np.ones(3),
        "control_norm_max": 0.8,
    }
    fuel, guess = halo_transfer(Cost.DELTA_V, **limits)
    seed = solve(fuel.with_cost(Cost.CONTROL_ENERGY), guess)
    found = solve_indirect(fuel, seed)
    report = checked(found)
    size = np.linalg.norm(found.u, axis=1)
    assert set(np.unique(np.round(size / 0.8, 9))) == {0.0, 1.0}
    burning = size > 0.4
    primer = -report.switching[burning]
    np.testing.assert_allclose(
        np.sum(primer * found.u[burning], axis=1),
        np.linalg.norm(primer, axis=1) * size[burning],
        rtol=1e-9,
    )
    direct = solve(fuel, seed.as_guess())
    assert direct.success, direct.status
    assert found.cost == pytest.approx(direct.cost, rel=1e-4)
    assert found.delta_v == pytest.approx(found.cost, rel=1e-8)


# --- What it does not cover --------------------------------------------------------


def test_problems_and_seeds_outside_its_scope_are_refused(
    direct: Solution, smooth: Solution
) -> None:
    fuel = direct.problem
    with pytest.raises(IndirectError, match="no multipliers"):
        solve_indirect(fuel, dataclasses.replace(direct, duals=None))
    with pytest.raises(IndirectError, match="same problem"):
        solve_indirect(fuel.with_cost(Cost.CONTROL_ENERGY), direct)
    with pytest.raises(IndirectError, match="fixed start"):
        solve_indirect(fuel.replace(departure_window=(-0.1, 0.1)), direct)
    with pytest.raises(IndirectError, match="between 0 and 1"):
        solve_indirect(fuel, smooth, smoothing=(1.5, 0.0))
    # Minimum time is not among the costs it covers.
    quick = rest_to_rest(Cost.TIME, tf_bounds=(0.5, 10.0))
    fastest = solve(quick, Guess(*rest_to_rest_guess(3.0)), mesh=40)
    with pytest.raises(IndirectError, match="covers"):
        solve_indirect(quick, fastest)
    # Nor is a seed that rides a limit on its state. The thrust-energy optimum
    # peaks at speed 0.5 midway; capped at 0.45 it cruises on the cap.
    limit = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.45)
    capped = rest_to_rest(Cost.CONTROL_ENERGY, path=[limit])
    riding = solve(capped, Guess(*rest_to_rest_guess(3.0)))
    assert riding.success and riding.x[:, 1].max() == pytest.approx(0.45, abs=1e-6)
    with pytest.raises(IndirectError, match="reaches the path constraint"):
        solve_indirect(capped, riding)


def test_a_seed_too_far_away_is_reported_not_returned_as_good(direct: Solution) -> None:
    # Costates of the wrong sign send the first shot the wrong way. The solver
    # says so; it does not hand back a trajectory that misses its target as good.
    assert direct.duals is not None
    wrong = dataclasses.replace(direct.duals, costate_before=-40.0 * direct.duals.costate_before)
    lost = solve_indirect(direct.problem, dataclasses.replace(direct, duals=wrong))
    if lost.success:
        # Newton recovered after all: then it must be the right answer.
        assert lost.cost == pytest.approx(2.0 * TB, abs=1e-9)
    else:
        assert lost.status.startswith("Indirect_Stalled")
        assert not feasibility_report(lost).passed or abs(lost.x[-1, 0] - 1.0) > 1e-6
