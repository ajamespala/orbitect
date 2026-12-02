"""An electric engine at constant power: propellant is thrust energy."""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, PowerLimitedThrust
from orbitect.optimize import (
    Cost,
    Guess,
    IndirectError,
    Problem,
    Solution,
    solve,
    solve_indirect,
    solve_on_mesh,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import _minimum_over_controls, pontryagin_report

from toy_models import FreeParticle, FreePlane

# A point on a line in free space moves a distance L in time T, rest to rest.
# With m the mass as a fraction of its start, u the thrust per unit of initial
# mass and a = u / m the acceleration, the mass obeys d(1 / m)/dt = a^2 / (2 p).
# So the least propellant is the least integral of a^2, whatever the mass does:
# a = (6 L / T^2)(1 - 2 t / T), and 1 / m ends at 1 + 6 L^2 / (T^3 p).
POWER = 1.0
L, T = 1.0, 3.0
FINAL_MASS = 1.0 / (1.0 + 6.0 * L**2 / (T**3 * POWER))


def hop(limit: float = 5.0) -> tuple[Problem, Guess]:
    problem = Problem(
        model=PowerLimitedThrust(FreeParticle(), POWER),
        x0=[0.0, 0.0, 1.0],
        xf=[L, 0.0, np.nan],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-limit],
        control_upper=[limit],
        tf_bounds=(T, T),
    )
    t = np.linspace(0.0, T, 21)
    x = np.column_stack([L * t / T, np.full(21, L / T), np.ones(21)])
    return problem, Guess(t, x, np.zeros((21, 1)))


def checked(solution: Solution) -> None:
    assert solution.success, solution.status
    flown = feasibility_report(solution)
    assert flown.passed, str(flown)
    report = pontryagin_report(solution)
    assert report.passed, str(report)


@pytest.mark.parametrize("method", ["hermite_simpson", "radau", "birkhoff"])
def test_least_propellant_matches_the_closed_form(method: str) -> None:
    sol = solve(*hop(), mesh=10, method=method)
    checked(sol)
    assert sol.x[-1, 2] == pytest.approx(FINAL_MASS, abs=1e-8)
    # The energy cost over the specific power is the propellant spent.
    assert sol.cost / POWER == pytest.approx(1.0 - FINAL_MASS, abs=1e-8)
    assert sol.propellant_fraction == pytest.approx(1.0 - FINAL_MASS, abs=1e-8)
    # The acceleration is the one that minimizes thrust energy without a mass.
    acceleration = sol.u[:, 0] / sol.x[:, 2]
    # The control is known less finely than the state: a few parts in 1e5 here.
    np.testing.assert_allclose(acceleration, 6.0 * L / T**2 * (1.0 - 2.0 * sol.t / T), atol=2e-4)


def test_a_thrust_limit_costs_propellant_and_is_priced() -> None:
    free = solve(*hop())
    capped = solve(*hop(limit=0.5))
    checked(capped)
    assert np.abs(capped.u).max() == pytest.approx(0.5, abs=1e-6)
    assert capped.propellant_fraction > free.propellant_fraction + 1e-3
    report = pontryagin_report(capped)
    assert report.price("Thrust limit").active != "no"
    assert report.price("Thrust limit").value > 0.0
    assert pontryagin_report(free).price("Thrust limit").active == "no"


def test_the_trajectory_does_not_depend_on_the_mass() -> None:
    # The same decoupling in three-body motion: with no thrust limit in the way,
    # the engine at constant power flies the acceleration that minimizes thrust
    # energy for a vehicle with no mass in the model, and 1 / m grows by that
    # energy over the specific power.
    cr = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    tf = 0.4
    t = np.linspace(0.0, tf, 25)
    coast = propagate(cr, halo.x0, (0.0, tf), t_eval=t)
    target = coast.x[-1] + np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.01])
    wide = {"control_lower": -5.0 * np.ones(3), "control_upper": 5.0 * np.ones(3)}
    light = Problem(
        model=AccelerationControl(cr),
        x0=halo.x0,
        xf=target,
        cost=Cost.CONTROL_ENERGY,
        tf_bounds=(tf, tf),
        **wide,
    )
    smooth = solve(light, Guess(t, coast.x, np.zeros((25, 3))))
    assert smooth.success, smooth.status
    power = 0.8
    heavy = Problem(
        model=PowerLimitedThrust(cr, power),
        x0=[*halo.x0, 1.0],
        xf=[*target, np.nan],
        cost=Cost.CONTROL_ENERGY,
        tf_bounds=(tf, tf),
        **wide,
    )
    start = Guess(t, np.column_stack([coast.x, np.ones(25)]), np.zeros((25, 3)))
    electric = solve(heavy, start)
    checked(electric)
    assert 1.0 / electric.x[-1, 6] - 1.0 == pytest.approx(smooth.control_energy / power, rel=1e-6)
    times = np.linspace(0.0, tf, 41)
    mass = np.interp(times, electric.t, electric.x[:, 6])
    np.testing.assert_allclose(
        electric.control(times) / mass[:, None], smooth.control(times), atol=2e-4
    )
    # A heavier vehicle needs more thrust for the same path: the start mass has a price.
    assert pontryagin_report(electric).price("Start mass").value > 0.0


def test_costs_and_solvers_that_do_not_fit_are_refused() -> None:
    # Minimum time is left out too: across a thrust reversal the solver's
    # multipliers are not reliable when propellant flow is curved in the thrust.
    for cost in (Cost.DELTA_V, Cost.L1_CONTROL, Cost.TIME):
        problem, guess = hop()
        with pytest.raises(ValueError, match="constant power"):
            solve_on_mesh(problem.with_cost(cost), guess, mesh=6)
    with pytest.raises(IndirectError):
        solve_indirect(hop()[0], solve(*hop()))


@pytest.mark.parametrize("radius", [None, 0.9])
def test_hamiltonian_minimum_at_constant_power_matches_a_search(radius: float | None) -> None:
    # The control enters the Hamiltonian through q . u and through c |u|^2 / 2,
    # with c set by the mass costate. Compare the minimum with the best of a
    # dense grid of allowed controls, for pulls that bend it either way.
    problem = Problem(
        model=PowerLimitedThrust(FreePlane(), POWER),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-1.0, -0.6] if radius is None else [-1.0, -1.0],
        control_upper=[0.8, 1.0] if radius is None else [1.0, 1.0],
        control_norm_max=radius,
        tf_bounds=(1.0, 2.0),
    )
    rng = np.random.default_rng(5)
    q = rng.normal(scale=0.8, size=(16, 2))
    c = rng.uniform(-1.8, 1.5, size=16)
    axis = np.linspace(-1.0, 1.0, 401)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    allowed = np.all((grid >= problem.control_lower) & (grid <= problem.control_upper), axis=1)
    if radius is not None:
        allowed &= np.linalg.norm(grid, axis=1) <= radius
    grid = grid[allowed]
    energy = 0.5 * np.sum(grid * grid, axis=1)
    minimum = _minimum_over_controls(problem, q, c)
    for row, pull, value in zip(q, c, minimum, strict=True):
        searched = float((energy + grid @ row + pull * energy).min())
        slope = 4.0 + float(np.abs(row).sum())
        assert searched - slope * (axis[1] - axis[0]) <= value <= searched + 1e-9


# --- The escape with an engine at constant power -------------------------------------------


def test_escape_problem_poses_the_constant_power_engine() -> None:
    from orbitect.verify.benchmarks import escape_problem

    problem = escape_problem(power_w=3000.0, efficiency=0.6, initial_mass_kg=1000.0)
    assert isinstance(problem.model, PowerLimitedThrust)
    # 1.8 W of jet power per kg of vehicle.
    assert problem.model.specific_power == pytest.approx(
        float(units.specific_power_to_nd(1.8)), rel=1e-14
    )
    assert problem.cost is Cost.CONTROL_ENERGY
    assert problem.x0.size == 7 and problem.x0[-1] == 1.0
    assert problem.control_norm_max == pytest.approx(problem.control_upper[0])
    # Only the power per kg matters.
    same = escape_problem(power_w=6000.0, efficiency=0.6, initial_mass_kg=2000.0)
    assert same.model.specific_power == pytest.approx(problem.model.specific_power, rel=1e-14)
    with pytest.raises(ValueError, match="thrust energy"):
        escape_problem(power_w=3000.0, cost=Cost.DELTA_V)
    with pytest.raises(ValueError, match="exhaust velocity"):
        escape_problem(power_w=3000.0, exhaust_velocity_ms=3000.0)
    with pytest.raises(ValueError, match="exhaust velocity"):
        escape_problem(power_w=3000.0, impulsive=True)
    with pytest.raises(ValueError, match="efficiency"):
        escape_problem(power_w=3000.0, efficiency=1.5)
    with pytest.raises(ValueError, match="positive"):
        escape_problem(power_w=0.0)


def test_low_energy_end_a_small_burn_spends_almost_nothing_at_constant_power() -> None:
    # No keepout sphere: the 0.5 m/s disposal of the burn scan, flown with the
    # constant-power engine and its mass. The scan's burn is at full thrust,
    # so the propellant is thrust squared over twice the power, times its length.
    from orbitect.optimize import scan_burns
    from orbitect.verify.benchmarks import escape_problem

    ms = float(units.velocity_to_nd(1e-3))
    day = float(units.days_to_nd(1.0))
    halo = load_orbit("halo_l2_southern")
    plain = escape_problem(keepout_km=None, max_days=150.0)
    electric = escape_problem(keepout_km=None, max_days=150.0, power_w=3000.0, efficiency=0.6)
    waits = np.linspace(0.0, halo.period, 8, endpoint=False)
    found = scan_burns(plain, [0.5 * ms], waits)
    with_mass = scan_burns(electric, [0.5 * ms], waits)
    assert found.arrivals() and with_mass.arrivals()
    best = with_mass.cheapest(150.0 * day)
    assert best.delta_v == pytest.approx(0.5 * ms)
    spent = 1.0 - with_mass.guess(best).x[-1, -1]
    thrust = best.thrust
    expected = thrust * (0.5 * ms) / (2.0 * electric.model.specific_power)
    assert spent == pytest.approx(expected, rel=0.1)
    assert spent < 2e-4  # 0.14 kg of a 1,000 kg vehicle


@pytest.mark.slow
def test_direct_end_the_escape_at_constant_power_spends_what_theory_says() -> None:
    # With the keepout sphere, a 1.41 N engine at 1.8 W/kg. The mass-agnostic
    # thrust-energy answer starts the solve and predicts the propellant: the
    # best path does not depend on the mass, so 1/m - 1 is its thrust energy
    # over the power. The thrust limit binds briefly, so they agree to a percent.
    from orbitect.optimize import burn_coast_guess
    from orbitect.verify.benchmarks import escape_problem

    limits = {"a_max_ms2": math.sqrt(2.0) * 1e-3, "max_days": 60.0}
    light = escape_problem(single_thruster=True, cost=Cost.CONTROL_ENERGY, **limits)
    smooth = solve(light, burn_coast_guess(light))
    assert smooth.success, smooth.status
    heavy = escape_problem(power_w=3000.0, efficiency=0.6, **limits)
    start = Guess(smooth.t, np.column_stack([smooth.x, np.ones(smooth.t.size)]), smooth.u)
    electric = solve(heavy, start)
    assert feasibility_report(electric).passed
    assert pontryagin_report(electric).passed
    spent = 1.0 - electric.x[-1, -1]
    predicted = 1.0 - 1.0 / (1.0 + smooth.control_energy / heavy.model.specific_power)
    assert spent == pytest.approx(0.070, abs=0.002)
    assert spent == pytest.approx(predicted, rel=0.01)
