"""An engine at constant power with a ceiling on its exhaust velocity: a smallest thrust."""

import numpy as np
import pytest

from orbitect.models.thrust import PowerLimitedThrust
from orbitect.optimize import Cost, EndCost, Guess, Problem, solve
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import _minimum_over_controls, pontryagin_report

from toy_models import FreeParticle, FreePlane

POWER, FLOOR = 1.0, 0.3
L, T = 1.0, 3.0


def test_the_engine_pays_the_energy_law_above_the_floor_and_pulses_below() -> None:
    engine = PowerLimitedThrust(FreePlane(), POWER, FLOOR)
    assert engine.effort == "pulsed"
    assert PowerLimitedThrust(FreePlane(), POWER).effort == "energy"
    assert engine.max_exhaust_velocity == pytest.approx(2.0 * POWER / FLOOR)
    # Above the floor: half the thrust squared. Below: half the floor times the
    # thrust, a fixed exhaust velocity 2 P / F.
    assert engine.spent([0.6, 0.0]) == pytest.approx(0.18)
    assert engine.spent([0.1, 0.0]) == pytest.approx(0.5 * FLOOR * 0.1)
    assert engine.spent([0.0, 0.0]) == 0.0
    # Continuous at the floor.
    assert engine.spent([FLOOR, 0.0]) == pytest.approx(0.5 * FLOOR**2)


@pytest.mark.parametrize("thrust", [[0.6, -0.2], [0.05, 0.1]])
def test_the_jacobians_match_finite_differences(thrust: list[float]) -> None:
    engine = PowerLimitedThrust(FreePlane(), POWER, FLOOR)
    x = np.array([0.1, 0.2, 0.3, -0.1, 0.8])
    u = np.array(thrust)
    A, B = engine.jacobians(0.0, x, u)
    step = 1e-7
    numeric_a = np.column_stack(
        [
            (engine.rhs(0.0, x + step * e, u) - engine.rhs(0.0, x - step * e, u)) / (2 * step)
            for e in np.eye(5)
        ]
    )
    numeric_b = np.column_stack(
        [
            (engine.rhs(0.0, x, u + step * e) - engine.rhs(0.0, x, u - step * e)) / (2 * step)
            for e in np.eye(2)
        ]
    )
    np.testing.assert_allclose(A, numeric_a, atol=1e-7)
    np.testing.assert_allclose(B, numeric_b, atol=1e-7)


def test_hamiltonian_minimum_with_a_floor_matches_a_search() -> None:
    problem = Problem(
        model=PowerLimitedThrust(FreePlane(), POWER, FLOOR),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=Cost.END,
        end_cost=EndCost("Propellant", lambda x: -x[4]),
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        control_norm_max=0.9,
        tf_bounds=(1.0, 2.0),
    )
    rng = np.random.default_rng(5)
    q = rng.normal(scale=0.6, size=(24, 2))
    c = rng.uniform(0.0, 2.0, size=24)
    axis = np.linspace(-1.0, 1.0, 401)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    grid = grid[np.linalg.norm(grid, axis=1) <= 0.9]
    size = np.linalg.norm(grid, axis=1)
    paid = 0.5 * size * np.maximum(size, FLOOR)
    minimum = _minimum_over_controls(problem, q, c)
    for row, pull, value in zip(q, c, minimum, strict=True):
        searched = float((grid @ row + pull * paid).min())
        slope = 4.0 + float(np.abs(row).sum())
        assert searched - slope * (axis[1] - axis[0]) <= value <= searched + 1e-9


def hop(floor: float) -> tuple[Problem, Guess]:
    """A point on a line moves L in time T, rest to rest, for the least propellant."""
    problem = Problem(
        model=PowerLimitedThrust(FreeParticle(), POWER, floor),
        x0=[0.0, 0.0, 1.0],
        xf=[L, 0.0, np.nan],
        # Without a floor the thrust energy is the propellant; with one, the
        # propellant itself is minimized.
        cost=Cost.END if floor > 0.0 else Cost.CONTROL_ENERGY,
        end_cost=EndCost("Propellant", lambda x: -x[2]) if floor > 0.0 else None,
        control_lower=[-1.0],
        control_upper=[1.0],
        control_norm_max=1.0,
        tf_bounds=(T, T),
    )
    t = np.linspace(0.0, T, 21)
    x = np.column_stack([L * t / T, np.full(21, L / T), np.ones(21)])
    u = (6.0 * L / T**2) * (1.0 - 2.0 * t / T)
    return problem, Guess(t, x, u[:, None])


@pytest.fixture(scope="module")
def hops() -> dict[float, object]:
    return {floor: solve(*hop(floor), mesh=30) for floor in (0.0, 0.3)}


def test_with_no_floor_it_is_the_constant_power_answer(hops: dict) -> None:
    free = hops[0.0]
    assert free.success
    # The closed form: 1 / m ends at 1 + 6 L^2 / (T^3 P).
    assert free.x[-1, 2] == pytest.approx(1.0 / (1.0 + 6.0 * L**2 / (T**3 * POWER)), rel=1e-4)


def test_a_ceiling_on_exhaust_velocity_costs_propellant_and_passes_both_reports(
    hops: dict,
) -> None:
    free, capped = hops[0.0], hops[0.3]
    assert capped.success, capped.status
    # The thrust the energy law wants falls through zero mid-flight; with a
    # floor the engine instead pulses at 0.3 there, at the ceiling's exhaust
    # velocity, and spends more.
    assert capped.x[-1, 2] < free.x[-1, 2]
    size = np.abs(capped.u[:, 0])
    pulsing = (size > 1e-4) & (size < FLOOR - 1e-4)
    assert pulsing.any()
    # What the solver paid is the engine's law at every node.
    law = np.array([capped.problem.model.spent(u) for u in capped.u])
    assert capped.paid == pytest.approx(law, abs=1e-6)
    flown = feasibility_report(capped)
    assert flown.passed, str(flown)
    report = pontryagin_report(capped)
    assert report.passed, str(report)


def test_only_a_cost_at_the_end_or_time_is_accepted() -> None:
    problem, guess = hop(0.3)
    with pytest.raises(ValueError, match="pulsed"):
        solve(problem.replace(cost=Cost.CONTROL_ENERGY, end_cost=None), guess)
    with pytest.raises(ValueError, match="min_thrust"):
        PowerLimitedThrust(FreeParticle(), POWER, -1.0)


@pytest.mark.slow
def test_the_escape_with_a_ceiling_on_exhaust_velocity() -> None:
    # The constant-power escape (1.41 N, 1.8 W/kg, 60 days) runs at exhaust
    # velocities up to millions of m/s where it barely thrusts. Capped at 8,000
    # m/s it pulses there instead, and spends a little more.
    import math

    from orbitect.optimize import burn_coast_guess
    from orbitect.verify.benchmarks import escape_problem

    limits = {"a_max_ms2": math.sqrt(2.0) * 1e-3, "max_days": 60.0}
    light = escape_problem(single_thruster=True, cost=Cost.CONTROL_ENERGY, **limits)
    # Every solve has a time limit, so a runner where it does not settle fails
    # with a plain message instead of hanging the job.
    smooth = solve(light, burn_coast_guess(light), max_seconds=120)
    assert smooth.success, smooth.status
    heavy = escape_problem(power_w=3000.0, efficiency=0.6, **limits)
    start = Guess(smooth.t, np.column_stack([smooth.x, np.ones(smooth.t.size)]), smooth.u)
    free = solve(heavy, start, max_seconds=180)
    assert free.success, free.status
    capped_problem = escape_problem(
        power_w=3000.0, efficiency=0.6, exhaust_velocity_range_ms=(2000.0, 8000.0), **limits
    )
    capped = solve(capped_problem, free.as_guess(), max_seconds=360)
    assert capped.success, (
        f"the 8,000 m/s ceiling did not settle in 6 minutes ({capped.status}); "
        "see the guide's known limits on exhaust-velocity ceilings"
    )
    spent_free = 1000.0 * (1.0 - free.x[-1, -1])
    spent_capped = 1000.0 * (1.0 - capped.x[-1, -1])
    assert spent_free == pytest.approx(70.0, abs=0.1)
    assert spent_capped == pytest.approx(70.68, abs=0.1) and spent_capped > spent_free
    law = np.array([capped_problem.model.spent(u) for u in capped.u])
    assert capped.paid == pytest.approx(law, abs=1e-6)
    assert feasibility_report(capped).passed
    report = pontryagin_report(capped)
    assert report.passed, str(report)
