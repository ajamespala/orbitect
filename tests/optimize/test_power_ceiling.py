"""An engine at constant power with a ceiling on its exhaust velocity: a smallest thrust."""

import os
from pathlib import Path

import numpy as np
import pytest

from orbitect.models.thrust import PowerLimitedThrust
from orbitect.optimize import Cost, EndCost, Guess, Problem, solve
from orbitect.optimize.collocation import _controls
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
    # What the solver paid is the engine's law at every node, to what an
    # interior-point method leaves of a bound it sits on.
    law = np.array([capped.problem.model.spent(u) for u in capped.u])
    assert capped.paid == pytest.approx(law, abs=5e-6)
    flown = feasibility_report(capped)
    assert flown.passed, str(flown)
    report = pontryagin_report(capped)
    assert report.passed, str(report)


def test_the_throttle_in_two_parts_pays_the_engines_law_exactly() -> None:
    # The solver's unknowns are the part of the throttle up to the floor and
    # the part above it. Filled in that order they decode to the thrust and
    # pay the law, below the floor, on it and above it; and their only limits
    # are bounds, with no rows beyond the direction's unit length.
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
    thrust = np.array(
        [[0.0, 0.0], [0.06, 0.08], [0.0, FLOOR], [0.3, -0.4], [0.9, 0.0], [2.0, 0.0]]
    )
    controls = _controls(problem, thrust.shape[0] - 1)
    assert set(controls.rows) == {"direction"}
    below, above, direction = controls.initial(thrust)
    np.testing.assert_allclose(below, [0.0, 0.1, FLOOR, FLOOR, FLOOR, FLOOR])
    np.testing.assert_allclose(above, [0.0, 0.0, 0.0, 0.2, 0.6, 0.6], atol=1e-15)
    values = np.concatenate([below, above, direction])
    held = thrust.copy()
    held[-1] = [0.9, 0.0]  # beyond the limit on the thrust's size: pulled back to it
    np.testing.assert_allclose(controls.decode(values), held, atol=1e-15)
    law = [problem.model.spent(u) for u in held]
    np.testing.assert_allclose(controls.paid(values), law, atol=1e-15)
    np.testing.assert_array_equal(controls.lower[0], 0.0)
    np.testing.assert_array_equal(controls.upper[0], FLOOR)
    np.testing.assert_allclose(controls.upper[1], 0.9 - FLOOR)
    # A limit no higher than the floor leaves the second part nothing.
    low = _controls(problem.replace(control_norm_max=0.2), 1)
    np.testing.assert_array_equal(low.upper[0], 0.2)
    np.testing.assert_array_equal(low.upper[1], 0.0)


def test_only_a_cost_at_the_end_or_time_is_accepted() -> None:
    problem, guess = hop(0.3)
    with pytest.raises(ValueError, match="pulsed"):
        solve(problem.replace(cost=Cost.CONTROL_ENERGY, end_cost=None), guess)
    with pytest.raises(ValueError, match="min_thrust"):
        PowerLimitedThrust(FreeParticle(), POWER, -1.0)


# The constant-power escape (1.41 N, 1.8 W/kg, keepout sphere, 60 days). Without
# a ceiling it spends 70.00 kg and runs at exhaust velocities up to millions of
# m/s where it barely thrusts; capped at 8,000 m/s it pulses there instead.
STORED = Path(__file__).resolve().parents[1] / "data" / "power_ceiling_8000.npz"


def escape_with_ceiling(ceiling_ms: float) -> Problem:
    import math

    from orbitect.verify.benchmarks import escape_problem

    return escape_problem(
        power_w=3000.0,
        efficiency=0.6,
        exhaust_velocity_range_ms=(2000.0, ceiling_ms),
        a_max_ms2=math.sqrt(2.0) * 1e-3,
        max_days=60.0,
    )


def stored_answer() -> tuple[Guess, np.ndarray]:
    """The escape's converged answer with an 8,000 m/s ceiling, and its mesh.

    Made by the opt-in benchmark below (``ORBITECT_BENCHMARKS=1``), which
    solves it cold and can write it again: 70.675 kg, both reports passing.
    """
    data = np.load(STORED)
    return Guess(data["t"], data["x"], data["u"]), data["mesh"]


def test_the_stored_ceiling_answer_is_the_one_documented() -> None:
    guess, mesh = stored_answer()
    assert 1000.0 * (1.0 - guess.x[-1, -1]) == pytest.approx(70.675, abs=0.01)
    assert guess.x.shape[1] == 7 and mesh[0] == 0.0 and mesh[-1] == 1.0


@pytest.mark.slow
@pytest.mark.parametrize(
    ("ceiling_ms", "spent_kg"), [(7000.0, 70.97), (11000.0, 70.29)], ids=["lower", "higher"]
)
def test_a_ceiling_is_reached_from_another_one_on_the_escape(
    ceiling_ms: float, spent_kg: float
) -> None:
    # One solve from a converged ceiling, warm on its mesh, a step down and a
    # step up. From 8,000 to 7,000 m/s it costs 0.29 kg more. The step up to
    # 11,000 m/s is the one that did not converge while the law was carried
    # as an unknown above two rows; each takes two to three minutes.
    guess, mesh = stored_answer()
    problem = escape_with_ceiling(ceiling_ms)
    step = solve(problem, guess, mesh=mesh, warm_start=True, max_seconds=600)
    assert step.success, (
        f"one continuation step from the stored 8,000 m/s answer did not settle ({step.status})"
    )
    spent = 1000.0 * (1.0 - step.x[-1, -1])
    assert spent == pytest.approx(spent_kg, abs=0.05)
    assert (spent > 70.675) == (ceiling_ms < 8000.0)
    law = np.array([problem.model.spent(u) for u in step.u])
    assert step.paid == pytest.approx(law, abs=5e-6)
    assert feasibility_report(step).passed
    report = pontryagin_report(step)
    assert report.passed, str(report)


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("ORBITECT_BENCHMARKS"),
    reason="opt-in benchmark: a cold solve whose time depends on the machine",
)
def test_benchmark_the_cold_8000_ms_ceiling_and_store_it() -> None:
    # The whole chain from scratch: the thrust-energy answer, the answer at
    # constant power with no ceiling, then the 8,000 m/s ceiling cold from it.
    # It converges here in three to five minutes, but on a loaded CI runner it
    # has run on for over an hour, so CI does not run it. With
    # ORBITECT_STORE=1 it also rewrites the stored answer the tests above use.
    import math

    from orbitect.optimize import burn_coast_guess
    from orbitect.verify.benchmarks import escape_problem

    limits = {"a_max_ms2": math.sqrt(2.0) * 1e-3, "max_days": 60.0}
    light = escape_problem(single_thruster=True, cost=Cost.CONTROL_ENERGY, **limits)
    smooth = solve(light, burn_coast_guess(light), max_seconds=300)
    assert smooth.success, smooth.status
    heavy = escape_problem(power_w=3000.0, efficiency=0.6, **limits)
    start = Guess(smooth.t, np.column_stack([smooth.x, np.ones(smooth.t.size)]), smooth.u)
    free = solve(heavy, start, max_seconds=600)
    assert free.success, free.status
    assert 1000.0 * (1.0 - free.x[-1, -1]) == pytest.approx(70.0, abs=0.1)
    capped = solve(escape_with_ceiling(8000.0), free.as_guess(), max_seconds=1200)
    assert capped.success, capped.status
    assert 1000.0 * (1.0 - capped.x[-1, -1]) == pytest.approx(70.675, abs=0.05)
    assert feasibility_report(capped).passed
    assert pontryagin_report(capped).passed
    if os.environ.get("ORBITECT_STORE"):
        stored = capped.as_guess()
        np.savez_compressed(STORED, t=stored.t, x=stored.x, u=stored.u, mesh=capped.mesh)
