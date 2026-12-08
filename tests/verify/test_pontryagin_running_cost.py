"""The Pontryagin report on a running cost that depends on the state, carried as a state."""

import dataclasses
import math

import numpy as np
import pytest

from orbitect.benchmarks.equations import EquationModel
from orbitect.benchmarks.textbook import hypersensitive
from orbitect.optimize import Cost, EndCost, Guess, Problem, solve
from orbitect.optimize.collocation import Solution
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import _minimum_over_controls, pontryagin_report

from toy_models import PlanarIntegrator

LENGTH, DURATION = 1.0, 2.0


def carried(weight: str = "even", limit: float | None = None) -> tuple[Problem, Guess]:
    """Rest to rest across a plane, with the thrust energy added up in a fifth state.

    ``weight`` chooses what is added up: ``"even"`` is half the thrust squared,
    ``"state"`` weighs it by ``1 + x^2`` and adds ``x^2 / 2``, ``"uneven"``
    charges one axis only and ``"downward"`` pays the vehicle for thrusting.
    """
    rates = {
        "even": lambda x, u: 0.5 * (u[0] * u[0] + u[1] * u[1]),
        "state": lambda x, u: (
            0.5 * x[0] * x[0] + 0.5 * (1.0 + x[0] * x[0]) * (u[0] * u[0] + u[1] * u[1])
        ),
        "uneven": lambda x, u: 0.5 * u[0] * u[0],
        "downward": lambda x, u: -0.5 * (u[0] * u[0] + u[1] * u[1]),
    }
    rate = rates[weight]
    model = EquationModel(
        5, 2, lambda t, x, u: (x[2], x[3], u[0], u[1], rate(x, u)), position_dim=2, name="Plane"
    )
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 0.0, 0.0, 0.0],
        xf=[LENGTH, 0.5, 0.0, 0.0, np.nan],
        cost=Cost.END,
        end_cost=EndCost("Accumulated cost", lambda x: x[4]),
        control_lower=[-10.0, -10.0],
        control_upper=[10.0, 10.0],
        control_norm_max=limit,
        tf_bounds=(DURATION, DURATION),
    )
    t = np.linspace(0.0, DURATION, 21)
    s = t / DURATION
    push = 6.0 / DURATION**2 * (1.0 - 2.0 * s)
    x = np.column_stack(
        [
            LENGTH * s * s * (3.0 - 2.0 * s),
            0.5 * s * s * (3.0 - 2.0 * s),
            LENGTH * 6.0 * s * (1.0 - s) / DURATION,
            0.5 * 6.0 * s * (1.0 - s) / DURATION,
            np.linspace(0.0, 2.0, t.size),
        ]
    )
    return problem, Guess(t, x, np.column_stack([LENGTH * push, 0.5 * push]))


def energy(limit: float | None = None) -> Problem:
    """The same flight with the thrust energy as the problem's own cost."""
    return Problem(
        model=PlanarIntegrator(),
        x0=[0.0, 0.0, 0.0, 0.0],
        xf=[LENGTH, 0.5, 0.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-10.0, -10.0],
        control_upper=[10.0, 10.0],
        control_norm_max=limit,
        tf_bounds=(DURATION, DURATION),
    )


@pytest.mark.parametrize("limit", [None, 1.3], ids=["thrust to spare", "thrust at its limit"])
def test_energy_carried_as_a_state_is_the_energy_cost(limit: float | None) -> None:
    # The same problem posed two ways must give one answer and one verdict.
    # Unlimited, the least energy is 12 d^2 / T^3 / 2 for a distance d.
    problem, guess = carried(limit=limit)
    sol = solve(problem, guess, 20)
    plain = solve(energy(limit), Guess(guess.t, guess.x[:, :4], guess.u), 20)
    assert sol.success and plain.success
    assert sol.cost == pytest.approx(plain.cost, rel=1e-6)
    if limit is None:
        assert sol.cost == pytest.approx(6.0 * (LENGTH**2 + 0.25) / DURATION**3, rel=1e-6)
    else:
        assert np.linalg.norm(sol.u, axis=1).max() == pytest.approx(limit, rel=1e-6)
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    assert pontryagin_report(plain).passed
    gap = report["Thrust law: largest gap to the best allowed control"]
    assert gap.value < 1e-3


def test_a_weight_that_depends_on_the_state_passes_and_a_wrong_thrust_fails() -> None:
    problem, guess = carried("state")
    sol = solve(problem, guess, 20)
    assert sol.success, sol.status
    assert feasibility_report(sol).passed
    report = pontryagin_report(sol)
    assert report.passed, str(report)
    # The same trajectory with half the thrust the costates ask for.
    weaker = dataclasses.replace(sol, u=0.5 * sol.u)
    law = pontryagin_report(weaker)["Thrust law: largest gap to the best allowed control"]
    assert not law.passed
    assert law.value > 100.0 * report["Thrust law: largest gap to the best allowed control"].value


@pytest.fixture(scope="module")
def layers() -> Solution:
    posed = hypersensitive(50.0)
    return solve(posed.problem, posed.guess, posed.mesh)


def test_the_hypersensitive_problem_passes_with_the_costates_theory_gives(
    layers: Solution,
) -> None:
    assert layers.success, layers.status
    report = pontryagin_report(layers)
    assert report.passed, str(report)
    # The cost to go from x is V(x), with V' = -x^3 + x sqrt(x^4 + 1) on the
    # way in and V' = -(x^3 + x sqrt(x^4 + 1)) on the way out: the costate of
    # x at each end. The costate of the accumulated cost is one throughout.
    duals = layers.duals
    assert duals is not None
    assert duals.costate_after[0, 0] == pytest.approx(math.sqrt(2.0) - 1.0, rel=1e-5)
    out = 1.5**3 + 1.5 * math.sqrt(1.5**4 + 1.0)
    assert duals.costate_before[-1, 0] == pytest.approx(-out, rel=1e-5)
    np.testing.assert_allclose(duals.costate_before[:, 1], 1.0, atol=1e-8)
    # With no limit in the way the best control is where the parabola is
    # flat: u = -lambda_x / lambda_q, to the accuracy of the mesh.
    np.testing.assert_allclose(layers.u[:, 0], -duals.costate_before[:, 0], atol=5e-3)


@pytest.mark.parametrize("shape", ["box", "ball"])
def test_hamiltonian_minimum_with_a_square_from_the_dynamics_matches_a_search(shape: str) -> None:
    problem, _ = carried(limit=0.9 if shape == "ball" else None)
    lower, upper = ([-1.0, -1.0], [1.0, 1.0]) if shape == "ball" else ([-1.0, -0.6], [0.8, 1.0])
    problem = problem.replace(control_lower=lower, control_upper=upper)
    rng = np.random.default_rng(12)
    q = rng.normal(scale=1.2, size=(20, 2))
    bend = rng.uniform(0.0, 3.0, size=20)
    bend[:3] = 0.0
    axis = np.linspace(-1.0, 1.0, 401)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    allowed = np.all((grid >= lower) & (grid <= upper), axis=1)
    if shape == "ball":
        allowed &= np.linalg.norm(grid, axis=1) <= 0.9
    grid = grid[allowed]
    minimum = _minimum_over_controls(problem, q, None, bend)
    for row, weight, value in zip(q, bend, minimum, strict=True):
        searched = float((0.5 * weight * np.sum(grid * grid, axis=1) + grid @ row).min())
        slope = 2.0 * weight + float(np.abs(row).sum())
        assert searched - slope * (axis[1] - axis[0]) <= value <= searched + 1e-9


def test_squares_the_report_does_not_cover_are_declined() -> None:
    problem, guess = carried()
    sol = solve(problem, guess, 20)
    for weight, why in (
        ("uneven", "every direction alike"),
        ("downward", "bends the Hamiltonian"),
    ):
        other, _ = carried(weight)
        with pytest.raises(ValueError, match=why):
            pontryagin_report(dataclasses.replace(sol, problem=other))
    # A box that cuts into the ball is a small program of its own, not covered.
    cut = problem.replace(
        control_lower=[-1.0, -0.5], control_upper=[0.7, 1.0], control_norm_max=0.9
    )
    with pytest.raises(ValueError, match="square of the control"):
        _minimum_over_controls(cut, np.ones((2, 2)), None, np.ones(2))
