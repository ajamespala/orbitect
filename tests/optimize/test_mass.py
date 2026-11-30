"""Optimal control of a vehicle that carries its mass, against the rocket equation."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Problem, Solution, solve, solve_on_mesh
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate_control, propagate_pieces
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import _minimum_over_controls, pontryagin_report

from toy_models import FreeParticle

# A point on a line in free space must gain 0.4 of speed. However it thrusts, the
# rocket equation fixes what that costs: the mass falls to exp(-0.4 / ve), and the
# thrust integrated over time, per unit of initial mass, is ve (1 - exp(-0.4 / ve)).
EXHAUST = 2.0
GAIN = 0.4
FINAL_MASS = math.exp(-GAIN / EXHAUST)
IMPULSE = EXHAUST * (1.0 - FINAL_MASS)
SPEED = Constraint("Speed", lambda x: x[1], lower=GAIN)


def rocket(cost: Cost, thrusters: str = "single") -> tuple[Problem, Guess]:
    model = ThrustWithMass(FreeParticle(), EXHAUST, thrusters)
    problem = Problem(
        model=model,
        x0=[0.0, 0.0, 1.0],
        cost=cost,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(0.5, 3.0),
        terminal=[SPEED],
    )
    t = np.linspace(0.0, 1.5, 16)
    push = np.full((16, 1), 0.3)
    return problem, Guess(t, propagate_control(model, problem.x0, t, push)[1], push)


@pytest.fixture(scope="module")
def burn() -> Solution:
    return solve(*rocket(Cost.DELTA_V), mesh=20)


@pytest.mark.parametrize("method", ["hermite_simpson", "radau", "birkhoff"])
@pytest.mark.parametrize("thrusters", ["single", "per_axis"])
def test_least_propellant_matches_the_rocket_equation(method: str, thrusters: str) -> None:
    cost = Cost.DELTA_V if thrusters == "single" else Cost.L1_CONTROL
    sol = solve(*rocket(cost, thrusters), mesh=20, method=method)
    assert sol.success, sol.status
    # The solver leaves an opposing thruster a hair above off, which costs a few
    # parts in a hundred million of propellant.
    assert sol.x[-1, 2] == pytest.approx(FINAL_MASS, abs=2e-7)
    assert sol.cost == pytest.approx(IMPULSE, abs=2e-7)
    assert sol.propellant_fraction == pytest.approx(1.0 - FINAL_MASS, abs=2e-7)
    assert sol.measures()["propellant_fraction"] == sol.propellant_fraction
    flown = feasibility_report(sol)
    assert flown.passed, str(flown)
    assert flown["Endpoint mass error"].value < 1e-8
    report = pontryagin_report(sol)
    assert report.passed, str(report)


def test_costates_are_the_gradients_of_the_rocket_equation(burn: Solution) -> None:
    # From speed v0 and mass m0 the impulse needed is ve m0 (1 - exp(-(0.4 - v0) / ve)).
    # Its gradient at the start: nothing for position, -exp(-0.4 / ve) per unit of
    # speed already in hand, and ve (1 - exp(-0.4 / ve)) per unit of mass to push.
    #
    # Costates are gradients of what the solver minimized, which for a fuel cost
    # includes the small price on flight time. Here the flight is one burn at
    # full thrust 0.5, so its length is the impulse over 0.5, and what was
    # minimized is the impulse times (1 + price / 0.5).
    assert burn.duals is not None
    minimized = 1.0 + burn.problem.time_tiebreak / 0.5
    np.testing.assert_allclose(
        burn.duals.costate_before[0], minimized * np.array([0.0, -FINAL_MASS, IMPULSE]), atol=1e-6
    )
    # The final mass is free, so its costate ends at zero.
    assert burn.duals.costate_before[-1][2] == pytest.approx(0.0, abs=1e-8)
    report = pontryagin_report(burn)
    mass = report.price("Start mass")
    assert mass.unit == "m/s per percent"
    per_percent = minimized * IMPULSE * EARTH_MOON.VU_kms * 1e3 / 100.0
    assert mass.value == pytest.approx(per_percent, rel=1e-5)


def test_thrust_paid_for_is_flown_as_the_solver_commanded_it(burn: Solution) -> None:
    assert burn.paid is not None and burn.paid.shape == burn.t.shape
    # It covers the thrust delivered, and exceeds it only by the solver's slack.
    delivered = np.abs(burn.u[:, 0])
    assert np.all(burn.paid >= delivered - 1e-12)
    np.testing.assert_allclose(burn.paid, delivered, atol=1e-6)
    piece = burn.interval_paid(0)
    assert piece is not None
    assert piece(float(burn.t[0])) == pytest.approx(burn.paid[0])
    # Flown with it, the mass is the solver's; recomputed from the thrust alone it
    # is the same to within that slack.
    controls, paid = burn.flight_pieces()
    model = burn.problem.model
    _, commanded = propagate_pieces(model, burn.x[0], burn.t, controls, paid=paid)
    _, recomputed = propagate_pieces(model, burn.x[0], burn.t, controls)
    assert commanded[-1, 2] == pytest.approx(burn.x[-1, 2], abs=1e-8)
    assert recomputed[-1, 2] == pytest.approx(burn.x[-1, 2], abs=1e-6)
    # A model without mass has no such history.
    assert (
        Solution(burn.problem, burn.t, burn.x, burn.u, 0.0, True, "", 0).interval_paid(0) is None
    )


def test_fastest_burn_runs_at_full_thrust() -> None:
    # Fastest way to gain the speed: full thrust 0.5 throughout. The mass falls at
    # 0.5 / ve, so the time is ve (1 - exp(-0.4 / ve)) / 0.5.
    sol = solve(*rocket(Cost.TIME), mesh=20)
    assert sol.success, sol.status
    assert sol.tf == pytest.approx(IMPULSE / 0.5, abs=1e-6)
    np.testing.assert_allclose(sol.u, 0.5, atol=1e-5)
    assert feasibility_report(sol).passed
    assert pontryagin_report(sol).passed


def test_costs_that_do_not_fit_a_vehicle_with_mass_are_refused() -> None:
    problem, guess = rocket(Cost.CONTROL_ENERGY)
    with pytest.raises(ValueError, match="thrust energy is not supported"):
        solve_on_mesh(problem, guess, mesh=10)
    # In three dimensions the cost must charge for what the thrusters spend
    # propellant on.
    halo = load_orbit("halo_l2_southern")
    t = np.linspace(0.0, 0.2, 5)
    for thrusters, cost in (("per_axis", Cost.DELTA_V), ("single", Cost.L1_CONTROL)):
        model = ThrustWithMass(CR3BP(EARTH_MOON.mu), EXHAUST, thrusters)
        mismatch = Problem(
            model=model,
            x0=[*halo.x0, 1.0],
            cost=cost,
            control_lower=-0.1 * np.ones(3),
            control_upper=0.1 * np.ones(3),
            tf_bounds=(0.2, 0.2),
        )
        coast = propagate_control(model, mismatch.x0, t, np.zeros((5, 3)))[1]
        with pytest.raises(ValueError, match="disagree"):
            solve_on_mesh(mismatch, Guess(t, coast, np.zeros((5, 3))), mesh=4)


# --- The thrust law with a pull on the thrust paid for -----------------------------


@dataclass(frozen=True)
class FreePlane:
    """A point in the plane with nothing acting on it."""

    state_dim: int = 4

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[2], x[3], 0.0, 0.0])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        A = np.zeros((4, 4))
        A[0, 2] = A[1, 3] = 1.0
        return A

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        return x[2], x[3], 0.0 * x[0], 0.0 * x[0]


CASES = {
    "thruster per axis, fuel": ("per_axis", Cost.L1_CONTROL, None),
    "thruster per axis, time": ("per_axis", Cost.TIME, None),
    "one engine, fuel": ("single", Cost.DELTA_V, 0.9),
    "one engine, time": ("single", Cost.TIME, 0.9),
}


@pytest.mark.parametrize("case", list(CASES))
def test_hamiltonian_minimum_with_mass_matches_a_search(case: str) -> None:
    # With a mass the control enters the Hamiltonian through q . u and through
    # c E(u), with E the thrust paid for and c set by the mass costate. Compare
    # the minimum with the best of a dense grid of allowed controls, for pulls of
    # either sign: c below -1 makes thrust pay for itself even against q.
    thrusters, cost, radius = CASES[case]
    problem = Problem(
        model=ThrustWithMass(FreePlane(), EXHAUST, thrusters),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=cost,
        control_lower=[-1.0, -0.6] if radius is None else [-1.0, -1.0],
        control_upper=[0.8, 1.0] if radius is None else [1.0, 1.0],
        control_norm_max=radius,
        tf_bounds=(1.0, 2.0),
    )
    rng = np.random.default_rng(11)
    q = rng.normal(scale=1.2, size=(16, 2))
    c = rng.uniform(-1.6, 0.6, size=16)
    axis = np.linspace(-1.0, 1.0, 401)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    allowed = np.all((grid >= problem.control_lower) & (grid <= problem.control_upper), axis=1)
    if radius is not None:
        allowed &= np.linalg.norm(grid, axis=1) <= radius
    grid = grid[allowed]
    fuel = np.abs(grid).sum(axis=1) if thrusters == "per_axis" else np.linalg.norm(grid, axis=1)
    charged = fuel if cost is not Cost.TIME else np.ones(grid.shape[0])
    minimum = _minimum_over_controls(problem, q, c)
    for row, pull, value in zip(q, c, minimum, strict=True):
        searched = float((charged + grid @ row + pull * fuel).min())
        slope = 4.0 + float(np.abs(row).sum())
        assert searched - slope * (axis[1] - axis[0]) <= value <= searched + 1e-9


def test_report_refuses_limits_it_cannot_minimize_over_with_mass() -> None:
    # A thruster per axis whose combined thrust is also capped: the minimum over
    # that set with a pull on the thrust paid for is not covered.
    problem = Problem(
        model=ThrustWithMass(FreePlane(), EXHAUST, "per_axis"),
        x0=[0.0, 0.0, 0.0, 0.0, 1.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        control_norm_max=1.1,
        tf_bounds=(1.0, 2.0),
    )
    with pytest.raises(ValueError, match="does not cover"):
        _minimum_over_controls(problem, np.array([[0.3, -0.2]]), np.array([-0.5]))
