"""The Pontryagin report: it passes true optima, fails others, and prices limits."""

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    Problem,
    Solution,
    outside_sphere,
    solve,
    solve_on_mesh,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_control
from orbitect.verify.pontryagin import (
    PontryaginReport,
    _gradient,
    _margin_rate,
    _minimum_over_controls,
    _running_cost,
    pontryagin_report,
)

from toy_models import (
    DoubleIntegrator,
    Oscillator,
    PlanarIntegrator,
    StiffeningSpring,
    rest_to_rest_guess,
)

# The toy problems are nondimensional but reported with the Earth-Moon scales, so
# one time unit is this many days and one velocity unit this many m/s.
DAYS = float(units.time_to_days(1.0))
MS = 1e3 * float(units.velocity_to_kms(1.0))
MMS2 = 1e6 * float(units.accel_to_kms2(1.0))

SPEED_LIMIT = Constraint("Speed limit", lambda x: x[1], lower=-math.inf, upper=0.5)


def rest_to_rest(cost: Cost, tf_bounds: tuple[float, float], **overrides: object) -> Problem:
    settings: dict = {
        "model": DoubleIntegrator(),
        "x0": [0.0, 0.0],
        "xf": [1.0, 0.0],
        "cost": cost,
        "control_lower": [-1.0],
        "control_upper": [1.0],
        "tf_bounds": tf_bounds,
    }
    return Problem(**(settings | overrides))


def checked(solution: Solution, **settings: float) -> PontryaginReport:
    assert solution.success, solution.status
    return pontryagin_report(solution, **settings)


@pytest.fixture(scope="module")
def energy() -> Solution:
    p = rest_to_rest(Cost.CONTROL_ENERGY, (1.0, 1.0), control_lower=[-10.0], control_upper=[10.0])
    return solve_on_mesh(p, Guess(*rest_to_rest_guess(1.0)), mesh=8)


@pytest.fixture(scope="module")
def fuel() -> Solution:
    # Least fuel, rest to rest in at most 3 time units: burn, coast, brake.
    return solve(rest_to_rest(Cost.L1_CONTROL, (1.0, 3.0)), Guess(*rest_to_rest_guess(3.0)))


@pytest.fixture(scope="module")
def cruise() -> Solution:
    # Fastest rest-to-rest move under a speed limit: accelerate, cruise, brake.
    p = rest_to_rest(Cost.TIME, (0.5, 10.0), path=[SPEED_LIMIT])
    return solve(p, Guess(*rest_to_rest_guess(3.0)), mesh=50)


# --- True optima pass, with the values the theory gives ---------------------------


def test_minimum_energy_passes_with_the_analytic_hamiltonian(energy: Solution) -> None:
    # u = 6 - 12 t with costates (-12, 12 t - 6): H = u^2 / 2 + l1 v + l2 u is -18
    # throughout, and the switching function is the velocity costate, with u = -q.
    report = checked(energy)
    assert report.passed, str(report)
    assert [check.name for check in report.checks] == [
        "Costate equation: largest mismatch over an interval",
        "Hamiltonian: drift over the flight",
        "Hamiltonian: distance from the price of flight time",
        "Thrust law: largest gap to the best allowed control",
        "Transversality: costate at the end",
        "Complementarity: largest price times distance from its limit",
    ]
    np.testing.assert_allclose(report.hamiltonian, -18.0, atol=1e-6)
    assert report.hamiltonian_expected == pytest.approx(-18.0, abs=1e-6)
    np.testing.assert_allclose(report.switching[:, 0], 12.0 * energy.t - 6.0, atol=1e-7)
    np.testing.assert_allclose(report.switching, -energy.u, atol=1e-7)
    np.testing.assert_allclose(report.control_gap, 0.0, atol=1e-9)
    np.testing.assert_allclose(report.costate[:, 0], -12.0, atol=1e-7)
    # This solution is exact on the mesh, so every row is at rounding level.
    assert report["Costate equation"].value < 1e-12
    assert report["Hamiltonian: drift"].value < 1e-8


def test_minimum_fuel_passes_and_switches_where_the_switching_function_crosses_one(
    fuel: Solution,
) -> None:
    report = checked(fuel)
    assert report.passed, str(report)
    # A free final time inside its bounds would make H equal minus the small price
    # on flight time. Here the flight is as long as allowed, which is cheaper, and
    # the upper bound's multiplier adds to it.
    assert fuel.tf == pytest.approx(3.0, abs=1e-6)
    assert fuel.duals is not None
    expected = -fuel.problem.time_tiebreak - fuel.duals.flight_time
    assert report.hamiltonian_expected == pytest.approx(expected)
    assert report.hamiltonian_expected < -0.1
    # Thrust is on exactly where |q| > 1, up to the one interval each switch takes.
    q = report.switching[:, 0]
    burning = np.abs(fuel.u[:, 0]) > 0.5
    assert np.all(np.abs(q[burning]) > 1.0 - 0.01)
    assert np.all(np.abs(q[~burning]) < 1.0 + 0.01)
    # q is linear in time and crosses -1 and +1 at the switch times.
    tb = (3.0 - math.sqrt(5.0)) / 2.0
    assert np.interp(-1.0, q, fuel.t) == pytest.approx(tb, abs=3e-3)
    assert np.interp(1.0, q, fuel.t) == pytest.approx(3.0 - tb, abs=3e-3)


def test_minimum_time_has_a_zero_hamiltonian() -> None:
    # Fastest rest-to-rest move, bang-bang. The cost's integrand is 1 and the final
    # time is free, so H = 1 + costate . rate = 0.
    sol = solve(rest_to_rest(Cost.TIME, (0.5, 10.0)), Guess(*rest_to_rest_guess(3.0)), mesh=40)
    report = checked(sol)
    assert report.passed, str(report)
    assert report.hamiltonian_expected == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(report.hamiltonian, 0.0, atol=5e-3)


def test_delta_v_cost_with_one_engine_passes() -> None:
    # Across the diagonal of the plane with |u| <= 1: the primer vector -q points
    # along the thrust, and its length exceeds 1 exactly while burning.
    target = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0])
    p = Problem(
        model=PlanarIntegrator(),
        x0=np.zeros(4),
        xf=target,
        cost=Cost.DELTA_V,
        control_lower=[-1.0, -1.0],
        control_upper=[1.0, 1.0],
        control_norm_max=1.0,
        tf_bounds=(3.0, 3.0),
    )
    t = np.linspace(0.0, 3.0, 5)
    guess = Guess(
        t, np.outer(t / 3.0, target), 0.1 * np.outer(np.cos(math.pi * t / 3.0), target[:2])
    )
    sol = solve(p, guess)
    report = checked(sol)
    assert report.passed, str(report)
    size = np.linalg.norm(sol.u, axis=1)
    primer = -report.switching
    burning = size > 0.5
    assert np.all(np.linalg.norm(primer[burning], axis=1) > 1.0 - 0.01)
    assert np.all(np.linalg.norm(primer[~burning], axis=1) < 1.0 + 0.01)
    along = np.sum(primer[burning] * sol.u[burning], axis=1)
    np.testing.assert_allclose(
        along, np.linalg.norm(primer[burning], axis=1) * size[burning], rtol=1e-6
    )
    assert report.price("Thrust limit, magnitude").value > 0.0
    assert report.price("Thrust limit, 1 axis").value == 0.0


def test_a_boundary_arc_passes(cruise: Solution) -> None:
    # On the speed limit the control is zero, inside its bounds, so the switching
    # function must vanish there: the limit's multipliers hold the velocity
    # costate at zero. Node by node the solver's costate zigzags about that value,
    # by an amount that shrinks with the mesh.
    report = checked(cruise)
    assert report.passed, str(report)
    cruising = (cruise.t > 0.6) & (cruise.t < 1.9)
    assert np.abs(report.switching[cruising, 0]).max() < 0.02
    assert np.abs(report.switching[~cruising, 0]).max() > 0.5


# --- Answers that are not optimal fail --------------------------------------------


def test_an_optimum_of_another_cost_fails_the_thrust_law(energy: Solution) -> None:
    # The minimum-energy control is a ramp. Judged as a minimum-fuel answer it
    # should be bang-off-bang, and its Hamiltonian should not be constant.
    relabeled = dataclasses.replace(energy, problem=energy.problem.with_cost(Cost.L1_CONTROL))
    report = pontryagin_report(relabeled)
    assert not report.passed
    assert not report["Thrust law"].passed
    assert not report["Hamiltonian: drift"].passed
    assert "FAIL" in str(report)
    # The costates still obey the costate equation: that row does not depend on
    # the cost.
    assert report["Costate equation"].passed


def halo_transfer() -> tuple[Problem, Guess]:
    """A short thrusting leg off the L2 halo in the CR3BP, minimizing thrust energy."""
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
        cost=Cost.CONTROL_ENERGY,
        control_lower=-5.0 * np.ones(3),
        control_upper=5.0 * np.ones(3),
        tf_bounds=(tf, tf),
    )
    return problem, Guess(t, coast.x, np.zeros((t.size, 3)))


def test_a_coarse_mesh_fails_the_costate_equation_and_refinement_fixes_it() -> None:
    # Four intervals are an optimum of the discretized problem, but too few for
    # its costates to follow the CR3BP's costate equation. The refined solve does.
    problem, guess = halo_transfer()
    coarse = checked(solve_on_mesh(problem, guess, mesh=4))
    assert not coarse["Costate equation"].passed
    assert not coarse.passed
    fine = checked(solve(problem, guess))
    assert fine.passed, str(fine)
    assert fine["Costate equation"].value < 1e-2 * coarse["Costate equation"].value
    # The limits are named settings: a looser one accepts the coarse answer's costates.
    loose = pontryagin_report(solve_on_mesh(problem, guess, mesh=4), costate_tol=1.0)
    assert loose["Costate equation"].passed and loose["Costate equation"].desired == "<= 1e+00"


# --- Models that depend on time, and a free point of departure ---------------------


def test_time_dependent_model_has_a_drifting_hamiltonian_that_is_accounted_for() -> None:
    # A spring that stiffens with time. H changes at the rate costate . df/dt; the
    # report integrates that and checks what is left for constancy.
    model = StiffeningSpring()
    p = Problem(
        model=model,
        x0=[1.0, 0.0],
        xf=[0.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(2.0, 2.0),
    )
    t = np.linspace(0.0, 2.0, 21)
    coast = propagate_control(model, p.x0, t, np.zeros((21, 1)))[1]
    report = checked(solve(p, Guess(t, coast, np.zeros((21, 1))), mesh=20))
    assert report.passed, str(report)
    assert np.ptp(report.hamiltonian) > 0.1
    assert report["Hamiltonian: drift"].value < 1e-5


@pytest.mark.parametrize("model", [Oscillator(), StiffeningSpring()])
def test_free_point_of_departure_meets_its_own_condition(model: Any) -> None:
    # Reach amplitude 1.5 in a flight of 0.6 with least thrust energy, leaving the
    # unpowered path wherever is best. At the best point, sliding the start either
    # way changes nothing: the costate is at right angles to the unpowered motion
    # (plus, for the time-dependent spring, what the changing model contributes).
    amplitude = Constraint("Amplitude", lambda x: x[0] * x[0] + x[1] * x[1], lower=1.5**2)
    p = Problem(
        model=model,
        x0=[1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-2.0],
        control_upper=[2.0],
        tf_bounds=(0.6, 0.6),
        terminal=[amplitude],
        departure_window=(-1.0, 2.0),
    )
    phase = 0.3
    t = phase + np.linspace(0.0, 0.6, 11)
    push = np.full((11, 1), -0.5)
    guess = Guess(t, propagate_control(model, p.start_state(phase), t, push)[1], push, phase)
    sol = solve(p, guess, mesh=20)
    report = checked(sol)
    assert report.passed, str(report)
    assert report["Transversality: point of departure"].value < 1e-6
    # The best start is inside the window, so neither edge of it has a price.
    assert -1.0 < sol.departure_phase < 2.0
    assert report.price("Earliest departure").value == 0.0
    assert report.price("Latest departure").active == "no"
    # With a free start there is no fixed starting state to price.
    with pytest.raises(KeyError):
        report.price("Start position")


# --- Prices ------------------------------------------------------------------------


def test_prices_match_the_analytic_sensitivities(cruise: Solution) -> None:
    # With speed limit v, distance 1 and acceleration a the fastest time is
    # 1 / v + v / a. At v = 0.5, a = 1 a unit more speed saves 1 / v^2 - 1 / a = 3
    # time units, and a unit more acceleration saves v / a^2 = 0.5.
    report = checked(cruise)
    speed = report.price("Speed limit")
    assert speed.unit == "days per unit"
    assert speed.value == pytest.approx(3.0 * DAYS, rel=5e-3)
    assert speed.active.startswith("days ")
    thrust = report.price("Thrust limit")
    assert thrust.unit == "days per mm/s^2"
    assert thrust.value == pytest.approx(0.5 * DAYS / MMS2, rel=5e-3)
    assert thrust.active.count("days") == 2  # one stretch speeding up, one braking
    # The start and the end are fixed: moving the end out by a unit costs 1 / v = 2
    # time units, and so does moving the start back.
    assert report.price("Start position").value == pytest.approx(
        2.0 * DAYS / EARTH_MOON.LU_km, rel=5e-3
    )
    assert report.price("End position").value == pytest.approx(
        2.0 * DAYS / EARTH_MOON.LU_km, rel=5e-3
    )
    # The flight time is free and inside its bounds: neither bound has a price.
    assert report.price("Shortest flight").value == 0.0
    assert report.price("Longest flight").active == "no"


def test_fixed_flight_time_is_priced_with_the_direction_that_helps(energy: Solution) -> None:
    # Cost 6 / T^3 at T = 1: a longer flight saves 18 per time unit.
    report = checked(energy)
    price = report.price("Flight time")
    assert price.name == "Flight time (fixed; longer is cheaper)"
    energy_unit = (1e3 * EARTH_MOON.AU_kms2) ** 2 * EARTH_MOON.TU_s
    assert price.value == pytest.approx(18.0 * energy_unit / DAYS, rel=1e-6)
    assert price.unit == "m^2/s^3 per day"
    # No thrust limit is reached, so thrust has no price.
    assert report.price("Thrust limit").value == 0.0
    assert report.price("Thrust limit").active == "no"


def test_terminal_constraint_price_and_units() -> None:
    # Reach x >= 1 as fast as possible: tf = sqrt(2 D) grows by 1 / sqrt(2) per
    # unit of D. The constraint has no margin unit, so the price is per unit.
    reach = Constraint("Reach", lambda x: x[0], lower=1.0)
    p = Problem(
        model=DoubleIntegrator(),
        x0=[0.0, 0.0],
        cost=Cost.TIME,
        control_lower=[-1.0],
        control_upper=[1.0],
        tf_bounds=(0.1, 10.0),
        terminal=[reach],
    )
    report = checked(solve_on_mesh(p, Guess(*rest_to_rest_guess(3.0)), mesh=10))
    assert report.passed, str(report)
    price = report.price("Reach")
    assert (price.active, price.unit) == ("at the end", "days per unit")
    assert price.value == pytest.approx(DAYS / math.sqrt(2.0), rel=1e-6)


def around_a_post(radius: float) -> Solution:
    """Cross the plane past a round obstacle at the origin, with least thrust energy."""

    def clearance(x: Sequence[Any]) -> Any:
        return x[0] * x[0] + x[1] * x[1] - radius * radius

    def margin(x: np.ndarray) -> np.ndarray:
        # In "km", taking one length unit as a thousand of them.
        return np.asarray(1e3 * (np.hypot(x[..., 0], x[..., 1]) - radius))

    post = Constraint("Post", clearance, margin_function=margin, margin_unit="km")
    p = Problem(
        model=PlanarIntegrator(),
        x0=[-1.0, 0.1, 0.0, 0.0],
        xf=[1.0, 0.1, 0.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-20.0, -20.0],
        control_upper=[20.0, 20.0],
        tf_bounds=(2.0, 2.0),
        path=[post],
    )
    t = np.linspace(0.0, 2.0, 21)
    over = np.column_stack(
        [-np.cos(math.pi * t / 2.0), 0.1 + 0.9 * np.sin(math.pi * t / 2.0), 0 * t, 0 * t]
    )
    sol = solve_on_mesh(p, Guess(t, over, np.zeros((21, 2))), mesh=40, tol=1e-11)
    assert sol.success, sol.status
    return sol


def test_keepout_price_matches_the_re_solved_cost() -> None:
    # The path must bend around the post, and a wider post costs more. The solver
    # sees the squared distance; the report states the price per unit of margin.
    radius, step = 0.5, 1e-4
    report = checked(around_a_post(radius), costate_tol=1.0)
    price = report.price("Post")
    assert price.unit == "m^2/s^3 per km"
    assert price.active != "no"
    slope = (around_a_post(radius + step).cost - around_a_post(radius - step).cost) / (2 * step)
    assert slope > 0.1
    energy_unit = (1e3 * EARTH_MOON.AU_kms2) ** 2 * EARTH_MOON.TU_s
    # A unit of radius is a thousand units of margin.
    assert price.value == pytest.approx(slope * energy_unit / 1e3, rel=1e-4)


def test_margin_rate_converts_a_squared_distance_to_km() -> None:
    # A sphere constraint is |r - c|^2 - R^2 >= 0 with its margin in km. On the
    # sphere the function changes by 2 R per length unit, the margin by LU km.
    radius = 0.16
    sphere = outside_sphere("Keepout", [1.0, 0.0, 0.0], radius, scales=EARTH_MOON)
    on_it = np.array([1.0 + radius * 0.6, radius * 0.8, 0.0, 0.1, 0.2, 0.3])
    rate = _margin_rate(sphere, _gradient(sphere, 6), on_it)
    assert rate == pytest.approx(2.0 * radius / EARTH_MOON.LU_km, rel=1e-8)
    # Without a margin function the margin is the function itself.
    plain = Constraint("Plain", lambda x: x[0] * x[0], lower=0.0)
    assert _margin_rate(plain, _gradient(plain, 6), on_it) == 1.0


# --- The best allowed control ------------------------------------------------------


def control_problem(
    cost: Cost, lower: list[float], upper: list[float], radius: float | None
) -> Problem:
    return Problem(
        model=PlanarIntegrator(),
        x0=np.zeros(4),
        cost=cost,
        control_lower=lower,
        control_upper=upper,
        control_norm_max=radius,
        tf_bounds=(1.0, 2.0),
    )


LIMITS = {
    "box": ([-1.0, -0.6], [0.8, 1.0], None),
    "ball": ([-1.0, -1.0], [1.0, 1.0], 0.9),
    "box cut by ball": ([-1.0, -0.5], [0.7, 1.0], 0.9),
}


# A cost on the final state has no integrand; test_sizing covers its thrust law.
@pytest.mark.parametrize("cost", [cost for cost in Cost if cost is not Cost.END])
@pytest.mark.parametrize("limits", list(LIMITS))
def test_hamiltonian_minimum_matches_a_search_over_the_allowed_controls(
    cost: Cost, limits: str
) -> None:
    # For each cost and each shape of allowed set, compare the minimum of
    # F(u) + q . u with the best of a dense grid of allowed controls. The grid can
    # only be worse, and by no more than the function's slope times its spacing.
    lower, upper, radius = LIMITS[limits]
    problem = control_problem(cost, lower, upper, radius)
    rng = np.random.default_rng(7)
    q = np.vstack([rng.normal(scale=1.5, size=(12, 2)), [[0.0, 0.0], [0.3, -0.2], [2.0, 0.0]]])
    axis = np.linspace(-1.0, 1.0, 401)
    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T
    allowed = np.all((grid >= lower) & (grid <= upper), axis=1)
    if radius is not None:
        allowed &= np.linalg.norm(grid, axis=1) <= radius
    grid = grid[allowed]
    minimum = _minimum_over_controls(problem, q)
    for row, value in zip(q, minimum, strict=True):
        searched = float((_running_cost(cost, grid) + grid @ row).min())
        slope = 2.0 + float(np.abs(row).sum())
        assert searched - slope * (axis[1] - axis[0]) <= value <= searched + 1e-7


# --- Inputs ------------------------------------------------------------------------


def test_report_needs_multipliers_and_control_linear_dynamics(energy: Solution) -> None:
    with pytest.raises(ValueError, match="no multipliers"):
        pontryagin_report(dataclasses.replace(energy, duals=None))

    @dataclasses.dataclass(frozen=True)
    class Drag(DoubleIntegrator):
        """Thrust that saturates: x'' = u - u^3 / 3."""

        def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
            return x[1], u[0] - u[0] * u[0] * u[0] / 3.0

    nonlinear = dataclasses.replace(
        energy, problem=dataclasses.replace(energy.problem, model=Drag())
    )
    with pytest.raises(ValueError, match="linear in the control"):
        pontryagin_report(nonlinear)


def test_report_prints_both_tables(cruise: Solution) -> None:
    text = str(checked(cruise))
    assert "PASS: the trajectory meets Pontryagin's conditions for a local optimum" in text
    assert "What each limit costs: the saving per unit it is loosened" in text
    lines = text.splitlines()
    assert lines[0].split() == ["Test", "Desired", "Value", "Status"]
    assert any(line.startswith("Speed limit") and "days per unit" in line for line in lines)
    with pytest.raises(KeyError):
        checked(cruise)["No such row"]
