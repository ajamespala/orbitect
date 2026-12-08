"""The escape reference problem re-solved: the Phase 2 gates and the Phase 3 gates."""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import propellant_mass
from orbitect.optimize import (
    Cost,
    Guess,
    Solution,
    burn_coast_guess,
    coast_guess,
    scan_burns,
    solve,
    solve_on_mesh,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.verify.benchmarks import ESCAPE_REFERENCE, SEALED_REFERENCE, escape_problem
from orbitect.verify.feasibility import FeasibilityReport, feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

from tolerances import REFERENCE_5SIG_RTOL, REFINED_MESH_COST_RTOL, SAME_MESH_COST_RTOL

DAY = float(units.days_to_nd(1.0))
MS = 1e3 * float(units.velocity_to_kms(1.0))


@pytest.fixture(scope="module")
def solution() -> Solution:
    problem = escape_problem()
    return solve(problem, burn_coast_guess(problem))


@pytest.fixture(scope="module")
def report(solution: Solution) -> FeasibilityReport:
    return feasibility_report(solution)


def test_problem_parameters_match_the_reference() -> None:
    p = escape_problem()
    keepout, disposed = p.path[0], p.terminal[0]
    # Scaled values quoted to 5 significant figures.
    np.testing.assert_allclose(p.control_upper, 3.7637e-1, rtol=REFERENCE_5SIG_RTOL)
    np.testing.assert_array_equal(p.control_lower, -p.control_upper)
    # The solver's form of a sphere constraint is |r - c|^2 - R^2, so its value at
    # the center is -R^2.
    moon = [1.0 - EARTH_MOON.mu, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert np.sqrt(-keepout.value(moon)) == pytest.approx(1.5938e-1, rel=REFERENCE_5SIG_RTOL)
    assert np.sqrt(-disposed.value(np.zeros(6))) == pytest.approx(3.8491, rel=REFERENCE_5SIG_RTOL)
    np.testing.assert_array_equal(p.x0, load_orbit("halo_l2_southern").x0)
    assert p.cost is Cost.L1_CONTROL and p.xf is None
    # The start, at apolune, is outside the keepout sphere by about 8,500 km.
    assert keepout.margin(p.x0) == pytest.approx(70_622.0 - 62_112.0, abs=5.0)
    # Both bodies' surfaces are off limits by default. With no keepout sphere the
    # Moon's own surface takes its place.
    assert [c.name for c in p.path] == ["Lunar keepout", "Earth surface"]
    bare = escape_problem(keepout_km=None)
    assert [c.name for c in bare.path] == ["Moon surface", "Earth surface"]
    assert bare.path[0].margin(p.x0) == pytest.approx(70_622.0 - 1737.4, abs=5.0)
    with pytest.raises(ValueError, match="Moon's radius"):
        escape_problem(keepout_km=1000.0)


def test_any_orbit_can_be_the_start() -> None:
    dro = load_orbit("distant_retrograde")
    by_name = escape_problem(orbit="distant_retrograde")
    np.testing.assert_array_equal(by_name.x0, dro.x0)
    np.testing.assert_array_equal(escape_problem(orbit=dro).x0, dro.x0)
    # Everything but the start is the reference problem.
    reference = escape_problem()
    np.testing.assert_array_equal(by_name.control_upper, reference.control_upper)
    assert by_name.tf_bounds == reference.tf_bounds
    assert [c.name for c in by_name.path] == [c.name for c in reference.path]
    assert by_name.path[0].name == "Lunar keepout"
    # A free departure covers the whole orbit when it never enters the sphere.
    window = escape_problem(orbit=dro, free_departure=True).departure_window
    assert window == pytest.approx((-0.5 * dro.period, 0.5 * dro.period), rel=1e-12)


def test_start_inside_the_keepout_sphere_is_refused() -> None:
    # The low lunar orbit lies about 31,000 km from the Moon, inside the sphere.
    with pytest.raises(ValueError, match="Lunar keepout"):
        escape_problem(orbit="low_prograde_eastern")
    # Without the sphere only the surfaces of the Moon and the Earth are off limits.
    open_path = escape_problem(orbit="low_prograde_eastern", keepout_km=None).path
    assert [c.name for c in open_path] == ["Moon surface", "Earth surface"]
    with pytest.raises(KeyError, match="unknown orbit"):
        escape_problem(orbit="no_such_orbit")


def test_gate_delta_v_within_5_percent_of_the_reference(solution: Solution) -> None:
    assert solution.success, solution.status
    assert solution.delta_v_ms == pytest.approx(ESCAPE_REFERENCE.delta_v_ms, rel=0.05)
    # In fact both the delta-v and the minimized cost agree to better than 1 percent.
    assert solution.delta_v_ms == pytest.approx(ESCAPE_REFERENCE.delta_v_ms, rel=0.01)
    assert solution.cost == pytest.approx(ESCAPE_REFERENCE.cost, rel=0.01)
    assert solution.control_l1 == pytest.approx(solution.cost, rel=1e-4)
    # The open solver's optimum is no worse than the published one.
    assert solution.cost <= ESCAPE_REFERENCE.cost


def test_gate_every_constraint_met_on_the_flown_trajectory(report: FeasibilityReport) -> None:
    assert report.passed, str(report)
    names = [check.name for check in report.checks]
    assert names == [
        "Initial state error",
        "Final distance from barycenter: margin at the end [km]",
        "Control bounds: smallest margin [m/s^2]",
        "Lunar keepout: smallest margin [km]",
        "Earth surface: smallest margin [km]",
        "Average position error [km]",
        "Average velocity error [m/s]",
        "Endpoint position error [km]",
        "Endpoint velocity error [m/s]",
    ]
    # The keepout sphere shapes the optimum: the flown path grazes it.
    assert abs(report["Lunar keepout"].value) < 1.0  # km, on a 62,112 km sphere


def test_gate_flown_position_error_beats_the_reference(report: FeasibilityReport) -> None:
    assert report["Average position error"].value <= ESCAPE_REFERENCE.average_position_error_km
    assert report["Endpoint position error"].value <= ESCAPE_REFERENCE.endpoint_position_error_km
    # By a wide margin: under a kilometer over 1.5 million.
    assert report["Average position error"].value < 1.0
    assert report["Endpoint position error"].value < 1.0


def test_solution_has_the_reference_structure(solution: Solution) -> None:
    # One burn at the start, on +x and -z, then a ballistic flight;
    # about 43 days to reach 1.5 million km.
    a_max = solution.problem.control_upper[0]
    burning = np.any(np.abs(solution.u) > 1e-3 * a_max, axis=1)
    assert burning[0]
    assert solution.t[burning][-1] < 3.0 * DAY
    assert np.abs(solution.u[:, 1]).max() < 1e-3 * a_max
    assert np.all(solution.u[:, 0] > -1e-3 * a_max)
    assert np.all(solution.u[:, 2] < 1e-3 * a_max)
    assert 40.0 < solution.duration_days < 46.0
    # The flight ends as it reaches 1.5 million km, not somewhere beyond.
    assert solution.problem.terminal[0].margin(solution.x[-1]) < 1.0  # km
    # Bang-off-bang: nearly every node is at a bound or at zero.
    level = np.abs(solution.u) / a_max
    assert np.mean((level < 1e-3) | (level > 1.0 - 1e-3)) > 0.97


def test_a_warm_start_from_the_answer_is_already_there(solution: Solution) -> None:
    # Re-solving the escape on its own mesh from its own answer. Warm-started
    # with the multipliers taken as zero, IPOPT needed 40 iterations here, 80
    # with mass, and over 500 on a 120-day electric escape; with multipliers it
    # estimates itself, 16. Every refinement pass starts like this, from the
    # answer before it.
    again = solve_on_mesh(solution.problem, solution.as_guess(), solution.mesh, warm_start=True)
    assert again.success
    assert again.iterations <= 25
    assert again.cost == pytest.approx(solution.cost, abs=1e-9)


def test_propellant_matches_the_reference(solution: Solution) -> None:
    # 1,000 kg at 3,000 m/s exhaust velocity: the reference gives 84.4 kg.
    assert propellant_mass(solution.delta_v_ms, 1000.0, 3000.0) == pytest.approx(
        ESCAPE_REFERENCE.propellant_kg, rel=0.01
    )


# --- Phase 3 gate: the escape meets Pontryagin's conditions ----------------------------


@pytest.fixture(scope="module")
def optimality(solution: Solution) -> PontryaginReport:
    return pontryagin_report(solution)


def test_gate_every_pontryagin_check_passes_on_the_escape(
    solution: Solution, optimality: PontryaginReport
) -> None:
    assert optimality.passed, str(optimality)
    assert [check.name for check in optimality.checks] == [
        "Costate equation: largest mismatch over an interval",
        "Hamiltonian: drift over the flight",
        "Hamiltonian: distance from the price of flight time",
        "Thrust law: largest gap to the best allowed control",
        "Transversality: costate at the end",
        "Complementarity: largest price times distance from its limit",
    ]
    # Each row with room to spare: the costates follow the CR3BP's costate
    # equation to a few parts in a hundred million per interval, and the control
    # is the Hamiltonian's minimizer to one part in a million.
    assert optimality["Costate equation"].value < 1e-7
    assert optimality["Thrust law"].value < 1e-5
    # The Hamiltonian steps at each thrust switch by an amount set by the width of
    # the mesh interval the switch takes; this is the largest of the rows.
    assert optimality["Hamiltonian: drift"].value < 5e-3
    # The final time is free and inside its limits, so the Hamiltonian should
    # equal minus the small price on flight time.
    assert optimality.hamiltonian_expected == pytest.approx(
        -solution.problem.time_tiebreak, abs=1e-8
    )


def test_escape_thrust_follows_its_switching_functions(
    solution: Solution, optimality: PontryaginReport
) -> None:
    # Per-axis fuel cost: an axis burns only while its switching function is
    # outside -1 to 1, against its sign. x burns positive, z negative, y never.
    a_max = solution.problem.control_upper[0]
    q = optimality.switching
    on = np.abs(solution.u) > 0.5 * a_max
    assert np.all(q[on[:, 0], 0] < -1.0) and np.all(q[on[:, 2], 2] > 1.0)
    assert not on[:, 1].any() and np.abs(q[:, 1]).max() < 0.6
    off = np.abs(solution.u) < 1e-3 * a_max
    assert np.abs(q[off]).max() < 1.0
    # The primer vector starts well above the threshold: the burn is not marginal.
    assert q[0, 0] == pytest.approx(-3.23, abs=0.02)
    assert q[0, 2] == pytest.approx(2.41, abs=0.02)


def test_escape_prices(optimality: PontryaginReport) -> None:
    # The trajectory grazes the keepout sphere once, near day 4.3, and that graze
    # is what the keepout costs: 0.7 m/s per 100 km of radius.
    keepout = optimality.price("Lunar keepout")
    assert keepout.active == "day 4.30"
    assert keepout.unit == "m/s per km"
    assert keepout.value == pytest.approx(0.00699, rel=0.02)
    # It never comes near the Earth, so that limit is free.
    earth = optimality.price("Earth surface")
    assert (earth.active, earth.value) == ("no", 0.0)
    # Asking for a greater final distance costs almost nothing: 9 m/s per million km.
    final = optimality.price("Final distance")
    assert final.active == "at the end"
    assert final.value == pytest.approx(9.0e-6, rel=0.02)
    # Thrust is what the answer is short of. Both burning axes are on their limits.
    x, y, z = (optimality.price(f"Thrust limit, {axis} axis") for axis in "xyz")
    assert x.active == "days 0.00 to 2.44" and z.active == "days 0.00 to 1.42"
    assert x.value == pytest.approx(232.0, rel=0.02)
    assert z.value == pytest.approx(78.0, rel=0.02)
    assert (y.active, y.value) == ("no", 0.0)
    # A velocity error at the start costs four times its size; the flight time is
    # free and inside its limits.
    assert optimality.price("Start velocity").value == pytest.approx(4.04, rel=0.02)
    assert optimality.price("Start position").value == pytest.approx(0.0213, rel=0.02)
    assert optimality.price("Shortest flight").value == 0.0
    assert optimality.price("Longest flight").value == 0.0


def test_escape_keepout_price_predicts_the_re_solved_cost(
    solution: Solution, optimality: PontryaginReport
) -> None:
    # Solve again with the keepout sphere 100 km smaller and 100 km larger. The
    # change in what the solver minimized (the cost plus the small price on flight
    # time) per km is the keepout's price.
    def minimized(keepout_km: float) -> float:
        again = solve(escape_problem(keepout_km=keepout_km), solution.as_guess())
        assert again.success, again.status
        price_on_time = again.problem.time_tiebreak * (again.t[-1] - again.t[0])
        return float((again.cost + price_on_time) * MS)

    slope = (minimized(62112.0 + 100.0) - minimized(62112.0 - 100.0)) / 200.0
    assert optimality.price("Lunar keepout").value == pytest.approx(slope, rel=0.01)


# --- Phase 3 gate: three transcriptions agree --------------------------------------


@pytest.mark.parametrize("method", ["radau", "birkhoff"])
def test_gate_three_transcriptions_agree_on_the_escape(solution: Solution, method: str) -> None:
    # The same problem from the same crude guess, transcribed with Radau and with
    # Birkhoff collocation, against the Hermite-Simpson solution. The minimized
    # cost agrees to a few parts in a hundred thousand and the delta-v, which is
    # not what was minimized, to 0.1 percent: well inside the gate's 1 percent.
    problem = escape_problem()
    other = solve(problem, burn_coast_guess(problem), mesh=30, method=method)
    assert other.success, other.status
    assert other.cost == pytest.approx(solution.cost, rel=1e-3)
    assert other.delta_v_ms == pytest.approx(solution.delta_v_ms, rel=0.01)
    assert other.delta_v_ms == pytest.approx(solution.delta_v_ms, rel=2e-3)
    assert other.duration_days == pytest.approx(solution.duration_days, abs=0.3)
    # Each needs about a quarter of the mesh intervals and flies truer still.
    assert other.mesh.size < 0.4 * solution.mesh.size
    flown = feasibility_report(other)
    assert flown.passed, str(flown)
    assert flown["Average position error"].value < 0.01  # km
    report = pontryagin_report(other)
    assert report.passed, str(report)
    # All three price the keepout sphere alike.
    assert report.price("Lunar keepout").value == pytest.approx(0.00699, rel=0.02)


# --- Phase 3 gate: escape with a vehicle that carries its mass --------------------


def test_gate_mass_changing_escape_is_solved(solution: Solution) -> None:
    # The reference vehicle with its mass in the state: 1 N from a thruster on each
    # axis, 1,000 kg, 3,000 m/s exhaust velocity.
    problem = escape_problem(exhaust_velocity_ms=3000.0)
    assert problem.model.state_dim == 7 and problem.x0[6] == 1.0
    heavy = solve(problem, burn_coast_guess(problem), mesh=30, method="radau")
    assert heavy.success, heavy.status
    flown = feasibility_report(heavy)
    assert flown.passed, str(flown)
    assert flown["Endpoint mass error"].value < 1e-8
    report = pontryagin_report(heavy)
    assert report.passed, str(report)
    # 102.9 kg of the 1,000 kg is propellant.
    spent = heavy.propellant_fraction
    assert spent is not None
    assert 1000.0 * spent == pytest.approx(102.9, rel=2e-3)
    # What was minimized is the thrust paid for, which is the propellant times
    # the exhaust velocity.
    assert heavy.cost * MS == pytest.approx(3000.0 * spent, rel=1e-6)
    # Without the mass in the model, the rocket equation applied to the same
    # vehicle's per-axis effort gives a little more: as the vehicle lightens its
    # thrust accelerates it harder, and the burn is shorter.
    estimate = propellant_mass(solution.control_l1_ms, 1000.0, 3000.0)
    assert 0.95 * estimate < 1000.0 * spent < estimate
    # The mass only falls while the thrusters fire, in the first days. Over the
    # forty-day coast the solver leaves every thruster a hair above off, which
    # adds up to less than a gram.
    days = np.asarray(units.time_to_days(heavy.t))
    np.testing.assert_allclose(heavy.x[days > 3.0, 6], heavy.x[-1, 6], atol=1e-6)
    assert np.all(np.diff(heavy.x[:, 6]) <= 1e-12)
    # The lighter vehicle prices its limits lower than the mass-agnostic one.
    assert report.price("Lunar keepout").value == pytest.approx(0.0058, rel=0.02)
    assert report.price("Start mass").value == pytest.approx(5.43, rel=0.01)


# --- The sealed escape: close the L2 corridor behind the spacecraft ---------------------------

SEALED_WINDOW_DAYS = (45.0, 51.0)


@pytest.fixture(scope="module")
def closed(solution: Solution) -> Solution:
    # The corridor-closing burn is cheaper the later it happens, so the problem
    # needs a flight-time window to have an answer. 45 to 51 days selects the
    # reference's solution, which closes the corridor near day 47. Start from the escape
    # coasted on into the window.
    low, high = SEALED_WINDOW_DAYS
    problem = escape_problem(close_corridor=True, min_days=low, max_days=high)
    return solve(problem, coast_guess(solution, 48.0 * DAY))


def test_sealed_escape_jacobi_target_matches_the_reference() -> None:
    p = escape_problem(close_corridor=True)
    assert [c.name for c in p.terminal] == [
        "Final distance from barycenter",
        "Final Jacobi constant",
    ]
    # C_min = C(L2) + 0.001, quoted to 16 digits.
    assert p.terminal[1].lower == pytest.approx(3.173160460968528, rel=1e-14)
    # The halo starts well below it: the corridor is open on departure.
    assert p.terminal[1].value(p.x0) == pytest.approx(3.0512, abs=1e-4)
    assert [c.name for c in escape_problem().terminal] == ["Final distance from barycenter"]


def test_gate_sealed_escape_delta_v_within_5_percent_of_the_reference(closed: Solution) -> None:
    assert closed.success, closed.status
    assert closed.delta_v_ms == pytest.approx(SEALED_REFERENCE.delta_v_ms, rel=0.05)
    assert closed.delta_v_ms == pytest.approx(SEALED_REFERENCE.delta_v_ms, rel=0.01)
    assert closed.cost == pytest.approx(SEALED_REFERENCE.cost, rel=0.01)
    assert closed.cost <= SEALED_REFERENCE.cost


def test_gate_sealed_escape_flown_trajectory_closes_the_corridor(closed: Solution) -> None:
    report = feasibility_report(closed)
    assert report.passed, str(report)
    assert report["Final Jacobi constant"].passed
    # The flown end state really is above L2's Jacobi constant.
    cr = CR3BP(EARTH_MOON.mu)
    c_l2 = float(cr.jacobi_constant([*cr.lagrange_points()[1], 0.0, 0.0, 0.0]))
    assert float(cr.jacobi_constant(report.x[-1])) > c_l2 + 0.99e-3
    assert report["Average position error"].value <= SEALED_REFERENCE.average_position_error_km
    assert report["Endpoint position error"].value <= SEALED_REFERENCE.endpoint_position_error_km


def test_sealed_escape_meets_pontryagins_conditions_and_prices_the_corridor(
    closed: Solution,
) -> None:
    report = pontryagin_report(closed)
    assert report.passed, str(report)
    # Closing the corridor is an end condition on the Jacobi constant, and it has
    # a price per unit of that constant. The flight-time window does not bind.
    jacobi = report.price("Final Jacobi constant")
    assert (jacobi.active, jacobi.unit) == ("at the end", "m/s per unit")
    assert jacobi.value > 0.0
    assert report.price("Longest flight").value == 0.0
    # The late burn is on +y, where that axis's switching function dips below -1.
    days = np.asarray(units.time_to_days(closed.t))
    late = (days > 46.0) & (closed.u[:, 1] > 0.5 * closed.problem.control_upper[1])
    assert late.any() and np.all(report.switching[late, 1] < -1.0)


def test_sealed_escape_adds_one_late_burn_to_the_escape(
    solution: Solution, closed: Solution
) -> None:
    # The same departure burn, then a short burn on +y near
    # day 47 that slows the spacecraft in the rotating frame and raises its
    # Jacobi constant.
    a_max = closed.problem.control_upper[0]
    days = np.asarray(units.time_to_days(closed.t))
    burning = np.any(np.abs(closed.u) > 1e-3 * a_max, axis=1)
    early, late = burning & (days < 10.0), burning & (days >= 10.0)
    assert days[early].max() < 3.0
    assert days[late].min() > 45.0 and days[late].max() < 49.0
    assert np.abs(closed.u[late][:, [0, 2]]).max() < 1e-3 * a_max
    assert np.all(closed.u[late, 1] > 0.0)
    # Closing the corridor costs a few percent more than leaving it open.
    extra = closed.cost - solution.cost
    assert 0.015 < extra < 0.025


# --- A different cost on the same problem -------------------------------------------


def test_minimizing_thrust_energy_trades_delta_v_for_a_gentler_burn(solution: Solution) -> None:
    # The reference problem with the cost switched to thrust energy, flights capped
    # at 50 days. The answer must beat the reference solution on energy and cannot
    # beat it on the per-axis effort that solution minimized.
    problem = escape_problem(max_days=50.0, cost=Cost.CONTROL_ENERGY)
    gentle = solve(problem, solution.as_guess())
    assert gentle.success, gentle.status
    assert feasibility_report(gentle).passed
    assert gentle.control_energy < 0.9 * solution.control_energy
    assert gentle.control_l1 > solution.control_l1
    assert gentle.measures()["minimized"] == "Thrust energy"
    assert gentle.control_energy_m2s3 == pytest.approx(0.1373, rel=0.01)
    assert gentle.delta_v_ms == pytest.approx(272.2, rel=0.01)


# --- Beyond the reference: one engine, and a free point of departure ------------------
#
# These are new results, not reproductions, so the numbers asserted are this
# project's own, to 1 percent. Flights are capped at 50 days, like the reference's.

CAP_DAYS = 50.0


@pytest.fixture(scope="module")
def free_start(solution: Solution) -> Solution:
    problem = escape_problem(max_days=CAP_DAYS, free_departure=True)
    return solve(problem, solution.as_guess())


@pytest.fixture(scope="module")
def one_engine(free_start: Solution) -> Solution:
    problem = escape_problem(max_days=CAP_DAYS, free_departure=True, single_thruster=True)
    return solve(problem, free_start.as_guess())


def test_departure_window_is_the_part_of_the_halo_outside_the_keepout_sphere() -> None:
    p = escape_problem(free_departure=True)
    assert p.departure_window is not None
    early, late = (float(units.time_to_days(v)) for v in p.departure_window)
    # The halo is symmetric about apolune and leaves the sphere 1.31 days either side.
    assert late == pytest.approx(1.3144, abs=1e-4)
    assert early == pytest.approx(-late, abs=1e-6)
    keepout = p.path[0]
    for phase in p.departure_window:
        assert keepout.margin(p.start_state(phase)) == pytest.approx(0.0, abs=1e-3)  # km
    # Without the sphere the whole orbit is open: half a period either side.
    whole = escape_problem(free_departure=True, keepout_km=None).departure_window
    assert whole is not None
    assert whole[1] == pytest.approx(0.5 * load_orbit("halo_l2_southern").period, rel=1e-14)
    assert escape_problem().departure_window is None


def test_a_free_start_leaves_early_and_costs_much_less(
    solution: Solution, free_start: Solution
) -> None:
    assert free_start.success, free_start.status
    assert feasibility_report(free_start).passed
    # Same vehicle and cost as the reference; only the starting point is freed.
    assert free_start.cost == pytest.approx(0.1561, rel=0.01)
    assert free_start.delta_v_ms == pytest.approx(157.4, rel=0.01)
    assert free_start.delta_v_ms < 0.65 * solution.delta_v_ms
    # It leaves as early as the keepout sphere allows, 1.31 days before apolune,
    # on the sphere and still climbing away from the Moon.
    window = free_start.problem.departure_window
    assert window is not None
    assert free_start.departure_phase == pytest.approx(window[0], abs=1e-6)
    start = free_start.x[0]
    assert free_start.problem.path[0].margin(start) == pytest.approx(0.0, abs=0.5)  # km
    from_moon = start[:3] - np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])
    assert from_moon @ start[3:] > 0.0


def test_a_free_start_is_priced_by_the_edge_of_its_window(free_start: Solution) -> None:
    # Leaving earlier still would be cheaper: the window's early edge, where the
    # halo crosses the keepout sphere, is what stops it. The report prices it.
    report = pontryagin_report(free_start)
    assert report.passed, str(report)
    assert report["Transversality: point of departure"].passed
    early = report.price("Earliest departure")
    assert early.active == "yes" and early.unit == "m/s per day"
    assert early.value > 10.0
    assert report.price("Latest departure").value == 0.0


@pytest.mark.slow
def test_one_engine_from_a_free_start_meets_pontryagins_conditions(one_engine: Solution) -> None:
    # Delta-v cost with a limit on the thrust's magnitude: the engine burns while
    # the primer vector is longer than 1, and points along it.
    report = pontryagin_report(one_engine)
    assert report.passed, str(report)
    size = np.linalg.norm(one_engine.u, axis=1)
    a_max = one_engine.problem.control_norm_max
    assert a_max is not None
    burning = size > 0.5 * a_max
    primer = -report.switching
    assert np.all(np.linalg.norm(primer[burning], axis=1) > 1.0)
    cosine = np.sum(primer[burning] * one_engine.u[burning], axis=1) / (
        np.linalg.norm(primer[burning], axis=1) * size[burning]
    )
    np.testing.assert_allclose(cosine, 1.0, atol=1e-4)
    assert report.price("Thrust limit, magnitude").value > 0.0


@pytest.mark.slow
def test_a_single_one_newton_engine_works_from_a_free_start(one_engine: Solution) -> None:
    # From the fixed apolune start the solver finds no trajectory for this
    # vehicle; with the start freed it does.
    assert one_engine.success, one_engine.status
    report = feasibility_report(one_engine)
    assert report.passed, str(report)
    assert report["Thrust magnitude"].passed
    a_max = one_engine.problem.control_norm_max
    assert a_max == pytest.approx(3.7637e-1, rel=REFERENCE_5SIG_RTOL)
    assert np.linalg.norm(one_engine.u, axis=1).max() <= a_max * (1.0 + 1e-7)
    assert one_engine.delta_v_ms == pytest.approx(135.9, rel=0.01)
    # The solver's cost is the delta-v, up to how the direction turns between nodes.
    assert one_engine.cost * EARTH_MOON.VU_kms * 1e3 == pytest.approx(
        one_engine.delta_v_ms, rel=1e-3
    )


@pytest.mark.slow
def test_one_engine_at_equal_peak_thrust_beats_the_per_axis_answer(solution: Solution) -> None:
    # The reference solution thrusts at 1.41 times a_max while two axes fire. One
    # engine allowed that same peak, minimizing delta-v from the same fixed start,
    # needs about 229 m/s where the per-axis solution spends 265.
    problem = escape_problem(
        max_days=CAP_DAYS, single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3
    )
    sol = solve(problem, solution.as_guess())
    assert sol.success, sol.status
    assert feasibility_report(sol).passed
    assert sol.delta_v_ms == pytest.approx(228.9, rel=0.01)
    assert sol.delta_v_ms < 0.9 * solution.delta_v_ms


# --- Instant burns: the least any engine could spend ----------------------------


@pytest.mark.slow
@pytest.mark.parametrize("single", [True, False], ids=["one engine", "thruster per axis"])
def test_instant_burns_set_the_floor_for_the_escape(solution: Solution, single: bool) -> None:
    # With thrust to spare the whole burn collapses into one kick at departure.
    # The one-engine problem has a second local optimum, a 398 m/s kick, and a
    # single solve can land on either depending on the mesh and the machine. The
    # solver runs instant burns from several starts and keeps the cheapest.
    problem = escape_problem(impulsive=True, single_thruster=single)
    sol = solve(problem, solution.as_guess(), mesh=30, method="radau")
    assert sol.success, sol.status
    flown = feasibility_report(sol)
    assert flown.passed, str(flown)
    optimal = pontryagin_report(sol)
    assert optimal.passed, str(optimal)
    ((when, change),) = sol.burns()
    assert when == pytest.approx(0.0, abs=1e-9)
    if single:
        # One engine: 163.6 m/s, mostly along +x and down. Finite thrust from the
        # same start needs 229 m/s at 1.41 N and cannot do it at all at 1 N.
        assert sol.delta_v_ms == pytest.approx(163.6, rel=2e-3)
        assert propellant_mass(sol.delta_v_ms, 1000.0, 3000.0) == pytest.approx(53.1, abs=0.1)
        assert change[0] > 0.0 > change[2]
    else:
        # A thruster per axis: one kick along +x of 178.9 m/s, where 1 N on each
        # axis spends 337 m/s of per-axis effort.
        assert sol.control_l1_ms == pytest.approx(178.9, rel=2e-3)
        assert sol.control_l1_ms < 0.6 * solution.control_l1_ms
        np.testing.assert_allclose(change[1:] * MS, 0.0, atol=1e-3)
    # The keepout sphere still shapes the path, and has a price.
    assert optimal.price("Lunar keepout").value > 0.0
    with pytest.raises(ValueError, match="carry no mass"):
        escape_problem(impulsive=True, exhaust_velocity_ms=3000.0)


@pytest.mark.slow
def test_one_engine_with_its_mass_spends_a_little_less_than_the_rocket_equation(
    one_engine: Solution,
) -> None:
    # A single 1 N engine from a free start, with the mass in the model. The
    # starting point is the answer without mass, given the mass history the
    # rocket equation implies and its acceleration turned into thrust.
    problem = escape_problem(
        max_days=CAP_DAYS, free_departure=True, single_thruster=True, exhaust_velocity_ms=3000.0
    )
    exhaust = problem.model.exhaust_velocity  # type: ignore[attr-defined]
    size = np.linalg.norm(one_engine.u, axis=1)
    spent = np.concatenate(
        [[0.0], np.cumsum(0.5 * np.diff(one_engine.t) * (size[:-1] + size[1:]))]
    )
    mass = np.exp(-spent / exhaust)
    start = Guess(
        one_engine.t,
        np.column_stack([one_engine.x, mass]),
        one_engine.u * mass[:, None],
        one_engine.departure_phase,
    )
    # Start on the mesh the answer without mass was refined to.
    sol = solve(problem, start, mesh=start.mesh)
    assert sol.success, sol.status
    assert feasibility_report(sol).passed
    assert pontryagin_report(sol).passed
    kilograms = 1000.0 * sol.propellant_fraction
    by_rocket_equation = propellant_mass(one_engine.delta_v_ms, 1000.0, 3000.0)
    assert by_rocket_equation == pytest.approx(44.3, abs=0.1)
    assert kilograms == pytest.approx(44.1, abs=0.1)
    assert kilograms < by_rocket_equation


# --- Propellant on board --------------------------------------------------------------------


def test_propellant_on_board_is_a_limit_on_the_final_mass() -> None:
    from orbitect.verify.benchmarks import propellant_on_board

    problem = escape_problem(exhaust_velocity_ms=3000.0, propellant_kg=150.0)
    tank = problem.terminal[-1]
    assert tank.name == "Propellant on board" and tank.lower == pytest.approx(0.85)
    # Its margin is the propellant left, in kg.
    assert tank.margin(np.append(problem.x0[:6], 0.90)) == pytest.approx(50.0)
    assert tank.margin(np.append(problem.x0[:6], 0.80)) == pytest.approx(-50.0)
    # Only the share of the vehicle matters to the solver.
    twice = escape_problem(exhaust_velocity_ms=3000.0, propellant_kg=300.0, initial_mass_kg=2000.0)
    assert twice.terminal[-1].lower == pytest.approx(0.85)
    assert escape_problem(power_w=3000.0, propellant_kg=50.0).terminal[-1].lower == pytest.approx(
        0.95
    )
    assert "Propellant on board" not in [c.name for c in escape_problem().terminal]
    with pytest.raises(ValueError, match="carries its mass"):
        escape_problem(propellant_kg=100.0)
    with pytest.raises(ValueError, match="less than initial_mass_kg"):
        escape_problem(exhaust_velocity_ms=3000.0, propellant_kg=1000.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        propellant_on_board(1.2)
    assert propellant_on_board(0.1).margin(np.array([0.0, 0.95])) == pytest.approx(0.05)


@pytest.mark.slow
def test_direct_end_the_tank_is_respected_priced_and_enforced() -> None:
    # The reference vehicle with its mass needs 102.9 kg. A 200 kg tank changes
    # nothing and costs nothing; a 95 kg tank cannot do it, and the solver
    # says so instead of overspending.
    plain = escape_problem(exhaust_velocity_ms=3000.0)
    free = solve(plain, burn_coast_guess(plain), mesh=30, method="radau")
    assert free.success, free.status
    needed_kg = 1000.0 * (1.0 - free.x[-1, -1])
    assert needed_kg == pytest.approx(102.9, abs=0.2)

    # Both tanks are solved once more on the free solve's refined mesh, from its
    # answer, so the two programs differ only by a limit that is not reached.
    # Comparing against the refining solve itself would mix in the mesh: two
    # refinements of this problem have landed 1.3e-4 apart between machines.
    # Warm, so each stays on that answer: a cold start can settle on a nearby
    # one that dips into the keepout sphere between the nodes of this mesh.
    on_mesh = {"mesh": free.mesh, "method": "radau", "warm_start": True}
    same = solve_on_mesh(plain, free.as_guess(), **on_mesh)
    roomy = solve_on_mesh(
        escape_problem(exhaust_velocity_ms=3000.0, propellant_kg=200.0),
        free.as_guess(),
        **on_mesh,
    )
    assert same.success and roomy.success
    assert roomy.cost == pytest.approx(same.cost, rel=SAME_MESH_COST_RTOL)
    assert roomy.cost == pytest.approx(free.cost, rel=REFINED_MESH_COST_RTOL)
    flown = feasibility_report(roomy)
    assert flown.passed
    assert flown["Propellant on board"].value == pytest.approx(200.0 - needed_kg, abs=0.2)
    price = pontryagin_report(roomy).price("Propellant on board")
    assert price.active == "no" and price.value == 0.0

    short = solve(
        escape_problem(exhaust_velocity_ms=3000.0, propellant_kg=95.0),
        free.as_guess(),
        mesh=30,
        method="radau",
        max_seconds=120.0,
    )
    assert not short.success


def test_low_energy_end_a_small_tank_is_enough_for_a_small_burn() -> None:
    # No keepout sphere: the 0.5 m/s disposal needs 0.17 kg of 1,000 at 3,000
    # m/s. A 1 kg tank lets it through; a 0.05 kg tank does not, and the scan
    # reports no arrival instead of a flight that overspends.
    ms = float(units.velocity_to_nd(1e-3))
    waits = np.linspace(0.0, load_orbit("halo_l2_southern").period, 8, endpoint=False)
    vehicle = {"keepout_km": None, "max_days": 150.0, "exhaust_velocity_ms": 3000.0}
    vehicle["single_thruster"] = True
    enough = scan_burns(escape_problem(propellant_kg=1.0, **vehicle), [0.5 * ms], waits)
    too_little = scan_burns(escape_problem(propellant_kg=0.05, **vehicle), [0.5 * ms], waits)
    assert enough.arrivals()
    best = enough.cheapest()
    spent_kg = 1000.0 * (1.0 - enough.guess(best).x[-1, -1])
    assert spent_kg == pytest.approx(0.17, abs=0.02)
    assert not too_little.arrivals()
