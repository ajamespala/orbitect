"""Multiple shooting: arcs flown by the propagator and made to join."""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.progress import ProgressUpdate
from orbitect.models.thrust import ImpulsiveControl, ThrustWithMass
from orbitect.models.two_body import TwoBody
from orbitect.optimize import (
    TIMED_OUT,
    Constraint,
    Cost,
    EndCost,
    Guess,
    Problem,
    scan_burns,
    solve,
)
from orbitect.optimize.multishoot import (
    ShootingSolution,
    _Transcription,
    shooting_mesh,
    solve_shooting,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report

from toy_models import DoubleIntegrator, FreeParticle, FreePlane

MS = float(units.velocity_to_nd(1e-3))
HALO = load_orbit("halo_l2_southern")


# --- Two transfers with closed-form answers -----------------------------------------
# A hop of length L in time T in free space, rest to rest: a burn of L / T at
# each end. And the Hohmann transfer between circular orbits of radius 1 and R.
L, T = 1.0, 3.0
R = 1.5
FIRST = math.sqrt(2.0 * R / (1.0 + R)) - 1.0
SECOND = math.sqrt(1.0 / R) * (1.0 - math.sqrt(2.0 / (1.0 + R)))
HALF_ORBIT = math.pi * (0.5 * (1.0 + R)) ** 1.5


def hop(cost: Cost = Cost.DELTA_V) -> tuple[Problem, Guess]:
    problem = Problem(
        model=ImpulsiveControl(FreeParticle()),
        x0=[0.0, 0.0],
        xf=[L, 0.0],
        cost=cost,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(T, T),
    )
    t = np.linspace(0.0, T, 11)
    return problem, Guess(t, np.column_stack([L * t / T, np.zeros(11)]), np.zeros((11, 1)))


def hohmann(free_time: bool) -> tuple[Problem, Guess]:
    """Pose the transfer with the time free and a point to reach, or fixed and an orbit."""
    x0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    settings: dict = {
        "model": ImpulsiveControl(TwoBody()),
        "x0": x0,
        "cost": Cost.DELTA_V,
        "control_lower": -np.ones(3),
        "control_upper": np.ones(3),
    }
    if free_time:
        settings |= {
            "xf": [-R, 0.0, 0.0, 0.0, -math.sqrt(1.0 / R), 0.0],
            "tf_bounds": (0.5 * HALF_ORBIT, 2.0 * HALF_ORBIT),
        }
    else:
        orbit = [
            ("Radius", lambda x: x[0] ** 2 + x[1] ** 2 + x[2] ** 2, R**2),
            ("Radial speed", lambda x: x[0] * x[3] + x[1] * x[4] + x[2] * x[5], 0.0),
            ("Speed", lambda x: x[3] ** 2 + x[4] ** 2 + x[5] ** 2, 1.0 / R),
        ]
        settings |= {
            "terminal": [Constraint(name, g, lower=at, upper=at) for name, g, at in orbit],
            "tf_bounds": (HALF_ORBIT, HALF_ORBIT),
        }
    # The guess coasts on the inner orbit; with the time free, a fifth too long.
    span = (1.2 if free_time else 1.0) * HALF_ORBIT
    t = np.linspace(0.0, span, 41)
    coast = propagate(TwoBody(), x0, (0.0, span), t_eval=t)
    return Problem(**settings), Guess(t, coast.x, np.zeros((41, 3)))


def flies(solution: ShootingSolution) -> None:
    """Fly the answer in one piece, looking 200 times along every arc."""
    assert solution.success, solution.status
    report = feasibility_report(solution, samples=200)
    assert report.passed, str(report)


@pytest.fixture(scope="module")
def direct_guess() -> Guess:
    """A direct exit from the reference halo: a burn of 250 m/s or so at apolune."""
    scan = scan_burns(
        escape_problem(max_days=60.0),
        np.array([250.0, 275.0, 300.0]) * MS,
        [0.0],
        directions=[[1, 0, -1], [1, 0, 0], [0, 0, -1]],
    )
    return scan.guess(scan.cheapest())


# --- The equations: every slope against finite differences -------------------------


@pytest.mark.parametrize(
    ("settings", "form"),
    [
        ({"single_thruster": True, "exhaust_velocity_ms": 3000.0}, "throttle"),
        ({"free_departure": True}, "split"),
        ({"cost": Cost.CONTROL_ENERGY}, "plain"),
        ({"impulsive": True, "free_departure": True}, "split"),
        ({"impulsive": True, "single_thruster": True}, "throttle"),
    ],
    ids=["one engine with mass", "per axis, free start", "energy", "burns", "one-engine burns"],
)
def test_slopes_of_the_shooting_equations_match_finite_differences(
    direct_guess: Guess, settings: dict, form: str
) -> None:
    # Every form the unknowns take: a size and a direction, two parts that
    # cannot be negative, and the control itself; a thrust held over an arc and
    # a burn at a node; with the vehicle's mass and with a free start.
    problem = escape_problem(max_days=60.0, **settings)
    guess = direct_guess
    if problem.model.state_dim == 7:
        mass = np.linspace(1.0, 0.9, guess.t.size)
        guess = Guess(guess.t, np.column_stack([guess.x, mass]), guess.u)
    work = _Transcription(problem, np.array([0.0, 0.02, 0.1, 0.4, 1.0]), 2, 1e-12, 1e-14)
    assert work.form == form
    rng = np.random.default_rng(3)
    z = work.start(guess)
    z = z + 1e-3 * rng.standard_normal(work.size) * (np.abs(z) > 0)
    if form != "plain":
        z[work.first_control :] = np.abs(z[work.first_control :]) + 1e-3
    z = np.clip(z, work.limits.lb + 1e-4, work.limits.ub - 1e-4)
    value = work.evaluate(z)
    rows, jac, gradient = value["g"].copy(), value["g_jac"].copy(), value["gradient"].copy()
    assert jac.shape == (rows.size, work.size)
    step = 1e-6
    worst = worst_cost = 0.0
    for j in range(work.size):
        d = np.zeros(work.size)
        d[j] = step
        ahead = work.evaluate(z + d)
        ahead_rows, ahead_cost = ahead["g"].copy(), ahead["objective"]
        behind = work.evaluate(z - d)
        slope = (ahead_rows - behind["g"]) / (2 * step)
        worst = max(worst, float(np.abs(slope - jac[:, j]).max()))
        worst_cost = max(
            worst_cost, abs((ahead_cost - behind["objective"]) / (2 * step) - gradient[j])
        )
    # Measured 6e-8 against entries of up to 53, and 3e-11 for the cost.
    assert worst < 1e-6 * np.abs(jac).max()
    assert worst_cost < 1e-8


# --- Known answers, direct and high-thrust -------------------------------------------


def test_hop_in_free_space_is_a_burn_at_each_end() -> None:
    problem, guess = hop()
    sol = solve_shooting(problem, guess, np.linspace(0.0, 1.0, 5))
    flies(sol)
    assert sol.cost == pytest.approx(2.0 * L / T, abs=1e-9)
    (first, leave), (last, arrive) = sol.burns()
    assert (first, last) == pytest.approx((0.0, T))
    assert (leave[0], arrive[0]) == pytest.approx((L / T, -L / T), abs=1e-9)
    assert sol.defect < 1e-9 and sol.optimality < 1e-6


def test_hohmann_transfer_in_a_given_time() -> None:
    # From a coast on the inner orbit the solver must find two burns among the
    # five nodes where it may burn, their sizes and their directions.
    sol = solve_shooting(*hohmann(free_time=False), np.linspace(0.0, 1.0, 5))
    flies(sol)
    assert sol.cost == pytest.approx(FIRST + SECOND, abs=1e-7)
    (first, leave), (last, arrive) = sol.burns()
    assert (first, last) == pytest.approx((0.0, HALF_ORBIT), abs=1e-9)
    np.testing.assert_allclose(leave, [0.0, FIRST, 0.0], atol=1e-6)
    assert np.linalg.norm(arrive) == pytest.approx(SECOND, abs=1e-6)


def test_hohmann_transfer_with_the_time_left_to_the_solver() -> None:
    # The guess coasts a fifth too long. An idle burn keeps the direction it
    # was given, and a wrong one hides a cheaper answer: the solver stops at a
    # transfer a fifth dearer unless it asks, at every idle node, whether a
    # burn in any direction would pay. That question is the primer vector's.
    sol = solve_shooting(*hohmann(free_time=True), np.linspace(0.0, 1.0, 5))
    flies(sol)
    # The small price on flight time ends the flight a little early.
    assert sol.cost == pytest.approx(FIRST + SECOND, abs=5e-6)
    assert sol.tf == pytest.approx(HALF_ORBIT, rel=1e-3)
    assert len(sol.burns()) == 2


def test_the_vehicles_mass_obeys_the_rocket_equation() -> None:
    # The same hop with an engine of limited thrust, with and without the
    # vehicle's mass. Thrust is held over each arc, and the outer arcs are where
    # the two burns go.
    exhaust = 4.0
    mesh = np.array([0.0, 0.1, 0.9, 1.0])

    def pose(model: object, x0: list[float], xf: list[float]) -> Problem:
        return Problem(
            model=model,
            x0=x0,
            xf=xf,
            cost=Cost.DELTA_V,
            control_lower=[-5.0],
            control_upper=[5.0],
            tf_bounds=(T, T),
        )

    t = np.linspace(0.0, T, 11)
    path = np.column_stack([L * t / T, np.zeros(11)])
    plain = solve_shooting(
        pose(DoubleIntegrator(), [0.0, 0.0], [L, 0.0]),
        Guess(t, path, np.zeros((11, 1))),
        mesh,
    )
    flies(plain)
    # Two burns of 0.1 T each, a coast between: the speed v on the coast
    # satisfies L = v (T - 0.1 T), and the delta-v is 2 v.
    cruise = L / (0.9 * T)
    assert plain.cost == pytest.approx(2.0 * cruise, abs=1e-8)
    np.testing.assert_allclose(plain.u[:3, 0], [cruise / 0.3, 0.0, -cruise / 0.3], atol=1e-7)

    heavy = solve_shooting(
        pose(ThrustWithMass(FreeParticle(), exhaust), [0.0, 0.0, 1.0], [L, 0.0, math.nan]),
        Guess(t, np.column_stack([path, np.ones(11)]), np.zeros((11, 1))),
        mesh,
    )
    flies(heavy)
    # What the engine pays for is thrust per unit of initial mass, and its sum
    # is the propellant spent times the exhaust velocity, exactly.
    final_mass = heavy.x[-1, -1]
    assert heavy.cost == pytest.approx(exhaust * (1.0 - final_mass), rel=1e-9)
    # The velocity changes are those of the rocket equation.
    speeds = np.abs(np.diff(heavy.x[:, 1]))
    assert final_mass == pytest.approx(math.exp(-speeds.sum() / exhaust), rel=1e-9)
    # A lighter vehicle answers the same thrust more, so it asks for less.
    assert heavy.cost < plain.cost
    assert speeds.sum() == pytest.approx(plain.cost, rel=0.02)


# --- Where the nodes go ---------------------------------------------------------------


def test_nodes_are_placed_by_how_much_an_arc_grows_a_change(direct_guess: Guess) -> None:
    problem = escape_problem(max_days=60.0)
    coarse = shooting_mesh(problem, direct_guess, growth=1000.0)
    fine = shooting_mesh(problem, direct_guess, growth=30.0)
    for mesh in (coarse, fine):
        assert mesh[0] == 0.0 and mesh[-1] == 1.0 and np.all(np.diff(mesh) > 0.0)
    assert fine.size > coarse.size
    # The guess burns from its start for about three days, ramping up and
    # down. Where the thrust comes on and goes off are nodes, to within a step
    # of the guess, and more arcs for the burn cut it evenly.
    burning = np.flatnonzero(np.linalg.norm(direct_guess.u, axis=1) > 0.0)
    on, off = direct_guess.mesh[burning[0]], direct_guess.mesh[burning[-1]]
    assert units.time_to_days(off * (direct_guess.t[-1] - direct_guess.t[0])) > 2.0
    begin, end = coarse[1], coarse[2]
    assert abs(begin - on) < 5e-4 and abs(end - off) < 5e-4
    cut = shooting_mesh(problem, direct_guess, growth=1000.0, burn_arcs=4)
    assert cut.size == coarse.size + 3
    for share in (0.25, 0.5, 0.75):
        assert np.abs(cut - (begin + share * (end - begin))).min() < 1e-12
    # Too few arcs are made up by halving the widest.
    assert shooting_mesh(problem, direct_guess, growth=1e9, min_arcs=6).size == 7
    with pytest.raises(ValueError, match="growth"):
        shooting_mesh(problem, direct_guess, growth=1.0)
    with pytest.raises(ValueError, match="max_arcs"):
        shooting_mesh(problem, direct_guess, growth=1.5, max_arcs=5)
    with pytest.raises(ValueError, match="burn_arcs"):
        shooting_mesh(problem, direct_guess, burn_arcs=0)


# --- The direct exit, with and without the keepout sphere ---------------------------


@pytest.mark.slow
@pytest.mark.parametrize("keepout", [True, False], ids=["keepout sphere", "no keepout"])
def test_direct_exit_with_instant_burns(direct_guess: Guess, keepout: bool) -> None:
    # One engine, burns that act in an instant, from the halo's apolune. The
    # sphere's answer is the reference value for this problem.
    limits = {} if keepout else {"keepout_km": None}
    problem = escape_problem(max_days=60.0, impulsive=True, single_thruster=True, **limits)
    sol = solve_shooting(problem, direct_guess)
    flies(sol)
    ((when, change),) = sol.burns()
    assert when == pytest.approx(0.0, abs=1e-9)
    if keepout:
        assert sol.delta_v_ms == pytest.approx(163.6, rel=2e-3)
        assert change[0] > 0.0 > change[2]
        # The path touches the sphere, and holds it between the nodes too: the
        # solver looked along every arc and added points where it had cut in.
        report = feasibility_report(sol, samples=400)
        assert report["Lunar keepout"].passed
        assert report["Lunar keepout"].value < 10.0
    else:
        # Without the sphere the same exit is 14 m/s cheaper: the sphere's price.
        assert sol.delta_v_ms == pytest.approx(149.2, rel=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_direct_exit_with_an_engine_of_limited_thrust(direct_guess: Guess, mass: bool) -> None:
    # One 1.41 N engine on 1,000 kg, with the keepout sphere, with and without
    # the mass it burns. The burn lasts two days and turns as it goes, so it is
    # cut into four arcs of held thrust. Collocation, with hundreds of nodes,
    # finds 229.0 m/s without the mass and 217.6 with it.
    vehicle = {"exhaust_velocity_ms": 3000.0} if mass else {}
    problem = escape_problem(
        max_days=60.0, single_thruster=True, a_max_ms2=math.sqrt(2.0) * 1e-3, **vehicle
    )
    mesh = shooting_mesh(problem, direct_guess, burn_arcs=4)
    assert mesh.size - 1 == 7
    sol = solve_shooting(problem, direct_guess, mesh)
    flies(sol)
    assert sol.delta_v_ms == pytest.approx(218.0 if mass else 229.3, rel=2e-3)
    # Within a fifth of a percent of collocation, and never below it: held
    # thrust is a coarser control.
    reference = 217.65 if mass else 229.00
    assert 0.0 <= sol.delta_v_ms / reference - 1.0 < 2e-3
    if mass:
        # 7.3% of the vehicle is spent, and the cost is that propellant times
        # the exhaust velocity.
        spent = 1.0 - sol.x[-1, -1]
        assert spent == pytest.approx(0.0727, abs=2e-4)
        assert spent == pytest.approx(sol.cost / problem.model.exhaust_velocity, rel=1e-6)


# --- The long, low-energy end --------------------------------------------------------
# Two flights that ride the halo's instability for weeks, found by a burn scan.
# Each multiplies a change at its burn many thousands of times by its end, and
# collocation started from either runs out of iterations.


@pytest.mark.slow
def test_a_56_day_low_energy_departure_is_refined_to_a_local_optimum() -> None:
    # A 5 m/s burn half a revolution in, then 56 days of coasting. No keepout
    # sphere: the halo passes inside it on every revolution.
    base = escape_problem(keepout_km=None, max_days=100.0)
    scan = scan_burns(base, [5.0 * MS], [0.5 * HALO.period])
    seed = scan.cheapest()
    assert units.time_to_days(seed.flight_time) == pytest.approx(55.8, abs=0.1)
    problem = escape_problem(
        keepout_km=None, max_days=60.0, impulsive=True, single_thruster=True
    ).replace(time_tiebreak=0.0)
    sol = solve_shooting(problem, scan.guess(seed))
    # A local optimum that the propagator flies in one piece from its start.
    flies(sol)
    assert sol.status.startswith("local optimum")
    assert sol.defect < 1e-9 and sol.optimality < 1e-3
    # One burn at perilune, where the manifold says a burn is worth most, of
    # 3.23 m/s: a third less than the seed's, for the same 56 days.
    ((when, _),) = sol.burns()
    assert units.time_to_days(when) == pytest.approx(3.22, abs=0.02)
    assert sol.delta_v_ms == pytest.approx(3.230, rel=2e-3)
    assert sol.delta_v_ms < 0.7 * seed.delta_v / MS
    assert units.time_to_days(sol.tf) == pytest.approx(55.8, abs=0.2)
    # No arc multiplies a change by more than a few thousand, where the whole
    # flight multiplies it by hundreds of thousands.
    assert sol.growth < 5e3
    # Stated for a vehicle: 1,000 kg at an exhaust velocity of 3,000 m/s.
    kilograms = 1000.0 * (1.0 - math.exp(-sol.delta_v_ms / 3000.0))
    assert kilograms == pytest.approx(1.076, abs=0.005)
    summary = sol.summary()
    assert summary["arcs"] == sol.t.size - 1
    assert summary["defect_km"] < 1e-3 and summary["defect_ms"] < 1e-6
    assert summary["converged"] and len(summary["burns"]) == 1


@pytest.mark.slow
def test_a_42_day_departure_past_the_moon_is_refined_to_a_local_optimum() -> None:
    # A 50 m/s burn, then 42 days with one close lunar pass: the second seed.
    base = escape_problem(keepout_km=None, max_days=150.0)
    waits = np.linspace(0.0, HALO.period, 16, endpoint=False)
    scan = scan_burns(base, [50.0 * MS], waits)
    seed = min(scan.arrivals(), key=lambda candidate: candidate.flight_time)
    assert units.time_to_days(seed.flight_time) == pytest.approx(41.8, abs=0.1)
    guess = scan.guess(seed)
    problem = escape_problem(
        keepout_km=None, max_days=60.0, impulsive=True, single_thruster=True
    ).replace(time_tiebreak=0.0)
    sol = solve_shooting(problem, guess, shooting_mesh(problem, guess, growth=300.0))
    flies(sol)
    # One burn at perilune again, 13.3 m/s where the seed spent 50.
    ((when, _),) = sol.burns()
    assert units.time_to_days(when) == pytest.approx(3.22, abs=0.02)
    assert sol.delta_v_ms == pytest.approx(13.30, rel=2e-3)
    assert units.time_to_days(sol.tf) == pytest.approx(42.5, abs=0.2)
    # It stays off the Moon, 870 km and more above the surface.
    assert feasibility_report(sol, samples=200)["Moon surface"].value > 800.0


@pytest.mark.slow
@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_a_long_departure_with_an_engine_of_limited_thrust(mass: bool) -> None:
    # The same kind of flight for the vehicle the scan flew: one 1 N engine on
    # 1,000 kg, with and without the mass it burns. Thrust is held over each
    # arc. One pass is allowed, which keeps the test to seconds: the answer
    # joins and flies and is cheaper than the seed, and the solver says plainly
    # that it had not finished. Three passes reach 3.90 m/s either way. The scan
    # burns along the velocity, so the seed is the same flight with the mass
    # and without it.
    vehicle = {"exhaust_velocity_ms": 3000.0} if mass else {}
    wide = escape_problem(
        keepout_km=None, max_days=100.0, single_thruster=True, **vehicle
    ).replace(time_tiebreak=0.0)
    scan = scan_burns(wide, [5.0 * MS], np.linspace(0.4, 0.6, 9) * HALO.period)
    seed = scan.cheapest()
    days = float(units.time_to_days(seed.flight_time))
    assert days == pytest.approx(55.8, abs=0.1)
    problem = wide.replace(tf_bounds=(wide.tf_bounds[0], float(units.days_to_nd(70.0))))
    sol = solve_shooting(problem, scan.guess(seed), passes=1)
    assert not sol.success and "still moving" in sol.status
    assert sol.defect < 1e-9 and sol.infeasibility < 1e-9
    report = feasibility_report(sol, samples=200)
    assert report.passed, str(report)
    # Measured 3.92 m/s with the mass and without, from the seed's 5.
    assert sol.delta_v_ms == pytest.approx(3.92, rel=0.02)
    assert sol.delta_v_ms < 0.8 * seed.delta_v / MS
    assert units.time_to_days(sol.tf) == pytest.approx(days, abs=0.3)
    # Only the arcs around perilune burn, within the engine's 1 mm/s^2.
    thrust = np.linalg.norm(sol.u[:-1], axis=1)
    assert 1 <= np.count_nonzero(thrust > 1e-9) <= 2
    assert thrust.max() <= problem.control_norm_max * (1.0 + 1e-9)
    if mass:
        # What the engine is paid for is the propellant times the exhaust
        # velocity: 1.31 kg of 1,000 kg.
        exhaust = problem.model.exhaust_velocity
        spent = 1.0 - sol.x[-1, -1]
        assert spent == pytest.approx(sol.cost / exhaust, rel=1e-6)
        assert 1000.0 * spent == pytest.approx(1.31, abs=0.03)
        assert report["Endpoint mass error"].passed


@pytest.mark.slow
@pytest.mark.parametrize("mass", [False, True], ids=["thrust", "thrust and mass"])
def test_a_long_departure_on_a_quarter_newton(mass: bool) -> None:
    # The same flight for a 0.245 N engine on 1,000 kg, with and without the
    # mass it burns at 1,500 s. The weaker engine's cheapest seed is a later
    # one, 66.6 days. One pass keeps the test to a minute: 3.40 m/s without
    # the mass and 3.62 m/s, 0.25 kg, with it. Three passes reach 2.84 m/s
    # and 2.82 m/s, 0.19 kg, on one arc at two fifths of the engine's thrust,
    # still improving.
    vehicle = {"exhaust_velocity_ms": 1500.0 * 9.80665} if mass else {}
    wide = escape_problem(
        keepout_km=None, max_days=100.0, single_thruster=True, a_max_ms2=0.245e-3, **vehicle
    ).replace(time_tiebreak=0.0)
    scan = scan_burns(wide, [5.0 * MS], np.linspace(0.4, 0.6, 9) * HALO.period)
    seed = scan.cheapest()
    days = float(units.time_to_days(seed.flight_time))
    assert days == pytest.approx(66.6, abs=0.1)
    problem = wide.replace(tf_bounds=(wide.tf_bounds[0], float(units.days_to_nd(70.0))))
    sol = solve_shooting(problem, scan.guess(seed), passes=1)
    assert sol.defect < 1e-9 and sol.infeasibility < 1e-9
    report = feasibility_report(sol, samples=200)
    assert report.passed, str(report)
    assert sol.delta_v_ms == pytest.approx(3.62 if mass else 3.40, rel=0.03)
    assert units.time_to_days(sol.tf) == pytest.approx(days, abs=0.3)
    thrust = np.linalg.norm(sol.u[:-1], axis=1)
    # One or two arcs carry the burn. After a single pass an arc beside them
    # may keep a trace of thrust on one machine and not on another, so an arc
    # counts as burning above a twentieth of the peak, and the traces must be
    # traces: under a hundredth of the engine's thrust (0.3 percent, measured).
    burning = thrust > 0.05 * thrust.max()
    assert 1 <= np.count_nonzero(burning) <= 2
    assert thrust[~burning].max(initial=0.0) < 0.01 * problem.control_norm_max
    assert thrust.max() < 0.6 * problem.control_norm_max
    if mass:
        assert 1000.0 * (1.0 - sol.x[-1, -1]) == pytest.approx(0.246, abs=0.01)


# --- Limits, progress and refusals ----------------------------------------------------


def test_time_limit_and_progress(direct_guess: Guess) -> None:
    problem = escape_problem(max_days=60.0, impulsive=True, single_thruster=True)
    seen: list[ProgressUpdate] = []
    sol = solve_shooting(problem, direct_guess, max_seconds=1.5, progress=seen.append)
    assert sol.status == TIMED_OUT and not sol.success
    # It stops within an iteration of the limit and returns where it was.
    assert seen and seen[-1].elapsed_s < 10.0
    assert [update.done for update in seen] == list(range(1, len(seen) + 1))
    assert all(update.total is None for update in seen)
    assert "largest gap between arcs" in seen[-1].message
    assert sol.x.shape == (sol.t.size, 6) and np.all(np.isfinite(sol.x))


def test_what_does_not_fit_is_refused(direct_guess: Guess) -> None:
    problem = escape_problem(max_days=60.0, impulsive=True, single_thruster=True)
    with pytest.raises(ValueError, match="increasing"):
        solve_shooting(problem, direct_guess, [0.0, 0.5, 0.5, 1.0])
    with pytest.raises(ValueError, match="from 0 to 1"):
        solve_shooting(problem, direct_guess, [0.1, 0.5, 1.0])
    with pytest.raises(ValueError, match="samples"):
        solve_shooting(problem, direct_guess, samples=0)
    # Burns that act in an instant have no thrust energy to minimize.
    energy, hop_guess = hop(Cost.CONTROL_ENERGY)
    with pytest.raises(ValueError, match="fuel cost"):
        solve_shooting(energy, hop_guess, [0.0, 0.5, 1.0])


# --- A start the solver chooses, and a cost at the end --------------------------------


def _slopes_match(work: _Transcription, z: np.ndarray) -> tuple[float, float, float]:
    """Compare the transcription's slopes with central differences at a point."""
    value = work.evaluate(z)
    jac, gradient = value["g_jac"].copy(), value["gradient"].copy()
    step = 1e-6
    worst = worst_cost = 0.0
    for j in range(work.size):
        d = np.zeros(work.size)
        d[j] = step
        ahead = work.evaluate(z + d)
        ahead_rows, ahead_cost = ahead["g"].copy(), ahead["objective"]
        behind = work.evaluate(z - d)
        worst = max(
            worst, float(np.abs((ahead_rows - behind["g"]) / (2 * step) - jac[:, j]).max())
        )
        worst_cost = max(
            worst_cost, abs((ahead_cost - behind["objective"]) / (2 * step) - gradient[j])
        )
    return worst, worst_cost, float(np.abs(jac).max())


def plane_with_mass(cost: Cost, **changes: object) -> tuple[Problem, Guess]:
    """Rest to rest across a plane on one engine, with the vehicle's mass."""
    settings: dict = {
        "model": ThrustWithMass(FreePlane(), 3.0, "single"),
        "x0": [0.0, 0.0, 0.0, 0.0, 1.0],
        "xf": [1.0, 0.5, 0.0, 0.0, np.nan],
        "cost": cost,
        "control_lower": [-2.0, -2.0],
        "control_upper": [2.0, 2.0],
        "control_norm_max": 2.0,
        "tf_bounds": (2.0, 2.0),
    }
    if cost is Cost.END:
        settings["end_cost"] = EndCost("Propellant", lambda x: -x[4])
    t = np.linspace(0.0, 2.0, 21)
    x = np.column_stack(
        [0.5 * t, 0.25 * t, np.full(21, 0.5), np.full(21, 0.25), np.linspace(1.0, 0.7, 21)]
    )
    u = np.column_stack([np.where(t < 0.5, 1.0, np.where(t > 1.5, -1.0, 0.0)), 0.0 * t])
    return Problem(**(settings | changes)), Guess(t, x, u)


def test_slopes_with_a_free_start_and_a_cost_at_the_end_match_finite_differences() -> None:
    # The start's height and the mass on board are the solver's to choose, a
    # path constraint reads the start, and the cost is the mass at the end.
    low, high = np.full(5, np.nan), np.full(5, np.nan)
    low[[1, 4]], high[[1, 4]] = [-1.0, 0.5], [1.0, 1.5]
    ceiling = Constraint("Height", lambda x: x[1], -2.0, 2.0, lambda x: 2.0 - np.abs(x[..., 1]))
    problem, guess = plane_with_mass(Cost.END, start_lower=low, start_upper=high, path=(ceiling,))
    work = _Transcription(problem, np.array([0.0, 0.2, 0.5, 1.0]), 2, 1e-12, 1e-14)
    assert work.form == "throttle"
    assert work.free.tolist() == [1, 4] and work.first_state == work.first_free + 2
    rng = np.random.default_rng(4)
    z = work.start(guess)
    z = z + 1e-2 * rng.standard_normal(work.size)
    z[work.first_control : work.first_control + work.controls] = 0.3 + 0.1 * rng.random(3)
    worst, worst_cost, largest = _slopes_match(work, z)
    assert worst < 1e-7 * max(1.0, largest)
    assert worst_cost < 1e-7


def test_a_start_the_solver_may_choose_is_moved_to_where_the_flight_is_cheapest() -> None:
    # A hop to (1, 0.5) with instant burns, from anywhere on the line x = 0
    # between heights -1 and 1. The cheapest start is level with the target.
    problem = Problem(
        model=ImpulsiveControl(FreePlane()),
        x0=[0.0, 0.0, 0.0, 0.0],
        xf=[1.0, 0.5, 0.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-5.0, -5.0],
        control_upper=[5.0, 5.0],
        tf_bounds=(T, T),
        start_lower=[np.nan, -1.0, np.nan, np.nan],
        start_upper=[np.nan, 1.0, np.nan, np.nan],
    )
    t = np.linspace(0.0, T, 11)
    guess = Guess(t, np.column_stack([t / T, 0.5 * t / T, 0.0 * t, 0.0 * t]), np.zeros((11, 2)))
    mesh = [0.0, 0.25, 0.5, 0.75, 1.0]
    held = solve_shooting(problem.replace(start_lower=None, start_upper=None), guess, mesh)
    assert held.success, held.status
    sol = solve_shooting(problem, guess, mesh)
    assert sol.success, sol.status
    assert sol.x[0] == pytest.approx([0.0, 0.5, 0.0, 0.0], abs=1e-7)
    assert sol.cost == pytest.approx(2.0 / T, rel=1e-9)
    assert held.cost == pytest.approx(2.0 * math.hypot(1.0, 0.5) / T, rel=1e-9)
    assert feasibility_report(sol).passed
    # The same answer as collocation gives for the same problem.
    assert solve(problem, guess, 8).cost == pytest.approx(sol.cost, rel=1e-6)


@pytest.mark.slow
def test_propellant_as_a_cost_at_the_end_agrees_with_the_thrust_paid_for() -> None:
    # With the mass in the model, the cost called delta-v is the thrust paid
    # for, which is the exhaust velocity times the propellant, so least
    # delta-v and least propellant are one flight. The cost at the end is found through every
    # arc and is slower to settle; here it starts from the delta-v answer on
    # a weaker engine and must not end dearer than that problem's own optimum
    # by more than a part in a thousand.
    paid, guess = plane_with_mass(Cost.DELTA_V)
    mesh = np.linspace(0.0, 1.0, 21)
    first = solve_shooting(paid, guess, mesh)
    assert first.success, first.status
    assert 1.0 - first.x[-1, 4] == pytest.approx(first.cost / 3.0, rel=1e-9)
    ended, _ = plane_with_mass(Cost.END)
    sol = solve_shooting(ended, first.as_guess(), mesh, max_seconds=60.0)
    assert sol.infeasibility < 1e-8
    assert sol.cost == pytest.approx(-first.x[-1, 4], abs=1e-4)
    assert feasibility_report(sol).passed
