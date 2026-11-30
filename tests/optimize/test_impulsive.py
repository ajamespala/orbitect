"""Burns that act in an instant: closed-form transfers, burn timing and the primer vector."""

import dataclasses
import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ImpulsiveControl
from orbitect.models.two_body import TwoBody
from orbitect.optimize import (
    Constraint,
    Cost,
    Guess,
    IndirectError,
    Problem,
    Solution,
    refine,
    solve,
    solve_indirect,
    solve_on_mesh,
)
from orbitect.optimize.refine import switch_intervals
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate, propagate_pieces
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, pontryagin_report

from toy_models import DoubleIntegrator, FreeParticle, FreePlane, Spring

METHODS = ["hermite_simpson", "radau", "birkhoff"]


def checked(solution: Solution) -> PontryaginReport:
    assert solution.success, solution.status
    flown = feasibility_report(solution)
    assert flown.passed, str(flown)
    report = pontryagin_report(solution)
    assert report.passed, str(report)
    return report


# --- Free space: a hop of length L in time T, rest to rest ---------------------------
# The cheapest way is a burn of L / T at the start and its opposite at the end.
L, T = 1.0, 3.0


def hop(model: object = None, cost: Cost = Cost.DELTA_V) -> tuple[Problem, Guess]:
    problem = Problem(
        model=ImpulsiveControl(FreeParticle()) if model is None else model,
        x0=[0.0, 0.0],
        xf=[L, 0.0],
        cost=cost,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(T, T),
    )
    t = np.linspace(0.0, T, 11)
    return problem, Guess(t, np.column_stack([L * t / T, np.zeros(11)]), np.zeros((11, 1)))


@pytest.mark.parametrize("method", METHODS)
def test_hop_is_a_burn_at_each_end(method: str) -> None:
    sol = solve(*hop(), mesh=10, method=method)
    report = checked(sol)
    assert sol.cost == pytest.approx(2.0 * L / T, abs=1e-5)
    assert sol.delta_v == pytest.approx(2.0 * L / T, abs=1e-5)
    (first, start), (last, stop) = sol.burns()
    assert (first, last) == pytest.approx((0.0, T))
    np.testing.assert_allclose([start[0], stop[0]], [L / T, -L / T], atol=1e-5)
    # The states are those on arrival at each node: at rest at the start, still
    # moving at the end. The end conditions hold after the last burn.
    assert sol.impulses is not None and sol.impulses.shape == (sol.knot_index.size, 1)
    np.testing.assert_array_equal(sol.u, 0.0)
    np.testing.assert_allclose(sol.x[0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(sol.x[-1], [L, L / T], atol=1e-5)
    np.testing.assert_allclose(sol.end_state, [L, 0.0], atol=1e-7)
    np.testing.assert_allclose(sol.interval_start(0), [0.0, L / T], atol=1e-5)
    assert math.isinf(sol.control_energy)
    # The cost is 2 (L - r0) / T from a start at r0, so the position costate is
    # -2 / T. The primer vector, minus the velocity costate, runs in a straight
    # line from 1 at the first burn to -1 at the last.
    np.testing.assert_allclose(report.costate[:, 0], -2.0 / T, atol=1e-5)
    np.testing.assert_allclose(-report.costate[:, 1], 1.0 - 2.0 * sol.t / T, atol=1e-5)
    np.testing.assert_allclose(-report.switching[:, 0], 1.0 - 2.0 * sol.t / T, atol=1e-5)
    assert report.price("Burn limit").active == "no"


def test_costs_measure_burns_per_axis_or_by_size() -> None:
    # In the plane, to (3, 4) in two time units: the burns are along the path,
    # 2.5 each by size and 1.5 + 2 each by axis.
    def plane(cost: Cost) -> Solution:
        problem = Problem(
            model=ImpulsiveControl(FreePlane()),
            x0=[0.0, 0.0, 0.0, 0.0],
            xf=[3.0, 4.0, 0.0, 0.0],
            cost=cost,
            control_lower=[-5.0, -5.0],
            control_upper=[5.0, 5.0],
            tf_bounds=(2.0, 2.0),
        )
        t = np.linspace(0.0, 2.0, 11)
        x = np.column_stack([1.5 * t, 2.0 * t, np.zeros(11), np.zeros(11)])
        return solve(problem, Guess(t, x, np.zeros((11, 2))), mesh=8)

    by_size = plane(Cost.DELTA_V)
    checked(by_size)
    assert by_size.cost == pytest.approx(5.0, abs=1e-5)
    by_axis = plane(Cost.L1_CONTROL)
    checked(by_axis)
    assert by_axis.cost == pytest.approx(7.0, abs=1e-5)
    assert by_axis.control_l1 == pytest.approx(7.0, abs=1e-5)
    assert by_axis.delta_v == pytest.approx(5.0, abs=1e-5)


def test_finite_thrust_approaches_the_instant_burns_from_above() -> None:
    # With thrust limited to a, the cheapest hop burns a (T - sqrt(T^2 - 4 L / a)),
    # which falls to 2 L / T as a grows.
    instant = solve(*hop(), mesh=10)
    previous = math.inf
    for a in (1.0, 4.0, 40.0):
        problem, guess = hop(DoubleIntegrator())
        limited = problem.replace(control_lower=[-a], control_upper=[a])
        finite = solve(limited, guess, mesh=20)
        assert finite.success, finite.status
        assert finite.cost == pytest.approx(a * (T - math.sqrt(T * T - 4.0 * L / a)), rel=1e-4)
        assert instant.cost < finite.cost < previous
        previous = finite.cost
    assert previous == pytest.approx(instant.cost, rel=0.01)


# --- A spring: one burn, and it belongs inside the flight ---------------------------
# x'' = -x from rest at x = 1. Raising the energy x^2 + v^2 from 1 to 4 costs
# least where the speed is greatest, at x = 0: a burn of 1 at t = pi / 2. The
# flight lasts 3, so that is the only such moment.
ENERGY = Constraint("Energy", lambda x: x[0] ** 2 + x[1] ** 2, lower=4.0, upper=4.0)


def spring() -> tuple[Problem, Guess]:
    problem = Problem(
        model=ImpulsiveControl(Spring()),
        x0=[1.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-5.0],
        control_upper=[5.0],
        tf_bounds=(3.0, 3.0),
        terminal=[ENERGY],
    )
    t = np.linspace(0.0, 3.0, 31)
    return problem, Guess(t, np.column_stack([np.cos(t), -np.sin(t)]), np.zeros((31, 1)))


@pytest.mark.parametrize("method", METHODS)
def test_refinement_finds_when_to_burn(method: str) -> None:
    sol = solve(*spring(), mesh=10, method=method)
    checked(sol)
    assert sol.cost == pytest.approx(1.0, abs=1e-5)
    ((when, change),) = sol.burns()
    # The mesh is refined around the burn while that still lowers the cost by a
    # ten-thousandth. Mistiming a burn costs only in proportion to the square
    # of the error, so that leaves the time good to a fraction of a percent of
    # the flight and the cost good to a few millionths.
    assert when == pytest.approx(math.pi / 2.0, abs=6e-3)
    assert change[0] == pytest.approx(-1.0, abs=1e-3)
    assert np.diff(sol.mesh).min() < 0.02
    assert sol.cost - 1.0 < 1e-5


def test_report_catches_a_burn_at_the_wrong_time() -> None:
    # On a mesh of three intervals the burn can only happen at t = 1 or t = 2.
    # The solver does its best with those, and the report shows it is not
    # optimal: between the mesh points the primer vector is longer than one,
    # which says a burn there would pay. A high degree keeps the coarse mesh
    # accurate, so the trajectory itself is sound.
    coarse = solve_on_mesh(*spring(), mesh=3, method="birkhoff", degree=10)
    assert coarse.success and coarse.cost > 1.0 + 1e-3
    assert feasibility_report(coarse).passed
    report = pontryagin_report(coarse)
    assert not report.passed
    assert not report["Thrust law"].passed
    # Refinement is told where to look: beside the mesh points that hold burns.
    assert switch_intervals(coarse).any()


# --- Two-body motion: the Hohmann transfer ------------------------------------------
# Between circular orbits of radius 1 and R, with gravitational parameter 1.
R = 1.5
FIRST = math.sqrt(2.0 * R / (1.0 + R)) - 1.0
SECOND = math.sqrt(1.0 / R) * (1.0 - math.sqrt(2.0 / (1.0 + R)))
HALF_ORBIT = math.pi * (0.5 * (1.0 + R)) ** 1.5


def hohmann(free_time: bool) -> tuple[Problem, Guess]:
    """Pose the transfer from the inner circular orbit to the outer one, two ways.

    With the time free, the target is one point of the outer orbit: the one
    opposite the start, with the orbit's velocity there. Aiming at the orbit as
    a whole would not do, because a coast on the first orbit before the first
    burn would then cost nothing, and only the small price on flight time would
    say when to burn; that solve is slow and can wander. A fixed point leaves
    one best moment to leave, and the solver has to find how long to take.

    With the time fixed at half an orbit of the transfer ellipse, the target is
    the outer orbit as a whole, as three end conditions.
    """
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
        settings |= {
            "terminal": [
                Constraint(
                    "Radius", lambda x: x[0] ** 2 + x[1] ** 2 + x[2] ** 2, lower=R**2, upper=R**2
                ),
                Constraint(
                    "Radial speed",
                    lambda x: x[0] * x[3] + x[1] * x[4] + x[2] * x[5],
                    lower=0.0,
                    upper=0.0,
                ),
                Constraint(
                    "Speed", lambda x: x[3] ** 2 + x[4] ** 2 + x[5] ** 2, lower=1 / R, upper=1 / R
                ),
            ],
            "tf_bounds": (HALF_ORBIT, HALF_ORBIT),
        }
    # The starting guess coasts on the first orbit. With the time free it runs
    # a fifth longer than the answer.
    span = (1.2 if free_time else 1.0) * HALF_ORBIT
    t = np.linspace(0.0, span, 41)
    coast = propagate(TwoBody(), x0, (0.0, span), t_eval=t)
    return Problem(**settings), Guess(t, coast.x, np.zeros((41, 3)))


@pytest.mark.parametrize("method", METHODS)
def test_hohmann_transfer_with_the_time_left_to_the_solver(method: str) -> None:
    # The solver is told where to start, where on the outer orbit to arrive and
    # that burns are instant. It may take from half to twice the right time, and
    # it has 21 mesh points where it may burn. It must find two burns, their
    # sizes and directions, and how long to take.
    sol = solve(*hohmann(free_time=True), mesh=20, method=method)
    report = checked(sol)
    # The small price on flight time ends the flight a little early, which
    # costs a few millionths of delta-v.
    assert sol.cost == pytest.approx(FIRST + SECOND, abs=5e-5)
    assert sol.tf == pytest.approx(HALF_ORBIT, rel=5e-3)
    # The solver may leave a sliver of the first burn, a thousandth of it or so,
    # on the next mesh point, a twentieth of the flight later. Count it in.
    (first, leave), (last, arrive) = sol.burns(apart=0.06)
    assert first == pytest.approx(0.0, abs=0.01 * HALF_ORBIT)
    assert last == pytest.approx(sol.tf, abs=1e-3)
    # Both burns are along the motion: +y at the start, -y half an orbit later.
    np.testing.assert_allclose(leave, [0.0, FIRST, 0.0], atol=1e-3)
    np.testing.assert_allclose(arrive, [0.0, -SECOND, 0.0], atol=1e-3)
    # A burn is along the primer vector, where its length is one. So a unit of
    # speed already had at the start, along the first burn, saves a unit of delta-v.
    assert report.price("Start velocity").value == pytest.approx(1.0, abs=1e-5)
    # The flight time was the solver's to choose: neither limit on it is reached.
    assert report.price("Shortest flight").active == "no"
    assert report.price("Longest flight").active == "no"


@pytest.mark.parametrize("method", METHODS)
def test_hohmann_transfer_in_a_given_time(method: str) -> None:
    # Told how long to take, and to reach the outer orbit anywhere on it.
    sol = solve(*hohmann(free_time=False), mesh=20, method=method)
    checked(sol)
    # The solver holds each burn's size above zero only to within 1e-8, over a
    # hundred or so mesh points, so its cost is good to about 1e-6.
    assert sol.cost == pytest.approx(FIRST + SECOND, abs=1e-5)
    (first, leave), (last, arrive) = sol.burns()
    # The solver leaves slivers of the burns on other mesh points, which nudges
    # the listed times and sizes by parts in ten thousand. The cost counts them all.
    assert (first, last) == pytest.approx((0.0, HALF_ORBIT), abs=1e-3)
    np.testing.assert_allclose(leave, [0.0, FIRST, 0.0], atol=2e-4)
    np.testing.assert_allclose(arrive, [0.0, -SECOND, 0.0], atol=2e-4)


# --- Three-body motion ---------------------------------------------------------------


def test_instant_burns_cost_less_than_any_finite_thrust_in_the_cr3bp() -> None:
    cr = CR3BP(EARTH_MOON.mu)
    halo = load_orbit("halo_l2_southern")
    tf = 0.4
    t = np.linspace(0.0, tf, 25)
    coast = propagate(cr, halo.x0, (0.0, tf), t_eval=t)
    target = coast.x[-1] + np.array([0.02, -0.01, 0.015, 0.03, 0.02, -0.01])
    limits = {"control_lower": -np.ones(3), "control_upper": np.ones(3)}
    guess = Guess(t, coast.x, np.zeros((25, 3)))
    engine = Problem(
        model=AccelerationControl(cr),
        x0=halo.x0,
        xf=target,
        cost=Cost.DELTA_V,
        tf_bounds=(tf, tf),
        control_norm_max=0.8,
        **limits,
    )
    # A smooth thrust-energy solve first, as a starting point for the fuel cost.
    finite = solve(engine, solve(engine.with_cost(Cost.CONTROL_ENERGY), guess).as_guess())
    assert finite.success, finite.status
    instant_problem = Problem(
        model=ImpulsiveControl(cr),
        x0=halo.x0,
        xf=target,
        cost=Cost.DELTA_V,
        tf_bounds=(tf, tf),
        **limits,
    )
    # The finite-thrust answer is a fair starting point: its thrust is gathered
    # into burns at the mesh points.
    instant = solve(instant_problem, finite.as_guess(), method="radau", mesh=10)
    checked(instant)
    assert instant.cost < finite.cost
    assert instant.cost > 0.5 * finite.cost
    assert len(instant.burns()) == 2


# --- Plumbing ------------------------------------------------------------------------


def test_a_solution_restarts_from_its_own_burns() -> None:
    sol = solve_on_mesh(*hop(), mesh=10)
    guess = sol.as_guess()
    assert guess.impulses is not None and guess.impulses.shape == sol.u.shape
    again = solve_on_mesh(sol.problem, guess, mesh=sol.mesh, warm_start=True)
    assert again.success and again.iterations < sol.iterations
    assert again.cost == pytest.approx(sol.cost, abs=1e-8)
    # The refining solve takes the same setting for its first pass.
    refined = solve(sol.problem, guess, mesh=sol.mesh, warm_start=True)
    assert refined.success and refined.cost == pytest.approx(sol.cost, abs=1e-8)
    with pytest.raises(ValueError, match="impulses must have shape"):
        Guess(sol.t, sol.x, sol.u, impulses=np.zeros((3, 1)))


def test_feasibility_flies_the_burns() -> None:
    sol = solve_on_mesh(*hop(), mesh=10)
    assert feasibility_report(sol).passed
    assert sol.impulses is not None and sol.jumps is not None
    # A solution whose burns do not match its states cannot be flown.
    off = dataclasses.replace(sol, impulses=1.05 * sol.impulses)
    assert not feasibility_report(off).passed
    # Burns past their limits are reported.
    tight = dataclasses.replace(
        sol, problem=sol.problem.replace(control_lower=[-0.2], control_upper=[0.2])
    )
    assert not feasibility_report(tight)["Burn limits"].passed
    # The propagator applies a jump on leaving each time.
    model = sol.problem.model
    coast = [lambda time: np.zeros(1)] * 2
    _, flown = propagate_pieces(
        model, [0.0, 0.0], [0.0, 1.0, 2.0], coast, jumps=[[0.0, 0.5], [0.0, -0.5]]
    )
    np.testing.assert_allclose(flown, [[0.0, 0.0], [0.5, 0.5], [0.5, 0.0]], atol=1e-12)
    with pytest.raises(ValueError, match="jumps must have shape"):
        propagate_pieces(model, [0.0, 0.0], [0.0, 1.0, 2.0], coast, jumps=[[0.0, 0.5]])


def test_what_does_not_fit_instant_burns_is_refused() -> None:
    problem, guess = hop()
    for cost in (Cost.CONTROL_ENERGY, Cost.TIME):
        with pytest.raises(ValueError, match="need a fuel cost"):
            solve_on_mesh(problem.with_cost(cost), guess, mesh=6)
    with pytest.raises(IndirectError, match="instant"):
        solve_indirect(problem, solve_on_mesh(problem, guess, mesh=6))


# --- Several starts, and refinement that knows when to stop ---------------------------


def test_several_starts_keep_the_cheapest_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, guess = hop()
    # By default an instant-burn problem is solved from three starts.
    plans: list[tuple[Cost, bool]] = []
    once = refine._solve_once

    def spy(problem: Problem, *args: object, **settings: object) -> Solution:
        plans.append((problem.cost, bool(settings.get("warm_start", False))))
        return once(problem, *args, **settings)  # type: ignore[arg-type]

    monkeypatch.setattr(refine, "_solve_once", spy)
    best = solve(problem, guess, mesh=10)
    assert best.cost == pytest.approx(2.0 * L / T, abs=1e-5)
    # With one control component there is no per-axis variant: the guess as
    # given, then two finer meshes.
    assert plans == [(Cost.DELTA_V, False)] * 3
    # One engine in the plane: the per-axis answer is solved first and then
    # used, warm, as a start for the real cost.
    plans.clear()
    plane = Problem(
        model=ImpulsiveControl(FreePlane()),
        x0=[0.0, 0.0, 0.0, 0.0],
        xf=[3.0, 4.0, 0.0, 0.0],
        cost=Cost.DELTA_V,
        control_lower=[-5.0, -5.0],
        control_upper=[5.0, 5.0],
        tf_bounds=(2.0, 2.0),
    )
    t = np.linspace(0.0, 2.0, 11)
    start = Guess(t, np.column_stack([1.5 * t, 2.0 * t, 0.0 * t, 0.0 * t]), np.zeros((11, 2)))
    assert solve(plane, start, mesh=8).cost == pytest.approx(5.0, abs=1e-5)
    assert plans == [
        (Cost.DELTA_V, False),
        (Cost.L1_CONTROL, False),
        (Cost.DELTA_V, True),
        (Cost.DELTA_V, False),
    ]
    # One start, or a warm start, solves once.
    for settings in ({"starts": 1}, {"warm_start": True}):
        plans.clear()
        solve(problem, guess, mesh=10, **settings)
        assert len(plans) == 1
    # A dear answer loses to a cheap one, and one that did not converge loses to both.
    cheap = once(problem, guess, 10)
    answers = iter(
        [
            dataclasses.replace(cheap, cost=9.0),
            dataclasses.replace(cheap, cost=0.1, success=False, status="Failed"),
            cheap,
        ]
    )
    monkeypatch.setattr(refine, "_solve_once", lambda *args, **settings: next(answers))
    assert solve(problem, guess, mesh=10) is cheap
    with pytest.raises(ValueError, match="at least 1"):
        solve(problem, guess, starts=0)
    # Any problem can ask for several starts; with thrust over time they are
    # the guess as given and finer meshes.
    monkeypatch.setattr(refine, "_solve_once", spy)
    plans.clear()
    finite, finite_guess = hop(DoubleIntegrator())
    limited = finite.replace(control_lower=[-1.0], control_upper=[1.0])
    assert solve(limited, finite_guess, mesh=20, starts=2).success
    assert plans == [(Cost.DELTA_V, False)] * 2
    # A finer mesh has half as many intervals again, or every interval cut in two.
    assert refine._finer(10) == 15
    np.testing.assert_allclose(refine._finer([0.0, 0.4, 1.0]), [0.0, 0.2, 0.4, 0.7, 1.0])


def test_refinement_stops_when_a_pass_leaves_its_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    # A refinement pass that fails is not retried from a cold start, which for
    # instant burns sends the solve wandering. The answer it started from comes
    # back, and it is not called a success if its mesh was still too coarse.
    problem, guess = hohmann(free_time=False)
    on_mesh = refine.solve_on_mesh
    calls: list[bool] = []

    def failing(*args: object, **settings: object) -> Solution:
        calls.append(bool(settings.get("warm_start", False)))
        result = on_mesh(*args, **settings)  # type: ignore[arg-type]
        if len(calls) == 1:
            return result
        return dataclasses.replace(result, success=False, status="Restoration_Failed")

    monkeypatch.setattr(refine, "solve_on_mesh", failing)
    stopped = solve(problem, guess, mesh=20, starts=1)
    assert calls == [False, True]
    assert not stopped.success and stopped.status == refine.STOPPED
    assert stopped.t.size == 21
    # The same happens to a pass that comes back dearer.
    calls.clear()

    def dearer(*args: object, **settings: object) -> Solution:
        calls.append(bool(settings.get("warm_start", False)))
        result = on_mesh(*args, **settings)  # type: ignore[arg-type]
        return result if len(calls) == 1 else dataclasses.replace(result, cost=2.0 * result.cost)

    monkeypatch.setattr(refine, "solve_on_mesh", dearer)
    assert solve(problem, guess, mesh=20, starts=1).status == refine.STOPPED
    assert calls == [False, True]


@pytest.mark.parametrize("method", ["radau", "birkhoff"])
def test_a_free_coast_before_the_first_burn_does_not_spoil_the_delta_v(method: str) -> None:
    # Aimed at the outer orbit as a whole with the time free, a coast on the
    # first orbit costs nothing, so when to leave is all but undetermined. The
    # delta-v is still Hohmann's, and the transfer still takes half an orbit of
    # the ellipse, whenever it begins.
    fixed, _ = hohmann(free_time=False)
    problem = fixed.replace(tf_bounds=(0.5 * HALF_ORBIT, 2.0 * HALF_ORBIT))
    t = np.linspace(0.0, 0.8 * HALF_ORBIT, 41)
    coast = propagate(TwoBody(), problem.x0, (0.0, t[-1]), t_eval=t)
    sol = solve(problem, Guess(t, coast.x, np.zeros((41, 3))), mesh=20, method=method)
    checked(sol)
    assert sol.cost == pytest.approx(FIRST + SECOND, abs=5e-5)
    (first, _), (last, _) = sol.burns(apart=0.06)
    assert last - first == pytest.approx(HALF_ORBIT, rel=5e-3)
