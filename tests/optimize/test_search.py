"""Global search: multi-start and monotonic basin hopping over the local solvers."""

from dataclasses import dataclass

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Problem, solve
from orbitect.optimize.search import (
    Baseline,
    SearchResult,
    _cost_name,
    _cost_unit,
    _same_basin,
    burn_seeds,
    global_search,
    hop_guess,
    low_energy_baseline,
)
from orbitect.verify.benchmarks import escape_problem

from toy_models import FreePlane, PlanarIntegrator, Saddle

# --- A long, cheap flight that rides unstable dynamics --------------------------------
# A mass just off the top of a hill, x'' = x + u, has to get a unit distance
# away on either side within six time units. Downhill is cheap. Uphill, back
# over the top and down the far side, is a local optimum too, and it is the one
# a local solve from the usual first guess lands on.


@dataclass(frozen=True)
class Hilltop:
    """The hill with nothing pushing: x'' = x. A ballistic model to add thrust to."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [1.0, 0.0]])

    def equations(self, t, x):
        return x[1], x[0]


OFFSET = 1e-3
SEEDS = {"delta_v": (1e-3, 0.5), "waits": (0.0, 1.0)}


def ridge(mass: bool = False, longest: float = 6.0) -> Problem:
    model = ThrustWithMass(Hilltop(), 2.0, thrusters="per_axis") if mass else Saddle()
    return Problem(
        model=model,
        x0=[OFFSET, 0.0, 1.0] if mass else [OFFSET, 0.0],
        cost=Cost.L1_CONTROL,
        control_lower=[-0.5],
        control_upper=[0.5],
        tf_bounds=(1.0, longest),
        terminal=(Constraint("Off the ridge", lambda x: x[0] * x[0], lower=1.0),),
    )


def downhill_burn(longest: float = 6.0) -> float:
    """The least push that carries the mass a unit distance downhill in the time allowed.

    With x(0) = a at rest and a push v, x(T) = a cosh T + v sinh T.
    """
    return float((1.0 - OFFSET * np.cosh(longest)) / np.sinh(longest))


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
def test_search_on_a_ridge_finds_the_downhill_side(mass: bool) -> None:
    problem = ridge(mass)
    result = global_search(problem, starts=4, hops=3, seed=0, seed_settings=SEEDS)
    assert isinstance(result, SearchResult)
    assert result.complete and len(result.runs) == 8
    # Two distinct answers, one down each side, and the local answer is the dearer.
    assert len(result.basins) == 2
    assert result.improved
    assert result.local is not None and result.best is not None
    assert result.best.x[-1, 0] > 0.0 > result.local.x[-1, 0]
    assert result.best.cost < 0.7 * result.local.cost
    if not mass:
        # The answer is known: one push at the start, timed by the longest flight.
        # The thrust limit spreads it over 0.008 time units, and a push made that
        # much later has that much less time to grow: 0.4% more.
        assert result.best.cost == pytest.approx(downhill_burn(), rel=1e-2)
        assert result.best.cost > downhill_burn()
    # Every answer counted passed the feasibility report.
    assert all(run.flies for run in result.runs if run.basin is not None)
    assert sum(basin.count for basin in result.basins) == sum(r.accepted for r in result.runs)


def test_the_same_seed_repeats_the_search_and_another_seed_differs() -> None:
    problem = ridge()
    first = global_search(problem, starts=3, hops=2, seed=5, seed_settings=SEEDS, baseline=False)
    again = global_search(problem, starts=3, hops=2, seed=5, seed_settings=SEEDS, baseline=False)
    other = global_search(problem, starts=3, hops=2, seed=6, seed_settings=SEEDS, baseline=False)
    assert [run.solution.cost for run in first.runs] == [run.solution.cost for run in again.runs]
    assert [run.basin for run in first.runs] == [run.basin for run in again.runs]
    starts = [run.solution.t[-1] for run in first.runs[1:4]]
    assert starts != [run.solution.t[-1] for run in other.runs[1:4]] or [
        run.basin for run in first.runs
    ] != [run.basin for run in other.runs]


def test_the_low_energy_baseline_sits_beside_the_answer() -> None:
    # From rest there is no velocity to burn along, so each axis is tried both ways.
    problem = ridge()
    baseline = low_energy_baseline(problem, delta_vs=[2e-3, 5e-3, 2e-2], waits=[0.0])
    assert baseline.found and baseline.tried == 6
    assert baseline.candidate is not None
    # 2e-3 is short of the least push, 5e-3 is past it.
    assert downhill_burn() < baseline.candidate.delta_v == pytest.approx(5e-3)
    assert baseline.candidate.direction[0] > 0.0
    assert "reaches the goal by coasting" in baseline.label
    result = global_search(
        problem, starts=1, hops=0, seed=0, seed_settings=SEEDS, baseline=baseline
    )
    assert result.baseline is baseline
    assert "Low-energy baseline" in str(result)
    assert result.summary()["baseline"]["found"] is True


def test_a_baseline_that_finds_nothing_says_so() -> None:
    # Too little time for burns this small to get anywhere.
    problem = ridge(longest=2.0)
    baseline = low_energy_baseline(problem, delta_vs=[1e-4, 1e-3], waits=[0.0])
    assert not baseline.found and baseline.tried == 4
    assert np.isnan(baseline.delta_v_ms) and np.isnan(baseline.flight_days)
    assert baseline.label.startswith("No single burn")
    assert baseline.summary()["delta_v_ms"] is None


def test_the_baseline_burns_along_the_velocity_of_a_vehicle_with_mass() -> None:
    # The mass is the last state; the velocity is the one before it.
    problem = ridge(mass=True).replace(x0=[OFFSET, 0.01, 1.0])
    baseline = low_energy_baseline(problem, delta_vs=[5e-3], waits=[0.0])
    assert baseline.tried == 2 and baseline.found
    assert baseline.candidate is not None and baseline.candidate.direction[0] == 1.0


# --- A direct, high-thrust flight with two ways round ---------------------------------
# A point crossing the plane at unit speed has to pass a disc that sits a
# little above its straight path, and arrive on the far side as it left. Below
# the disc is the short way round and above is the long one.


def crossing(mass: bool = False) -> Problem:
    disc = Constraint(
        "Disc",
        lambda x: (x[0] - 1.0) ** 2 + (x[1] - 0.15) ** 2 - 0.4**2,
        lower=0.0,
        tolerance=1e-3,
    )
    if mass:
        return Problem(
            model=ThrustWithMass(FreePlane(), 5.0, thrusters="per_axis"),
            x0=[0.0, 0.0, 1.0, 0.0, 1.0],
            xf=[2.0, 0.0, 1.0, 0.0, np.nan],
            cost=Cost.L1_CONTROL,
            control_lower=[-3.0, -3.0],
            control_upper=[3.0, 3.0],
            tf_bounds=(2.0, 2.0),
            path=(disc,),
        )
    return Problem(
        model=PlanarIntegrator(),
        x0=[0.0, 0.0, 1.0, 0.0],
        xf=[2.0, 0.0, 1.0, 0.0],
        cost=Cost.CONTROL_ENERGY,
        control_lower=[-3.0, -3.0],
        control_upper=[3.0, 3.0],
        tf_bounds=(2.0, 2.0),
        path=(disc,),
    )


def arc(problem: Problem, side: float, points: int = 21) -> Guess:
    """A half sine round one side of the disc."""
    t = np.linspace(0.0, 2.0, points)
    x = np.zeros((points, problem.model.state_dim))
    x[:, 0], x[:, 2] = t, 1.0
    x[:, 1] = side * 0.6 * np.sin(0.5 * np.pi * t)
    x[:, 3] = side * 0.3 * np.pi * np.cos(0.5 * np.pi * t)
    if x.shape[1] == 5:
        x[:, 4] = 1.0
    return Guess(t, x, np.zeros((points, 2)))


def test_given_starts_find_the_short_way_round_an_obstacle() -> None:
    problem = crossing()
    above = solve(problem, arc(problem, 1.0))
    result = global_search(
        problem,
        local=above,
        starts=[arc(problem, -1.0), arc(problem, 1.0)],
        hops=3,
        seed=0,
    )
    assert result.runs[0].solution is above and result.local is above
    assert result.baseline is None  # a fixed end state is not reached by coasting
    assert len(result.basins) == 2 and result.improved
    best = result.best
    assert best is not None
    assert best.x[:, 1].min() < -0.2 and best.x[:, 1].max() < 0.05
    assert result.gain == pytest.approx(1.0 - best.cost / above.cost)
    assert result.gain > 0.5
    # A hop this small stays on its side of the disc: every hop ends where it began.
    hops = [run for run in result.runs if run.kind == "hop"]
    assert len(hops) == 3 and all(result.runs[run.parent].basin == 0 for run in hops)
    assert {run.basin for run in hops if run.accepted} <= {0}
    assert "Found a cheaper answer" in result.verdict
    # The cost is named, and when it is not the delta-v the delta-v is given too,
    # so a figure in m/s is never read as a delta-v it is not.
    factor, unit = _cost_unit(problem)
    name = _cost_name(problem)
    assert f"{best.cost * factor:.6g} {unit} of {name}" in result.verdict
    if name != "delta-v":
        assert f"({best.delta_v_ms:.1f} m/s delta-v)" in result.verdict


@pytest.mark.slow
def test_the_short_way_round_with_the_vehicles_mass() -> None:
    problem = crossing(mass=True)
    above = solve(problem, arc(problem, 1.0), max_seconds=120.0)
    assert above.success
    result = global_search(problem, local=above, starts=[arc(problem, -1.0)], hops=0)
    assert result.improved and len(result.basins) == 2
    assert result.best is not None
    # Propellant, as the mass spent: the short way round takes less than half.
    assert 1.0 - result.best.x[-1, 4] < 0.5 * (1.0 - above.x[-1, 4])


def test_no_cheaper_answer_is_reported_as_such() -> None:
    problem = crossing()
    below = solve(problem, arc(problem, -1.0))
    result = global_search(problem, local=below, starts=[arc(problem, 1.0)], hops=2, seed=1)
    assert not result.improved and result.gain == 0.0
    assert result.best is not None and result.best.cost == pytest.approx(below.cost, rel=1e-6)
    assert result.verdict.startswith("No cheaper answer found")
    assert "is the cheapest of them" in result.verdict
    assert [row["is_local_answer"] for row in result.basin_rows()] == [True, False]


# --- The pieces -------------------------------------------------------------------------


def test_seeds_arrive_repeat_and_differ() -> None:
    problem = ridge()
    seeds = burn_seeds(problem, 6, seed=3, **SEEDS)
    again = burn_seeds(problem, 6, seed=3, **SEEDS)
    assert len(seeds) == 6
    for one, two in zip(seeds, again, strict=True):
        np.testing.assert_array_equal(one.t, two.t)
        np.testing.assert_array_equal(one.x, two.x)
    for guess in seeds:
        assert abs(guess.x[-1, 0]) == pytest.approx(1.0, abs=1e-6)
        assert problem.tf_bounds[0] <= guess.t[-1] <= problem.tf_bounds[1] + 1e-9
    # Chosen to differ: both sides of the ridge are among them.
    assert {float(np.sign(guess.x[-1, 0])) for guess in seeds} == {-1.0, 1.0}
    first_come = burn_seeds(problem, 2, seed=3, spread=False, **SEEDS)
    assert len(first_come) == 2


def test_seeds_need_something_to_aim_for() -> None:
    with pytest.raises(ValueError, match="terminal constraint"):
        burn_seeds(crossing(), 2)
    with pytest.raises(ValueError, match="at least 1"):
        burn_seeds(ridge(), 0)
    with pytest.raises(ValueError, match="increasing positive"):
        burn_seeds(ridge(), 2, delta_v=(0.1, 0.01))


@pytest.mark.parametrize("impulsive", [False, True], ids=["thrust", "instant burns"])
def test_a_hop_stays_inside_the_problems_limits(impulsive: bool) -> None:
    problem = crossing()
    solution = solve(problem, arc(problem, -1.0))
    if impulsive:
        # The same arrays read as burns at the nodes.
        solution = type(solution)(
            **{**solution.__dict__, "impulses": 0.1 * solution.u, "u": 0.0 * solution.u}
        )
    rng = np.random.default_rng(0)
    for _ in range(20):
        guess = hop_guess(solution, rng, size=0.5)
        field = guess.impulses if impulsive else guess.u
        assert field is not None
        assert np.all(field >= problem.control_lower) and np.all(field <= problem.control_upper)
        assert guess.t[-1] == pytest.approx(2.0)  # the flight time is fixed
        assert guess.x.shape == solution.x.shape
    same = hop_guess(solution, np.random.default_rng(4))
    again = hop_guess(solution, np.random.default_rng(4))
    np.testing.assert_array_equal(same.u, again.u)
    assert not np.array_equal(same.u, solution.u) or impulsive
    with pytest.raises(ValueError, match="positive"):
        hop_guess(solution, rng, size=0.0)


def test_a_hop_respects_a_limit_on_the_thrusts_magnitude_and_stretches_the_flight() -> None:
    problem = ridge().replace(control_norm_max=0.3)
    result = global_search(problem, starts=0, hops=0, baseline=False)
    solution = result.local
    assert solution is not None
    rng = np.random.default_rng(1)
    spans = set()
    for _ in range(10):
        guess = hop_guess(solution, rng, size=1.0)
        assert np.abs(guess.u).max() <= 0.3 + 1e-12
        spans.add(round(float(guess.t[-1]), 9))
        assert 1.0 <= guess.t[-1] <= 6.0
    assert len(spans) > 1


def test_two_answers_are_one_basin_only_if_cost_time_and_path_agree() -> None:
    problem = crossing()
    below = solve(problem, arc(problem, -1.0))
    above = solve(problem, arc(problem, 1.0))
    assert _same_basin(below, below, 1e-3, 2e-2)
    assert not _same_basin(below, above, 1e-3, 2e-2)
    # The same cost by a different path is a different answer.
    mirrored = type(below)(**{**below.__dict__, "x": below.x * np.array([1.0, -1.0, 1.0, -1.0])})
    assert not _same_basin(below, mirrored, 1e-3, 2e-2)
    assert _same_basin(below, mirrored, 1e-3, 10.0)


def test_rows_and_summary_are_plain_data_with_units_in_their_keys() -> None:
    problem = ridge()
    updates: list[ProgressUpdate] = []
    result = global_search(
        problem, starts=2, hops=1, seed=0, seed_settings=SEEDS, progress=updates.append
    )
    rows = result.rows()
    assert [row["run"] for row in rows] == [0, 1, 2, 3]
    assert [row["kind"] for row in rows] == ["local answer", "start", "start", "hop"]
    assert set(rows[0]) == {
        "run",
        "kind",
        "hopped_from",
        "converged",
        "flies",
        "basin",
        "cost_ms",
        "delta_v_ms",
        "flight_days",
        "time_s",
        "status",
    }
    summary = result.summary()
    assert summary["solves"] == 4 and summary["seed"] == 0
    assert summary["budget"] == {
        "starts": 2,
        "hops": 1,
        "solve_seconds": 120.0,
        "max_seconds": None,
    }
    slack = 1e-9 * summary["local_cost_ms"]  # one basin's members differ in the last digits
    assert summary["best_cost_ms"] <= summary["local_cost_ms"] + slack
    assert summary["local_cost_ms"] <= summary["worst_cost_ms"] + slack
    assert summary["verdict"] == result.verdict
    assert [u.done for u in updates] == [1, 2, 3, 4] and updates[0].total == 4
    assert "local answer 0" in updates[0].message
    text = str(result)
    assert "Budget: 2 starts and 1 hops, seed 0" in text and "(the local answer)" in text
    # A cost in other units names them.
    energy = crossing()
    found = global_search(
        energy, local=solve(energy, arc(energy, -1.0)), starts=0, hops=0, baseline=False
    )
    assert "cost_m2s3" in found.rows()[0] and "best_cost_m2s3" in found.summary()


def test_a_solve_that_raises_or_fails_is_recorded_and_not_counted() -> None:
    problem = ridge()
    calls = []

    def flaky(posed: Problem, guess: Guess, seconds: float | None):
        calls.append(seconds)
        if len(calls) == 2:
            raise RuntimeError("the solver fell over")
        return solve(posed, guess, max_seconds=seconds, max_iter=3 if len(calls) == 3 else 3000)

    result = global_search(
        problem, starts=2, hops=0, seed=0, solver=flaky, seed_settings=SEEDS, baseline=False
    )
    assert calls == [120.0, 120.0, 120.0]
    raised, failed = result.runs[1], result.runs[2]
    assert raised.solution is None and "RuntimeError" in raised.note and not raised.accepted
    assert failed.solution is not None and not failed.solution.success and not failed.accepted
    assert raised.basin is None and failed.basin is None
    assert result.rows()[1]["cost_ms"] is None
    assert len(result.basins) == 1 and not result.improved


def test_a_flight_from_a_solve_that_did_not_finish_is_reported_beside_the_answers() -> None:
    # The downhill answers come back marked as stopped early. They still fly,
    # so they are an upper bound on the least cost, but they are not counted.
    problem = ridge()

    def stops_early(posed: Problem, guess: Guess, seconds: float | None):
        solution = solve(posed, guess, max_seconds=seconds)
        if solution.x[-1, 0] > 0.0:
            return type(solution)(**{**solution.__dict__, "success": False, "status": "stopped"})
        return solution

    result = global_search(
        problem, starts=4, hops=0, seed=0, solver=stops_early, seed_settings=SEEDS, baseline=False
    )
    assert len(result.basins) == 1 and not result.improved
    flown = result.cheapest_flown
    assert flown is not None and flown.flies and not flown.accepted and flown.basin is None
    assert result.best is not None and flown.solution.cost < 0.7 * result.best.cost
    summary = result.summary()
    assert summary["cheapest_flown_converged"] is False
    assert summary["cheapest_flown_cost_ms"] < summary["best_cost_ms"]
    assert "from a solve that did not finish" in str(result)
    # With every solve finished, the cheapest flight is the best answer.
    whole = global_search(problem, starts=2, hops=0, seed=0, seed_settings=SEEDS, baseline=False)
    assert whole.cheapest_flown is not None and whole.cheapest_flown.accepted
    assert "did not finish" not in str(whole)


def test_a_time_limit_ends_the_search_with_what_it_has() -> None:
    problem = ridge()
    ticks = iter(range(100))

    def slow(posed: Problem, guess: Guess, seconds: float | None):
        next(ticks)
        return solve(posed, guess, max_seconds=seconds)

    result = global_search(
        problem,
        starts=40,
        hops=40,
        seed=0,
        solver=slow,
        seed_settings=SEEDS,
        baseline=False,
        max_seconds=1.5,
    )
    assert not result.complete
    assert 1 <= len(result.runs) < 81
    assert result.best is not None
    assert "stopped by the time limit" in str(result)


def test_nothing_that_flies_is_said_plainly() -> None:
    problem = ridge()

    def hopeless(posed: Problem, guess: Guess, seconds: float | None):
        return solve(posed, guess, max_iter=1)

    result = global_search(
        problem, starts=1, hops=2, solver=hopeless, seed_settings=SEEDS, baseline=False
    )
    assert result.best is None and result.local is None and not result.improved
    assert result.verdict.startswith("No answer that flies")
    assert result.basins == () and len(result.runs) == 2  # nothing to hop from
    with pytest.raises(ValueError, match="patience"):
        global_search(problem, patience=0)


def test_a_baseline_is_plain_data() -> None:
    baseline = Baseline(None, 3, 1e-3, 1e-2, 5.0, ridge().scales)
    assert not baseline.found
    assert set(baseline.summary()) == {
        "found",
        "delta_v_ms",
        "flight_days",
        "burns_tried",
        "complete",
        "label",
    }


# --- The reference escape --------------------------------------------------------------


@pytest.mark.slow
def test_a_small_search_on_the_reference_escape_returns_to_the_local_answer() -> None:
    # The gate's search, at a tenth of its budget. With the keepout sphere in
    # force no single burn survives, so the seeds are flown without it and the
    # solver puts the sphere back.
    from orbitect.core import units

    day = float(units.days_to_nd(1.0))
    ms = float(units.velocity_to_nd(1e-3))
    problem = escape_problem()
    result = global_search(
        problem,
        starts=2,
        hops=1,
        seed=0,
        seed_problem=escape_problem(keepout_km=None),
        seed_settings={"waits": (0.0, 1.2 * day), "delta_v": (20.0 * ms, 400.0 * ms)},
        solve_seconds=150.0,
    )
    local = result.local
    assert local is not None
    assert local.delta_v_ms == pytest.approx(264.6, abs=0.3)
    assert result.best is not None
    # Nothing found is cheaper than the local answer by more than the mesh moves it.
    assert result.best.cost > local.cost * (1.0 - 1e-3)
    assert not result.improved or result.gain < 1e-3
    # With the sphere the halo dips inside it within a day and a half, and no
    # small burn gets away first: the low-energy route is shut.
    assert result.baseline is not None and not result.baseline.found


@pytest.mark.slow
def test_the_route_search_finds_a_cheaper_departure_from_a_low_lunar_orbit() -> None:
    # Leaving the low prograde orbit with a 1,800 km zone, the single solve
    # does not give an answer that flies. The route search the viewer runs
    # (search_routes: eight random single burns, then hops) finds one that
    # does, at 302.9 m/s, from its eighth start; the hops only confirm it. The
    # test draws the same eight starts and solves the eighth alone, to keep to
    # a few minutes. That solve takes about 145 s on an idle machine, close to
    # the 150 s the viewer allows each solve, so on a busy one the viewer's
    # search can miss it; the test gives it 300 s. Not a proof that nothing is
    # cheaper: a local optimum the search reached.
    from dataclasses import replace

    from orbitect.apps.missions import (
        MOON_RADIUS_KM,
        SEARCH_SOLVE_SECONDS,
        SEARCH_STARTS,
        Mission,
        fly,
    )
    from orbitect.verify.feasibility import feasibility_report

    mission = Mission(start="low_prograde_eastern", keepout_km=1800.0)
    local = fly(mission).solution
    seeds = burn_seeds(
        replace(mission, keepout_km=MOON_RADIUS_KM).problem(sun=False),
        SEARCH_STARTS,
        seed=np.random.default_rng(0),
    )
    assert len(seeds) == SEARCH_STARTS
    result = global_search(
        local.problem,
        local=local,
        starts=seeds[-1:],
        hops=0,
        solve_seconds=2.0 * SEARCH_SOLVE_SECONDS,
    )
    best = result.best
    assert best is not None and feasibility_report(best).passed
    assert best.delta_v_ms == pytest.approx(302.9, abs=1.0)
    assert f"({best.delta_v_ms:.1f} m/s delta-v)" in result.verdict
