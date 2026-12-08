"""Learned warm starts: proposers fitted to the solver's own verified answers."""

from dataclasses import dataclass

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Constraint, Cost, Guess, Problem, solve
from orbitect.optimize.learn import (
    Dataset,
    Interpolant,
    NeuralWarmStart,
    ProblemFamily,
    collect,
    compare_starts,
    find_trajectory,
    nearest_start,
    solve_from_proposal,
)
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report

from toy_models import DoubleIntegrator, FreeParticle, Saddle


@dataclass(frozen=True)
class Hilltop:
    """A mass on a hilltop with nothing pushing: x'' = x. A ballistic model."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [1.0, 0.0]])

    def equations(self, t, x):
        return x[1], x[0]


def ridge_family(mass: bool = False) -> ProblemFamily:
    """Long, cheap flights that ride unstable dynamics: how far off the top, how far to go."""

    def build(values: np.ndarray) -> Problem:
        offset, reach = (float(v) for v in values)
        model = ThrustWithMass(Hilltop(), 2.0, thrusters="per_axis") if mass else Saddle()
        return Problem(
            model=model,
            x0=[offset, 0.0, 1.0] if mass else [offset, 0.0],
            cost=Cost.L1_CONTROL,
            control_lower=[-0.5],
            control_upper=[0.5],
            tf_bounds=(1.0, 6.0),
            terminal=(Constraint("Off the ridge", lambda x: x[0], lower=reach, tolerance=1e-4),),
        )

    return ProblemFamily(("Start offset", "Distance to reach"), [5e-4, 0.6], [5e-3, 1.6], build)


def dash_family(mass: bool = False) -> ProblemFamily:
    """Direct, high-thrust flights: how far the line is, and how hard the engine can push."""

    def build(values: np.ndarray) -> Problem:
        reach, thrust = (float(v) for v in values)
        model = (
            ThrustWithMass(FreeParticle(), 4.0, thrusters="per_axis")
            if mass
            else DoubleIntegrator()
        )
        return Problem(
            model=model,
            x0=[0.0, 0.0, 1.0] if mass else [0.0, 0.0],
            cost=Cost.L1_CONTROL,
            control_lower=[-thrust],
            control_upper=[thrust],
            tf_bounds=(2.0, 2.0),
            terminal=(Constraint("Past the line", lambda x: x[0], lower=reach, tolerance=1e-4),),
        )

    def cold(problem: Problem) -> Guess:
        t = np.linspace(0.0, 2.0, 21)
        x = np.zeros((21, problem.model.state_dim))
        x[:, 0], x[:, 1] = 0.25 * t * t, 0.5 * t
        if x.shape[1] == 3:
            x[:, 2] = 1.0
        return Guess(t, x, 0.5 * np.ones((21, 1)))

    return ProblemFamily(
        ("Distance to the line", "Thrust limit"), [0.6, 1.5], [1.4, 3.0], build, cold
    )


@pytest.fixture(scope="module")
def ridge_data() -> Dataset:
    return collect(ridge_family(), 24, seed=0)


# --- The dataset ---------------------------------------------------------------------------


def test_a_family_draws_its_parameters_evenly_and_repeatably() -> None:
    family = ridge_family()
    drawn = family.sample(10, seed=4)
    assert drawn.shape == (10, 2) and family.size == 2
    np.testing.assert_array_equal(drawn, family.sample(10, seed=4))
    assert not np.array_equal(drawn, family.sample(10, seed=5))
    unit = family.unit(drawn)
    assert np.all((unit >= 0.0) & (unit <= 1.0))
    # A Latin hypercube: every tenth of each range is used exactly once.
    for column in unit.T:
        assert sorted(np.floor(10 * column).astype(int)) == list(range(10))
    for wrong in (
        {"names": ("a",), "lower": [0.0, 1.0], "upper": [1.0, 2.0]},
        {"names": ("a",), "lower": [1.0], "upper": [1.0]},
        {"names": (), "lower": [], "upper": []},
    ):
        with pytest.raises(ValueError):
            ProblemFamily(build=lambda v: None, **wrong)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least 1"):
        family.sample(0)


def test_only_answers_that_converge_and_fly_are_kept(ridge_data: Dataset) -> None:
    assert len(ridge_data) == ridge_data.tried == 24
    assert ridge_data.grid[0] == 0.0 and ridge_data.grid[-1] == 1.0
    # The grid is closer near the start, where the push is.
    assert np.diff(ridge_data.grid)[0] < 0.6 * np.diff(ridge_data.grid)[-1]
    example = ridge_data.examples[0]
    assert example.x.shape == (60, 2) and example.u.shape == (60, 1)
    assert example.x[0] == pytest.approx([example.parameters[0], 0.0])
    assert example.x[-1, 0] == pytest.approx(example.parameters[1], abs=1e-3)
    assert example.seconds > 0.0 and example.cost > 0.0
    summary = ridge_data.summary()
    assert summary["examples"] == 24 and summary["grid_points"] == 60
    assert summary["parameters"] == ["Start offset", "Distance to reach"]
    # A row and the trajectory it stands for are the same thing.
    row = ridge_data.targets()[0]
    guess = ridge_data.guess(row)
    assert guess.t[-1] == pytest.approx(example.duration)
    np.testing.assert_array_equal(guess.x, example.x)
    np.testing.assert_array_equal(guess.u, example.u)

    # A solver that does not finish leaves nothing behind.
    calls = []

    def half_the_time(problem: Problem, start: Guess, seconds: float | None):
        calls.append(1)
        return solve(problem, start, max_iter=1 if len(calls) % 2 else 3000)

    updates: list[ProgressUpdate] = []
    some = collect(ridge_family(), 6, seed=1, solver=half_the_time, progress=updates.append)
    assert some.tried == 6 and len(some) == 3
    assert [u.done for u in updates] == [1, 2, 3, 4, 5, 6]
    assert "kept" in updates[1].message and "kept" not in updates[0].message
    with pytest.raises(RuntimeError, match="no problem of the family"):
        collect(ridge_family(), 2, solver=lambda p, g, s: solve(p, g, max_iter=1))


def test_a_dataset_is_saved_and_read_back_whole(ridge_data: Dataset, tmp_path) -> None:
    path = tmp_path / "ridge.npz"
    ridge_data.save(path)
    back = Dataset.load(ridge_data.family, path)
    assert len(back) == len(ridge_data) and back.tried == ridge_data.tried
    np.testing.assert_array_equal(back.grid, ridge_data.grid)
    np.testing.assert_array_equal(back.targets(), ridge_data.targets())
    np.testing.assert_array_equal(back.parameters, ridge_data.parameters)
    assert back.examples[2].cost == ridge_data.examples[2].cost
    assert back.examples[2].iterations == ridge_data.examples[2].iterations
    other = ProblemFamily(("One",), [0.0], [1.0], lambda values: None)  # type: ignore[arg-type,return-value]
    with pytest.raises(ValueError, match="not of this family"):
        Dataset.load(other, path)


# --- The proposers ---------------------------------------------------------------------------


def test_the_nearest_start_is_an_examples_own_answer(ridge_data: Dataset) -> None:
    propose = nearest_start(ridge_data)
    example = ridge_data.examples[5]
    np.testing.assert_array_equal(propose(example.parameters).x, example.x)
    nudged = example.parameters * (1.0 + 1e-6)
    np.testing.assert_array_equal(propose(nudged).x, example.x)


def test_the_interpolant_passes_through_its_examples_and_blends_between(
    ridge_data: Dataset,
) -> None:
    model = Interpolant(ridge_data)
    example = ridge_data.examples[3]
    at = model(example.parameters)
    np.testing.assert_allclose(at.x, example.x, atol=1e-8)
    assert at.t[-1] == pytest.approx(example.duration, abs=1e-8)
    # Between examples it is nearer the true answer than the nearest example is.
    family = ridge_data.family
    values = family.sample(1, seed=123)[0]
    truth = solve(family.build(values), family.cold(family.build(values)))
    grid_t = truth.t[0] + ridge_data.grid * (truth.t[-1] - truth.t[0])
    true_x = np.interp(grid_t, truth.t, truth.x[:, 0])
    blended = np.abs(model(values).x[:, 0] - true_x).max()
    nearest = np.abs(nearest_start(ridge_data)(values).x[:, 0] - true_x).max()
    assert blended < nearest
    few = Dataset(family, ridge_data.grid, ridge_data.examples[:3], 3)
    with pytest.raises(ValueError, match="more examples than parameters"):
        Interpolant(few)


def test_the_neural_network_fits_its_examples_and_runs_without_jax(ridge_data: Dataset) -> None:
    pytest.importorskip("jax")
    net = NeuralWarmStart.fit(ridge_data, epochs=1500, seed=0)
    assert net.losses[-1] < 0.02 * net.losses[0]
    again = NeuralWarmStart.fit(ridge_data, epochs=1500, seed=0)
    np.testing.assert_allclose(net.weights[0][0], again.weights[0][0], rtol=1e-9)
    # A prediction is a trajectory of the right shape, close to the example's.
    example = ridge_data.examples[7]
    guess = net(example.parameters)
    assert guess.x.shape == example.x.shape and guess.u.shape == example.u.shape
    assert guess.t[0] == 0.0 and np.all(np.diff(guess.t) > 0.0)
    assert np.abs(guess.x[:, 0] - example.x[:, 0]).max() < 0.1 * example.parameters[1]
    # Evaluation is plain NumPy on stored weights.
    assert all(isinstance(matrix, np.ndarray) for matrix, _ in net.weights)


# --- What a proposer is worth ---------------------------------------------------------------


@pytest.mark.parametrize("mass", [False, True], ids=["no mass", "with mass"])
@pytest.mark.parametrize("kind", ["rides the dynamics", "direct"])
def test_every_start_reaches_the_same_verified_answer(kind: str, mass: bool) -> None:
    family = ridge_family(mass) if kind == "rides the dynamics" else dash_family(mass)
    data = collect(family, 14, seed=0)
    assert len(data) == 14
    tests = family.sample(3, seed=77)
    proposers = {"nearest": nearest_start(data), "interpolant": Interpolant(data)}
    result = compare_starts(family, proposers, tests)
    rows = {row["start"]: row for row in result.rows()}
    assert set(rows) == {"cold", "nearest", "interpolant"}
    for row in rows.values():
        # Whatever proposed the start, the optimizer and the feasibility
        # report have the last word, and they agree on the answer.
        assert row["solved"] == row["same_answer"] == row["problems"] == 3
        assert row["time_median_s"] > 0.0 and row["iterations_median"] >= 1
    costs = {name: [t["cost"] for t in trials] for name, trials in result.trials.items()}
    np.testing.assert_allclose(costs["nearest"], costs["cold"], rtol=1e-3)
    np.testing.assert_allclose(costs["interpolant"], costs["cold"], rtol=1e-3)
    summary = result.summary()
    assert set(summary["time_saved_against_cold"]) == {"nearest", "interpolant"}
    assert "less solve time than a cold start" in str(result) or "more solve time" in str(result)


def test_a_bad_proposal_costs_time_and_never_a_wrong_answer(ridge_data: Dataset) -> None:
    family = ridge_data.family
    tests = family.sample(3, seed=5)

    def nonsense(values: np.ndarray) -> Guess:
        t = np.linspace(0.0, 3.0, 11)
        return Guess(t, np.column_stack([-np.ones(11), np.sin(t)]), 0.4 * np.ones((11, 1)))

    def raises(values: np.ndarray) -> Guess:
        raise ValueError("no proposal")

    result = compare_starts(family, {"nonsense": nonsense, "broken": raises}, tests)
    rows = {row["start"]: row for row in result.rows()}
    assert rows["broken"]["solved"] == 0 and rows["broken"]["time_median_s"] is None
    assert "ValueError" in result.trials["broken"][0]["status"]
    # The optimizer recovers from a start that is nowhere near, or says it did not.
    for cold, odd in zip(result.trials["cold"], result.trials["nonsense"], strict=True):
        if odd["converged"] and odd["flies"]:
            assert odd["cost"] == pytest.approx(cold["cost"], rel=1e-3)
    assert np.isnan(result.speedup("broken"))
    only = compare_starts(family, {"nearest": nearest_start(ridge_data)}, tests[:1], cold=False)
    assert set(only.trials) == {"nearest"} and only.summary()["time_saved_against_cold"] == {}


def test_a_kind_of_start_can_bring_its_own_solve(ridge_data: Dataset) -> None:
    # A proposal close to the answer is best solved on its own grid as a warm
    # start; the cold start keeps the ordinary solve. Both reach one answer.
    family = ridge_data.family
    tests = family.sample(3, seed=8)
    model = Interpolant(ridge_data)
    used = []

    def watched(problem: Problem, start: Guess, seconds: float | None):
        used.append(start.t.size)
        return solve_from_proposal(problem, start, seconds)

    result = compare_starts(family, {"plain": model, "as it stands": (model, watched)}, tests)
    assert used == [60, 60, 60]  # the proposal's own grid, one solve a problem
    rows = {row["start"]: row for row in result.rows()}
    assert rows["as it stands"]["solved"] == rows["plain"]["solved"] == 3
    # The same answers to what two different meshes allow: the push is short,
    # and where a mesh lets it end moves the cost by parts in a thousand.
    for own, plain in zip(result.trials["as it stands"], result.trials["plain"], strict=True):
        # (One test problem starts far enough down the hill to need almost
        # no push at all, so the costs are compared with an absolute floor.)
        assert own["cost"] == pytest.approx(plain["cost"], rel=1e-2, abs=1e-6)


def test_the_trajectory_finder_returns_the_best_proposal_that_passes_both_reports(
    ridge_data: Dataset,
) -> None:
    family = ridge_data.family
    values = family.sample(1, seed=31)[0]
    proposers = {"interpolant": Interpolant(ridge_data), "nearest": nearest_start(ridge_data)}
    best, candidates = find_trajectory(family, values, proposers, cold=True)
    assert best is not None and feasibility_report(best).passed
    assert [c["start"] for c in candidates] == ["interpolant", "nearest", "cold"]
    assert all(c["converged"] and c["flies"] and c["optimal"] for c in candidates)
    assert best.cost == pytest.approx(min(c["cost"] for c in candidates))
    assert best.x[-1, 0] == pytest.approx(values[1], abs=1e-3)

    def hopeless(problem: Problem, start: Guess, seconds: float | None):
        return solve(problem, start, max_iter=1)

    nothing, tried = find_trajectory(family, values, proposers, solver=hopeless)
    assert nothing is None and not any(c["flies"] for c in tried)


# --- The benchmark's escape, as a family ----------------------------------------------------


@pytest.mark.slow
def test_warm_starts_on_the_reference_escape_reach_the_cold_starts_answer() -> None:
    # The gate's family at a seventh of its size: the thrust level and the
    # keepout radius vary. Too few examples to promise a time saving; the
    # answers must agree whatever proposed the start.
    def build(values: np.ndarray) -> Problem:
        return escape_problem(a_max_ms2=float(values[0]) * 1e-3, keepout_km=float(values[1]))

    family = ProblemFamily(
        ("Thrust acceleration, mm/s^2", "Keep-out radius, km"),
        [0.9, 54000.0],
        [1.5, 64000.0],
        build,
    )
    data = collect(family, 6, seed=0, solve_seconds=150.0)
    assert len(data) >= 5
    tests = family.sample(1, seed=99)
    result = compare_starts(
        family, {"nearest": nearest_start(data), "interpolant": Interpolant(data)}, tests
    )
    for index in range(1):
        cold = result.trials["cold"][index]
        assert cold["converged"] and cold["flies"]
        for name in ("nearest", "interpolant"):
            trial = result.trials[name][index]
            if trial["converged"] and trial["flies"]:
                # A different start can end at a different local optimum, but
                # never at one that does not fly.
                assert trial["cost"] > 0.9 * cold["cost"]
