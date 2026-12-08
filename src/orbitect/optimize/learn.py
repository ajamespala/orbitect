r"""Learned warm starts: a model of the solver's own answers proposes where to start.

A local solve spends most of its time getting from a crude guess to the
neighbourhood of the answer. Across a family of problems that differ in a few
numbers (a thrust level, the size of a keepout zone, a distance to reach) the
answers change smoothly with those numbers, so a model fitted to answers
already found can propose a start much closer than a crude guess. Three
proposers are offered, from the simplest up:

* the nearest solved problem's answer;
* a smooth interpolant of the answers over the parameters (radial basis
  functions);
* a small neural network, :math:`\theta \mapsto (t_f, x(\tau), u(\tau))` on a
  fixed grid of flight fractions :math:`\tau`, fitted by minimizing the mean
  squared error over the solved examples,

  .. math::

      \min_w\ \frac1N \sum_{i=1}^N
      \bigl\lVert g_w(\hat\theta_i) - \hat y_i \bigr\rVert^2 ,

  with inputs and outputs scaled to zero mean and unit spread.

None of them is trusted. A proposal is only a starting trajectory: the
optimizer refines it, and the feasibility and Pontryagin reports check the
result exactly as they check any other. Learning changes how long the solve
takes, never what counts as an answer. The training set holds only answers
that converged and passed the feasibility report.

The neural network needs JAX, an optional extra (``pip install
orbitect[learn]``); everything else here runs without it.

Reference: D. Izzo and E. Öztürk, "Real-time guidance for low-thrust transfers
using deep neural networks", Journal of Guidance, Control, and Dynamics
(2021), on networks trained on optimal trajectories; the warm-start use
follows the same idea with the optimizer kept in the loop.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import RBFInterpolator

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.guess import GuessError, burn_coast_guess
from orbitect.optimize.problem import Problem
from orbitect.optimize.refine import solve
from orbitect.propagate import PropagationError

__all__ = [
    "Dataset",
    "Example",
    "Interpolant",
    "NeuralWarmStart",
    "ProblemFamily",
    "StartComparison",
    "collect",
    "compare_starts",
    "find_trajectory",
    "nearest_start",
    "solve_from_proposal",
]

Solver = Callable[[Problem, Guess, float | None], Solution]
Proposer = Callable[[NDArray[np.float64]], Guess]


def _default_solver(problem: Problem, guess: Guess, seconds: float | None) -> Solution:
    return solve(problem, guess, max_seconds=seconds)


def solve_from_proposal(problem: Problem, guess: Guess, seconds: float | None) -> Solution:
    """Solve from a proposed trajectory on its own grid, as a warm start.

    A proposal that is already close to the answer is best used as it
    stands: on the grid it was stored on, which is dense where the thrust
    is, and without first pushing every unknown away from its bounds. Pass
    this as the solver for a learned start. From a crude start it is the
    wrong choice.
    """
    return solve(problem, guess, mesh=guess.mesh, warm_start=True, max_seconds=seconds)


def _flies(solution: Solution) -> bool:
    from orbitect.verify.feasibility import feasibility_report

    try:
        return bool(feasibility_report(solution).passed)
    except (PropagationError, ValueError, FloatingPointError):
        return False


@dataclass(frozen=True)
class ProblemFamily:
    """A family of problems that differ in a few numbers.

    Parameters
    ----------
    names : sequence of str
        Plain-language name of each parameter, with its unit.
    lower, upper : array_like
        Range of each parameter.
    build : callable
        ``build(parameters)`` returns the problem for one set of values.
    cold : callable, optional
        ``cold(problem)`` returns the starting trajectory used when nothing
        has been learned. Defaults to
        :func:`orbitect.optimize.guess.burn_coast_guess`.
    """

    names: tuple[str, ...]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    build: Callable[[NDArray[np.float64]], Problem]
    cold: Callable[[Problem], Guess] = burn_coast_guess

    def __post_init__(self) -> None:
        names = tuple(self.names)
        lower = np.array(self.lower, dtype=np.float64)
        upper = np.array(self.upper, dtype=np.float64)
        if lower.shape != (len(names),) or upper.shape != lower.shape or not names:
            raise ValueError("give one lower and one upper value for each named parameter")
        if np.any(lower >= upper):
            raise ValueError("every lower value must be below its upper value")
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def size(self) -> int:
        """Number of parameters."""
        return len(self.names)

    def sample(self, count: int, seed: int | np.random.Generator = 0) -> NDArray[np.float64]:
        """Draw parameter values evenly over the family's ranges, shape (count, size).

        A Latin hypercube: each parameter's range is cut into ``count`` slices
        and every slice is used once, so few draws still cover the ranges.
        """
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")
        rng = np.random.default_rng(seed)
        slices = np.column_stack([rng.permutation(count) for _ in range(self.size)])
        unit = (slices + rng.uniform(size=(count, self.size))) / count
        return np.asarray(self.lower + unit * (self.upper - self.lower))

    def unit(self, parameters: ArrayLike) -> NDArray[np.float64]:
        """Scale parameter values to the range 0 to 1."""
        return np.asarray(
            (np.asarray(parameters, dtype=np.float64) - self.lower) / (self.upper - self.lower)
        )


@dataclass(frozen=True)
class Example:
    """One solved problem of a family, on the family's fixed grid.

    Attributes
    ----------
    parameters : numpy.ndarray
        The parameter values.
    duration : float
        Flight time, nondimensional.
    x, u : numpy.ndarray
        States and controls at the grid's flight fractions, shapes (K, n) and (K, m).
    cost : float
        The answer's cost.
    seconds : float
        Wall-clock time of the solve that found it.
    iterations : int
        Iterations of that solve's last pass.
    """

    parameters: NDArray[np.float64]
    duration: float
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    cost: float
    seconds: float
    iterations: int


def _resample(solution: Solution, grid: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
    """Read a solution's states and controls at fixed fractions of its flight."""
    span = float(solution.t[-1] - solution.t[0])
    tau = (solution.t - solution.t[0]) / span
    x = np.column_stack(
        [np.interp(grid, tau, solution.x[:, j]) for j in range(solution.x.shape[1])]
    )
    u = np.asarray(solution.control(solution.t[0] + grid * span))
    return x, u


@dataclass(frozen=True)
class Dataset:
    """Verified answers of a family of problems, on one grid of flight fractions.

    Attributes
    ----------
    family : ProblemFamily
        The family the examples belong to.
    grid : numpy.ndarray
        Flight fractions from 0 to 1 at which every example is stored. It is
        closer near the start, where a departure's thrust usually is.
    examples : tuple of Example
        The solved problems. Only answers that converged and passed the
        feasibility report are kept.
    tried : int
        Problems attempted, including those that did not yield an example.
    t0 : float
        Initial time of the problems.
    """

    family: ProblemFamily
    grid: NDArray[np.float64]
    examples: tuple[Example, ...]
    tried: int = 0
    t0: float = 0.0

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def parameters(self) -> NDArray[np.float64]:
        """Parameter values of the examples, shape (N, size)."""
        return np.array([example.parameters for example in self.examples])

    def targets(self) -> NDArray[np.float64]:
        """Every example as one row: flight time, then states, then controls."""
        return np.array(
            [
                np.concatenate([[example.duration], example.x.ravel(), example.u.ravel()])
                for example in self.examples
            ]
        )

    def guess(self, row: ArrayLike) -> Guess:
        """Turn one row, as :meth:`targets` lays it out, into a starting trajectory."""
        values = np.asarray(row, dtype=np.float64)
        K = self.grid.size
        n = self.examples[0].x.shape[1]
        m = self.examples[0].u.shape[1]
        duration = float(values[0])
        x = values[1 : 1 + K * n].reshape(K, n)
        u = values[1 + K * n :].reshape(K, m)
        return Guess(self.t0 + self.grid * duration, x, u)

    def add(self, parameters: ArrayLike, solution: Solution, seconds: float = 0.0) -> Dataset:
        """Return the dataset with one more verified answer."""
        x, u = _resample(solution, self.grid)
        example = Example(
            np.array(parameters, dtype=np.float64),
            float(solution.t[-1] - solution.t[0]),
            x,
            u,
            float(solution.cost),
            float(seconds),
            int(solution.iterations),
        )
        return Dataset(self.family, self.grid, (*self.examples, example), self.tried + 1, self.t0)

    def save(self, path: Any) -> None:
        """Write the examples to a NumPy ``.npz`` file.

        The family's ``build`` is code and is not stored; :meth:`load` takes
        the family again.
        """
        np.savez(
            path,
            grid=self.grid,
            parameters=self.parameters,
            targets=self.targets(),
            shape=np.array([self.examples[0].x.shape[1], self.examples[0].u.shape[1]]),
            cost=np.array([example.cost for example in self.examples]),
            seconds=np.array([example.seconds for example in self.examples]),
            iterations=np.array([example.iterations for example in self.examples]),
            tried=np.array(self.tried),
            t0=np.array(self.t0),
        )

    @classmethod
    def load(cls, family: ProblemFamily, path: Any) -> Dataset:
        """Read examples written by :meth:`save`, for the family they were solved for."""
        with np.load(path) as stored:
            grid = np.array(stored["grid"])
            n, m = (int(v) for v in stored["shape"])
            K = grid.size
            if stored["parameters"].shape[1] != family.size:
                raise ValueError("the file's examples are not of this family")
            examples = tuple(
                Example(
                    np.array(values),
                    float(row[0]),
                    np.array(row[1 : 1 + K * n]).reshape(K, n),
                    np.array(row[1 + K * n :]).reshape(K, m),
                    float(cost),
                    float(seconds),
                    int(iterations),
                )
                for values, row, cost, seconds, iterations in zip(
                    stored["parameters"],
                    stored["targets"],
                    stored["cost"],
                    stored["seconds"],
                    stored["iterations"],
                    strict=True,
                )
            )
            return cls(family, grid, examples, int(stored["tried"]), float(stored["t0"]))

    def summary(self) -> dict[str, Any]:
        """Return how many problems were tried and kept, and how long the solves took."""
        times = [example.seconds for example in self.examples]
        return {
            "examples": len(self.examples),
            "tried": self.tried,
            "grid_points": int(self.grid.size),
            "parameters": list(self.family.names),
            "solve_time_median_s": float(np.median(times)) if times else None,
            "solve_time_total_s": float(np.sum(times)),
        }


def _grid(points: int) -> NDArray[np.float64]:
    """Flight fractions from 0 to 1, closer together near the start."""
    even = np.linspace(0.0, 1.0, points)
    return np.asarray(0.5 * (even + even * even))


def collect(
    family: ProblemFamily,
    count: int,
    *,
    seed: int = 0,
    points: int = 60,
    solver: Solver | None = None,
    solve_seconds: float | None = 120.0,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Dataset:
    """Solve problems drawn from a family and keep the answers that check out.

    Each problem is solved from its cold start. An answer is kept only if the
    solve converged and the answer passes the feasibility report, so the
    training set holds nothing the engine would not stand behind.

    Parameters
    ----------
    family : ProblemFamily
        The family to draw from.
    count : int
        Problems to attempt.
    seed : int
        Seed of the draw.
    points : int
        Grid points every answer is stored on.
    solver : callable, optional
        The local solve: a problem, a start and a time limit. Defaults to
        :func:`orbitect.optimize.refine.solve`.
    solve_seconds : float, optional
        Time limit on each solve.
    max_seconds, progress
        A time limit on the whole collection, checked between solves, and
        progress reports. Cut short, the dataset holds what was solved.

    Returns
    -------
    Dataset
    """
    run = solver or _default_solver
    watch = Watch(max_seconds, progress)
    data: Dataset | None = None
    tried = 0
    for index, parameters in enumerate(family.sample(count, seed)):
        if watch.expired:
            break
        tried += 1
        problem = family.build(parameters)
        note = "no starting trajectory"
        try:
            start = family.cold(problem)
            began = time.perf_counter()
            answer = run(problem, start, solve_seconds)
            took = time.perf_counter() - began
            note = str(answer.status)
            if answer.success and _flies(answer):
                if data is None:
                    data = Dataset(family, _grid(points), (), 0, float(problem.t0))
                data = data.add(parameters, answer, took)
                note = f"kept, {took:.1f} s"
        except (GuessError, RuntimeError, ValueError) as error:
            note = f"{type(error).__name__}: {error}"
        watch.tell(index + 1, count, f"problem {index + 1} of {count}: {note}")
    if data is None:
        raise RuntimeError("no problem of the family gave an answer that could be kept")
    return Dataset(data.family, data.grid, data.examples, tried, data.t0)


# --- Proposers ----------------------------------------------------------------------------


def nearest_start(data: Dataset) -> Proposer:
    """Return a proposer that starts from the nearest solved problem's answer.

    Nearest in the parameters, each scaled to its range. It is the baseline
    any learned proposer has to beat.
    """
    known = data.family.unit(data.parameters)
    rows = data.targets()

    def propose(parameters: NDArray[np.float64]) -> Guess:
        distance = np.linalg.norm(known - data.family.unit(parameters), axis=1)
        return data.guess(rows[int(np.argmin(distance))])

    return propose


@dataclass(frozen=True)
class Interpolant:
    """A smooth interpolant of a family's answers over its parameters.

    Radial basis functions (thin-plate splines) through every example: it
    reproduces the examples exactly and blends between them. Needs more
    examples than parameters.

    Parameters
    ----------
    data : Dataset
        The examples.
    smoothing : float
        Zero passes through every example; larger values fit them loosely,
        which helps when neighbouring answers belong to different local optima.
    """

    data: Dataset
    smoothing: float = 0.0
    _model: Any = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.data) <= self.data.family.size + 1:
            raise ValueError("the interpolant needs more examples than parameters, plus two")
        model = RBFInterpolator(
            self.data.family.unit(self.data.parameters),
            self.data.targets(),
            kernel="thin_plate_spline",
            smoothing=self.smoothing,
        )
        object.__setattr__(self, "_model", model)

    def __call__(self, parameters: ArrayLike) -> Guess:
        """Propose a starting trajectory for one set of parameter values."""
        at = self.data.family.unit(np.asarray(parameters, dtype=np.float64))[None, :]
        return self.data.guess(self._model(at)[0])


@dataclass(frozen=True)
class NeuralWarmStart:
    """A small neural network that maps a family's parameters to a starting trajectory.

    Build one with :meth:`fit`. It needs JAX.

    Attributes
    ----------
    data : Dataset
        The examples it was fitted to; it supplies the grid and the layout.
    weights : tuple
        For each layer, its matrix and its offsets.
    scales : tuple of numpy.ndarray
        Mean and spread of the scaled inputs and of the outputs.
    losses : numpy.ndarray
        Mean squared error on the training examples after each pass, in
        scaled units.
    """

    data: Dataset
    weights: tuple[tuple[NDArray[np.float64], NDArray[np.float64]], ...]
    scales: tuple[NDArray[np.float64], ...]
    losses: NDArray[np.float64]

    @classmethod
    def fit(
        cls,
        data: Dataset,
        *,
        hidden: Sequence[int] = (64, 64),
        epochs: int = 2000,
        rate: float = 3e-3,
        decay: float = 1e-5,
        seed: int = 0,
    ) -> NeuralWarmStart:
        """Fit the network to a dataset by gradient descent (Adam) on the mean squared error.

        Parameters
        ----------
        data : Dataset
            Verified answers of one family.
        hidden : sequence of int
            Width of each hidden layer; tanh between layers.
        epochs : int
            Passes over the whole dataset.
        rate : float
            Step size.
        decay : float
            Weight on the squared size of the matrices, which keeps a network
            fitted to few examples from bending wildly between them.
        seed : int
            Seed of the starting weights.

        Raises
        ------
        ImportError
            If JAX is not installed.
        """
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as error:  # pragma: no cover - exercised only without JAX
            raise ImportError(
                "the neural warm start needs JAX: pip install orbitect[learn]"
            ) from error
        jax.config.update("jax_enable_x64", True)
        inputs = data.family.unit(data.parameters)
        targets = data.targets()
        in_mean, in_spread = inputs.mean(axis=0), np.maximum(inputs.std(axis=0), 1e-9)
        out_mean = targets.mean(axis=0)
        # A component that never changes carries no information; leave it be.
        out_spread = np.where(targets.std(axis=0) > 1e-12, targets.std(axis=0), 1.0)
        X = jnp.asarray((inputs - in_mean) / in_spread)
        Y = jnp.asarray((targets - out_mean) / out_spread)
        sizes = [inputs.shape[1], *hidden, targets.shape[1]]
        rng = np.random.default_rng(seed)
        params = [
            (
                jnp.asarray(rng.normal(size=(a, b)) / math.sqrt(a)),
                jnp.zeros(b),
            )
            for a, b in itertools.pairwise(sizes)
        ]

        def forward(weights: Any, x: Any) -> Any:
            for matrix, offset in weights[:-1]:
                x = jnp.tanh(x @ matrix + offset)
            matrix, offset = weights[-1]
            return x @ matrix + offset

        def loss(weights: Any) -> Any:
            error = forward(weights, X) - Y
            size = sum(jnp.sum(matrix * matrix) for matrix, _ in weights)
            return jnp.mean(error * error) + decay * size

        # Adam, written out: running means of the gradient and of its square.
        def one_step(weights: Any, first: Any, second: Any, count: Any) -> Any:
            value, slope = jax.value_and_grad(loss)(weights)
            first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, slope)
            second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, second, slope)
            scale = rate * jnp.sqrt(1.0 - 0.999**count) / (1.0 - 0.9**count)
            weights = jax.tree.map(
                lambda w, m, v: w - scale * m / (jnp.sqrt(v) + 1e-8), weights, first, second
            )
            return weights, first, second, value

        step = jax.jit(one_step)
        first = jax.tree.map(jnp.zeros_like, params)
        second = jax.tree.map(jnp.zeros_like, params)
        losses = np.empty(epochs)
        for epoch in range(epochs):
            params, first, second, value = step(params, first, second, epoch + 1.0)
            losses[epoch] = float(value)
        weights = tuple((np.asarray(matrix), np.asarray(offset)) for matrix, offset in params)
        return cls(data, weights, (in_mean, in_spread, out_mean, out_spread), losses)

    def __call__(self, parameters: ArrayLike) -> Guess:
        """Propose a starting trajectory for one set of parameter values.

        Evaluated with NumPy, so a fitted network needs no JAX to use.
        """
        in_mean, in_spread, out_mean, out_spread = self.scales
        x = (self.data.family.unit(np.asarray(parameters, dtype=np.float64)) - in_mean) / in_spread
        for matrix, offset in self.weights[:-1]:
            x = np.tanh(x @ matrix + offset)
        matrix, offset = self.weights[-1]
        return self.data.guess((x @ matrix + offset) * out_spread + out_mean)


# --- Measuring what a proposer is worth ---------------------------------------------------


@dataclass(frozen=True)
class StartComparison:
    """The same problems solved from several kinds of start, side by side.

    Attributes
    ----------
    family : ProblemFamily
        The family the problems came from.
    parameters : numpy.ndarray
        The test problems' parameter values, shape (problems, size).
    trials : dict
        For each kind of start, by name: one dictionary per test problem with
        ``converged``, ``flies``, ``cost``, ``time_s``, ``iterations`` and
        ``status``.
    """

    family: ProblemFamily
    parameters: NDArray[np.float64]
    trials: dict[str, tuple[dict[str, Any], ...]]

    def rows(self) -> list[dict[str, Any]]:
        """Return one dictionary per kind of start, with its totals over the test problems.

        ``solved`` counts answers that converged and fly; ``same_answer``
        those whose cost is within a thousandth of the cheapest any start
        found for that problem; the times and iterations are medians over
        the problems that kind of start solved.
        """
        problems = len(self.parameters)
        best = [
            min(
                (
                    t[i]["cost"]
                    for t in self.trials.values()
                    if t[i]["converged"] and t[i]["flies"]
                ),
                default=math.nan,
            )
            for i in range(problems)
        ]
        rows = []
        for name, trials in self.trials.items():
            good = [t for t in trials if t["converged"] and t["flies"]]
            same = sum(
                1
                for i, t in enumerate(trials)
                if t["converged"] and t["flies"] and t["cost"] <= best[i] + 1e-3 * abs(best[i])
            )
            rows.append(
                {
                    "start": name,
                    "problems": problems,
                    "solved": len(good),
                    "same_answer": same,
                    "time_median_s": float(np.median([t["time_s"] for t in good]))
                    if good
                    else None,
                    "time_total_s": float(sum(t["time_s"] for t in trials)),
                    "iterations_median": (
                        float(np.median([t["iterations"] for t in good])) if good else None
                    ),
                }
            )
        return rows

    def speedup(self, name: str, against: str = "cold") -> float:
        """Total solve time from one kind of start as a share saved against another.

        Over the test problems both kinds solved; 0.4 means 40 percent less time.
        """
        ours, theirs = self.trials[name], self.trials[against]
        both = [
            (a["time_s"], b["time_s"])
            for a, b in zip(ours, theirs, strict=True)
            if a["converged"] and a["flies"] and b["converged"] and b["flies"]
        ]
        if not both:
            return math.nan
        return float(1.0 - sum(a for a, _ in both) / sum(b for _, b in both))

    def summary(self) -> dict[str, Any]:
        """Return the rows and each start's time saved against the cold start."""
        saved = {
            name: self.speedup(name)
            for name in self.trials
            if name != "cold" and "cold" in self.trials
        }
        return {
            "problems": len(self.parameters),
            "rows": self.rows(),
            "time_saved_against_cold": saved,
        }

    def __str__(self) -> str:
        lines = [
            f"{'start':<14}{'solved':>8}{'same answer':>13}{'median s':>10}{'total s':>9}"
            f"{'median iterations':>19}"
        ]
        for row in self.rows():
            median = "-" if row["time_median_s"] is None else f"{row['time_median_s']:.2f}"
            passes = "-" if row["iterations_median"] is None else f"{row['iterations_median']:.0f}"
            lines.append(
                f"{row['start']:<14}{row['solved']:>5} of {row['problems']:<2}"
                f"{row['same_answer']:>9}{median:>12}{row['time_total_s']:>9.1f}{passes:>15}"
            )
        for name, saved in self.summary()["time_saved_against_cold"].items():
            if math.isfinite(saved):
                word = "less" if saved >= 0.0 else "more"
                lines.append(
                    f"{name}: {abs(100.0 * saved):.0f}% {word} solve time than a cold start"
                )
        return "\n".join(lines)


def compare_starts(
    family: ProblemFamily,
    proposers: dict[str, Proposer | tuple[Proposer, Solver]],
    parameters: ArrayLike,
    *,
    solver: Solver | None = None,
    solve_seconds: float | None = 120.0,
    cold: bool = True,
    progress: ProgressCallback | None = None,
) -> StartComparison:
    """Solve the same test problems from several kinds of start and time each.

    Parameters
    ----------
    family : ProblemFamily
        The family of problems.
    proposers : dict
        Kinds of start by name: each maps parameter values to a starting
        trajectory. A pair of a proposer and a solver gives that kind of
        start its own local solve, such as :func:`solve_from_proposal`.
    parameters : array_like, shape (problems, size)
        The test problems. They should not be among the examples the
        proposers were fitted to.
    solver : callable, optional
        The local solve, the same for every kind of start.
    solve_seconds : float, optional
        Time limit on each solve.
    cold : bool
        Also solve from the family's cold start, under the name ``"cold"``.
    progress : callable, optional
        Called after every solve.

    Returns
    -------
    StartComparison
        Every answer is checked with the feasibility report, whatever
        proposed its start.
    """
    run = solver or _default_solver
    tests = np.atleast_2d(np.asarray(parameters, dtype=np.float64))
    kinds: dict[str, Any] = {"cold": None} if cold else {}
    kinds.update(proposers)
    watch = Watch(None, progress)
    trials: dict[str, list[dict[str, Any]]] = {name: [] for name in kinds}
    done, total = 0, len(kinds) * len(tests)
    for values in tests:
        problem = family.build(values)
        for name, kind in kinds.items():
            propose, own = kind if isinstance(kind, tuple) else (kind, run)
            trial: dict[str, Any] = {
                "converged": False,
                "flies": False,
                "cost": math.nan,
                "time_s": 0.0,
                "iterations": 0,
                "status": "",
            }
            began = time.perf_counter()
            try:
                # Making the start is part of what a kind of start costs.
                start = family.cold(problem) if propose is None else propose(values)
                answer = own(problem, start, solve_seconds)
                trial.update(
                    converged=bool(answer.success),
                    cost=float(answer.cost),
                    iterations=int(answer.iterations),
                    status=str(answer.status),
                )
                trial["time_s"] = time.perf_counter() - began
                trial["flies"] = bool(answer.success) and _flies(answer)
            except (GuessError, RuntimeError, ValueError) as error:
                trial["time_s"] = time.perf_counter() - began
                trial["status"] = f"{type(error).__name__}: {error}"
            trials[name].append(trial)
            done += 1
            watch.tell(done, total, f"{name}: {trial['status']} in {trial['time_s']:.1f} s")
    return StartComparison(family, tests, {name: tuple(runs) for name, runs in trials.items()})


def find_trajectory(
    family: ProblemFamily,
    parameters: ArrayLike,
    proposers: dict[str, Proposer],
    *,
    solver: Solver | None = None,
    solve_seconds: float | None = 120.0,
    cold: bool = False,
) -> tuple[Solution | None, list[dict[str, Any]]]:
    """Propose trajectories for a new problem, refine each, and return the best that checks out.

    Every proposal goes through the optimizer and then both reports: the
    feasibility report must pass, and the Pontryagin report's verdict is
    recorded. The cheapest answer that converged and flies is returned.

    Parameters
    ----------
    family : ProblemFamily
        The family of problems.
    parameters : array_like
        The new problem's parameter values.
    proposers : dict
        Proposers by name.
    solver, solve_seconds
        The local solve and its time limit.
    cold : bool
        Also try the family's cold start.

    Returns
    -------
    solution : Solution or None
        The best verified answer; None if no proposal led to one.
    candidates : list of dict
        One entry per proposal: ``start``, ``converged``, ``flies``,
        ``optimal`` (the Pontryagin verdict, or None where the report does
        not apply), ``cost``, ``time_s`` and ``status``.
    """
    from orbitect.verify.pontryagin import pontryagin_report

    run = solver or _default_solver
    values = np.asarray(parameters, dtype=np.float64)
    problem = family.build(values)
    kinds: dict[str, Proposer | None] = dict(proposers)
    if cold:
        kinds["cold"] = None
    best: Solution | None = None
    candidates = []
    for name, propose in kinds.items():
        began = time.perf_counter()
        entry: dict[str, Any] = {
            "start": name,
            "converged": False,
            "flies": False,
            "optimal": None,
            "cost": math.nan,
            "time_s": 0.0,
            "status": "",
        }
        try:
            start = family.cold(problem) if propose is None else propose(values)
            answer = run(problem, start, solve_seconds)
            entry.update(converged=bool(answer.success), cost=float(answer.cost))
            entry["status"] = str(answer.status)
            entry["flies"] = bool(answer.success) and _flies(answer)
            if entry["flies"]:
                try:
                    entry["optimal"] = bool(pontryagin_report(answer).passed)
                except (ValueError, NotImplementedError, TypeError):
                    entry["optimal"] = None
                if best is None or answer.cost < best.cost:
                    best = answer
        except (GuessError, RuntimeError, ValueError) as error:
            entry["status"] = f"{type(error).__name__}: {error}"
        entry["time_s"] = time.perf_counter() - began
        candidates.append(entry)
    return best, candidates
