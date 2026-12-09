r"""Global search: many local solves, and a record of where each one ended.

Every solver in this package is local. It starts from a guess and walks
downhill to the nearest answer that satisfies the first-order conditions, and
a problem with a keepout zone, a free flight time or a lunar pass has several
such answers. A global search wraps the local solver in a strategy for where
to start it:

* **Multi-start.** Solve from many different starting trajectories and keep
  the cheapest answer that can be flown. With :math:`n` independent starts and
  a best answer whose basin catches a fraction :math:`p` of them, the chance of
  missing it is :math:`(1 - p)^n`.
* **Monotonic basin hopping.** Take the best answer so far, disturb it, solve
  again from the disturbed trajectory, and move there only if the new answer
  is cheaper:

  .. math::

      x_{k+1} = \begin{cases} L(x_k + \delta_k) & \text{if } J(L(x_k + \delta_k)) < J(x_k) \\
      x_k & \text{otherwise,} \end{cases}

  with :math:`L` the local solve and :math:`\delta_k` a random disturbance.
  It pays where good answers sit close together, as they do in trajectory
  problems, so that a short hop from one lands in the basin of a better one.

Neither proves a global optimum. What a search can state is its budget, what
it found, and how often it found each answer; :class:`SearchResult` reports
all three, with the local answer the search set out to beat and the
low-energy baseline beside them.

Reference: D. J. Wales and J. P. K. Doye, "Global optimization by
basin-hopping and the lowest energy structures of Lennard-Jones clusters
containing up to 110 atoms", J. Phys. Chem. A 101 (1997), 5111-5116. The
monotonic variant is usually credited to R. H. Leary, "Global optimization on
funneling landscapes", J. Global Optimization 18 (2000), 367-383.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.extended import position_dim
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.guess import GuessError, burn_coast_guess
from orbitect.optimize.problem import Cost, Problem
from orbitect.optimize.refine import solve
from orbitect.optimize.scan import BurnCandidate, BurnScan, ScanError, _candidate, scan_burns
from orbitect.propagate import PropagationError

__all__ = [
    "Baseline",
    "Basin",
    "LocalSolver",
    "SearchResult",
    "SearchRun",
    "burn_seeds",
    "global_search",
    "hop_guess",
    "low_energy_baseline",
]

LocalSolver = Callable[[Problem, Guess, float | None], Solution]
"""A local solve: a problem, a starting trajectory and a time limit in seconds."""


def _cost_unit(problem: Problem) -> tuple[float, str]:
    """Factor from the nondimensional cost to engineering units, and the unit's name."""
    scales = problem.scales
    if problem.cost is Cost.END and problem.end_cost is not None:
        return problem.end_cost.factor, problem.end_cost.unit or "unit"
    if problem.cost is Cost.TIME:
        return float(units.time_to_days(1.0, scales)), "days"
    if problem.cost is Cost.CONTROL_ENERGY:
        return (1e3 * scales.AU_kms2) ** 2 * scales.TU_s, "m^2/s^3"
    return 1e3 * float(units.velocity_to_kms(1.0, scales)), "m/s"


def _cost_name(problem: Problem) -> str:
    """Return what the cost measures, in plain words."""
    if problem.cost is Cost.END and problem.end_cost is not None:
        return problem.end_cost.name.lower()
    return {
        Cost.L1_CONTROL: "thruster effort",
        Cost.DELTA_V: "delta-v",
        Cost.TIME: "flight time",
        Cost.CONTROL_ENERGY: "control energy",
    }.get(problem.cost, "cost")


def _amount(problem: Problem, solution: Solution) -> str:
    """Return a solution's cost in its unit and words, with its delta-v if that differs.

    Thruster effort is in m/s but is not the delta-v: each axis that fires adds
    its own share. A reader who sees m/s reads delta-v, so both are given.
    """
    factor, unit = _cost_unit(problem)
    name = _cost_name(problem)
    text = f"{solution.cost * factor:.6g} {unit} of {name}"
    if name != "delta-v":
        text += f" ({solution.delta_v_ms:.1f} m/s delta-v)"
    return text


def _unit_key(unit: str) -> str:
    """Write a unit as the end of a dictionary key: ``m/s`` becomes ``ms``."""
    return "".join(ch for ch in unit if ch.isalnum()) or "value"


def _default_solver(problem: Problem, guess: Guess, seconds: float | None) -> Solution:
    return solve(problem, guess, max_seconds=seconds)


def _flies(solution: Solution) -> bool:
    """Whether the feasibility report passes: the answer flies and keeps every limit."""
    from orbitect.verify.feasibility import feasibility_report

    try:
        return bool(feasibility_report(solution).passed)
    except (PropagationError, ValueError, FloatingPointError):
        return False


# --- Starts ---------------------------------------------------------------------------


def burn_seeds(
    problem: Problem,
    count: int,
    *,
    seed: int | np.random.Generator = 0,
    delta_v: tuple[float, float] | None = None,
    waits: tuple[float, float] | None = None,
    max_flight_time: float | None = None,
    max_trials: int | None = None,
    spread: bool = True,
    rtol: float = 1e-9,
    atol: float = 1e-11,
    max_seconds: float | None = None,
) -> list[Guess]:
    """Draw random single burns, fly each, and return the ones that arrive as guesses.

    A start for a local solve needs to be a trajectory of roughly the right
    kind, not a good one. Each trial is one burn at full thrust in a direction
    drawn evenly over the sphere, of a size drawn evenly in its logarithm,
    after a wait drawn evenly, followed by a coast. A trial that meets the
    problem's terminal constraints without breaking a path constraint is kept.

    Parameters
    ----------
    problem : Problem
        The problem the seeds are flown in. To seed a solve whose path
        constraints leave almost no single burn standing, pass the same
        problem with those constraints lifted: the local solver enforces them.
    count : int
        Seeds wanted.
    seed : int or numpy.random.Generator
        Seed of the random draws, or the generator to draw from. The same seed
        gives the same seeds.
    delta_v : tuple of float, optional
        Smallest and largest burn, nondimensional velocity. Defaults to what
        full thrust delivers in 0.02 and in 2 percent of the longest flight,
        and for burns that act in an instant to a thousandth of the largest
        burn allowed and that burn.
    waits : tuple of float, optional
        Earliest and latest start of the burn, in time units from the
        problem's ``x0``. Defaults to the departure window if there is one,
        and otherwise to the first tenth of the longest flight.
    max_flight_time : float, optional
        Longest flight to allow. Defaults to the problem's own.
    max_trials : int, optional
        Most burns to fly. Defaults to fifty for each seed wanted.
    spread : bool
        Choose the seeds to differ: from all the trials that arrive, pick
        those farthest apart in flight time and direction. Otherwise the
        first ``count`` that arrive are returned.
    rtol, atol : float
        Integrator tolerances.
    max_seconds : float, optional
        Wall-clock limit on the flights.

    Returns
    -------
    list of Guess
        Up to ``count`` flown trajectories; fewer if too few trials arrive.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    if not problem.terminal or problem.xf is not None:
        raise ValueError(
            "single-burn seeds need a terminal constraint to aim for and no fixed final state"
        )
    rng = np.random.default_rng(seed)
    m = problem.model.control_dim
    span = problem.tf_bounds[1] - problem.t0
    limit = span if max_flight_time is None else float(max_flight_time)
    reach = np.maximum(np.abs(problem.control_lower), np.abs(problem.control_upper))
    full = float(np.linalg.norm(reach))
    if problem.control_norm_max is not None:
        full = min(full, float(problem.control_norm_max))
    if delta_v is None:
        impulsive = bool(getattr(problem.model, "impulsive", False))
        # A burn that acts in an instant is bounded by its own limit; any other
        # by how long full thrust is held.
        delta_v = (1e-3 * full, full) if impulsive else (2e-4 * span * full, 0.02 * span * full)
    low, high = (float(v) for v in delta_v)
    if not 0.0 < low <= high:
        raise ValueError(f"delta_v must be two increasing positive values, got {delta_v!r}")
    if waits is None:
        waits = problem.departure_window or (0.0, 0.1 * span)
    early, late = (float(v) for v in waits)
    if late < early:
        raise ValueError(f"waits must be two increasing values, got {waits!r}")
    trials = 50 * count if max_trials is None else int(max_trials)
    watch = Watch(max_seconds)
    arrived: list[BurnCandidate] = []
    for _ in range(trials):
        if watch.expired or (not spread and len(arrived) >= count):
            break
        direction = rng.normal(size=m)
        direction /= np.linalg.norm(direction)
        wait = float(rng.uniform(early, late))
        size = float(np.exp(rng.uniform(math.log(low), math.log(high))))
        candidate = _candidate(problem, wait, direction, size, limit, rtol, atol)
        if candidate is not None and candidate.reached:
            arrived.append(candidate)
    chosen = _farthest_apart(arrived, count, limit) if spread else arrived[:count]
    scan = BurnScan(problem, tuple(arrived), limit)
    guesses = []
    for candidate in chosen:
        try:
            guesses.append(scan.guess(candidate))
        except (ScanError, PropagationError):
            continue
    return guesses


def _farthest_apart(
    candidates: Sequence[BurnCandidate], count: int, limit: float
) -> list[BurnCandidate]:
    """Pick candidates that differ most in flight time, wait and direction."""
    if len(candidates) <= count:
        return list(candidates)
    features = np.array(
        [[c.flight_time / limit, c.wait / limit, *(0.5 * c.direction)] for c in candidates]
    )
    # Start from the cheapest, then add whichever is farthest from all chosen.
    picked = [int(np.argmin([c.delta_v for c in candidates]))]
    nearest = np.linalg.norm(features - features[picked[0]], axis=1)
    while len(picked) < count:
        following = int(np.argmax(nearest))
        picked.append(following)
        nearest = np.minimum(nearest, np.linalg.norm(features - features[following], axis=1))
    return [candidates[i] for i in picked]


def hop_guess(solution: Solution, rng: np.random.Generator, size: float = 0.1) -> Guess:
    r"""Disturb a solution into a starting trajectory for another solve.

    Three disturbances are applied together, each of relative size ``size``:
    the flight time is stretched by :math:`e^{\sigma \xi}`, the thrust history
    is slid earlier or later along the flight, and a smooth pulse of thrust is
    added at a random time in a random direction. For burns that act in an
    instant, every burn is rescaled and a small burn is added at a random
    node. The states are left as they are: the local solver makes the
    disturbed trajectory obey the dynamics again.

    Parameters
    ----------
    solution : Solution
        The answer to hop from.
    rng : numpy.random.Generator
        Source of the random draws.
    size : float
        Relative size of the disturbance; 0.1 moves the flight time by about
        a tenth and adds a pulse of about a tenth of full thrust.

    Returns
    -------
    Guess
        Within the problem's flight-time and thrust limits.
    """
    if not size > 0.0:
        raise ValueError(f"size must be positive, got {size!r}")
    problem = solution.problem
    guess = solution.as_guess()
    t0 = float(guess.t[0])
    span = float(guess.t[-1] - t0)
    shortest, longest = (bound - problem.t0 for bound in problem.tf_bounds)
    stretched = float(np.clip(span * math.exp(size * rng.normal()), shortest, longest))
    tau = (guess.t - t0) / span
    times = t0 + tau * stretched
    lower, upper = problem.control_lower, problem.control_upper
    reach = np.maximum(np.abs(lower), np.abs(upper))
    m = guess.u.shape[1]
    direction = rng.normal(size=m)
    direction /= np.linalg.norm(direction)
    center = float(rng.uniform(0.0, 1.0))
    strength = size * float(rng.uniform(0.5, 1.5))

    def within(field: NDArray[np.float64]) -> NDArray[np.float64]:
        field = np.clip(field, lower, upper)
        top = problem.control_norm_max
        if top is not None:
            sizes = np.linalg.norm(field, axis=1, keepdims=True)
            field = field * np.minimum(1.0, top / np.maximum(sizes, 1e-300))
        return np.asarray(field)

    if guess.impulses is not None:
        burns = guess.impulses * (1.0 + size * rng.normal())
        typical = float(np.linalg.norm(burns, axis=1).max(initial=0.0))
        if typical == 0.0:
            typical = float(np.linalg.norm(reach))
        node = int(np.argmin(np.abs(tau - center)))
        burns[node] += strength * typical * direction
        return Guess(times, guess.x, guess.u, guess.phase, within(burns))
    slide = 0.5 * size * float(rng.normal())
    slid = np.column_stack(
        [np.interp(tau - slide, tau, guess.u[:, j], left=0.0, right=0.0) for j in range(m)]
    )
    width = float(rng.uniform(0.02, 0.2))
    pulse = np.exp(-0.5 * ((tau - center) / width) ** 2)[:, None] * (strength * reach * direction)
    return Guess(times, guess.x, within(slid * (1.0 + size * rng.normal()) + pulse), guess.phase)


# --- The low-energy baseline ------------------------------------------------------------


@dataclass(frozen=True)
class Baseline:
    """The least single burn a scan found that reaches the goal by coasting.

    It is what the dynamics offer for almost nothing: a small push at the
    right moment, then a long unpowered flight. Every optimized answer is set
    beside it, so that a direct answer is never read as the least possible.

    Attributes
    ----------
    candidate : BurnCandidate or None
        The cheapest burn that arrives; None if none of those tried does.
    tried : int
        Burns flown.
    smallest, largest : float
        Smallest and largest burn tried, nondimensional velocity.
    max_flight_time : float
        Longest flight allowed, nondimensional.
    scales : UnitScales
        Units for the properties in m/s and days.
    complete : bool
        False if a time limit ended the scan early.
    """

    candidate: BurnCandidate | None
    tried: int
    smallest: float
    largest: float
    max_flight_time: float
    scales: Any
    complete: bool = True

    @property
    def found(self) -> bool:
        """Whether any burn tried reaches the goal."""
        return self.candidate is not None

    @property
    def delta_v_ms(self) -> float:
        """The baseline's burn in m/s; NaN if there is none."""
        if self.candidate is None:
            return math.nan
        return 1e3 * float(units.velocity_to_kms(self.candidate.delta_v, self.scales))

    @property
    def flight_days(self) -> float:
        """The baseline's flight time in days; NaN if there is none."""
        if self.candidate is None:
            return math.nan
        return float(units.time_to_days(self.candidate.flight_time, self.scales))

    @property
    def label(self) -> str:
        """The baseline in one plain sentence."""
        to_ms = 1e3 * float(units.velocity_to_kms(1.0, self.scales))
        days = float(units.time_to_days(self.max_flight_time, self.scales))
        if self.candidate is None:
            return (
                f"No single burn of {self.smallest * to_ms:.3g} to {self.largest * to_ms:.3g} m/s "
                f"reaches the goal by coasting within {days:.0f} days with every limit in force "
                f"({self.tried} tried)"
            )
        return (
            f"A single burn of {self.delta_v_ms:.3g} m/s reaches the goal by coasting in "
            f"{self.flight_days:.0f} days"
        )

    def summary(self) -> dict[str, Any]:
        """Return the baseline as plain data, with ``delta_v_ms`` and ``flight_days``."""
        return {
            "found": self.found,
            "delta_v_ms": None if self.candidate is None else self.delta_v_ms,
            "flight_days": None if self.candidate is None else self.flight_days,
            "burns_tried": self.tried,
            "complete": self.complete,
            "label": self.label,
        }


def low_energy_baseline(
    problem: Problem,
    *,
    delta_vs: ArrayLike | None = None,
    waits: ArrayLike | None = None,
    max_flight_time: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Baseline:
    """Scan small burns along and against the velocity for the cheapest that arrives.

    From a start at rest, where there is no velocity to burn along, each axis
    is tried both ways instead.

    Parameters
    ----------
    problem : Problem
        The problem, with every limit in force.
    delta_vs : array_like, optional
        Burn sizes to try, nondimensional velocity. Defaults to 0.5, 1, 2, 5,
        10, 20 and 50 m/s in the problem's units.
    waits : array_like, optional
        Times of the burn after the problem's ``x0``. Defaults to eight spread
        over the departure window if there is one, and otherwise over the
        first tenth of the longest flight.
    max_flight_time : float, optional
        Longest flight to allow. Defaults to the problem's own.
    max_seconds, progress
        Time limit and progress reports, as for
        :func:`orbitect.optimize.scan.scan_burns`.

    Returns
    -------
    Baseline
    """
    scales = problem.scales
    if delta_vs is None:
        sizes = np.asarray(
            units.velocity_to_nd(1e-3 * np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]), scales)
        )
    else:
        sizes = np.atleast_1d(np.asarray(delta_vs, dtype=np.float64))
    if waits is None:
        span = problem.tf_bounds[1] - problem.t0
        early, late = problem.departure_window or (0.0, 0.1 * span)
        times = np.linspace(early, late, 8)
    else:
        times = np.atleast_1d(np.asarray(waits, dtype=np.float64))
    half, m = position_dim(problem.model), problem.model.control_dim
    along: Any = "velocity"
    if not np.any(problem.start_state(float(times[0]))[half : half + m]):
        # A start at rest has no velocity to burn along: try each axis both ways.
        along = np.vstack([np.eye(m), -np.eye(m)])
    scan = scan_burns(
        problem,
        sizes,
        times,
        directions=along,
        max_flight_time=max_flight_time,
        max_seconds=max_seconds,
        progress=progress,
    )
    arrivals = scan.arrivals()
    return Baseline(
        candidate=arrivals[0] if arrivals else None,
        tried=len(scan.candidates),
        smallest=float(sizes.min()),
        largest=float(sizes.max()),
        max_flight_time=scan.max_flight_time,
        scales=scales,
        complete=scan.complete,
    )


# --- The search and its record --------------------------------------------------------


@dataclass(frozen=True)
class SearchRun:
    """One local solve of a search.

    Attributes
    ----------
    index : int
        Position in the order the solves were made.
    kind : str
        ``"local answer"`` for the answer the search sets out to beat,
        ``"start"`` for a solve from a fresh starting trajectory, ``"hop"`` for
        a solve from a disturbed copy of an earlier answer.
    parent : int or None
        For a hop, the index of the run it hopped from.
    solution : Solution or None
        What the solve returned; None if it raised an error.
    flies : bool
        Whether the answer passes the feasibility report. It is flown whether
        or not the solve converged.
    seconds : float
        Wall-clock time of the solve.
    basin : int or None
        Which of the result's basins the answer belongs to; None unless the
        solve converged and the answer flies.
    note : str
        The solver's status, or the error.
    """

    index: int
    kind: str
    parent: int | None
    solution: Solution | None
    flies: bool
    seconds: float
    basin: int | None
    note: str

    @property
    def accepted(self) -> bool:
        """Whether the solve converged to an answer that flies."""
        return self.solution is not None and bool(self.solution.success) and self.flies


@dataclass(frozen=True)
class Basin:
    """One local optimum, and how often the search arrived at it.

    Attributes
    ----------
    index : int
        Rank by cost, cheapest first, from zero.
    solution : Solution
        The cheapest answer found in this basin.
    runs : tuple of int
        Indices of the runs that ended here.
    """

    index: int
    solution: Solution
    runs: tuple[int, ...]

    @property
    def cost(self) -> float:
        """The basin's cost, nondimensional."""
        return float(self.solution.cost)

    @property
    def count(self) -> int:
        """How many solves ended in this basin."""
        return len(self.runs)


def _shape(solution: Solution, points: int = 48) -> NDArray[np.float64]:
    """Positions along a flight at even fractions of its duration."""
    half = solution.x.shape[1] // 2 if solution.x.shape[1] % 2 == 0 else 3
    half = min(half, solution.x.shape[1])
    tau = (solution.t - solution.t[0]) / (solution.t[-1] - solution.t[0])
    grid = np.linspace(0.0, 1.0, points)
    return np.column_stack([np.interp(grid, tau, solution.x[:, j]) for j in range(half)])


def _same_basin(a: Solution, b: Solution, cost_rtol: float, shape_tol: float) -> bool:
    """Whether two answers are the same local optimum: like costs, times and paths."""
    scale = max(abs(a.cost), abs(b.cost), 1e-12)
    if abs(a.cost - b.cost) > cost_rtol * scale:
        return False
    span_a, span_b = float(a.t[-1] - a.t[0]), float(b.t[-1] - b.t[0])
    if abs(span_a - span_b) > shape_tol * max(span_a, span_b):
        return False
    path_a, path_b = _shape(a), _shape(b)
    size = max(float(np.ptp(path_a, axis=0).max()), 1e-12)
    return bool(np.abs(path_a - path_b).max() <= shape_tol * size)


@dataclass(frozen=True)
class SearchResult:
    """What a global search found, and what it cost to look.

    Attributes
    ----------
    problem : Problem
        The problem searched.
    runs : tuple of SearchRun
        Every local solve, in order. The first is the local answer.
    basins : tuple of Basin
        The distinct local optima found, cheapest first.
    baseline : Baseline or None
        The low-energy baseline, if it was asked for.
    seed : int
        Seed of the random draws; the same seed repeats the search.
    budget : dict
        The budget as stated: ``starts``, ``hops``, ``solve_seconds`` and
        ``max_seconds``.
    seconds : float
        Wall-clock time of the whole search.
    complete : bool
        False if the time limit ended the search before its budget was spent.
    gain_tol : float
        Relative drop in cost below which an answer does not count as cheaper.
    """

    problem: Problem
    runs: tuple[SearchRun, ...]
    basins: tuple[Basin, ...]
    baseline: Baseline | None
    seed: int
    budget: dict[str, Any]
    seconds: float
    complete: bool
    gain_tol: float = 1e-4

    @property
    def local(self) -> Solution | None:
        """The local answer the search set out to beat; None if it did not solve."""
        first = self.runs[0] if self.runs else None
        return first.solution if first is not None and first.accepted else None

    @property
    def best(self) -> Solution | None:
        """The cheapest answer that converged and flies; None if there is none."""
        return self.basins[0].solution if self.basins else None

    @property
    def cheapest_flown(self) -> SearchRun | None:
        """The cheapest run whose trajectory flies, whether or not its solve finished.

        A solve stopped by its time limit can hold a trajectory that passes
        the feasibility report. It is not a local optimum and is not counted
        among the answers, but it is a flight that exists: an upper bound on
        the least cost. None if nothing flies.
        """
        flown = [run for run in self.runs if run.flies and run.solution is not None]
        if not flown:
            return None
        return min(flown, key=lambda run: float(run.solution.cost))  # type: ignore[union-attr]

    @property
    def improved(self) -> bool:
        """Whether the search found an answer cheaper than the local one."""
        local, best = self.local, self.best
        if best is None:
            return False
        if local is None:
            return True
        return bool(best.cost < local.cost - self.gain_tol * abs(local.cost))

    @property
    def gain(self) -> float:
        """Share of the local answer's cost that the best answer saves; zero if none."""
        local, best = self.local, self.best
        if local is None or best is None or local.cost == 0.0:
            return 0.0
        return max(0.0, float(1.0 - best.cost / local.cost))

    @property
    def verdict(self) -> str:
        """The outcome in one plain sentence."""
        solves = len(self.runs)
        accepted = sum(run.accepted for run in self.runs)
        local, best = self.local, self.best
        if best is None:
            return f"No answer that flies in {solves} solves"
        if local is None:
            return (
                f"The local solve did not give an answer that flies; the search found "
                f"{_amount(self.problem, best)} in {solves} solves"
            )
        if self.improved:
            return (
                f"Found a cheaper answer: {_amount(self.problem, best)} against the local "
                f"answer's {_amount(self.problem, local)} ({100.0 * self.gain:.2g}% less), "
                f"in {solves} solves"
            )
        return (
            f"No cheaper answer found: {accepted} of {solves} solves converged to "
            f"{len(self.basins)} distinct answers and the local answer, "
            f"{_amount(self.problem, local)}, is the cheapest of them"
        )

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per local solve, in order.

        Keys: ``run``, ``kind``, ``hopped_from``, ``converged``, ``flies``,
        ``basin``, the cost under a key that ends in its unit (``cost_ms`` for
        the fuel costs), ``delta_v_ms``, ``flight_days``, ``time_s`` and
        ``status``.
        """
        factor, unit = _cost_unit(self.problem)
        key = f"cost_{_unit_key(unit)}"
        rows = []
        for run in self.runs:
            solution = run.solution
            row: dict[str, Any] = {
                "run": run.index,
                "kind": run.kind,
                "hopped_from": run.parent,
                "converged": bool(solution is not None and solution.success),
                "flies": run.flies,
                "basin": run.basin,
                key: None if solution is None else float(solution.cost) * factor,
                "delta_v_ms": None if solution is None else solution.delta_v_ms,
                "flight_days": None if solution is None else solution.duration_days,
                "time_s": run.seconds,
                "status": run.note,
            }
            rows.append(row)
        return rows

    def basin_rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per distinct answer, cheapest first.

        Keys: ``basin``, the cost under a key that ends in its unit,
        ``delta_v_ms``, ``flight_days``, ``found`` (how many solves ended
        there), ``first_run`` and ``is_local_answer``.
        """
        factor, unit = _cost_unit(self.problem)
        key = f"cost_{_unit_key(unit)}"
        return [
            {
                "basin": basin.index,
                key: basin.cost * factor,
                "delta_v_ms": basin.solution.delta_v_ms,
                "flight_days": basin.solution.duration_days,
                "found": basin.count,
                "first_run": min(basin.runs),
                "is_local_answer": 0 in basin.runs,
            }
            for basin in self.basins
        ]

    def summary(self) -> dict[str, Any]:
        """Return the headline numbers of the search, for a table or a front end."""
        factor, unit = _cost_unit(self.problem)
        key = _unit_key(unit)
        local, best = self.local, self.best
        flown = self.cheapest_flown
        costs = [basin.cost * factor for basin in self.basins]
        return {
            "solves": len(self.runs),
            "converged_and_fly": sum(run.accepted for run in self.runs),
            "distinct_answers": len(self.basins),
            f"local_cost_{key}": None if local is None else float(local.cost) * factor,
            f"best_cost_{key}": None if best is None else float(best.cost) * factor,
            f"worst_cost_{key}": max(costs) if costs else None,
            "local_delta_v_ms": None if local is None else local.delta_v_ms,
            "best_delta_v_ms": None if best is None else best.delta_v_ms,
            "best_flight_days": None if best is None else best.duration_days,
            "improved": self.improved,
            "gain_percent": 100.0 * self.gain,
            f"cheapest_flown_cost_{key}": (
                None if flown is None or flown.solution is None else flown.solution.cost * factor
            ),
            "cheapest_flown_converged": None if flown is None else flown.accepted,
            "baseline": None if self.baseline is None else self.baseline.summary(),
            "seed": self.seed,
            "budget": dict(self.budget),
            "complete": self.complete,
            "time_s": self.seconds,
            "verdict": self.verdict,
        }

    def __str__(self) -> str:
        factor, unit = _cost_unit(self.problem)
        lines = [self.verdict + ".", ""]
        lines.append(
            f"{'answer':>6}  {'cost [' + unit + ']':>16}  {'delta-v [m/s]':>13}  "
            f"{'days':>6}  {'found':>5}"
        )
        for basin in self.basins:
            mark = "  (the local answer)" if 0 in basin.runs else ""
            lines.append(
                f"{basin.index:>6}  {basin.cost * factor:>16.6g}  "
                f"{basin.solution.delta_v_ms:>13.2f}  {basin.solution.duration_days:>6.1f}  "
                f"{basin.count:>5}{mark}"
            )
        flown = self.cheapest_flown
        if flown is not None and flown.solution is not None and not flown.accepted:
            lines += [
                "",
                f"Cheapest trajectory that flies, from a solve that did not finish (run "
                f"{flown.index}): {flown.solution.cost * factor:.6g} {unit} in "
                f"{flown.solution.duration_days:.1f} days. It is a flight, not a local optimum.",
            ]
        if self.baseline is not None:
            lines += ["", "Low-energy baseline: " + self.baseline.label + "."]
        budget = self.budget
        lines.append(
            f"Budget: {budget['starts']} starts and {budget['hops']} hops, seed {self.seed}; "
            f"{len(self.runs)} solves in {self.seconds:.0f} s"
            + ("" if self.complete else ", stopped by the time limit")
            + "."
        )
        return "\n".join(lines)


def global_search(
    problem: Problem,
    *,
    local: Solution | None = None,
    starts: int | Sequence[Guess] = 8,
    hops: int = 8,
    patience: int = 4,
    hop_size: float = 0.1,
    seed: int = 0,
    solver: LocalSolver | None = None,
    seed_problem: Problem | None = None,
    seed_settings: dict[str, Any] | None = None,
    baseline: bool | Baseline = True,
    solve_seconds: float | None = 120.0,
    cost_rtol: float = 1e-3,
    shape_tol: float = 2e-2,
    gain_tol: float = 1e-4,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> SearchResult:
    """Search for a cheaper answer than a local solve gives, and report what was found.

    The search has three parts. It takes the local answer, solving for it if
    none is given. It solves again from ``starts`` different starting
    trajectories (multi-start). Then it hops: it disturbs the cheapest answer
    found, solves from there, and moves to the new answer only if it is
    cheaper (monotonic basin hopping). Each hop from an answer that has not
    paid is longer than the last: twice the size, then three times. When
    ``patience`` hops from one answer have not found a cheaper one, it hops
    from the next cheapest answer, and stops early when none is left.

    Parameters
    ----------
    problem : Problem
        The problem to search.
    local : Solution, optional
        The local answer to beat. By default the problem is solved once from
        :func:`orbitect.optimize.guess.burn_coast_guess`.
    starts : int or sequence of Guess
        How many random single-burn seeds to solve from (:func:`burn_seeds`),
        or the starting trajectories themselves.
    hops : int
        Most local solves spent hopping.
    patience : int
        Hops from one answer without a gain before moving to another.
    hop_size : float
        Relative size of the first hop from an answer; see :func:`hop_guess`.
    seed : int
        Seed of every random draw. The same seed repeats the search, up to
        solves cut short by a time limit.
    solver : callable, optional
        The local solve, called with a problem, a starting trajectory and a
        time limit in seconds. Defaults to
        :func:`orbitect.optimize.refine.solve`; pass a wrapper of
        :func:`orbitect.optimize.multishoot.solve_shooting` for long flights.
    seed_problem : Problem, optional
        The problem the random seeds are flown in, if not ``problem``: the
        same flight with a constraint lifted, where no single burn survives
        that constraint.
    seed_settings : dict, optional
        Further settings for :func:`burn_seeds`.
    baseline : bool or Baseline
        Whether to scan for the low-energy baseline
        (:func:`low_energy_baseline`), or one found already.
    solve_seconds : float, optional
        Time limit on each local solve.
    cost_rtol, shape_tol : float
        Two answers are the same local optimum when their costs agree to
        ``cost_rtol`` and their flight times and paths to ``shape_tol``, as
        fractions of the cost, the flight time and the path's extent.
    gain_tol : float
        An answer counts as cheaper when its cost is lower by more than this
        fraction.
    max_seconds : float, optional
        Wall-clock limit on the whole search. It stops after the solve in
        progress and returns what it has, with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        every local solve.

    Returns
    -------
    SearchResult
        Print it for the table of distinct answers; ``improved`` says whether
        a cheaper answer than the local one was found.

    Notes
    -----
    A search that finds nothing cheaper has not proved the local answer best.
    It has shown that none of its solves, from the starts and hops it states,
    did better.
    """
    if hops < 0 or patience < 1:
        raise ValueError("hops must not be negative and patience must be at least 1")
    rng = np.random.default_rng(seed)
    run_solver = solver or _default_solver
    watch = Watch(max_seconds, progress)
    runs: list[SearchRun] = []
    planned = starts if isinstance(starts, int) else len(starts)
    total = 1 + planned + hops

    def limit() -> float | None:
        left = watch.remaining
        if left is None:
            return solve_seconds
        return left if solve_seconds is None else min(left, solve_seconds)

    def attempt(
        kind: str, guess: Guess | None, parent: int | None, given: Solution | None
    ) -> None:
        began = time.monotonic()
        solution, note = given, ""
        if solution is None and guess is not None:
            try:
                solution = run_solver(problem, guess, limit())
            except (RuntimeError, ValueError, FloatingPointError) as error:
                note = f"the solve raised {type(error).__name__}: {error}"
        # Flown whether or not the solve finished: a trajectory that flies and
        # keeps every limit is an upper bound on the least cost, optimum or not.
        flies = solution is not None and math.isfinite(solution.cost) and _flies(solution)
        if solution is not None:
            note = str(solution.status)
        runs.append(
            SearchRun(
                index=len(runs),
                kind=kind,
                parent=parent,
                solution=solution,
                flies=flies,
                seconds=time.monotonic() - began,
                basin=None,
                note=note or "no starting trajectory",
            )
        )
        last = runs[-1]
        outcome = "no answer"
        if last.solution is not None:
            factor, unit = _cost_unit(problem)
            state = "not accepted"
            if last.accepted:
                state = "flies"
            elif last.flies:
                state = "flies, but the solve did not finish"
            outcome = f"{last.solution.cost * factor:.6g} {unit}, {state}"
        watch.tell(len(runs), total, f"{kind} {len(runs) - 1}: {outcome}")

    # The local answer.
    first_guess: Guess | None = None
    if local is None:
        try:
            first_guess = burn_coast_guess(problem)
        except (GuessError, ValueError):
            first_guess = None
    attempt("local answer", first_guess, None, local)

    # Multi-start.
    if isinstance(starts, int):
        guesses: list[Guess] = []
        if starts > 0:
            settings = {"seed": rng, **(seed_settings or {})}
            guesses = burn_seeds(seed_problem or problem, starts, **settings)
    else:
        guesses = list(starts)
    complete = True
    for guess in guesses:
        if watch.expired:
            complete = False
            break
        attempt("start", guess, None, None)

    # Monotonic basin hopping, moving on to another answer when one is exhausted.
    # Patience is counted for an answer, not for a run: two runs that ended at
    # the same answer share it.
    hopped: list[tuple[Solution, int]] = []

    def tries(solution: Solution) -> int:
        return sum(
            count for other, count in hopped if _same_basin(other, solution, cost_rtol, shape_tol)
        )

    spent = 0
    while spent < hops and complete:
        if watch.expired:
            complete = False
            break
        open_runs = [r for r in runs if r.accepted and tries(r.solution) < patience]  # type: ignore[arg-type]
        if not open_runs:
            break
        at = min(open_runs, key=lambda r: float(r.solution.cost))  # type: ignore[union-attr]
        incumbent = at.solution
        assert incumbent is not None
        # Each hop from an answer that has not paid is longer than the last.
        reach = hop_size * (1 + tries(incumbent))
        hopped.append((incumbent, 1))
        attempt("hop", hop_guess(incumbent, rng, reach), at.index, None)
        spent += 1

    found: Baseline | None
    if isinstance(baseline, Baseline):
        found = baseline
    elif baseline and problem.terminal and problem.xf is None:
        found = low_energy_baseline(problem, max_seconds=watch.remaining)
    else:
        found = None

    basins, labelled = _basins(runs, cost_rtol, shape_tol)
    return SearchResult(
        problem=problem,
        runs=tuple(labelled),
        basins=tuple(basins),
        baseline=found,
        seed=seed,
        budget={
            "starts": planned,
            "hops": hops,
            "solve_seconds": solve_seconds,
            "max_seconds": max_seconds,
        },
        seconds=watch.elapsed,
        complete=complete,
        gain_tol=gain_tol,
    )


def _basins(
    runs: Sequence[SearchRun], cost_rtol: float, shape_tol: float
) -> tuple[list[Basin], list[SearchRun]]:
    """Group the accepted runs into distinct answers, cheapest first, and label the runs."""
    groups: list[list[SearchRun]] = []
    accepted = sorted(
        (run for run in runs if run.accepted),
        key=lambda run: float(run.solution.cost),  # type: ignore[union-attr]
    )
    for run in accepted:
        assert run.solution is not None
        for group in groups:
            head = group[0].solution
            assert head is not None
            if _same_basin(head, run.solution, cost_rtol, shape_tol):
                group.append(run)
                break
        else:
            groups.append([run])
    basins = []
    where: dict[int, int] = {}
    for index, group in enumerate(groups):
        head = group[0].solution
        assert head is not None
        basins.append(Basin(index, head, tuple(sorted(run.index for run in group))))
        for run in group:
            where[run.index] = index
    labelled = [
        SearchRun(
            run.index,
            run.kind,
            run.parent,
            run.solution,
            run.flies,
            run.seconds,
            where.get(run.index),
            run.note,
        )
        for run in runs
    ]
    return basins, labelled
