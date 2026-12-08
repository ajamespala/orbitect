"""The benchmark suite: shared problems with published answers, scored in one call.

A benchmark is a problem, a published value for one quantity of its answer, and
where that value comes from. Running it solves the problem, measures the
quantity, compares it with the published value and runs the feasibility and
Pontryagin reports on the answer. :func:`run_all` runs the whole suite under one
time limit and reports progress after each solve.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from orbitect.benchmarks import orbits, textbook
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.refine import solve
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

__all__ = [
    "BENCHMARKS",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkRun",
    "benchmark",
    "run_all",
    "run_benchmark",
]

Tick = Callable[[str], None] | None
Solver = Callable[[str | None, float | None, Tick], tuple[Any, str]]

PASS, FAIL, NOT_COVERED, NOT_RUN = "pass", "fail", "not covered", "not run"


@dataclass(frozen=True)
class Benchmark:
    """One problem of the suite and the published value it is scored against.

    Attributes
    ----------
    name : str
        Short identifier, for :func:`run_benchmark`.
    title : str
        Plain-language name.
    quantity : str
        What is compared, for example ``"Least time"``.
    unit : str
        Unit of the quantity.
    published : float
        The published value, in ``unit``.
    source : str
        Where the published value comes from.
    solver : callable
        ``solver(method, max_seconds, tick)`` returns the solution and the
        transcription used. ``method`` None means the problem's own choice.
    value : callable
        Reads the quantity, in ``unit``, from a solution.
    tolerance : float
        Largest relative difference from the published value that still agrees.
    expected_offset : float
        Relative difference expected by design, for a published value that is a
        limit the solved problem does not reach; zero for most rows.
    kind : str
        ``"textbook"`` or ``"orbit"``.
    end : str
        ``"direct"`` or ``"low-energy"``: which end of the trade the case is.
    mass : bool
        Whether the vehicle's mass is in the model.
    slow : bool
        Whether a solve takes more than about fifteen seconds.
    pontryagin_options : dict
        Settings for the Pontryagin report where a row needs other than the
        defaults, as the docs state them for that case.
    """

    name: str
    title: str
    quantity: str
    unit: str
    published: float
    source: str
    solver: Solver = field(repr=False)
    value: Callable[[Any], float] = field(repr=False)
    tolerance: float = 1e-4
    expected_offset: float = 0.0
    kind: str = "textbook"
    end: str = "direct"
    mass: bool = False
    slow: bool = False
    pontryagin_options: dict[str, float] = field(default_factory=dict)


def _posed(build: Callable[[], textbook.Posed], default: str = "hermite_simpson") -> Solver:
    """Make a solver for a textbook problem that refines its mesh."""

    def run(method: str | None, max_seconds: float | None, tick: Tick) -> tuple[Any, str]:
        posed = build()
        chosen = method or default

        def report(_: Any, error: float) -> None:
            if tick is not None:
                tick(f"a mesh pass finished, largest interval error {error:.1e}")

        return (
            solve(
                posed.problem,
                posed.guess,
                posed.mesh,
                method=chosen,
                max_seconds=max_seconds,
                callback=report,
            ),
            chosen,
        )

    return run


def _end(index: int, sign: float = 1.0) -> Callable[[Any], float]:
    return lambda solution: sign * float(solution.x[-1, index])


BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark(
        name="bryson_denham",
        title="Bryson-Denham",
        quantity="Least control energy",
        unit="",
        published=textbook.bryson_denham_cost(1.0 / 9.0),
        source="Bryson, Denham and Dreyfus (1963); Bryson and Ho (1975): 4 / (9 l) for l = 1/9",
        solver=_posed(textbook.bryson_denham),
        value=lambda s: float(s.cost),
        tolerance=1e-6,
    ),
    Benchmark(
        name="brachistochrone",
        title="Brachistochrone",
        quantity="Least time",
        unit="",
        published=textbook.brachistochrone_time(),
        source="The cycloid in closed form, to (1, 0.6) with g = 1",
        solver=_posed(textbook.brachistochrone),
        value=lambda s: float(s.tf - s.t[0]),
    ),
    Benchmark(
        name="goddard",
        title="Goddard rocket",
        quantity="Greatest final altitude",
        unit="launch radii",
        published=1.01283,
        source="COPS benchmark set (Dolan, More and Munson, Argonne), rocket problem",
        solver=_posed(textbook.goddard),
        value=_end(0),
        tolerance=1e-5,
    ),
    Benchmark(
        name="hypersensitive",
        title="Hypersensitive",
        quantity="Least cost",
        unit="",
        published=3.3620559,
        source="Agamawi and Rao, CGPOPS, for GPOPS-II; problem of Rao and Mease (2000)",
        solver=_posed(textbook.hypersensitive, "radau"),
        value=_end(1),
        tolerance=1e-6,
        slow=True,
    ),
    Benchmark(
        name="hohmann",
        title="Low Earth orbit to geostationary, instant burns",
        quantity="Delta-v",
        unit="m/s",
        published=orbits.hohmann_delta_v_ms(),
        source="Hohmann transfer in closed form",
        solver=orbits.solve_hohmann_row,
        value=lambda s: float(s.delta_v_ms),
        tolerance=1e-3,
        kind="orbit",
    ),
    Benchmark(
        name="spiral",
        title="Low Earth orbit to geostationary, 28 mm/s^2 spiral",
        quantity="Delta-v",
        unit="m/s",
        published=orbits.edelbaum_delta_v_ms(),
        source="Edelbaum (1961); the docs state the solved spiral 5.5% above it",
        solver=orbits.solve_spiral_row,
        value=lambda s: float(s.summary()["delta_v_ms"]),
        tolerance=1e-3,
        expected_offset=0.055,
        kind="orbit",
        slow=True,
        pontryagin_options={"costate_tol": 1e-3},
    ),
    Benchmark(
        name="escape",
        title="Escape from the L2 halo, thruster per axis",
        quantity="Delta-v",
        unit="m/s",
        published=264.7,
        source="The escape's reference values (orbitect.verify.benchmarks)",
        solver=orbits.solve_escape_row,
        value=lambda s: float(s.delta_v_ms),
        tolerance=5e-3,
        kind="orbit",
        slow=True,
    ),
    Benchmark(
        name="escape_mass",
        title="Escape from the L2 halo, with the vehicle's mass",
        quantity="Propellant",
        unit="kg",
        published=102.9,
        source="Stated on the problems page: 1,000 kg at 3,000 m/s",
        solver=orbits.solve_escape_mass_row,
        value=lambda s: 1000.0 * float(s.propellant_fraction),
        tolerance=2e-3,
        kind="orbit",
        mass=True,
        slow=True,
    ),
    Benchmark(
        name="escape_instant",
        title="Escape from the L2 halo, one engine, instant burns",
        quantity="Delta-v",
        unit="m/s",
        published=163.6,
        source="Stated on the problems page",
        solver=orbits.solve_escape_instant_row,
        value=lambda s: float(s.delta_v_ms),
        tolerance=2e-3,
        kind="orbit",
        slow=True,
    ),
    Benchmark(
        name="escape_low_energy",
        title="Escape from the L2 halo, 56-day low-energy departure",
        quantity="Delta-v",
        unit="m/s",
        published=3.23,
        source="Stated on the problems page: multiple shooting from a burn scan",
        solver=orbits.solve_low_energy_row,
        value=lambda s: float(s.delta_v_ms),
        tolerance=2e-3,
        kind="orbit",
        end="low-energy",
        slow=True,
        # Shooting's multipliers are fitted to an answer whose first-order
        # conditions hold to a part in a thousand, and this flight grows a
        # change two hundred thousand times.
        pontryagin_options={"costate_tol": 5e-3, "transversality_tol": 5e-4},
    ),
)
"""Every benchmark, textbook problems first."""

_BY_NAME = {b.name: b for b in BENCHMARKS}


def benchmark(name: str) -> Benchmark:
    """Return the benchmark with this name."""
    try:
        return _BY_NAME[name]
    except KeyError:
        raise KeyError(f"no benchmark named {name!r}; choose from {sorted(_BY_NAME)}") from None


def _label(passed: bool | None) -> str:
    return NOT_RUN if passed is None else (PASS if passed else FAIL)


@dataclass(frozen=True)
class BenchmarkResult:
    """One benchmark solved and scored.

    Attributes
    ----------
    benchmark : Benchmark
        What was solved.
    method : str
        The transcription used, or ``"shooting"``.
    value : float
        The quantity measured on the answer, in the benchmark's unit; NaN when
        there is no answer.
    solved : bool
        Whether the solver reported success.
    status : str
        The solver's status, or the error that stopped it.
    feasibility : str
        ``"pass"``, ``"fail"`` or ``"not run"``.
    pontryagin : str
        ``"pass"``, ``"fail"``, ``"not covered"`` (the report does not apply to
        this kind of problem; ``pontryagin_note`` says why) or ``"not run"``.
    pontryagin_note : str
        Why the Pontryagin report does not cover the problem, if it does not.
    mesh_intervals : int
        Mesh intervals, or shooting arcs, of the answer.
    time_s : float
        Wall-clock seconds for the solve, reports left out.
    solution : object
        The answer itself, or None.
    """

    benchmark: Benchmark
    method: str
    value: float
    solved: bool
    status: str
    feasibility: str
    pontryagin: str
    pontryagin_note: str
    mesh_intervals: int
    time_s: float
    solution: Any = field(default=None, repr=False)

    @property
    def relative_error(self) -> float:
        """Signed relative difference from the published value."""
        return self.value / self.benchmark.published - 1.0

    @property
    def agrees(self) -> bool:
        """Whether the value is within tolerance of the published one."""
        gap = self.relative_error - self.benchmark.expected_offset
        return bool(math.isfinite(gap) and abs(gap) <= self.benchmark.tolerance)

    @property
    def passed(self) -> bool:
        """Solved, agreeing with the published value and passing both reports."""
        return self.solved and self.agrees and self.feasibility == PASS and self.pontryagin == PASS

    @property
    def verdict(self) -> str:
        """One plain line: agreement and both reports."""
        if not self.solved:
            return f"not solved: {self.status}"
        agreement = "agrees" if self.agrees else "does not agree"
        return (
            f"{agreement} with the published value; feasibility {self.feasibility}, "
            f"Pontryagin {self.pontryagin}"
        )

    def row(self) -> dict[str, Any]:
        """Plain data for a table; keys that carry a unit end in it."""
        b = self.benchmark
        return {
            "name": b.name,
            "problem": b.title,
            "quantity": b.quantity,
            "unit": b.unit,
            "published_value": b.published,
            "our_value": self.value,
            "relative_error": self.relative_error,
            "expected_offset": b.expected_offset,
            "tolerance": b.tolerance,
            "agrees": self.agrees,
            "feasibility": self.feasibility,
            "pontryagin": self.pontryagin,
            "pontryagin_note": self.pontryagin_note,
            "pontryagin_settings": dict(b.pontryagin_options),
            "passed": self.passed,
            "method": self.method,
            "mesh_intervals": self.mesh_intervals,
            "time_s": self.time_s,
            "kind": b.kind,
            "end": b.end,
            "mass": b.mass,
            "source": b.source,
            "status": self.status,
        }


def _intervals(solution: Any) -> int:
    mesh = getattr(solution, "mesh", None)
    if mesh is not None:
        return int(len(mesh) - 1)
    return int(len(solution.t) - 1)


def run_benchmark(
    name: str | Benchmark,
    *,
    method: str | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    reports: bool = True,
) -> BenchmarkResult:
    """Solve one benchmark and score it.

    Parameters
    ----------
    name : str or Benchmark
        Which benchmark.
    method : {"hermite_simpson", "radau", "birkhoff"}, optional
        The transcription. None, the default, uses each problem's own: the one
        the docs report for the orbit rows, Hermite-Simpson or Radau for the
        textbook ones. The low-energy row is solved by multiple shooting.
    max_seconds : float, optional
        Wall-clock limit on the solve, which every mesh pass checks.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each mesh
        pass and when the reports are done.
    reports : bool
        Run the feasibility and Pontryagin reports. On by default.

    Returns
    -------
    BenchmarkResult
    """
    spec = name if isinstance(name, Benchmark) else benchmark(name)
    watch = Watch(max_seconds, progress)
    passes = [0]

    def tick(message: str) -> None:
        passes[0] += 1
        watch.tell(passes[0], None, f"{spec.title}: {message}")

    started = time.perf_counter()
    try:
        solution, used = spec.solver(method, max_seconds, tick)
    except Exception as error:  # a solver that raises is a row that failed, not a crash
        return BenchmarkResult(
            spec, method or "", math.nan, False, f"{type(error).__name__}: {error}",
            NOT_RUN, NOT_RUN, "", 0, time.perf_counter() - started,
        )  # fmt: skip
    elapsed = time.perf_counter() - started
    solved = bool(solution.success)
    try:
        value = float(spec.value(solution))
    except (TypeError, ValueError):
        value = math.nan
    feasible: bool | None = None
    optimal, note = NOT_RUN, ""
    if reports and solved:
        feasible = feasibility_report(solution).passed
        try:
            checked = pontryagin_report(solution, **spec.pontryagin_options)
            optimal = _label(checked.passed)
        except (ValueError, NotImplementedError, TypeError, AttributeError) as error:
            optimal, note = NOT_COVERED, str(error)
        watch.tell(passes[0] + 1, None, f"{spec.title}: reports done")
    return BenchmarkResult(
        spec,
        used,
        value,
        solved,
        str(solution.status),
        _label(feasible),
        optimal,
        note,
        _intervals(solution),
        elapsed,
        solution,
    )


@dataclass(frozen=True)
class BenchmarkRun:
    """The suite's results.

    Attributes
    ----------
    results : tuple of BenchmarkResult
        One per benchmark run, in order.
    skipped : tuple of str
        Benchmarks left out: slow ones when asked, or those the time limit did
        not reach.
    complete : bool
        False when the time limit stopped the run early.
    """

    results: tuple[BenchmarkResult, ...]
    skipped: tuple[str, ...] = ()
    complete: bool = True

    @property
    def passed(self) -> bool:
        """Whether every benchmark run passed."""
        return all(r.passed for r in self.results)

    def __getitem__(self, name: str) -> BenchmarkResult:
        for result in self.results:
            if result.benchmark.name == name:
                return result
        raise KeyError(name)

    def rows(self) -> list[dict[str, Any]]:
        """One row per benchmark run; see :meth:`BenchmarkResult.row`."""
        return [r.row() for r in self.results]

    def summary(self) -> dict[str, Any]:
        """Return the counts and the overall verdict, as plain data."""
        return {
            "run": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "agree": sum(r.agrees for r in self.results),
            "pontryagin_not_covered": sum(r.pontryagin == NOT_COVERED for r in self.results),
            "skipped": list(self.skipped),
            "complete": self.complete,
            "all_passed": self.passed,
            "time_s": sum(r.time_s for r in self.results),
        }

    def __str__(self) -> str:
        head = f"{'Problem':<52} {'Published':>12} {'Ours':>12} {'Rel. err':>9}  Feas  Pontryagin"
        lines = [head, "-" * len(head)]
        for r in self.results:
            lines.append(
                f"{r.benchmark.title[:52]:<52} {r.benchmark.published:>12.6g} "
                f"{r.value:>12.6g} {r.relative_error:>9.1e}  {r.feasibility:<5} {r.pontryagin}"
            )
        s = self.summary()
        lines.append("-" * len(head))
        lines.append(
            f"{s['passed']} of {s['run']} pass"
            + ("" if self.complete else "; stopped by the time limit")
        )
        return "\n".join(lines)


def run_all(
    names: Sequence[str] | None = None,
    *,
    slow: bool = True,
    method: str | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> BenchmarkRun:
    """Run the suite, or the named part of it.

    Parameters
    ----------
    names : sequence of str, optional
        Benchmarks to run, in order. All of them by default.
    slow : bool
        Include the slow ones. On by default.
    method : str, optional
        Transcription for every collocation solve; see :func:`run_benchmark`.
    max_seconds : float, optional
        Wall-clock limit on the whole run. Each solve gets what is left, and
        benchmarks not started when it runs out are listed as skipped.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each mesh
        pass and each benchmark.

    Returns
    -------
    BenchmarkRun
    """
    chosen = [benchmark(n) for n in names] if names is not None else list(BENCHMARKS)
    skipped = [b.name for b in chosen if b.slow and not slow]
    todo = [b for b in chosen if slow or not b.slow]
    watch = Watch(max_seconds, progress)
    results: list[BenchmarkResult] = []
    for i, spec in enumerate(todo):
        if watch.expired:
            skipped.extend(b.name for b in todo[i:])
            return BenchmarkRun(tuple(results), tuple(skipped), complete=False)

        def inner(update: Any, title: str = spec.title, done: int = i) -> None:
            watch.tell(done, len(todo), update.message)

        results.append(
            run_benchmark(spec, method=method, max_seconds=watch.remaining, progress=inner)
        )
        watch.tell(i + 1, len(todo), f"{spec.title}: {results[-1].verdict}")
    return BenchmarkRun(tuple(results), tuple(skipped), complete=True)
