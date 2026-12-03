"""The benchmark suite: textbook and orbit problems with published answers.

:func:`run_benchmark` solves one problem and scores it; :func:`run_all` runs the
suite under one time limit. Each result gives the published value, ours, the
relative error, both reports' verdicts, the mesh and the time taken. The
textbook problems are ordinary :class:`orbitect.optimize.Problem` objects, posed
by the builders in :mod:`orbitect.benchmarks.textbook` on an
:class:`EquationModel`.
"""

from orbitect.benchmarks.board import Board, load_board, save_board
from orbitect.benchmarks.equations import EquationModel
from orbitect.benchmarks.suite import (
    BENCHMARKS,
    Benchmark,
    BenchmarkResult,
    BenchmarkRun,
    benchmark,
    run_all,
    run_benchmark,
)

__all__ = [
    "BENCHMARKS",
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkRun",
    "Board",
    "EquationModel",
    "benchmark",
    "load_board",
    "run_all",
    "run_benchmark",
    "save_board",
]
