"""The benchmark suite as a plain call: rows, verdicts, time limits and progress."""

import math

import pytest

from orbitect.benchmarks import BENCHMARKS, Benchmark, run_all, run_benchmark
from orbitect.benchmarks.suite import benchmark
from orbitect.core.progress import ProgressUpdate

QUICK = [b.name for b in BENCHMARKS if not b.slow]


def test_the_suite_has_both_kinds_and_both_ends() -> None:
    names = {b.name for b in BENCHMARKS}
    assert {"bryson_denham", "brachistochrone", "goddard", "hypersensitive"} <= names
    assert {b.kind for b in BENCHMARKS} == {"textbook", "orbit"}
    assert {b.end for b in BENCHMARKS} == {"direct", "low-energy"}
    assert any(b.mass for b in BENCHMARKS) and any(not b.mass for b in BENCHMARKS)
    assert all(b.source for b in BENCHMARKS)
    with pytest.raises(KeyError, match="no benchmark"):
        benchmark("nonesuch")


def test_one_benchmark_gives_a_row_whose_keys_carry_their_units() -> None:
    updates: list[ProgressUpdate] = []
    result = run_benchmark("bryson_denham", progress=updates.append)
    assert result.passed, result.verdict
    assert updates and "reports done" in updates[-1].message
    row = result.row()
    assert row["published_value"] == 4.0
    assert abs(row["relative_error"]) < 1e-6
    assert (row["feasibility"], row["pontryagin"]) == ("pass", "pass")
    assert row["mesh_intervals"] >= 20 and row["time_s"] > 0.0
    assert row["method"] == "hermite_simpson"


def test_the_quick_rows_all_pass_with_both_transcriptions_of_choice() -> None:
    run = run_all(slow=False)
    assert [r.benchmark.name for r in run.results] == QUICK
    assert run.passed, str(run)
    assert set(run.skipped) == {b.name for b in BENCHMARKS if b.slow}
    summary = run.summary()
    assert summary["run"] == summary["passed"] == len(QUICK)
    radau = run_benchmark("goddard", method="radau")
    assert radau.method == "radau" and radau.passed, radau.verdict


def test_a_time_limit_stops_the_run_and_lists_what_was_left() -> None:
    updates: list[ProgressUpdate] = []
    run = run_all(["brachistochrone", "goddard"], max_seconds=1e-3, progress=updates.append)
    assert not run.complete
    assert len(run.results) + len(run.skipped) == 2
    assert "time limit" in str(run)


def test_a_solver_that_raises_gives_a_failed_row() -> None:
    def broken(method, max_seconds, tick):
        raise RuntimeError("no luck")

    spec = Benchmark("broken", "Broken", "Cost", "", 1.0, "nowhere", broken, lambda s: 1.0)
    result = run_benchmark(spec)
    assert not result.solved and not result.passed
    assert math.isnan(result.value) and "no luck" in result.status
    assert result.row()["feasibility"] == "not run"


@pytest.mark.slow
def test_the_whole_suite_scores_as_the_docs_state() -> None:
    run = run_all()
    assert run.complete
    for result in run.results:
        assert result.solved and result.agrees and result.feasibility == "pass", result.verdict
    # The Pontryagin report covers every row but two: the hypersensitive cost
    # depends on the state, and multiple shooting carries no multipliers.
    uncovered = {r.benchmark.name for r in run.results if r.pontryagin == "not covered"}
    assert uncovered == {"hypersensitive", "escape_low_energy"}
    assert all(r.pontryagin == "pass" for r in run.results if r.benchmark.name not in uncovered)
