"""The published benchmark board: a stored run of the suite, for reading without solving.

A run of :func:`orbitect.benchmarks.run_all` is saved as a small JSON file with
:func:`save_board`, committed, and read back by :func:`load_board`. The docs build
turns it into the table on the benchmarks page, so readers see the scores
without running anything. ``tools/refresh_benchmarks.py`` makes a new one.

This module imports nothing heavy, so the docs build can read a board quickly.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["BOARD_FIELDS", "Board", "board_markdown", "load_board", "save_board"]

BOARD_FIELDS = (
    "name",
    "problem",
    "quantity",
    "unit",
    "published_value",
    "our_value",
    "relative_error",
    "expected_offset",
    "tolerance",
    "agrees",
    "feasibility",
    "pontryagin",
    "pontryagin_note",
    "passed",
    "method",
    "mesh_intervals",
    "time_s",
    "kind",
    "end",
    "mass",
    "source",
)
"""The row keys a board keeps; the solution itself is left out."""


@dataclass(frozen=True)
class Board:
    """A stored run of the benchmark suite.

    Attributes
    ----------
    rows_data : tuple of dict
        One row per benchmark, with the keys in :data:`BOARD_FIELDS`.
    run_date : str
        When the run was made, as an ISO date.
    machine : str
        The machine and Python version it ran on, in plain words.
    version : str
        The package version that ran it.
    complete : bool
        Whether the run finished within its time limit.
    """

    rows_data: tuple[dict[str, Any], ...]
    run_date: str
    machine: str
    version: str
    complete: bool = True

    def rows(self) -> list[dict[str, Any]]:
        """One dictionary per benchmark; keys that carry a unit end in it."""
        return [dict(row) for row in self.rows_data]

    def summary(self) -> dict[str, Any]:
        """Return the headline counts and when and where the run was made."""
        rows = self.rows_data
        return {
            "run_date": self.run_date,
            "machine": self.machine,
            "version": self.version,
            "run": len(rows),
            "passed": sum(bool(r["passed"]) for r in rows),
            "agree": sum(bool(r["agrees"]) for r in rows),
            "complete": self.complete,
            "time_s": float(sum(r["time_s"] for r in rows)),
        }


def _clean(value: Any) -> Any:
    """Make a value JSON-safe: NaN becomes None."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bool | int | str) or value is None:
        return value
    return float(value)


def save_board(run: Any, path: str | Path, *, version: str = "") -> Board:
    """Store a run of the suite as a board.

    Parameters
    ----------
    run : BenchmarkRun
        The run, from :func:`orbitect.benchmarks.run_all`.
    path : str or Path
        Where to write the JSON file.
    version : str
        The package version, for the record.

    Returns
    -------
    Board
        What was written.
    """
    rows = tuple({key: _clean(row[key]) for key in BOARD_FIELDS} for row in run.rows())
    machine = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    board = Board(rows, _dt.date.today().isoformat(), machine, version, bool(run.complete))
    payload = {
        "run_date": board.run_date,
        "machine": board.machine,
        "version": board.version,
        "complete": board.complete,
        "rows": list(rows),
    }
    Path(path).write_text(json.dumps(payload, indent=1) + "\n")
    return board


def load_board(path: str | Path) -> Board:
    """Read a board written by :func:`save_board`."""
    data = json.loads(Path(path).read_text())
    rows = tuple(data["rows"])
    for row in rows:
        missing = set(BOARD_FIELDS) - set(row)
        if missing:
            raise ValueError(f"board row {row.get('name')!r} lacks {sorted(missing)}")
    return Board(rows, data["run_date"], data["machine"], data["version"], data["complete"])


def _number(value: Any, unit: str) -> str:
    if value is None:
        return "none"
    text = f"{value:,.6g}" if abs(value) >= 1000 else f"{value:.8g}"
    return f"{text} {unit}".strip()


def board_markdown(board: Board) -> str:
    """Render a board as a Markdown table with a line saying when it was run."""
    lines = [
        "| Problem | Published | Ours | Relative error | Feasibility | Pontryagin | Mesh | Time |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in board.rows_data:
        error = row["relative_error"]
        gap = "none" if error is None else f"{error:.1e}"
        if row["expected_offset"]:
            gap += f", {row['expected_offset']:.1%} expected"
        mesh = (
            f"{row['mesh_intervals']} arcs"
            if row["method"] == "shooting"
            else row["mesh_intervals"]
        )
        lines.append(
            f"| {row['problem']} | {_number(row['published_value'], row['unit'])} "
            f"| {_number(row['our_value'], row['unit'])} | {gap} | {row['feasibility']} "
            f"| {row['pontryagin']} | {mesh} | {row['time_s']:.1f} s |"
        )
    s = board.summary()
    tail = "" if board.complete else " The run stopped at its time limit."
    lines.append("")
    lines.append(
        f"{s['passed']} of {s['run']} pass outright and {s['agree']} agree with their "
        f"published value. Run on {s['run_date']}, {s['machine']}, version {s['version']}.{tail}"
    )
    return "\n".join(lines) + "\n"
