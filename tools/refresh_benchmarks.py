"""Run the benchmark suite and store it as the published board.

Usage: ``python tools/refresh_benchmarks.py``. Writes ``docs/data/benchmarks.json``,
which the docs build turns into the table on the benchmarks page. A full run
takes a few minutes; commit the file it writes.
"""

from __future__ import annotations

import sys
from pathlib import Path

from orbitect import __version__
from orbitect.benchmarks import run_all
from orbitect.benchmarks.board import board_markdown, save_board

TARGET = Path(__file__).resolve().parents[1] / "docs" / "data" / "benchmarks.json"


def main() -> int:
    """Run every benchmark, write the board and print it."""
    run = run_all(progress=lambda update: print(f"  {update.message}", flush=True))
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    board = save_board(run, TARGET, version=__version__)
    print(board_markdown(board))
    print(f"Wrote {TARGET}")
    return 0 if run.complete else 1


if __name__ == "__main__":
    sys.exit(main())
