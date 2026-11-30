"""Draw the The reference escape switching-function figure for the docs.

Solves the benchmark, runs the Pontryagin report and plots each axis's switching
function against the thrust the solver chose. A per-axis fuel cost burns an axis
only while its switching function is outside the band from -1 to 1.

Usage: python tools/plot_switching.py
(needs matplotlib; writes docs/images/escape_switching.png)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbitect.core import units
from orbitect.optimize import burn_coast_guess, solve
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.pontryagin import pontryagin_report

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "escape_switching.png"

SERIES = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
BAND = "#f0f0f0"
EARLY_DAYS = 8.0

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.linewidth": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    }
)


def main() -> None:
    problem = escape_problem()
    solution = solve(problem, burn_coast_guess(problem))
    report = pontryagin_report(solution)
    if not (solution.success and report.passed):
        raise SystemExit(f"solve did not pass its checks:\n{report}")

    a_max = problem.control_upper[0]
    days = np.asarray(units.time_to_days(solution.t))
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 6.0), dpi=200, sharex=True, facecolor="white")
    fig.subplots_adjust(hspace=0.3)
    for row, (ax, name) in enumerate(zip(axes, "xyz", strict=True)):
        q = report.switching[:, row]
        burning = np.abs(solution.u[:, row]) > 0.5 * a_max
        # Thrust is free to act only outside the band from -1 to 1.
        ax.axhspan(-1.0, 1.0, color=BAND, lw=0)
        ax.axhline(1.0, color=MUTED, lw=1.0)
        ax.axhline(-1.0, color=MUTED, lw=1.0)
        ax.plot(days, q, color=SERIES, lw=2.0, solid_capstyle="round")
        if burning.any():
            end = float(days[burning][-1])
            direction = "+" if solution.u[burning, row].mean() > 0.0 else "-"
            ax.plot(end, q[burning][-1], "o", ms=8, color=SERIES, mec="white", mew=2.0)
            ax.annotate(
                f"thrust on ${direction}{name}$ until day {end:.2f}",
                (end, q[burning][-1]),
                xytext=(10, -14 if q[burning][-1] < 0.0 else 10),
                textcoords="offset points",
            )
        else:
            ax.annotate(
                f"stays inside the band: no thrust on ${name}$",
                (EARLY_DAYS, 1.0),
                xytext=(0, 6),
                textcoords="offset points",
                ha="right",
                color=MUTED,
            )
        ax.set_ylim(-3.6, 3.6)
        ax.set_yticks([-3, -1, 1, 3])
        ax.set_ylabel(f"$q_{name}$", rotation=0, labelpad=10, va="center")
        if row == 0:
            ax.set_title("Switching function per axis: thrust is on only outside the band")
    axes[-1].set_xlim(0.0, EARLY_DAYS)
    axes[-1].set_xlabel("days since departure")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")
    print(report)


if __name__ == "__main__":
    main()
