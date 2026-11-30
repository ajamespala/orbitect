"""Draw the The reference escape figure for the docs.

Solves the benchmark, flies the control through the propagator and plots the flown
trajectory, the control on each axis and the distance from the Moon.

Usage: python tools/plot_escape.py   (needs matplotlib; writes docs/images/escape_trajectory.png)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.optimize import burn_coast_guess, solve
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report

OUT = Path(__file__).resolve().parents[1] / "docs" / "images" / "escape_trajectory.png"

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
    report = feasibility_report(solution, samples=8)
    if not (solution.success and report.passed):
        raise SystemExit(f"solve did not pass its checks:\n{report}")

    a_max = problem.control_upper[0]
    days = np.asarray(units.time_to_days(report.t))
    r_km = np.asarray(units.length_to_km(report.x[:, :3]))
    moon_km = np.array([EARTH_MOON.x_secondary * EARTH_MOON.LU_km, 0.0, 0.0])
    earth_km = np.array([EARTH_MOON.x_primary * EARTH_MOON.LU_km, 0.0, 0.0])
    node_days = np.asarray(units.time_to_days(solution.t))
    burning = np.any(np.abs(solution.u) > 1e-3 * a_max, axis=1)
    burn_end = float(node_days[burning][-1])

    fig = plt.figure(figsize=(11.0, 6.4), dpi=200, facecolor="white")
    grid = fig.add_gridspec(
        4, 2, width_ratios=[1.15, 1.0], height_ratios=[1, 1, 1, 2.6], hspace=0.32, wspace=0.2
    )

    # --- Whole trajectory, seen from above ------------------------------------------
    ax = fig.add_subplot(grid[:, 0])
    ax.set_title("Flown trajectory, rotating frame, seen from above")
    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(1500.0 * np.cos(angle), 1500.0 * np.sin(angle), color=MUTED, lw=1.0)
    ax.plot(r_km[:, 0] / 1e3, r_km[:, 1] / 1e3, color=SERIES, lw=2.0, solid_capstyle="round")
    ax.plot(*r_km[-1, :2] / 1e3, "o", ms=8, color=SERIES, mec="white", mew=2.0)
    ax.plot(*earth_km[:2] / 1e3, "o", ms=7, color=INK, mec="white", mew=1.5)
    ax.plot(*moon_km[:2] / 1e3, "o", ms=5, color=MUTED, mec="white", mew=1.5)
    ax.annotate(
        "Earth", earth_km[:2] / 1e3, xytext=(-8, -14), textcoords="offset points", ha="right"
    )
    ax.annotate("Moon and start", moon_km[:2] / 1e3, xytext=(6, 8), textcoords="offset points")
    ax.annotate(
        f"day {solution.duration_days:.0f}: disposed",
        r_km[-1, :2] / 1e3,
        xytext=(10, 8),
        textcoords="offset points",
    )
    ax.annotate(
        "1.5 million km from the barycenter",
        (0.0, -1500.0),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        color=MUTED,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-1700, 1700)
    ax.set_ylim(-1700, 1700)
    ax.set_xticks([-1500, -750, 0, 750, 1500])
    ax.set_yticks([-1500, -750, 0, 750, 1500])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.set_xlabel("x (1,000 km)")
    ax.set_ylabel("y (1,000 km)")

    # --- Control on each axis ---------------------------------------------------------
    first = None
    for row, name in enumerate(("x", "y", "z")):
        ax = fig.add_subplot(grid[row, 1], sharex=first)
        first = first or ax
        ax.axvspan(0.0, burn_end, color=BAND, lw=0)
        ax.plot(node_days, solution.u[:, row] / a_max, color=SERIES, lw=2.0)
        ax.set_ylim(-1.25, 1.25)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel(f"$u_{name}$", rotation=0, labelpad=10, va="center")
        ax.tick_params(labelbottom=False)
        if row == 0:
            ax.set_title("Thrust acceleration per axis (1 = 0.001 m/s$^2$)")
            ax.annotate(
                f"thrust on: first {burn_end:.1f} days",
                (burn_end, 1.0),
                xytext=(8, -3),
                textcoords="offset points",
                va="top",
                color=MUTED,
            )

    # --- Distance from the Moon -------------------------------------------------------
    ax = fig.add_subplot(grid[3, 1], sharex=first)
    ax.set_title("Distance from the Moon (1,000 km)")
    early = days <= EARLY_DAYS
    distance = np.linalg.norm(r_km - moon_km, axis=1) / 1e3
    ax.axvspan(0.0, burn_end, color=BAND, lw=0)
    ax.axhline(62.112, color=MUTED, lw=1.0)
    ax.plot(days[early], distance[early], color=SERIES, lw=2.0, solid_capstyle="round")
    closest = int(np.argmin(np.where(early & (days > 1.0), distance, np.inf)))
    ax.plot(days[closest], distance[closest], "o", ms=8, color=SERIES, mec="white", mew=2.0)
    ax.annotate(
        "grazes the keepout sphere",
        (days[closest], distance[closest]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
    )
    ax.annotate(
        "keepout sphere, 62,112 km",
        (EARLY_DAYS, 62.112),
        xytext=(0, -5),
        textcoords="offset points",
        ha="right",
        va="top",
        color=MUTED,
    )
    ax.set_xlim(0.0, EARLY_DAYS)
    ax.set_ylim(0.0, 200.0)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_xlabel("days since departure")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")
    print(f"delta-v {solution.delta_v_ms:.1f} m/s, cost {solution.cost:.4f}")
    print(f"{solution.duration_days:.1f} days")
    print(report)


if __name__ == "__main__":
    main()
