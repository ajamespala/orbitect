"""Orbit problems the engine already solves, as benchmark solves.

Each function solves one case the docs report and returns the solution and the
transcription it used. The values they are scored against are the ones the
docs state, so a change that moves an answer shows on the board.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from orbitect.apps.circular import CanonicalUnits, solve_hohmann, solve_spiral
from orbitect.core import units
from orbitect.core.bodies import EARTH
from orbitect.optimize.guess import burn_coast_guess
from orbitect.optimize.multishoot import solve_shooting
from orbitect.optimize.refine import solve
from orbitect.optimize.scan import scan_burns
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.maneuvers import edelbaum, hohmann
from orbitect.verify.benchmarks import escape_problem

__all__ = [
    "GEO_KM",
    "LEO_KM",
    "SPIRAL_ACCELERATION_MS2",
    "edelbaum_delta_v_ms",
    "hohmann_delta_v_ms",
]

LEO_KM = EARTH.radius_km + 200.0
"""Radius of the low Earth orbit, km: 200 km up."""

GEO_KM = 42164.0
"""Radius of the geostationary orbit, km."""

SPIRAL_ACCELERATION_MS2 = 0.028
"""Thrust acceleration of the benchmark spiral, m/s^2: 13 revolutions."""

Solved = tuple[Any, str]
Tick = Callable[[str], None] | None


def hohmann_delta_v_ms() -> float:
    """Hohmann's delta-v from low Earth orbit to geostationary, m/s, in closed form."""
    return 1000.0 * hohmann(LEO_KM, GEO_KM, EARTH.mu_km3s2).delta_v


def edelbaum_delta_v_ms() -> float:
    """Edelbaum's spiral delta-v from low Earth orbit to geostationary, m/s."""
    spiral = edelbaum(LEO_KM, GEO_KM, EARTH.mu_km3s2, SPIRAL_ACCELERATION_MS2 * 1e-3)
    return 1000.0 * spiral.delta_v


def solve_hohmann_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Solve for the least delta-v with instant burns, low Earth orbit to geostationary."""
    scales = CanonicalUnits(EARTH, LEO_KM)
    return solve_hohmann(GEO_KM / LEO_KM, scales, max_seconds=max_seconds), "radau"


def solve_spiral_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Solve the fastest spiral at 28 mm/s^2, 60 intervals a revolution."""
    scales = CanonicalUnits(EARTH, LEO_KM)
    thrust = SPIRAL_ACCELERATION_MS2 * 1e-3 / scales.AU_kms2
    solution = solve_spiral(
        GEO_KM / LEO_KM,
        thrust,
        scales,
        intervals_per_revolution=60,
        max_seconds=max_seconds,
    )
    return solution, "hermite_simpson"


def _collocation(method: str | None) -> str:
    return method or "hermite_simpson"


def solve_escape_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Solve the reference escape: a thruster per axis at 1 mm/s^2, keepout sphere on."""
    problem = escape_problem()
    chosen = _collocation(method)
    return solve(
        problem, burn_coast_guess(problem), method=chosen, max_seconds=max_seconds
    ), chosen


def solve_escape_mass_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Solve the escape with its mass: 1,000 kg, 3,000 m/s exhaust velocity."""
    problem = escape_problem(exhaust_velocity_ms=3000.0)
    chosen = method or "radau"
    guess = burn_coast_guess(problem)
    return solve(problem, guess, mesh=30, method=chosen, max_seconds=max_seconds), chosen


def solve_escape_instant_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Solve the escape for one engine with instant burns, from the low-thrust answer."""
    first = solve_escape_row(None, max_seconds, tick)[0]
    if tick is not None:
        tick("the low-thrust escape that seeds the instant burns is solved")
    remaining = None if max_seconds is None else max(1.0, max_seconds / 2.0)
    problem = escape_problem(impulsive=True, single_thruster=True)
    chosen = method or "radau"
    return solve(problem, first.as_guess(), mesh=30, method=chosen, max_seconds=remaining), chosen


def solve_low_energy_row(method: str | None, max_seconds: float | None, tick: Tick) -> Solved:
    """Refine a 56-day departure from a 5 m/s burn scan by multiple shooting."""
    halo = load_orbit("halo_l2_southern")
    base = escape_problem(keepout_km=None, max_days=100.0)
    burn = float(units.velocity_to_nd(5e-3))
    scan = scan_burns(base, [burn], [0.5 * halo.period])
    problem = escape_problem(
        keepout_km=None, max_days=60.0, impulsive=True, single_thruster=True
    ).replace(time_tiebreak=0.0)
    return solve_shooting(
        problem, scan.guess(scan.cheapest()), max_seconds=max_seconds
    ), "shooting"
