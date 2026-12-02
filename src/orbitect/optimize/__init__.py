"""Trajectory optimization: problems, transcriptions and solvers.

The usual path is: build a :class:`Problem`, look for cheap trajectories with
:func:`scan_burns`, get a starting point from the scan or from
:func:`burn_coast_guess`, call :func:`solve`, then check the answer with
:func:`orbitect.verify.feasibility.feasibility_report`. For a long flight that
rides unstable dynamics, call :func:`solve_shooting` in place of ``solve``.
"""

from orbitect.optimize.collocation import (
    TIMED_OUT,
    Duals,
    Guess,
    Solution,
    SolverError,
    solve_on_mesh,
)
from orbitect.optimize.departure import Aim, DepartureMap, map_departures
from orbitect.optimize.guess import GuessError, burn_coast_guess, coast_guess
from orbitect.optimize.indirect import IndirectError, solve_indirect
from orbitect.optimize.multishoot import ShootingSolution, shooting_mesh, solve_shooting
from orbitect.optimize.problem import (
    Constraint,
    Cost,
    Problem,
    outside_sphere,
    surface_floors,
)
from orbitect.optimize.refine import solve
from orbitect.optimize.scan import BurnCandidate, BurnScan, ScanError, scan_burns

__all__ = [
    "TIMED_OUT",
    "Aim",
    "BurnCandidate",
    "BurnScan",
    "Constraint",
    "Cost",
    "DepartureMap",
    "Duals",
    "Guess",
    "GuessError",
    "IndirectError",
    "Problem",
    "ScanError",
    "ShootingSolution",
    "Solution",
    "SolverError",
    "burn_coast_guess",
    "coast_guess",
    "map_departures",
    "outside_sphere",
    "scan_burns",
    "shooting_mesh",
    "solve",
    "solve_indirect",
    "solve_on_mesh",
    "solve_shooting",
    "surface_floors",
]
