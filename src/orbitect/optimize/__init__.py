"""Trajectory optimization: problems, transcriptions and solvers.

The usual path is: build a :class:`Problem`, look for cheap trajectories with
:func:`scan_burns`, get a starting point from the scan or from
:func:`burn_coast_guess`, call :func:`solve`, then check the answer with
:func:`orbitect.verify.feasibility.feasibility_report`. For a long flight that
rides unstable dynamics, call :func:`solve_shooting` in place of ``solve``. Every
solve is local; :func:`global_search` solves from many starts and reports the
distinct answers it finds.
"""

from orbitect.optimize.collocation import (
    TIMED_OUT,
    Duals,
    Guess,
    Scaling,
    Solution,
    SolverError,
    auto_scaling,
    solve_on_mesh,
)
from orbitect.optimize.departure import Aim, DepartureMap, map_departures
from orbitect.optimize.guess import GuessError, burn_coast_guess, coast_guess
from orbitect.optimize.indirect import IndirectError, solve_indirect
from orbitect.optimize.multishoot import (
    ShootingSolution,
    polish_by_shooting,
    shooting_mesh,
    solve_shooting,
)
from orbitect.optimize.phases import (
    Link,
    PhasedSolution,
    Phases,
    solve_phases,
    solve_phases_on_mesh,
)
from orbitect.optimize.problem import (
    Constraint,
    Cost,
    EndCost,
    Problem,
    outside_sphere,
    state_limit,
    surface_floors,
)
from orbitect.optimize.refine import solve
from orbitect.optimize.scan import BurnCandidate, BurnScan, ScanError, scan_burns
from orbitect.optimize.search import SearchResult, global_search
from orbitect.optimize.switching import (
    SwitchedSolution,
    solve_switching,
    sum_up_rounding,
    switching_phases,
)
from orbitect.optimize.whole import WholeSolution, solve_whole

__all__ = [
    "TIMED_OUT",
    "Aim",
    "BurnCandidate",
    "BurnScan",
    "Constraint",
    "Cost",
    "DepartureMap",
    "Duals",
    "EndCost",
    "Guess",
    "GuessError",
    "IndirectError",
    "Link",
    "PhasedSolution",
    "Phases",
    "Problem",
    "Scaling",
    "ScanError",
    "SearchResult",
    "ShootingSolution",
    "Solution",
    "SolverError",
    "SwitchedSolution",
    "WholeSolution",
    "auto_scaling",
    "burn_coast_guess",
    "coast_guess",
    "global_search",
    "map_departures",
    "outside_sphere",
    "polish_by_shooting",
    "scan_burns",
    "shooting_mesh",
    "solve",
    "solve_indirect",
    "solve_on_mesh",
    "solve_phases",
    "solve_phases_on_mesh",
    "solve_shooting",
    "solve_switching",
    "solve_whole",
    "state_limit",
    "sum_up_rounding",
    "surface_floors",
    "switching_phases",
]
