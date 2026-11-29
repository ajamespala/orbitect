"""Trajectory optimization: problems, transcriptions and solvers.

The usual path is: build a :class:`Problem`, get a starting point from
:func:`burn_coast_guess`, call :func:`solve`, then check the answer with
:func:`orbitect.verify.feasibility.feasibility_report`.
"""

from orbitect.optimize.collocation import Guess, Solution, SolverError, solve_on_mesh
from orbitect.optimize.guess import GuessError, burn_coast_guess, coast_guess
from orbitect.optimize.problem import (
    Constraint,
    Cost,
    Problem,
    outside_sphere,
    surface_floors,
)
from orbitect.optimize.refine import solve

__all__ = [
    "Constraint",
    "Cost",
    "Guess",
    "GuessError",
    "Problem",
    "Solution",
    "SolverError",
    "burn_coast_guess",
    "coast_guess",
    "outside_sphere",
    "solve",
    "solve_on_mesh",
    "surface_floors",
]
