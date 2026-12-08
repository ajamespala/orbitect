"""Feasibility report: check that a solution can actually be flown.

A solver's trajectory satisfies the dynamics only approximately. The test here
throws the solver's states away, keeps the initial state and the control history,
and integrates them with the propagator and the same model the solver used. The
flown trajectory is then checked:

* each terminal constraint, at the flown end state;
* the control bounds, per axis and on the magnitude if the problem limits it;
* each path constraint, along the whole flown path, between nodes as well as at
  them;
* how far the flown trajectory is from the solver's, on average and at the end.

Every row is a plain pass or fail against a stated limit. A constraint's margin
is positive when it is met.
Its limit is zero less the constraint's tolerance: an optimal trajectory rides its
active constraints with zero margin, so a check needs a stated allowance for
integration error.

The state is taken to be positions followed by velocities and, for a model that
carries mass, the mass as a fraction of the initial mass.

The thrust is flown as the solver commanded it. For a model that carries mass the
solver also commands the thrust the vehicle pays for, which is flown with it; see
:attr:`orbitect.optimize.collocation.Solution.paid`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.models.extended import mass_index, position_dim
from orbitect.optimize.collocation import Solution
from orbitect.optimize.problem import Constraint
from orbitect.propagate.controlled import propagate_pieces
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL

__all__ = ["Check", "FeasibilityReport", "feasibility_report"]

# Largest acceptable distance between the solver's first state and the true
# start, nondimensional: 0.4 m in the Earth-Moon system. A fixed start matches
# exactly; a free one is read from a spline of the departure orbit.
_START_TOL = 1e-9

# IPOPT relaxes variable bounds by 1e-8 (relative) by default, so a control "on"
# its bound can sit a hair outside it. Allow ten times that, nondimensional.
_BOUND_TOL = 1e-7


@dataclass(frozen=True)
class Check:
    """One row of a report.

    Attributes
    ----------
    name : str
        What was checked, with its unit.
    desired : str
        The limit, in words a table can show, for example ``">= 0"``.
    value : float
        The measured value.
    passed : bool
        Whether the value is within the limit.
    """

    name: str
    desired: str
    value: float
    passed: bool

    def row(self) -> dict[str, Any]:
        """Return the check as a plain dictionary; a value that is not finite becomes None."""
        value = float(self.value)
        return {
            "name": self.name,
            "desired": self.desired,
            "value": value if math.isfinite(value) else None,
            "passed": bool(self.passed),
        }


@dataclass(frozen=True)
class FeasibilityReport:
    """Result of flying a solution's control through the propagator.

    Attributes
    ----------
    checks : tuple of Check
        The rows of the report.
    t : numpy.ndarray
        Times of the flown states, shape (k,), nondimensional.
    x : numpy.ndarray
        The flown states, shape (k, n), nondimensional.
    position_error_km : numpy.ndarray
        Distance between the flown and the solver's positions at each mesh point,
        in km.
    velocity_error_ms : numpy.ndarray
        Difference between the flown and the solver's velocities at each mesh
        point, in m/s.
    """

    checks: tuple[Check, ...]
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    position_error_km: NDArray[np.float64]
    velocity_error_ms: NDArray[np.float64]

    @property
    def passed(self) -> bool:
        """True if every check passed."""
        return all(check.passed for check in self.checks)

    def __getitem__(self, name: str) -> Check:
        """Return the check whose name starts with ``name``."""
        for check in self.checks:
            if check.name.startswith(name):
                return check
        raise KeyError(name)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per check: ``name``, ``desired``, ``value`` and ``passed``.

        A check's name carries its unit in square brackets.
        """
        return [check.row() for check in self.checks]

    def summary(self) -> dict[str, Any]:
        """Return the report as plain data, for a table or a front end.

        Returns
        -------
        dict
            ``passed`` and ``verdict`` (the answer to "can it be flown?" in a
            sentence); ``checks``, the rows; and the gap between the solver's
            trajectory and the flown one: ``average_position_error_km``,
            ``largest_position_error_km``, ``endpoint_position_error_km``,
            ``average_velocity_error_ms`` and ``endpoint_velocity_error_ms``.
        """
        return {
            "passed": self.passed,
            "verdict": (
                "The trajectory can be flown" if self.passed else "One or more checks failed"
            ),
            "checks": self.rows(),
            "average_position_error_km": float(self.position_error_km.mean()),
            "largest_position_error_km": float(self.position_error_km.max()),
            "endpoint_position_error_km": float(self.position_error_km[-1]),
            "average_velocity_error_ms": float(self.velocity_error_ms.mean()),
            "endpoint_velocity_error_ms": float(self.velocity_error_ms[-1]),
        }

    def __str__(self) -> str:
        rows = [("Test", "Desired", "Value", "Status")]
        rows += [
            (c.name, c.desired, f"{c.value:.6g}", "pass" if c.passed else "FAIL")
            for c in self.checks
        ]
        widths = [max(len(row[i]) for row in rows) for i in range(4)]
        lines = [
            f"{row[0]:<{widths[0]}}  {row[1]:>{widths[1]}}  {row[2]:>{widths[2]}}  {row[3]}"
            for row in rows
        ]
        rule = "-" * len(lines[0])
        verdict = (
            "PASS: the trajectory can be flown" if self.passed else "FAIL: see the rows above"
        )
        return "\n".join([lines[0], rule, *lines[1:], rule, verdict])


def _unit(constraint: Constraint) -> str:
    """Return the constraint's margin unit in brackets, or nothing if it has none."""
    return f" [{constraint.margin_unit}]" if constraint.margin_unit else ""


def _limit(constraint: Constraint) -> str:
    """Return the pass limit of a constraint's margin: zero less its tolerance."""
    return f">= {-constraint.tolerance:.2g}" if constraint.tolerance > 0.0 else ">= 0"


def feasibility_report(
    solution: Solution,
    *,
    position_tol: float = 1e-4,
    velocity_tol: float = 1e-4,
    mass_tol: float = 1e-6,
    samples: int = 4,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    start: ArrayLike | None = None,
) -> FeasibilityReport:
    """Fly a solution's control through the propagator and check the result.

    Parameters
    ----------
    solution : Solution
        A collocation solution.
    position_tol, velocity_tol : float
        Largest acceptable distance between the flown and the solver's trajectory,
        in nondimensional length and velocity. The defaults are 39 km and 0.1 m/s
        in the Earth-Moon system.
    mass_tol : float
        For a model that carries mass: largest acceptable gap between the flown
        and the solver's final mass, as a fraction of the initial mass.
    samples : int
        Flown states stored per mesh interval, for checking path constraints
        between nodes.
    rtol, atol : float
        Integrator tolerances.
    start : array_like, shape (n,), optional
        State to fly from, for a phase that follows another: where the flight
        of the earlier phases ended. By default the problem's own start.

    Returns
    -------
    FeasibilityReport
        ``print`` it for the table; ``passed`` is the overall verdict.
    """
    problem = solution.problem
    scales = problem.scales
    half = position_dim(problem.model)
    # With a free point of departure the true start is wherever the propagator
    # puts the unpowered path at the solver's departure phase.
    origin = problem.start_state(solution.departure_phase)
    free = problem.start_free
    # Values the solver chose at the start are flown as chosen.
    origin[free] = solution.x[0, free]
    if start is not None:
        origin = np.array(start, dtype=np.float64)
    knots = solution.knot_index
    pieces, paid = solution.flight_pieces()
    # Burns that act in an instant are applied as the propagator reaches them.
    jumps = solution.jumps
    t, x = propagate_pieces(
        problem.model,
        origin,
        solution.knot_times,
        pieces,
        paid=paid,
        jumps=None if jumps is None else jumps[:-1],
        samples=samples,
        rtol=rtol,
        atol=atol,
    )
    end = x[-1] if jumps is None else x[-1] + jumps[-1]
    at_nodes = x[::samples]
    solved = solution.x[knots]
    component_margins, magnitude_margins = solution.control_margins()
    checks: list[Check] = []

    off = float(np.abs(solution.x[0] - origin).max())
    # A phase flown on from the one before it starts with that phase's flight
    # error, so its start is held to the tolerance of a flown state.
    start_tol = _START_TOL if start is None else max(position_tol, velocity_tol)
    checks.append(Check("Initial state error", f"<= {start_tol:.0e}", off, off <= start_tol))
    if problem.start_lower is not None and problem.start_upper is not None:
        chosen = solution.x[0, free]
        room = float(
            np.minimum(
                chosen - problem.start_lower[free], problem.start_upper[free] - chosen
            ).min()
        )
        checks.append(
            Check(
                "Values chosen at the start: smallest margin to their bounds",
                f">= {-_BOUND_TOL:.0e}",
                room,
                room >= -_BOUND_TOL,
            )
        )

    for constraint in problem.terminal:
        margin = float(constraint.margin(end))
        label = f"{constraint.name}: margin at the end{_unit(constraint)}"
        checks.append(Check(label, _limit(constraint), margin, margin >= -constraint.tolerance))

    control_margin = float(component_margins.min())
    to_ms2 = 1e3 * float(units.accel_to_kms2(1.0, scales))
    if solution.impulses is not None:
        # The control is a velocity change, and its bounds limit each burn.
        burns = solution.impulses
        burn_margin = float(
            np.minimum(burns - problem.control_lower, problem.control_upper - burns).min()
        )
        if problem.control_norm_max is not None:
            sizes = np.linalg.norm(burns, axis=1)
            burn_margin = min(burn_margin, float(problem.control_norm_max - sizes.max()))
        to_ms = 1e3 * float(units.velocity_to_kms(1.0, scales))
        checks.append(
            Check(
                "Burn limits: smallest margin [m/s]",
                f">= {-_BOUND_TOL * to_ms:.2g}",
                burn_margin * to_ms,
                burn_margin >= -_BOUND_TOL,
            )
        )
    else:
        checks.append(
            Check(
                "Control bounds: smallest margin [m/s^2]",
                f">= {-_BOUND_TOL * to_ms2:.2g}",
                control_margin * to_ms2,
                control_margin >= -_BOUND_TOL,
            )
        )

    if problem.control_norm_max is not None and solution.impulses is None:
        size_margin = float(magnitude_margins.min())
        checks.append(
            Check(
                "Thrust magnitude: smallest margin [m/s^2]",
                f">= {-_BOUND_TOL * to_ms2:.2g}",
                size_margin * to_ms2,
                size_margin >= -_BOUND_TOL,
            )
        )

    if problem.control_norm_min and solution.impulses is None:
        # An engine that cannot throttle below a level: the thrust at the
        # solver's nodes must not be under it.
        sizes = np.linalg.norm(solution.u[: solution.t.size - (not solution.closed)], axis=1)
        under = float((sizes - problem.control_norm_min).min())
        checks.append(
            Check(
                "Thrust magnitude: smallest margin above its lowest [m/s^2]",
                f">= {-_BOUND_TOL * to_ms2:.2g}",
                under * to_ms2,
                under >= -_BOUND_TOL,
            )
        )

    for constraint in problem.path:
        margin = float(constraint.margin(x).min())
        label = f"{constraint.name}: smallest margin{_unit(constraint)}"
        checks.append(Check(label, _limit(constraint), margin, margin >= -constraint.tolerance))

    flown_at, solved_at, width = at_nodes, solved, half
    if hasattr(problem.model, "cartesian"):
        # A state that is not positions and velocities is converted to them.
        at_knots = solution.knot_times
        flown_at = problem.model.cartesian(at_knots, at_nodes)
        solved_at = problem.model.cartesian(at_knots, solved)
        width = 3
    position_error = np.asarray(
        units.length_to_km(
            np.linalg.norm(flown_at[:, :width] - solved_at[:, :width], axis=1), scales
        )
    )
    velocity_error = 1e3 * np.asarray(
        units.velocity_to_kms(
            np.linalg.norm(
                flown_at[:, width : 2 * width] - solved_at[:, width : 2 * width], axis=1
            ),
            scales,
        )
    )
    position_limit = float(units.length_to_km(position_tol, scales))
    velocity_limit = 1e3 * float(units.velocity_to_kms(velocity_tol, scales))
    rows = (
        ("position", position_error, position_limit, "km"),
        ("velocity", velocity_error, velocity_limit, "m/s"),
    )
    for which in ("Average", "Endpoint"):
        for label, errors, limit, unit in rows:
            value = float(errors.mean() if which == "Average" else errors[-1])
            checks.append(
                Check(f"{which} {label} error [{unit}]", f"<= {limit:.3g}", value, value <= limit)
            )

    mass = mass_index(problem.model)
    if mass is not None:
        # The mass, as a fraction of the initial mass.
        mass_error = float(abs(at_nodes[-1, mass] - solved[-1, mass]))
        checks.append(
            Check(
                "Endpoint mass error [fraction of initial mass]",
                f"<= {mass_tol:.3g}",
                mass_error,
                mass_error <= mass_tol,
            )
        )

    names = getattr(problem.model, "state_names", ())
    for index in range(2 * half, len(names)):
        if index == mass:
            continue
        # A constant, a total or a clock: compare with its own size.
        size = max(1.0, float(np.abs(solved[:, index]).max()))
        error = float(abs(at_nodes[-1, index] - solved[-1, index])) / size
        checks.append(
            Check(
                f"Endpoint error, {names[index]} [fraction of its size]",
                f"<= {mass_tol:.3g}",
                error,
                error <= mass_tol,
            )
        )

    return FeasibilityReport(
        checks=tuple(checks),
        t=t,
        x=x,
        position_error_km=position_error,
        velocity_error_ms=velocity_error,
    )
