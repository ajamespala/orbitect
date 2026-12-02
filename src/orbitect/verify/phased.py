"""The two reports for a flight solved as several phases.

Each phase gets its own report, and the junctions between them a few rows of
their own. The feasibility report flies the whole flight in one piece: every
phase starts from where the *flown* phase before it ended, carried through the
link, so an error does not hide at a junction. The Pontryagin report checks
each phase and, where the time of a junction is free, that the Hamiltonian is
the same on both sides of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from orbitect.optimize.phases import PhasedSolution
from orbitect.optimize.problem import Cost
from orbitect.verify.feasibility import Check, FeasibilityReport, feasibility_report
from orbitect.verify.pontryagin import PontryaginReport, Price, pontryagin_report

__all__ = ["PhasedReport", "phased_feasibility_report", "phased_pontryagin_report"]


@dataclass(frozen=True)
class PhasedReport:
    """One report per phase, and the checks at the junctions between them.

    Attributes
    ----------
    names : tuple of str
        The phases' names.
    reports : tuple of FeasibilityReport or PontryaginReport
        Each phase's own report, with everything it carries.
    junctions : tuple of Check
        Checks that belong to no single phase.
    kind : str
        ``"feasibility"`` or ``"pontryagin"``.
    """

    names: tuple[str, ...]
    reports: tuple[Any, ...]
    junctions: tuple[Check, ...]
    kind: str

    @property
    def checks(self) -> tuple[Check, ...]:
        """Every check, each phase's named after its phase."""
        rows = [
            Check(f"{name}: {check.name}", check.desired, check.value, check.passed)
            for name, report in zip(self.names, self.reports, strict=True)
            for check in report.checks
        ]
        return (*rows, *self.junctions)

    @property
    def passed(self) -> bool:
        """True if every check of every phase and every junction passed."""
        return all(check.passed for check in self.checks)

    def __getitem__(self, name: str) -> Check:
        """Return the check whose name starts with ``name``, such as ``"Burn: Initial"``."""
        for check in self.checks:
            if check.name.startswith(name):
                return check
        raise KeyError(name)

    @property
    def prices(self) -> tuple[Price, ...]:
        """What each limit costs, each named after its phase; empty for feasibility."""
        return tuple(
            Price(f"{name}: {price.name}", price.active, price.value, price.unit)
            for name, report in zip(self.names, self.reports, strict=True)
            for price in getattr(report, "prices", ())
        )

    def price(self, name: str) -> Price:
        """Return the price whose name starts with ``name``, such as ``"Coast: Longest"``."""
        for price in self.prices:
            if price.name.startswith(name):
                return price
        raise KeyError(name)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per check: ``name``, ``desired``, ``value`` and ``passed``."""
        return [check.row() for check in self.checks]

    def summary(self) -> dict[str, Any]:
        """Return the report as plain data, for a table or a front end.

        Returns
        -------
        dict
            ``passed``, ``verdict``, ``checks`` (every row), ``prices`` (for the
            Pontryagin report) and ``phases``: each phase's own summary with
            its ``name``.
        """
        good, bad = {
            "feasibility": ("The whole flight can be flown", "One or more checks failed"),
            "pontryagin": (
                "Every phase meets Pontryagin's conditions for a local optimum",
                "One or more of Pontryagin's conditions is not met",
            ),
        }[self.kind]
        summary: dict[str, Any] = {
            "passed": self.passed,
            "verdict": good if self.passed else bad,
            "checks": self.rows(),
            "phases": [
                {"name": name, **report.summary()}
                for name, report in zip(self.names, self.reports, strict=True)
            ],
        }
        if self.kind == "pontryagin":
            summary["prices"] = [
                {"name": p.name, "active": p.active, "value": float(p.value), "unit": p.unit}
                for p in self.prices
            ]
        return summary

    def __str__(self) -> str:
        parts = [
            f"{name}\n{report}" for name, report in zip(self.names, self.reports, strict=True)
        ]
        if self.junctions:
            width = max(len(check.name) for check in self.junctions)
            lines = [
                f"{c.name:<{width}}  {c.desired:>8}  {c.value:>9.3g}  "
                f"{'pass' if c.passed else 'FAIL'}"
                for c in self.junctions
            ]
            parts.append("\n".join(["Junctions", *lines]))
        parts.append("PASS: every phase and junction" if self.passed else "FAIL: see above")
        return "\n\n".join(parts)


def phased_feasibility_report(solution: PhasedSolution, **settings: Any) -> PhasedReport:
    """Fly a phased solution end to end through the propagator and check it.

    Parameters
    ----------
    solution : PhasedSolution
        The solution to check.
    **settings
        Passed to :func:`orbitect.verify.feasibility.feasibility_report` for
        every phase: tolerances, samples per interval, integrator tolerances.

    Returns
    -------
    PhasedReport
        Each phase's "Initial state error" is the gap, at its start, between
        where the flown flight arrived and where the solver put the phase.
    """
    reports: list[FeasibilityReport] = []
    start = None
    for k, phase in enumerate(solution.solutions):
        report = feasibility_report(phase, start=start, **settings)
        reports.append(report)
        if k + 1 == len(solution.solutions):
            break
        end = report.x[-1]
        if phase.jumps is not None:
            end = end + phase.jumps[-1]
        # Where the link leaves a component alone, the next phase's own start stands.
        following = solution.solutions[k + 1].x[0]
        carried = solution.phases.carried(k, end)
        start = np.array(
            [following[i] if value is None else value for i, value in enumerate(carried)]
        )
    return PhasedReport(solution.phases.names, tuple(reports), (), "feasibility")


def phased_pontryagin_report(
    solution: PhasedSolution, *, hamiltonian_tol: float = 1e-2, **settings: Any
) -> PhasedReport:
    """Check every phase of a solution against Pontryagin's conditions, and its junctions.

    Parameters
    ----------
    solution : PhasedSolution
        A converged solution.
    hamiltonian_tol : float
        Largest acceptable drift of the Hamiltonian within a phase, and step in
        it across a junction whose time is free, as a fraction of the largest
        terms that make it up.
    **settings
        Passed to :func:`orbitect.verify.pontryagin.pontryagin_report` for every
        phase.

    Returns
    -------
    PhasedReport
        With the price of every limit of every phase.

    Notes
    -----
    The Hamiltonian compared across a junction is that of the minimized
    quantity (for a fuel cost it includes the small price on flight time),
    less what a limit on the phase's own duration holds back, so the row
    applies whether or not a phase sits on such a limit.
    """
    reports: list[PontryaginReport] = [
        pontryagin_report(phase, hamiltonian_tol=hamiltonian_tol, **settings)
        for phase in solution.solutions
    ]
    junctions = []
    names = solution.phases.names
    for k in range(len(reports) - 1):
        sides = []
        for phase, report, node in (
            (solution.solutions[k], reports[k], -1),
            (solution.solutions[k + 1], reports[k + 1], 0),
        ):
            problem = phase.problem
            fuel = problem.cost in (Cost.L1_CONTROL, Cost.DELTA_V)
            assert phase.duals is not None
            # The Hamiltonian of what was minimized, less what a limit on the
            # phase's own duration holds back.
            level = float(report.hamiltonian[node]) + phase.duals.flight_time
            price = problem.time_tiebreak if fuel else 0.0
            if problem.cost is Cost.END and problem.end_cost is not None:
                price = problem.end_cost.time_price
            sides.append(level + price)
        # Each phase's Hamiltonian is of its own cost; the junction balances
        # them as the weighted sum counts them.
        weights = solution.phases.weights
        sides = [sides[0] * weights[k], sides[1] * weights[k + 1]]
        size = max(
            weights[k] * reports[k].hamiltonian_size,
            weights[k + 1] * reports[k + 1].hamiltonian_size,
        )
        step = abs(sides[0] - sides[1]) / size
        junctions.append(
            Check(
                f"Junction {names[k]} to {names[k + 1]}: step in the Hamiltonian",
                f"<= {hamiltonian_tol:.0e}",
                step,
                step <= hamiltonian_tol,
            )
        )
    return PhasedReport(names, tuple(reports), tuple(junctions), "pontryagin")
