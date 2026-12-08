r"""Accuracy report: where a collocation answer is least accurate, and what would fix it.

A transcription replaces the dynamics by polynomials on each mesh interval. The
answer then satisfies the equations of motion exactly only at its nodes. The
report measures the error that leaves, interval by interval, the same way mesh
refinement does: it flies each interval's control through the shared propagator
from the solver's state at the interval's start and compares the state at its
end,

.. math::

    e_k = \max_i \left| \phi_{t_k \to t_{k+1}}(x_k, u)_i - x_{k+1, i} \right|,

nondimensional, and split into position and velocity in km and m/s.

What to do about a large :math:`e_k` depends on why it is large. On a smooth
stretch a polynomial of degree :math:`p` on an interval of length :math:`h`
has an error that falls like :math:`h^{p+1}`, so the cheap fix is a higher
order: more collocation points in the same interval. Across a switch, where the
control jumps between limits, no polynomial converges quickly, and the fix is
to split the interval so that the switch sits in a short one. The report labels
each interval by whether its control switches inside it, with the same test the
refinement uses (:func:`orbitect.optimize.refine.switch_intervals`).

A switch also hides from the state error. The solver's control ramps linearly
across the interval that holds the switch, and the state follows that ramp
exactly, so :math:`e_k` can be tiny there while the answer is still wrong: the
true control jumps, and the ramp costs about the square of the interval's
length. So an interval that holds a switch and is wider than
``switch_resolution`` times the flight time is marked for a split whatever its
:math:`e_k`.

Given the history of a refinement, recorded by a :class:`RefinementLog` passed
as ``callback`` to :func:`orbitect.optimize.solve`, the report also lists each
pass: its mesh, its largest error, the cost and the time taken, and the order
the error fell with, :math:`\log(e_{j-1} / e_j) / \log(h_{j-1} / h_j)` with
:math:`h` the widest interval. An observed order well below the method's says
that a switch or a corner, not the polynomial degree, limits the accuracy.

Pitfall: the error is local. A small :math:`e_k` on every interval does not
bound how far the whole flight drifts in an unstable model; that is what the
feasibility report checks, by flying the whole control from the start.

Reference: J. T. Betts, *Practical Methods for Optimal Control and Estimation
Using Nonlinear Programming*, 2nd ed., SIAM, 2010, on mesh refinement; and
M. A. Patterson, W. W. Hager and A. V. Rao, "A ph mesh refinement method for
optimal control", *Optimal Control Applications and Methods* 36 (2015), on
choosing between a higher order and a split.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.models.extended import position_dim
from orbitect.optimize.collocation import Solution
from orbitect.optimize.refine import switch_intervals
from orbitect.propagate.controlled import propagate_pieces
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL

__all__ = [
    "AccuracyReport",
    "IntervalAccuracy",
    "RefinementLog",
    "RefinementPass",
    "accuracy_report",
]

FINE, RAISE_ORDER, SPLIT = "fine", "raise the order", "split at the switch"


@dataclass(frozen=True)
class RefinementPass:
    """One solve of a refinement.

    Attributes
    ----------
    index : int
        Pass number, from 0 for the first solve.
    intervals : int
        Mesh intervals.
    widest : float
        Widest interval, as a fraction of the flight time.
    error : float
        Largest interval error, nondimensional.
    cost : float
        The solve's cost.
    elapsed_s : float
        Seconds from the start of the refinement to the end of this pass.
    """

    index: int
    intervals: int
    widest: float
    error: float
    cost: float
    elapsed_s: float


class RefinementLog:
    """Records each pass of a refinement; pass it to ``solve`` as ``callback``.

    Example: ``log = RefinementLog(); sol = solve(problem, guess, callback=log)``,
    then ``accuracy_report(sol, log)``. The clock starts when the log is made.
    """

    def __init__(self) -> None:
        self._started = time.perf_counter()
        self.passes: list[RefinementPass] = []

    def __call__(self, solution: Solution, error: float) -> None:
        """Record one finished pass."""
        mesh = solution.mesh
        self.passes.append(
            RefinementPass(
                len(self.passes),
                int(mesh.size - 1),
                float(np.diff(mesh).max()),
                float(error),
                float(solution.cost),
                time.perf_counter() - self._started,
            )
        )


@dataclass(frozen=True)
class IntervalAccuracy:
    """The error of one mesh interval.

    Attributes
    ----------
    index : int
        Interval number.
    start_days, end_days : float
        Where it is on the flight, days from the start.
    error : float
        Largest state component error at its end, nondimensional.
    position_km, velocity_ms : float
        The same error as a distance and a speed.
    switch : bool
        Whether the control switches inside it.
    width : float
        Its length as a fraction of the flight time.
    advice : str
        ``"fine"``, ``"raise the order"`` or ``"split at the switch"``.
    """

    index: int
    start_days: float
    end_days: float
    error: float
    position_km: float
    velocity_ms: float
    switch: bool
    width: float
    advice: str


@dataclass(frozen=True)
class AccuracyReport:
    """Where the discretization error is, what kind of stretch holds it, and its history.

    Attributes
    ----------
    intervals : tuple of IntervalAccuracy
        One per mesh interval, in order.
    tolerance : float
        Interval error the report holds the answer to, nondimensional.
    switch_resolution : float
        Widest a switch interval may be, as a fraction of the flight time.
    method : str
        The transcription, as the caller named it.
    passes : tuple of RefinementPass
        The refinement's history, if a log was given; empty otherwise.
    stopped : str
        Why refinement stopped short of its tolerance, from the solution's
        ``refinement``; empty if it did not.
    """

    intervals: tuple[IntervalAccuracy, ...]
    tolerance: float
    switch_resolution: float = 1e-3
    method: str = ""
    passes: tuple[RefinementPass, ...] = field(default=())
    stopped: str = ""

    @property
    def worst(self) -> IntervalAccuracy:
        """The interval with the largest error."""
        return max(self.intervals, key=lambda i: i.error)

    @property
    def largest_error(self) -> float:
        """Largest interval error, nondimensional."""
        return self.worst.error

    @property
    def passed(self) -> bool:
        """Whether every interval is within the tolerance and every switch is pinned down."""
        return all(i.advice == FINE for i in self.intervals)

    @property
    def to_split(self) -> tuple[int, ...]:
        """Intervals that hold a switch and are too wide or too inaccurate."""
        return tuple(i.index for i in self.intervals if i.advice == SPLIT)

    @property
    def to_raise(self) -> tuple[int, ...]:
        """Intervals over the tolerance that are smooth."""
        return tuple(i.index for i in self.intervals if i.advice == RAISE_ORDER)

    def observed_orders(self) -> list[float]:
        """Order the largest error fell with from each pass to the next; NaN where it cannot."""
        orders = []
        for before, after in zip(self.passes, self.passes[1:], strict=False):
            ratio = before.widest / after.widest
            ok = ratio > 1.0 + 1e-9 and before.error > 0.0 and after.error > 0.0
            orders.append(
                math.log(before.error / after.error) / math.log(ratio) if ok else math.nan
            )
        return orders

    @property
    def verdict(self) -> str:
        """One plain line."""
        w = self.worst
        where = f"largest error {w.error:.1e} on days {w.start_days:.3g} to {w.end_days:.3g}"
        if self.passed:
            within = f"every interval within {self.tolerance:.0e}, every switch pinned down"
            return f"PASS: {within}; {where}"
        kinds = []
        if self.to_split:
            kinds.append(f"{len(self.to_split)} to split at a switch")
        if self.to_raise:
            kinds.append(f"{len(self.to_raise)} smooth, to raise the order")
        return f"FAIL: {where}; " + ", ".join(kinds)

    def rows(self) -> list[dict[str, Any]]:
        """One dictionary per interval; keys that carry a unit end in it."""
        return [
            {
                "interval": i.index,
                "start_days": i.start_days,
                "end_days": i.end_days,
                "error": i.error,
                "position_km": i.position_km,
                "velocity_ms": i.velocity_ms,
                "switch": i.switch,
                "width_fraction": i.width,
                "advice": i.advice,
            }
            for i in self.intervals
        ]

    def pass_rows(self) -> list[dict[str, Any]]:
        """One dictionary per refinement pass, with the order observed since the last."""
        orders = [math.nan, *self.observed_orders()][: len(self.passes)]
        return [
            {
                "pass": p.index,
                "intervals": p.intervals,
                "widest_fraction": p.widest,
                "error": p.error,
                "cost": p.cost,
                "elapsed_s": p.elapsed_s,
                "observed_order": order,
            }
            for p, order in zip(self.passes, orders, strict=True)
        ]

    def summary(self) -> dict[str, Any]:
        """Return the headline as plain data."""
        w = self.worst
        return {
            "passed": self.passed,
            "verdict": self.verdict,
            "method": self.method,
            "tolerance": self.tolerance,
            "switch_resolution": self.switch_resolution,
            "intervals": len(self.intervals),
            "largest_error": w.error,
            "worst_interval": w.index,
            "worst_start_days": w.start_days,
            "worst_end_days": w.end_days,
            "worst_position_km": w.position_km,
            "worst_velocity_ms": w.velocity_ms,
            "worst_is_switch": w.switch,
            "to_split": list(self.to_split),
            "to_raise": list(self.to_raise),
            "passes": len(self.passes),
            "stopped": self.stopped,
        }

    def __str__(self) -> str:
        lines = [self.verdict]
        if self.stopped:
            lines.append(self.stopped)
        flagged = [i for i in self.intervals if i.advice != FINE]
        shown = sorted(flagged or [self.worst], key=lambda i: -i.error)[:10]
        lines.append(f"{'Interval':>8} {'Days':>21} {'Error':>9} {'km':>9} {'m/s':>9}  Advice")
        for i in shown:
            lines.append(
                f"{i.index:>8} {i.start_days:>10.4g}-{i.end_days:<10.4g} {i.error:>9.1e} "
                f"{i.position_km:>9.2g} {i.velocity_ms:>9.2g}  {i.advice}"
            )
        if self.passes:
            lines.append(f"{'Pass':>4} {'Intervals':>9} {'Error':>9} {'Order':>6} {'Time':>8}")
            for row in self.pass_rows():
                order = row["observed_order"]
                lines.append(
                    f"{row['pass']:>4} {row['intervals']:>9} {row['error']:>9.1e} "
                    f"{'' if math.isnan(order) else f'{order:.1f}':>6} {row['elapsed_s']:>7.2f}s"
                )
        return "\n".join(lines)


def accuracy_report(
    solution: Solution,
    log: RefinementLog | None = None,
    *,
    tolerance: float = 1e-9,
    switch_resolution: float = 1e-3,
    method: str = "",
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> AccuracyReport:
    """Measure where a collocation answer is least accurate, and why.

    Parameters
    ----------
    solution : Solution
        An answer from any transcription.
    log : RefinementLog, optional
        The refinement's history, recorded by passing the log to ``solve`` as
        ``callback``.
    tolerance : float
        Interval error the answer is held to, nondimensional. The default is
        ``solve``'s own ``mesh_tol``.
    switch_resolution : float
        Widest an interval that holds a switch may be, as a fraction of the
        flight time. The default is ``solve``'s own.
    method : str
        The transcription that made the answer, for the record; a solution does
        not carry it.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    AccuracyReport
    """
    if not tolerance > 0.0:
        raise ValueError(f"tolerance must be positive, got {tolerance!r}")
    if not switch_resolution >= 0.0:
        raise ValueError(f"switch_resolution must not be negative, got {switch_resolution!r}")
    problem = solution.problem
    scales = problem.scales
    knots = solution.knot_index
    mesh = solution.knot_times
    half = position_dim(problem.model)
    switches = switch_intervals(solution)
    intervals = []
    for k in range(knots.size - 1):
        paid = solution.interval_paid(k)
        _, states = propagate_pieces(
            problem.model,
            solution.interval_start(k),
            mesh[k : k + 2],
            [solution.interval_control(k)],
            paid=None if paid is None else [paid],
            rtol=rtol,
            atol=atol,
        )
        gap = np.abs(states[-1] - solution.x[knots[k + 1]])
        error = float(gap.max())
        position = float(np.linalg.norm(_part(gap, 0, half)))
        velocity = float(np.linalg.norm(_part(gap, half, 2 * half)))
        switch = bool(switches[k])
        width = float((mesh[k + 1] - mesh[k]) / (mesh[-1] - mesh[0]))
        if switch and (width > switch_resolution or error > tolerance):
            advice = SPLIT
        else:
            advice = FINE if error <= tolerance else RAISE_ORDER
        intervals.append(
            IntervalAccuracy(
                k,
                float(units.time_to_days(mesh[k] - mesh[0], scales)),
                float(units.time_to_days(mesh[k + 1] - mesh[0], scales)),
                error,
                float(units.length_to_km(position, scales)),
                1000.0 * float(units.velocity_to_kms(velocity, scales)),
                switch,
                width,
                advice,
            )
        )
    passes = tuple(log.passes) if log is not None else ()
    return AccuracyReport(
        tuple(intervals),
        float(tolerance),
        float(switch_resolution),
        method,
        passes,
        str(getattr(solution, "refinement", "")),
    )


def _part(values: NDArray[np.float64], start: int, stop: int) -> NDArray[np.float64]:
    return values[start : min(stop, values.size)]
