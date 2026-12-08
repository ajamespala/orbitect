r"""The smallest engine that can fly a problem at all.

Some flights cannot be flown below a certain thrust, however long they are
given: a limit must be cleared by a certain time, and only thrust clears it.
Leaving the reference halo past the keepout sphere is one. The halo dips
inside the sphere on every revolution, so a vehicle that starts outside it has
a few days to push itself clear.

**The idea.** Make the thrust level a constant the solver chooses and
minimize it. With :math:`\kappa` the largest thrust per unit of initial mass
and a throttle :math:`|w| \le 1`,

.. math::

    \min_{\kappa,\, w(\cdot)} \ \kappa
    \qquad \text{with} \qquad u = \kappa\, w ,

subject to everything else in the problem: its dynamics, its ends, its path
constraints, its flight-time limit. The constant is carried as a state that
does not change and starts free (:class:`orbitect.models.extended.Extended`),
so the answer is an ordinary solution for both reports. Its optimality
condition is the constant's own: the pull of the costates on the thrust,
added up over the flight, balances the unit cost of :math:`\kappa`.

**What the answer says.** An engine below the least thrust cannot fly the
problem; no flight time, departure point or starting guess changes that, as
long as the answer is the global one. An engine above it can, and the same
answer scaled is a starting point for its solve.

**Without the vehicle's mass.** The thrust level is found for thrust acting on
a constant mass. With the mass in the model the question changes: propellant
costs nothing when only the thrust level is minimized, so the best flight
burns flat out from start to end, in any direction, to make the vehicle
lighter, and a thruster per axis fires both ways at once. That answer is true
and useless. On a constant mass the level is slightly on the safe side, by
about the share of the mass a real flight burns before the critical stretch
is over. :meth:`LeastThrust.as_guess` starts the problem as posed, with or
without its mass, for any engine at or above the level.

**Pitfalls.** The answer is a local optimum from its seed. A route of another
shape may need less: compare seeds, and say which were tried. Where the limit
that sets the thrust is passed early, the engine runs flat out only until
then, and the rest of the flight is not unique: any coast that arrives will
do. The thrust level is then exact and the trajectory after the critical
stretch is one of many.

Reference: Bryson and Ho, *Applied Optimal Control* (1975), section 3.4, for
parameters chosen with a trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.extended import Extended
from orbitect.optimize.collocation import Guess, Solution
from orbitect.optimize.problem import Cost, EndCost, Problem
from orbitect.optimize.refine import solve
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

__all__ = ["LeastThrust", "least_thrust", "least_thrust_problem"]

_NAME = "Thrust level"


def least_thrust_problem(
    problem: Problem, *, lowest: float = 1e-3, highest: float = 2.0
) -> Problem:
    """Pose a problem again with its thrust level free and minimized.

    Parameters
    ----------
    problem : Problem
        A problem for an engine with continuous thrust and a largest thrust:
        one engine with a limit on the thrust's size (``control_norm_max``),
        or a thruster per axis with the same limit on every axis, on a model
        without the vehicle's mass. Its own cost is not used.
    lowest, highest : float
        Bounds on the thrust level, as multiples of the problem's own.

    Returns
    -------
    Problem
        The same flight with the control a throttle of size at most one and
        the thrust level a constant, ``"Thrust level"``, free between
        ``lowest`` and ``highest`` times the problem's own. The cost is that
        constant.
    """
    if not 0.0 < lowest < highest:
        raise ValueError(f"need 0 < lowest < highest, got {lowest!r} and {highest!r}")
    model = problem.model
    if getattr(model, "impulsive", False):
        raise ValueError("burns that act in an instant have no thrust level to choose")
    if isinstance(model, Extended):
        raise ValueError(
            "the thrust level is added to a plain model, not to one with extra states"
        )
    if getattr(model, "effort", None) in ("energy", "pulsed"):
        raise ValueError("an engine at constant power is sized by its power, not a thrust level")
    if getattr(model, "effort", None) is not None:
        raise ValueError(
            "pose the problem without the vehicle's mass: with it, the least thrust "
            "level is reached by burning propellant only to grow lighter"
        )
    reach = np.maximum(np.abs(problem.control_lower), np.abs(problem.control_upper))
    if problem.control_norm_max is not None:
        level = float(problem.control_norm_max)
    elif np.allclose(reach, reach[0]) and np.allclose(problem.control_lower, -reach):
        level = float(reach[0])
    else:
        raise ValueError(
            "the thrust level needs one limit to scale: control_norm_max, or the same "
            "bound on every axis"
        )
    if not level > 0.0:
        raise ValueError("the problem's own thrust limit must be positive")
    wrapped = Extended(model=model, constants={_NAME: level}, control_factor=lambda c: c[_NAME])
    n = wrapped.state_dim
    chosen = wrapped.index(_NAME)
    low, high = np.full(n, np.nan), np.full(n, np.nan)
    low[chosen], high[chosen] = lowest * level, highest * level
    factor = 1e6 * float(units.accel_to_kms2(1.0, problem.scales))
    one = np.ones(model.control_dim)
    return problem.replace(
        model=wrapped,
        x0=wrapped.start(problem.x0),
        xf=None if problem.xf is None else np.append(problem.xf, np.nan),
        cost=Cost.END,
        end_cost=EndCost(_NAME, lambda x: x[chosen], "mm/s^2", factor=factor),
        control_lower=-one,
        control_upper=one,
        control_norm_max=None if problem.control_norm_max is None else 1.0,
        start_lower=low,
        start_upper=high,
    )


@dataclass(frozen=True)
class LeastThrust:
    """The smallest thrust that flies a problem, and the flight that does it.

    Attributes
    ----------
    solution : Solution
        The flight at the least thrust; its model carries the thrust level as
        the constant ``"Thrust level"`` and its control is a throttle.
    level : float
        The least thrust per unit of initial mass, nondimensional acceleration.
    own_level : float
        The thrust limit of the problem as it was posed, in the same units.
    flyable, optimal : bool or None
        Verdicts of the feasibility and Pontryagin reports; None if the solve
        did not converge.
    capped : bool
        True if the level ended at the top of the range searched, converged
        or not: the least thrust is then at or above ``level``.
    """

    solution: Solution
    level: float
    own_level: float
    flyable: bool | None
    optimal: bool | None
    capped: bool = False

    @property
    def success(self) -> bool:
        """True if the solve converged below the top of the range and both reports pass."""
        return bool(self.solution.success and self.flyable and self.optimal and not self.capped)

    @property
    def enough(self) -> bool:
        """True if the problem's own engine is at or above the least thrust."""
        return bool(self.own_level >= self.level * (1.0 - 1e-9))

    def as_guess(self) -> Guess:
        """Return the flight as a starting point for the problem as it was posed.

        The throttle becomes a thrust at the least level, which an engine at
        or above it can give. For the same problem with the vehicle's mass,
        multiple shooting and the mass-carrying guesses of the guide take it
        from there.
        """
        guess = self.solution.as_guess()
        return Guess(guess.t, guess.x[:, :-1], self.level * guess.u, guess.phase)

    def summary(self, mass_kg: float = 1000.0) -> dict[str, Any]:
        """Headline numbers.

        Parameters
        ----------
        mass_kg : float
            Vehicle mass at the start, in kg, for the thrust in newtons.

        Returns
        -------
        dict
            ``converged``, ``least_thrust_mms2`` (per unit of initial mass),
            ``least_thrust_n`` for the mass given, ``own_thrust_n`` (the
            problem's own engine), ``enough`` (whether that engine can fly
            it), ``full_throttle_days`` (how long the engine runs flat out),
            ``flight_days``, ``flyable``, ``optimal`` and ``check`` ("pass" or
            "fail").
        """
        scales = self.solution.problem.scales
        to_mms2 = 1e6 * float(units.accel_to_kms2(1.0, scales))
        throttle = np.linalg.norm(self.solution.u, axis=1)
        if self.solution.problem.control_norm_max is None:
            throttle = np.abs(self.solution.u).max(axis=1)
        steps = np.diff(self.solution.t)
        flat_out = float(steps @ (0.5 * (throttle[:-1] + throttle[1:]) > 0.99))
        to_days = float(units.time_to_days(1.0, scales))

        def newtons(level: float) -> float:
            return 1e-3 * level * to_mms2 * mass_kg

        return {
            "converged": bool(self.solution.success),
            "least_thrust_mms2": self.level * to_mms2,
            "least_thrust_n": newtons(self.level),
            "own_thrust_n": newtons(self.own_level),
            "enough": self.enough,
            "full_throttle_days": flat_out * to_days,
            "flight_days": float((self.solution.t[-1] - self.solution.t[0]) * to_days),
            "flyable": self.flyable,
            "optimal": self.optimal,
            "check": "pass" if self.success else "fail",
        }

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per node of the flight; see ``Solution.rows``."""
        return self.solution.rows()


def least_thrust(
    problem: Problem,
    guess: Guess,
    mesh: Any = 60,
    *,
    lowest: float = 1e-3,
    highest: float = 2.0,
    ceiling: float = 32.0,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    **settings: Any,
) -> LeastThrust:
    """Find the smallest thrust with which a problem can be flown.

    Parameters
    ----------
    problem : Problem
        The problem, posed for any engine of the right kind, strong enough
        to fly it or not; see :func:`least_thrust_problem`.
    guess : Guess
        A flight to start from: a solution of the problem as posed, or of the
        same problem with a stronger engine when its own cannot fly it. Its
        thrust becomes the throttle's starting point.
    mesh : array_like or int
        Starting mesh.
    lowest : float
        Lower bound on the thrust level, as a fraction of the problem's own.
    highest, ceiling : float
        The level is first searched up to ``highest`` times the problem's
        own. If that solve does not converge, or stops at the top, the top
        is doubled and the solve repeated, up to ``ceiling`` times the
        problem's own, so an engine posed too weak still finds the answer
        above it. At the ceiling the answer is returned as ``capped``.
    max_seconds : float, optional
        Wall-clock limit on the solve and its two reports.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after the
        solve and after the reports.
    **settings
        Passed to :func:`orbitect.optimize.solve`.

    Returns
    -------
    LeastThrust
        Check ``success``; ``enough`` says whether the problem's own engine
        is at or above the least thrust.

    Notes
    -----
    The start matters more than the range. Leaving the reference halo past
    its keep-out sphere, a start that is free to choose its point on the
    orbit with 50 days allowed converges in about 30 s; from the marked
    start with 120 days allowed it had not converged in 4 minutes.
    """
    if not highest <= ceiling:
        raise ValueError(f"need highest <= ceiling, got {highest!r} and {ceiling!r}")
    watch = Watch(max_seconds, progress)
    top = highest
    while True:
        posed = least_thrust_problem(problem, lowest=lowest, highest=top)
        chosen = posed.model.index(_NAME)  # type: ignore[attr-defined]
        own = float(posed.x0[chosen])
        # Start the level where the guess's own thrust fits, inside the range.
        size = np.linalg.norm(guess.u, axis=1) if problem.control_norm_max is not None else None
        largest = float(np.max(size if size is not None else np.abs(guess.u), initial=0.0))
        level = float(np.clip(max(own, largest), lowest * own, top * own))
        states = guess.x
        if states.shape[1] == problem.model.state_dim:
            states = np.column_stack([states, np.full(guess.t.size, level)])
        start = Guess(guess.t, states, guess.u / level, guess.phase)
        solution = solve(posed, start, mesh, max_seconds=watch.remaining, **settings)
        at_top = bool(solution.x[0, chosen] >= top * own * (1.0 - 1e-6))
        if (solution.success and not at_top) or top >= ceiling or watch.expired:
            break
        top = min(2.0 * top, ceiling)
    capped = at_top
    watch.tell(1, 2, "least thrust solved")
    flyable = optimal = None
    if solution.success:
        flyable = bool(feasibility_report(solution).passed)
        optimal = bool(pontryagin_report(solution).passed)
    watch.tell(2, 2, "checked")
    return LeastThrust(solution, float(solution.x[0, chosen]), own, flyable, optimal, capped)
