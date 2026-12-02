"""Sizing an engine: the constant that spends the least propellant, confirmed on both sides.

A solver can choose a constant such as an exhaust velocity by carrying it as a
state with free start bounds (see the bigger problems page). On a problem with
more than one valley a free solve can settle in the wrong one, or climb out of
a good one into a worse. This app makes the choice robust in three steps:

1. Solve at a few fixed levels of the constant. Each is an ordinary solve.
2. Take the best level and bracket it between its neighbors. Solve with the
   constant free inside that bracket, starting from the best fixed answer.
3. Confirm: solve at fixed levels just below and just above the choice. Both
   must spend more, and the free answer must spend no more than any fixed one.

Every solve is the same problem with different start bounds on one state, so
one dynamics model serves every step, and every answer can be checked by both
reports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON
from orbitect.models.extended import Extended
from orbitect.models.thrust import ThrustWithMass
from orbitect.optimize import Cost, EndCost, Guess, Problem, Solution, burn_coast_guess, solve

__all__ = ["Level", "SizingTrade", "escape_sizing_problem", "escape_sizing_seed", "size_constant"]

Seed = Callable[[float], Guess]


@dataclass(frozen=True)
class Level:
    """One solve at a fixed value of the constant, or with it free.

    Attributes
    ----------
    value : float
        The constant, in the problem's own units; for a free solve, the value chosen.
    role : str
        ``"level"`` (a fixed level asked for), ``"free"`` (the free solve),
        ``"below"`` or ``"above"`` (a confirming solve).
    solution : Solution or None
        The answer; None if no solve was started for it (the time ran out).
    seeded_from : str
        Where the starting guess came from: ``"seed"`` or the value of the
        neighbor whose answer it was.
    """

    value: float
    role: str
    solution: Solution | None
    seeded_from: str

    @property
    def converged(self) -> bool:
        """True if the solve converged."""
        return self.solution is not None and bool(self.solution.success)

    @property
    def propellant_fraction(self) -> float:
        """Propellant spent as a share of the initial mass; NaN if not converged."""
        if not self.converged:
            return float("nan")
        assert self.solution is not None
        return _spent(self.solution)


@dataclass(frozen=True)
class SizingTrade:
    """Fixed levels, the free choice and the solves that confirm it.

    Attributes
    ----------
    constant : str
        Name of the constant.
    levels : list of Level
        Every solve, in the order made.
    bracket : tuple of float
        The bounds of the free solve, in the problem's units.
    unit : str
        Unit the constant is reported in.
    factor : float
        Multiplies a value in the problem's units to give it in ``unit``.
    initial_mass_kg : float or None
        The vehicle's mass at the start, to report propellant in kg.
    complete : bool
        False if a time limit ended the work early.
    """

    constant: str
    levels: list[Level] = field(repr=False)
    bracket: tuple[float, float]
    unit: str = ""
    factor: float = 1.0
    initial_mass_kg: float | None = None
    complete: bool = True

    def _role(self, role: str) -> list[Level]:
        return [level for level in self.levels if level.role == role]

    @property
    def free(self) -> Level | None:
        """The free solve, if it was made."""
        found = self._role("free")
        return found[0] if found else None

    @property
    def best_fixed(self) -> Level | None:
        """The fixed level asked for that spent the least, if any converged."""
        fixed = [level for level in self._role("level") if level.converged]
        return min(fixed, key=lambda level: level.propellant_fraction) if fixed else None

    @property
    def confirmed(self) -> bool:
        """True if the free choice is confirmed on both sides.

        The free solve converged, inside its bracket; the confirming solves
        below and above it both converged and spent more; and no fixed level
        spent less than the free choice.
        """
        free = self.free
        if free is None or not free.converged:
            return False
        sides = self._role("below") + self._role("above")
        if len(sides) != 2 or not all(side.converged for side in sides):
            return False
        spent = free.propellant_fraction
        if not all(side.propellant_fraction > spent for side in sides):
            return False
        fixed = [level.propellant_fraction for level in self._role("level") if level.converged]
        return all(value >= spent * (1.0 - 1e-6) for value in fixed)

    @property
    def on_edge(self) -> bool:
        """True if the choice sits on a bound of its bracket: widen the levels."""
        free = self.free
        if free is None or not free.converged:
            return False
        low, high = self.bracket
        return bool(
            np.isclose(free.value, low, rtol=1e-6) or np.isclose(free.value, high, rtol=1e-6)
        )

    def _propellant(self, fraction: float) -> dict[str, float]:
        row = {"propellant_fraction": fraction}
        if self.initial_mass_kg is not None:
            row["propellant_kg"] = fraction * self.initial_mass_kg
        return row

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per solve, in the order made.

        Returns
        -------
        list of dict
            ``role`` ("level", "free", "below" or "above"), ``value`` and
            ``unit`` (the constant), ``converged``, ``propellant_fraction``,
            ``propellant_kg`` (with ``initial_mass_kg``), ``flight_days`` and
            ``seeded_from``.
        """
        rows = []
        for level in self.levels:
            solution = level.solution
            days = float(solution.duration_days) if level.converged and solution else float("nan")
            rows.append(
                {
                    "role": level.role,
                    "value": level.value * self.factor,
                    "unit": self.unit,
                    "converged": level.converged,
                    **self._propellant(level.propellant_fraction),
                    "flight_days": days,
                    "seeded_from": level.seeded_from,
                }
            )
        return rows

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the trade.

        Returns
        -------
        dict
            ``constant``, ``unit``, ``chosen`` (the free choice, NaN if it did
            not converge), ``bracket_low`` and ``bracket_high``,
            ``propellant_fraction`` and ``propellant_kg`` of the choice,
            ``best_fixed`` and its ``best_fixed_propellant_fraction`` and
            ``best_fixed_propellant_kg``, ``confirmed``, ``on_edge``,
            ``complete`` and ``check`` ("pass" or "fail": confirmed on both sides).
        """
        free, best = self.free, self.best_fixed
        chosen = free.value * self.factor if free is not None and free.converged else float("nan")
        spent = free.propellant_fraction if free is not None else float("nan")
        summary: dict[str, Any] = {
            "constant": self.constant,
            "unit": self.unit,
            "chosen": chosen,
            "bracket_low": self.bracket[0] * self.factor,
            "bracket_high": self.bracket[1] * self.factor,
            **self._propellant(spent),
            "best_fixed": best.value * self.factor if best is not None else float("nan"),
        }
        best_spent = best.propellant_fraction if best is not None else float("nan")
        summary["best_fixed_propellant_fraction"] = best_spent
        if self.initial_mass_kg is not None:
            summary["best_fixed_propellant_kg"] = best_spent * self.initial_mass_kg
        summary.update(
            confirmed=self.confirmed,
            on_edge=self.on_edge,
            complete=self.complete,
            check="pass" if self.confirmed else "fail",
        )
        return summary


def _pinned(problem: Problem, index: int, low: float, high: float) -> Problem:
    n = len(problem.x0)
    lower = np.full(n, np.nan) if problem.start_lower is None else np.array(problem.start_lower)
    upper = np.full(n, np.nan) if problem.start_upper is None else np.array(problem.start_upper)
    lower[index], upper[index] = low, high
    x0 = np.array(problem.x0, dtype=float)
    x0[index] = min(max(x0[index], low), high)
    return problem.replace(x0=x0, start_lower=lower, start_upper=upper)


def _spent(solution: Solution) -> float:
    index = getattr(solution.problem.model, "mass_index", None)
    assert index is not None
    return float(1.0 - solution.x[-1, index] / solution.x[0, index])


def _carried(guess: Guess, index: int, value: float) -> Guess:
    """Carry a neighbor's answer to another value of the constant, as a guess."""
    x = np.array(guess.x, dtype=float)
    x[:, index] = value
    return Guess(guess.t, x, guess.u)


def size_constant(
    problem: Problem,
    constant: str,
    levels: Sequence[float],
    seed: Seed,
    *,
    confirm_step: float = 0.03,
    narrowings: int = 3,
    mesh: int = 30,
    method: str = "radau",
    unit: str = "",
    factor: float = 1.0,
    initial_mass_kg: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> SizingTrade:
    """Choose a constant for the least propellant: fixed levels, a bracketed free solve, a check.

    Parameters
    ----------
    problem : Problem
        A problem whose model is an :class:`orbitect.models.extended.Extended`
        with ``constant`` among its constants, and which carries the vehicle's
        mass. Its start bounds on the constant are the widest range allowed;
        each solve narrows them. Its cost should measure propellant, such as
        ``Cost.END`` with minus the final mass.
    constant : str
        Name of the constant to choose.
    levels : sequence of float
        Fixed values to solve at first, in the problem's own units, at least two.
    seed : callable
        ``seed(value)`` returns a starting guess for the problem at that fixed
        value. Where it raises or its solve fails, the level is solved again
        from the nearest converged neighbor's answer.
    confirm_step : float
        The confirming solves sit this fraction of the chosen value below and
        above it.
    narrowings : int
        If the free solve fails, or converges to more propellant than the best
        fixed level (it climbed into another valley), how many times to halve
        the bracket about the best level and try again.
    mesh, method : int, str
        First mesh and transcription for every solve
        (:func:`orbitect.optimize.solve`).
    unit, factor : str, float
        Unit the constant is reported in, and the factor that converts the
        problem's units to it.
    initial_mass_kg : float, optional
        The vehicle's starting mass, to report propellant in kg.
    max_seconds : float, optional
        Wall-clock limit for the whole trade. Each solve gets what is left;
        when it runs out, what is done is returned with ``complete=False``.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each solve.

    Returns
    -------
    SizingTrade
        Every solve, the bracket and whether the choice is confirmed.
    """
    model = problem.model
    if not isinstance(model, Extended) or constant not in (model.constants or {}):
        raise ValueError(f"the problem's model must be an Extended model with {constant!r}")
    if model.mass_index is None:
        raise ValueError("sizing for the least propellant needs a vehicle that carries its mass")
    values = sorted(float(v) for v in levels)
    if len(values) < 2 or len(set(values)) != len(values):
        raise ValueError("levels must be at least two different values")
    if not 0.0 < confirm_step < 0.5:
        raise ValueError("confirm_step must be between 0 and 0.5")
    index = model.index(constant)
    nothing = np.full(model.state_dim, np.nan)
    start_lower = nothing if problem.start_lower is None else problem.start_lower
    start_upper = nothing if problem.start_upper is None else problem.start_upper
    lowest, highest = float(start_lower[index]), float(start_upper[index])
    lowest = values[0] if np.isnan(lowest) else lowest
    highest = values[-1] if np.isnan(highest) else highest
    if values[0] < lowest or values[-1] > highest:
        raise ValueError("levels must lie within the problem's start bounds on the constant")

    watch = Watch(max_seconds, progress)
    done: list[Level] = []
    total = len(values) + 3

    def attempt(low: float, high: float, start: Guess | Solution, value: float) -> Solution:
        """Solve between two bounds, from a seed or warm from an earlier answer."""
        pinned = _pinned(problem, index, low, high)
        if isinstance(start, Solution):
            # The earlier answer on its own mesh, with its multipliers: the
            # solver starts where that answer stands. A cold start there sets
            # the multipliers to zero and the barrier high, which can throw
            # the iterate out of the valley it started in.
            guess = _carried(start.as_guess(), index, value) if low == high else start.as_guess()
            return solve(
                pinned,
                guess,
                mesh=start.mesh,
                method=method,
                warm_start=True,
                max_seconds=watch.remaining,
            )
        return solve(pinned, start, mesh=mesh, method=method, max_seconds=watch.remaining)

    def nearest(value: float) -> Level | None:
        solved = [level for level in done if level.converged]
        return min(solved, key=lambda level: abs(level.value - value)) if solved else None

    def fixed(value: float, role: str, origin: Solution | None) -> Level:
        """Solve at one value: from the seed, or warm from ``origin``; else from a neighbor."""
        solution: Solution | None = None
        source = "seed"
        try:
            solution = attempt(value, value, origin if origin else seed(value), value)
        except Exception:  # a seed that cannot be built falls back to a neighbor
            solution = None
        if origin is not None:
            source = f"{float(origin.x[0, index]) * factor:g}"
        if (solution is None or not solution.success) and not watch.expired and origin is None:
            neighbor = nearest(value)
            if neighbor is not None and neighbor.solution is not None:
                source = f"{neighbor.value * factor:g}"
                solution = attempt(value, value, neighbor.solution, value)
        return Level(value, role, solution, source)

    def finish(bracket: tuple[float, float], complete: bool) -> SizingTrade:
        return SizingTrade(constant, done, bracket, unit, factor, initial_mass_kg, complete)

    if narrowings < 0:
        raise ValueError("narrowings must be zero or more")
    for value in values:
        if watch.expired:
            return finish((lowest, highest), False)
        done.append(fixed(value, "level", None))
        watch.tell(len(done), total, f"solved at {value * factor:g} {unit}".strip())

    trade = finish((lowest, highest), True)
    best = trade.best_fixed
    if best is None or best.solution is None:
        return trade
    k = values.index(best.value)
    bracket = (
        values[k - 1] if k > 0 else lowest,
        values[k + 1] if k + 1 < len(values) else highest,
    )
    if watch.expired:
        return finish(bracket, False)
    for _ in range(narrowings + 1):
        free = attempt(*bracket, best.solution, best.value)
        if watch.expired:
            break
        # A local solver can still leave the best level's valley for a worse
        # one and converge there. Such an answer is no choice: narrow and retry.
        if free.success and _spent(free) <= best.propellant_fraction * (1.0 + 1e-9):
            break
        bracket = (0.5 * (bracket[0] + best.value), 0.5 * (bracket[1] + best.value))
    chosen = float(free.x[0, index]) if free.success else best.value
    done.append(Level(chosen, "free", free, f"{best.value * factor:g}"))
    watch.tell(len(done), total, "solved with the constant free")
    if not free.success:
        return finish(bracket, not watch.expired)
    for role, scale in (("below", 1.0 - confirm_step), ("above", 1.0 + confirm_step)):
        if watch.expired:
            return finish(bracket, False)
        done.append(fixed(chosen * scale, role, free))
        watch.tell(len(done), total, f"confirmed {role} the choice")
    return finish(bracket, True)


def escape_sizing_problem(
    *,
    exhaust_velocity_range_ms: tuple[float, float] = (2000.0, 6000.0),
    reference_exhaust_velocity_ms: float = 3000.0,
    a_max_ms2: float = 1e-3,
    max_days: float = 45.0,
    initial_mass_kg: float = 1000.0,
    **escape: Any,
) -> Problem:
    """Pose the reference escape with an engine at constant power, its exhaust velocity free.

    Each axis's thrust is ``a_max_ms2`` per unit of initial mass at the
    reference exhaust velocity and falls in inverse proportion to the exhaust
    velocity, as for any engine at fixed jet power: :math:`F = 2 P / v_e`.
    The cost is the propellant, as minus the final mass (``Cost.END``).

    Parameters
    ----------
    exhaust_velocity_range_ms : tuple of float
        Lowest and highest exhaust velocity the solver may choose, in m/s.
    reference_exhaust_velocity_ms : float
        Exhaust velocity at which the thrust is ``a_max_ms2``, in m/s.
    a_max_ms2 : float
        Thrust per unit of initial mass on each axis at the reference exhaust
        velocity, in m/s^2. The jet power per axis is half of it times the
        initial mass times the reference exhaust velocity: 1.5 kW for the
        default 1,000 kg vehicle.
    max_days : float
        Longest allowed flight, in days.
    initial_mass_kg : float
        The vehicle's starting mass, in kg.
    **escape
        Any other setting of :func:`orbitect.verify.benchmarks.escape_problem`,
        such as ``keepout_km``.

    Returns
    -------
    Problem
        Nondimensional, in the Earth-Moon rotating frame; the state is the
        position, the velocity, the mass as a fraction of the initial mass and
        the exhaust velocity.
    """
    from orbitect.verify.benchmarks import escape_problem

    low, high = exhaust_velocity_range_ms
    if not 0.0 < low < high:
        raise ValueError("exhaust_velocity_range_ms must be two increasing positive values")
    base = escape_problem(
        exhaust_velocity_ms=reference_exhaust_velocity_ms,
        a_max_ms2=a_max_ms2,
        max_days=max_days,
        initial_mass_kg=initial_mass_kg,
        **escape,
    )
    to_nd = float(units.velocity_to_nd(1e-3, EARTH_MOON))
    reference = reference_exhaust_velocity_ms * to_nd
    thrust = float(base.control_upper[0])
    inner = base.model.model  # type: ignore[attr-defined]
    model = Extended(
        build=lambda c: ThrustWithMass(inner, c["Exhaust velocity"], "per_axis"),
        constants={"Exhaust velocity": reference},
        # The control is a throttle per axis; this is the thrust at full throttle.
        control_factor=lambda c: thrust * reference / c["Exhaust velocity"],
    )
    n = model.state_dim
    lower, upper = np.full(n, np.nan), np.full(n, np.nan)
    chosen = model.index("Exhaust velocity")
    lower[chosen], upper[chosen] = low * to_nd, high * to_nd
    return base.replace(
        model=model,
        x0=model.start(base.x0),
        cost=Cost.END,
        end_cost=EndCost("Propellant", lambda x: -x[6], "kg", factor=initial_mass_kg),
        control_lower=-np.ones(3),
        control_upper=np.ones(3),
        start_lower=lower,
        start_upper=upper,
    )


def escape_sizing_seed(problem: Problem, **escape: Any) -> Seed:
    """Build a seed for :func:`size_constant` on an :func:`escape_sizing_problem`.

    At each exhaust velocity it solves nothing: it builds the burn-then-coast
    guess of the same escape with a fixed engine and carries it into the
    sizing problem's state and throttle.

    Parameters
    ----------
    problem : Problem
        The sizing problem the seed is for.
    **escape
        The settings of :func:`orbitect.verify.benchmarks.escape_problem` the
        sizing problem was built with, such as ``keepout_km``.
    """
    from orbitect.verify.benchmarks import escape_problem

    model = problem.model
    assert isinstance(model, Extended)
    index = model.index("Exhaust velocity")
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, EARTH_MOON))
    max_days = float(units.time_to_days(problem.tf_bounds[1], EARTH_MOON))

    def seed(value: float) -> Guess:
        level = float(model.factor(model.start(problem.x0[:7], **{"Exhaust velocity": value})))
        plain = escape_problem(
            exhaust_velocity_ms=value * to_ms,
            a_max_ms2=level * 1e3 * float(units.accel_to_kms2(1.0, EARTH_MOON)),
            max_days=max_days,
            **escape,
        )
        guess = burn_coast_guess(plain)
        x = np.column_stack([guess.x, np.full(len(guess.t), value)])
        assert x.shape[1] == index + 1
        return Guess(guess.t, x, np.clip(guess.u / level, -1.0, 1.0))

    return seed
