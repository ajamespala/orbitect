r"""Transfers between circular orbits about one body, as one trade against time.

The question a mission designer asks first: to go from this circular orbit to
that one, low Earth orbit to geostationary say, what does each kind of engine
spend and how long does it take? Three families of answer:

* two burns that act in an instant, joined by half an ellipse (Hohmann);
* three burns by way of a far point (bi-elliptic), slower and for orbits this
  close also dearer;
* a spiral under a small, steady thrust (Edelbaum), which spends the whole
  difference in circular speed, more than Hohmann, and takes days to months.

:func:`circular_transfer_trade` lays them side by side: delta-v in m/s, flight
time in days and, given a vehicle, propellant in kg, with a high exhaust
velocity turning the spiral's larger delta-v into far less propellant. Each
row is the closed form (:mod:`orbitect.orbits.maneuvers`). Where asked, the
row is also *solved* as an optimal control problem with the shared two-body
dynamics and checked by the feasibility and Pontryagin reports, so the closed
forms are not taken on trust:

* Hohmann: least delta-v with instant burns and the flight time left free;
* bi-elliptic: its three burns flown through the propagator, which must end on
  the second orbit. It is not solved as an optimum, because for orbits this
  close it is not one: left free, the solver would skip the far point and
  find Hohmann;
* the spiral: least time at the given thrust over many revolutions, in
  equinoctial elements with an angle as the independent variable
  (:mod:`orbitect.models.equinoctial`).

The solved spiral ends on an exactly circular orbit and Edelbaum's formula
describes the averaged motion, so the two differ by an amount that shrinks in
proportion to the thrust: 5.5% at 28 mm/s^2 from low Earth orbit to
geostationary, 1.2% at 9 mm/s^2. Real electric thrust is a hundred times
weaker still, far too many revolutions to solve node by node, and there the
row is the formula alone.

Everything inside is in canonical units of the first orbit: its radius, and
the time unit that makes the gravitational parameter one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core.bodies import EARTH, Body
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.equinoctial import EquinoctialThrust
from orbitect.models.thrust import ImpulsiveControl, exhaust_velocity, propellant_mass
from orbitect.models.two_body import TwoBody
from orbitect.optimize.collocation import Guess, Solution, SolverError, solve_on_mesh
from orbitect.optimize.problem import Constraint, Cost, EndCost, Problem
from orbitect.optimize.refine import solve
from orbitect.orbits.kepler import kepler_propagate
from orbitect.orbits.maneuvers import CircularTransfer, bi_elliptic, edelbaum, hohmann
from orbitect.propagate.propagator import propagate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

__all__ = [
    "CanonicalUnits",
    "CircularTrade",
    "FlownBurns",
    "TradeOption",
    "circular_transfer_trade",
    "fly_burns",
    "solve_hohmann",
    "solve_spiral",
]


@dataclass(frozen=True)
class CanonicalUnits:
    """Units in which an orbit's radius and the gravitational parameter are one.

    Parameters
    ----------
    body : Body
        The central body.
    radius_km : float
        The length unit: the radius of the first orbit.
    """

    body: Body
    radius_km: float

    @property
    def LU_km(self) -> float:
        """Length unit, in km."""
        return self.radius_km

    @property
    def TU_s(self) -> float:
        """Time unit, in s."""
        return math.sqrt(self.radius_km**3 / self.body.mu_km3s2)

    @property
    def VU_kms(self) -> float:
        """Velocity unit, in km/s: the circular speed of the first orbit."""
        return self.LU_km / self.TU_s

    @property
    def AU_kms2(self) -> float:
        """Acceleration unit, in km/s^2: gravity at the first orbit."""
        return self.LU_km / self.TU_s**2


@dataclass(frozen=True)
class TradeOption:
    """One way to fly the transfer.

    Attributes
    ----------
    name : str
        Plain-language label, for example ``"Hohmann"`` or ``"Spiral at 10 mm/s^2"``.
    engine : str
        ``"instant burns"`` or ``"low thrust"``.
    delta_v_ms : float
        Delta-v of the closed form, in m/s.
    flight_days : float
        Flight time of the closed form, in days.
    propellant_kg : float or None
        Propellant by the rocket equation for the vehicle given; None without one.
    solved_delta_v_ms, solved_flight_days : float or None
        The same from the optimal control solve; None if it was not solved.
    solved_propellant_kg : float or None
        Propellant of the solve when it carried the vehicle's mass.
    agreement : float or None
        Solved delta-v over the closed form's, less one.
    flyable, optimal : bool or None
        Verdicts of the feasibility and the Pontryagin reports on the solve;
        None where the report was not run. For the bi-elliptic transfer
        ``flyable`` says its burns, flown through the propagator, end on the
        second orbit.
    note : str
        Why a row was not solved, or what to know about it.
    solutions : tuple of Solution
        The solve's own solutions, for drawing or for the reports.
    """

    name: str
    engine: str
    delta_v_ms: float
    flight_days: float
    propellant_kg: float | None = None
    solved_delta_v_ms: float | None = None
    solved_flight_days: float | None = None
    solved_propellant_kg: float | None = None
    agreement: float | None = None
    flyable: bool | None = None
    optimal: bool | None = None
    note: str = ""
    solutions: tuple[Solution, ...] = field(default=(), repr=False, compare=False)

    def row(self) -> dict[str, Any]:
        """Return the option as a plain dictionary; keys end in their unit."""
        return {
            "name": self.name,
            "engine": self.engine,
            "delta_v_ms": self.delta_v_ms,
            "flight_days": self.flight_days,
            "propellant_kg": self.propellant_kg,
            "solved_delta_v_ms": self.solved_delta_v_ms,
            "solved_flight_days": self.solved_flight_days,
            "solved_propellant_kg": self.solved_propellant_kg,
            "agreement": self.agreement,
            "flyable": self.flyable,
            "optimal": self.optimal,
            "note": self.note,
        }


@dataclass(frozen=True)
class CircularTrade:
    """Every option for one transfer, ordered by flight time.

    Attributes
    ----------
    options : tuple of TradeOption
        The options, fastest first.
    r1_km, r2_km : float
        Radii of the two orbits.
    body : str
        Name of the central body.
    complete : bool
        False if a time limit left some options unsolved.
    """

    options: tuple[TradeOption, ...]
    r1_km: float
    r2_km: float
    body: str
    complete: bool

    def __getitem__(self, name: str) -> TradeOption:
        """Return the option whose name starts with ``name``."""
        for option in self.options:
            if option.name.startswith(name):
                return option
        raise KeyError(name)

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per option; see :meth:`TradeOption.row`."""
        return [option.row() for option in self.options]

    def cheapest(self, by: str = "delta_v_ms") -> TradeOption:
        """Return the option that spends least, by ``"delta_v_ms"`` or ``"propellant_kg"``."""
        priced = [option for option in self.options if getattr(option, by) is not None]
        if not priced:
            raise ValueError(f"no option has {by}")
        return min(priced, key=lambda option: getattr(option, by))

    def fastest(self) -> TradeOption:
        """Return the option with the shortest flight."""
        return min(self.options, key=lambda option: option.flight_days)

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the trade.

        Returns
        -------
        dict
            ``body``, ``r1_km``, ``r2_km``, ``complete``, ``options`` (how
            many), ``least_delta_v`` and ``fastest`` (names),
            ``least_delta_v_ms``, ``fastest_days``, and with a vehicle
            ``least_propellant`` and ``least_propellant_kg``; then
            ``solved`` (how many options were solved) and ``all_checks_passed``
            (None if nothing was checked).
        """
        least, quick = self.cheapest(), self.fastest()
        summary: dict[str, Any] = {
            "body": self.body,
            "r1_km": self.r1_km,
            "r2_km": self.r2_km,
            "complete": self.complete,
            "options": len(self.options),
            "least_delta_v": least.name,
            "least_delta_v_ms": least.delta_v_ms,
            "fastest": quick.name,
            "fastest_days": quick.flight_days,
        }
        if any(option.propellant_kg is not None for option in self.options):
            frugal = self.cheapest("propellant_kg")
            summary |= {
                "least_propellant": frugal.name,
                "least_propellant_kg": frugal.propellant_kg,
            }
        verdicts = [
            verdict
            for option in self.options
            for verdict in (option.flyable, option.optimal)
            if verdict is not None
        ]
        summary["solved"] = sum(option.solved_delta_v_ms is not None for option in self.options)
        summary["all_checks_passed"] = all(verdicts) if verdicts else None
        return summary


# A guess's burn as a share of the closed form's: an ellipse that falls a little
# short, so the solver has something to correct and nothing to undo.
_SHORT = 0.98


# --- Instant burns ------------------------------------------------------------------
def _coast(r: NDArray[np.float64], v: NDArray[np.float64], span: float, points: int) -> Guess:
    """Return an unpowered arc from a state, as a guess."""
    t = np.linspace(0.0, span, points)
    x = [np.concatenate([r, v])]
    x += [np.concatenate(kepler_propagate(r, v, float(when), 1.0)) for when in t[1:]]
    return Guess(t, np.array(x), np.zeros((points, 3)))


def _instant_problem(
    start: NDArray[np.float64], end: list[float], span: float, scales: CanonicalUnits
) -> Problem:
    """Least delta-v with instant burns between two states, flight time near ``span``."""
    return Problem(
        model=ImpulsiveControl(TwoBody()),
        x0=start,
        cost=Cost.DELTA_V,
        # No burn here needs more than the first orbit's circular speed.
        control_lower=-np.ones(3),
        control_upper=np.ones(3),
        xf=np.array(end),
        tf_bounds=(0.6 * span, 1.6 * span),
        scales=scales,
    )


def solve_hohmann(
    ratio: float, scales: CanonicalUnits, *, mesh: int = 20, max_seconds: float | None = None
) -> Solution:
    """Find the least delta-v with instant burns between two circular orbits.

    The target is the point of the second orbit opposite the start, with the
    orbit's velocity there, and the flight time is free. Aiming at one point
    leaves one best moment to leave; the solver finds the burns and how long
    to take.

    Parameters
    ----------
    ratio : float
        Radius of the second orbit over the first.
    scales : CanonicalUnits
        Units of the first orbit, for results in km, m/s and days.
    mesh : int
        Starting mesh intervals.
    max_seconds : float, optional
        Wall-clock limit on the solve.

    Returns
    -------
    Solution
        In canonical units of the first orbit.
    """
    span = math.pi * (0.5 * (1.0 + ratio)) ** 1.5
    start = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    problem = _instant_problem(
        start, [-ratio, 0.0, 0.0, 0.0, -math.sqrt(1.0 / ratio), 0.0], span, scales
    )
    # A guess on an ellipse that falls a little short of the second orbit. A
    # coast on the first orbit is too far from the answer for orbits far apart.
    leave = np.array([0.0, _SHORT * math.sqrt(2.0 - 2.0 / (1.0 + ratio)), 0.0])
    guess = _coast(start[:3], leave, 1.05 * span, 81)
    return solve(problem, guess, mesh=mesh, method="radau", max_seconds=max_seconds)


@dataclass(frozen=True)
class FlownBurns:
    """A closed-form transfer flown through the propagator, burn by burn.

    Attributes
    ----------
    t : numpy.ndarray
        Times of the flown states, in canonical units of the first orbit.
    x : numpy.ndarray
        The flown states, position then velocity, shape (k, 6); a burn's time
        appears twice, before and after it.
    radius_error_km : float
        Distance of the final radius from the second orbit's.
    velocity_error_ms : float
        Size of the difference between the final velocity and the circular
        velocity of the second orbit at that point, in its plane.
    passed : bool
        Whether both errors are within the tolerances asked.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    radius_error_km: float
    velocity_error_ms: float
    passed: bool


def fly_burns(
    transfer: CircularTransfer,
    scales: CanonicalUnits,
    *,
    radius_tol_km: float = 1.0,
    velocity_tol_ms: float = 0.01,
    samples: int = 60,
) -> FlownBurns:
    """Fly a Hohmann or bi-elliptic transfer's burns through the two-body propagator.

    Each burn is applied in an instant across the radius, with the size the
    closed form gives it and its share of the plane change. Between
    burns the vehicle coasts half an ellipse in the shared two-body model. The
    flight must end on the second orbit, which checks the closed form's burns
    and timing against the dynamics instead of against its own algebra.

    Parameters
    ----------
    transfer : CircularTransfer
        The transfer, in canonical units of the first orbit (radius one,
        gravitational parameter one).
    scales : CanonicalUnits
        Units of the first orbit, for the errors in km and m/s.
    radius_tol_km, velocity_tol_ms : float
        Largest acceptable errors at the end.
    samples : int
        States stored per coast.

    Returns
    -------
    FlownBurns
    """
    if not transfer.burns:
        raise ValueError("a spiral has no burns to fly")
    radii = transfer.radii
    position = np.array([radii[0], 0.0, 0.0])
    velocity = np.array([0.0, math.sqrt(1.0 / radii[0]), 0.0])
    times, states = [np.array([0.0])], [np.concatenate([position, velocity])[None, :]]
    now = 0.0
    for index, (burn, turn) in enumerate(zip(transfer.burns, transfer.plane_changes, strict=True)):
        here = radii[index]
        last = index == len(radii) - 1
        radial = position / np.linalg.norm(position)
        normal = np.cross(position, velocity)
        normal /= np.linalg.norm(normal)
        across = np.cross(normal, radial)
        before = float(velocity @ across)
        # The burn's size and its turn fix the speed after it, up to whether
        # the burn speeds the vehicle up or slows it: the one nearer the speed
        # the next arc needs.
        axis = here if last else 0.5 * (here + radii[index + 1])
        wanted = math.sqrt(2.0 / here - 1.0 / axis)
        reach = math.sqrt(max(burn**2 - (before * math.sin(turn)) ** 2, 0.0))
        speed = min(
            (before * math.cos(turn) + reach, before * math.cos(turn) - reach),
            key=lambda value: abs(value - wanted),
        )
        # Successive burns are half a turn apart, on opposite sides of the line
        # the two planes share, so the same tilt is a turn the other way round.
        tilt = turn if index % 2 == 0 else -turn
        velocity = speed * (math.cos(tilt) * across + math.sin(tilt) * normal)
        times.append(np.array([now]))
        states.append(np.concatenate([position, velocity])[None, :])
        if last:
            break
        span = math.pi * axis**1.5
        coast = propagate(
            TwoBody(),
            np.concatenate([position, velocity]),
            (now, now + span),
            t_eval=np.linspace(now, now + span, samples + 1),
        )
        times.append(coast.t[1:])
        states.append(coast.x[1:])
        now, position, velocity = now + span, coast.x[-1, :3].copy(), coast.x[-1, 3:].copy()
    final = radii[-1]
    radius_error = abs(float(np.linalg.norm(position)) - final) * scales.LU_km
    radial = position / np.linalg.norm(position)
    normal = np.cross(position, velocity)
    normal /= np.linalg.norm(normal)
    circular = math.sqrt(1.0 / final) * np.cross(normal, radial)
    velocity_error = float(np.linalg.norm(velocity - circular)) * 1e3 * scales.VU_kms
    return FlownBurns(
        np.concatenate(times),
        np.concatenate(states),
        radius_error,
        velocity_error,
        radius_error <= radius_tol_km and velocity_error <= velocity_tol_ms,
    )


# --- Low thrust ---------------------------------------------------------------------
def solve_spiral(
    ratio: float,
    thrust: float,
    scales: CanonicalUnits,
    *,
    exhaust_velocity: float | None = None,
    intervals_per_revolution: int = 30,
    max_seconds: float | None = None,
) -> Solution:
    """Find the fastest low-thrust transfer between two circular orbits.

    Least time at a fixed thrust, over as many revolutions as it takes, in
    equinoctial elements with an angle as the independent variable. Thrust is
    on all the way, so least time is also least propellant for this engine.
    The guess is Edelbaum's spiral.

    Parameters
    ----------
    ratio : float
        Radius of the second orbit over the first; above one.
    thrust : float
        Thrust acceleration at the start, in canonical units (gravity at the
        first orbit is one). With a mass the thrust is constant and the
        acceleration grows as propellant is spent.
    scales : CanonicalUnits
        Units of the first orbit.
    exhaust_velocity : float, optional
        Carry the vehicle's mass, with this exhaust velocity in canonical units.
    intervals_per_revolution : int
        Mesh intervals per revolution. Thirty is enough for the trajectory to
        fly within the feasibility report's default tolerances over a dozen
        revolutions; the Pontryagin report's costates need about sixty.
    max_seconds : float, optional
        Wall-clock limit on the solve.

    Returns
    -------
    Solution
        Its states are equinoctial; ``summary()`` reports time and delta-v from
        the states that carry them.
    """
    if not ratio > 1.0:
        raise ValueError(f"the spiral is solved outward: ratio must be above one, got {ratio!r}")
    model = EquinoctialThrust(1.0, "angle", exhaust_velocity)
    v2 = 1.0 / math.sqrt(ratio)
    # Edelbaum's spiral: circular speed falls steadily, v = 1 - f t, and the
    # angle flown is the integral of v^3.
    turned = (1.0 - v2**4) / (4.0 * thrust)
    angle = np.linspace(0.0, turned, 400)
    speed = (1.0 - 4.0 * thrust * angle) ** 0.25
    spent = 1.0 - speed
    columns = [1.0 / speed**2, *([0.0 * angle] * 4), angle, spent / thrust, spent]
    if exhaust_velocity is not None:
        columns.append(np.exp(-spent / exhaust_velocity))
    x = np.column_stack(columns)
    n = model.state_dim
    end = np.full(n, np.nan)
    end[:5] = [ratio, 0.0, 0.0, 0.0, 0.0]
    problem = Problem(
        model=model,
        x0=x[0],
        t0=0.0,
        cost=Cost.END,
        end_cost=EndCost(
            "Flight time", lambda s: s[model.time_index], "days", scales.TU_s / 86400.0
        ),
        control_lower=np.full(3, -thrust),
        control_upper=np.full(3, thrust),
        control_norm_max=thrust,
        # Ending on an exact circle takes a little longer than the spiral.
        tf_bounds=(turned, 1.3 * turned),
        xf=end,
        # Keeps the solver's trial steps where the elements mean an orbit.
        path=(Constraint("Orbit size", lambda s: s[0], lower=0.5),),
        scales=scales,
    )
    u = np.column_stack([0.0 * angle, np.full(angle.size, thrust), 0.0 * angle])
    intervals = max(20, round(intervals_per_revolution * turned / (2.0 * math.pi)))
    return solve_on_mesh(problem, Guess(angle, x, u), intervals, max_seconds=max_seconds)


def _checked(
    solutions: tuple[Solution, ...], optimality: bool, costate_tol: float
) -> tuple[bool | None, bool | None]:
    """Run the reports on each solution; a verdict holds only if every one passes."""
    if not all(solution.success for solution in solutions):
        return False, None
    flyable = all(feasibility_report(solution).passed for solution in solutions)
    optimal = None
    if optimality:
        optimal = all(
            pontryagin_report(solution, costate_tol=costate_tol).passed for solution in solutions
        )
    return flyable, optimal


def circular_transfer_trade(
    r1_km: float,
    r2_km: float,
    *,
    body: Body = EARTH,
    far_radius_km: float | None = None,
    accelerations_ms2: tuple[float, ...] = (1e-4, 1e-3, 1e-2),
    mass_kg: float | None = None,
    chemical_isp_s: float = 320.0,
    electric_isp_s: float = 1800.0,
    solve_options: bool = True,
    check_optimality: bool = True,
    max_revolutions: float = 45.0,
    spiral_costate_tol: float = 1e-3,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> CircularTrade:
    """Lay out every way between two circular orbits as one trade against time.

    Parameters
    ----------
    r1_km, r2_km : float
        Radii of the first and the second orbit, from the body's center; the
        second is the larger.
    body : Body
        The central body.
    far_radius_km : float, optional
        Radius of the bi-elliptic transfer's far point. By default twice the
        second orbit's radius.
    accelerations_ms2 : tuple of float
        Thrust accelerations of the low-thrust options at the start, in m/s^2.
    mass_kg : float, optional
        Vehicle mass at the start. With it every option gets its propellant.
    chemical_isp_s, electric_isp_s : float
        Specific impulse of the engine for instant burns and for low thrust.
    solve_options : bool
        Also solve each option as an optimal control problem and check it.
        Without this the trade is the closed forms alone, and instant.
    check_optimality : bool
        Run the Pontryagin report on what is solved. For a spiral that needs a
        mesh five times finer, so it is the slow part.
    max_revolutions : float
        A spiral of more revolutions than this is not solved; its row is
        Edelbaum's formula.
    spiral_costate_tol : float
        How closely a spiral's costates must obey their equation for the
        Pontryagin report to pass. The report's own default, a millionth,
        supposes a mesh refined until the trajectory is accurate to rounding;
        a spiral is solved on a fixed mesh of 60 intervals a revolution, on
        which the costates are good to about four digits.
    max_seconds : float, optional
        Wall-clock limit on the whole trade. Options not reached stay as their
        closed forms, and ``complete`` is False.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each option.

    Returns
    -------
    CircularTrade
    """
    if not r2_km > r1_km > 0.0:
        raise ValueError("the second orbit must be the larger, and both radii positive")
    far_km = 2.0 * r2_km if far_radius_km is None else float(far_radius_km)
    if far_km < r2_km:
        raise ValueError("the far point must be at least as far as the second orbit")
    scales = CanonicalUnits(body, r1_km)
    to_ms, to_days = 1e3 * scales.VU_kms, scales.TU_s / 86400.0
    to_ms2 = 1e3 * scales.AU_kms2
    ratio, far_ratio = r2_km / r1_km, far_km / r1_km
    watch = Watch(max_seconds, progress)
    complete = True
    count = 2 + len(accelerations_ms2)

    def propellant(delta_v_ms: float, isp_s: float) -> float | None:
        if mass_kg is None:
            return None
        return float(propellant_mass(delta_v_ms, mass_kg, exhaust_velocity(isp_s)))

    def option(
        name: str,
        engine: str,
        closed: CircularTransfer,
        isp_s: float,
        solutions: tuple[Solution, ...] = (),
        optimality: bool = False,
        note: str = "",
        costate_tol: float = 1e-6,
    ) -> TradeOption:
        dv_ms, days = closed.delta_v * to_ms, closed.duration * to_days
        if solutions and not all(solution.success for solution in solutions):
            # A solve that stopped short is not an answer to report.
            stopped = next(solution.status for solution in solutions if not solution.success)
            solutions, note = (), f"Not solved: the solver stopped with {stopped}"
        if not solutions:
            return TradeOption(name, engine, dv_ms, days, propellant(dv_ms, isp_s), note=note)
        solved_ms = float(sum(solution.delta_v_ms for solution in solutions))
        solved_days = float(sum(solution.duration_days for solution in solutions))
        flyable, optimal = _checked(solutions, optimality, costate_tol)
        burned = None
        mass = getattr(solutions[-1].problem.model, "mass_index", None)
        if mass_kg is not None and mass is not None:
            burned = mass_kg * float(1.0 - solutions[-1].end_state[mass])
        return TradeOption(
            name,
            engine,
            dv_ms,
            days,
            propellant(dv_ms, isp_s),
            solved_ms,
            solved_days,
            burned if burned is not None else propellant(solved_ms, isp_s),
            solved_ms / dv_ms - 1.0,
            flyable,
            optimal,
            note,
            solutions,
        )

    options: list[TradeOption] = []

    def attempt(name: str, make: Any) -> tuple[tuple[Solution, ...], str]:
        nonlocal complete
        if not solve_options:
            return (), ""
        if watch.expired:
            complete = False
            return (), "Not solved: the time limit was reached"
        try:
            result = make()
        except SolverError as error:
            return (), f"Not solved: {error}"
        return (result if isinstance(result, tuple) else (result,)), ""

    solved, note = attempt(
        "Hohmann", lambda: solve_hohmann(ratio, scales, max_seconds=watch.remaining)
    )
    options.append(
        option(
            "Hohmann",
            "instant burns",
            hohmann(1.0, ratio, 1.0),
            chemical_isp_s,
            solved,
            check_optimality,
            note,
        )
    )
    watch.tell(1, count, "Hohmann")
    far = bi_elliptic(1.0, ratio, far_ratio, 1.0)
    detour = option(
        f"Bi-elliptic by way of {far_km:,.0f} km", "instant burns", far, chemical_isp_s
    )
    if solve_options:
        better = "Hohmann spends less" if far.delta_v > options[0].delta_v_ms / to_ms else ""
        detour = replace(
            detour,
            flyable=fly_burns(far, scales).passed,
            note="Its burns are flown, not optimized" + (f": {better}" if better else ""),
        )
    options.append(detour)
    watch.tell(2, count, "Bi-elliptic")

    electric = exhaust_velocity(electric_isp_s) / to_ms
    for index, acceleration in enumerate(accelerations_ms2):
        thrust = acceleration / to_ms2
        closed = edelbaum(1.0, ratio, 1.0, thrust)
        name = f"Spiral at {1e3 * acceleration:g} mm/s^2"
        revolutions = (1.0 - ratio**-2) / (4.0 * thrust) / (2.0 * math.pi)
        if revolutions > max_revolutions:
            solved, note = (
                (),
                (f"Edelbaum's formula: about {revolutions:,.0f} revolutions, too many to solve"),
            )
        else:
            per_revolution = 60 if check_optimality else 30
            solved, note = attempt(
                name,
                lambda thrust=thrust, per_revolution=per_revolution: solve_spiral(
                    ratio,
                    thrust,
                    scales,
                    exhaust_velocity=electric if mass_kg is not None else None,
                    intervals_per_revolution=per_revolution,
                    max_seconds=watch.remaining,
                ),
            )
        options.append(
            option(
                name,
                "low thrust",
                closed,
                electric_isp_s,
                solved,
                check_optimality,
                note,
                spiral_costate_tol,
            )
        )
        watch.tell(3 + index, count, name)
    options.sort(key=lambda entry: entry.flight_days)
    return CircularTrade(tuple(options), r1_km, r2_km, body.name, complete)
