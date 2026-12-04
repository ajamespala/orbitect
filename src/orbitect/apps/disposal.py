r"""Leaving the Earth-Moon system for good, and checking that it stays left.

A disposal is judged two ways, as decided for the project:

**A long coast in the best model available.** The end state is flown on with
no thrust, for ten years by default, and must not come back within the
distance of L2. With the Sun in the model the result depends on where the Sun
is, so the coast is flown at several Sun angles.

**The Sun-Earth Jacobi constant of the orbit it is left on.** Far from the
Moon, the bicircular model written about the Earth-Moon barycenter B is the
Sun-Earth restricted problem with the Earth and the Moon as one mass at B. In
a frame that turns with the Sun-B line at the Sun's mean motion :math:`n_s`,
about the Sun-B barycenter G, B and the Sun stand still. With r and v the
position and velocity in the Earth-Moon rotating frame and :math:`r_s` the
Sun's position there (all in Earth-Moon units, the Earth-Moon mass one and
the Sun's :math:`m_s`),

.. math::

    \rho = r - \frac{m_s}{1 + m_s}\, r_s, \qquad
    w = v + (1 - n_s)\, \hat z \times r,

.. math::

    C_{SE} = \frac{1}{(n_s a_s)^2} \left( n_s^2 (\rho_x^2 + \rho_y^2)
        + \frac{2 m_s}{|r - r_s|} + \frac{2}{|r|} - |w|^2 \right).

The first is the position from G, the second the velocity in the turning
frame: the Earth-Moon frame turns at one, the Sun-B frame at :math:`n_s`, and
B stands still in both. Divided by :math:`(n_s a_s)^2` it is the Jacobi
constant of the Sun-Earth problem in its own units, with mass ratio
:math:`\mu_{SE} = 1 / (1 + m_s)`. Like the Earth-Moon one, it gates where the
vehicle can go: once it is above the value at the Sun-Earth L1 point, the
necks at L1 and L2 are closed, and a vehicle outside the Earth's region can
never get back into it. Unlike the Earth-Moon one, the Sun barely changes it,
since it is the Sun's own problem; only the Moon does, and only nearby.

**Pitfalls.** The test holds only outside the Earth's region: a vehicle still
near the Earth also has a high value, so the planner also asks that the end
state be farther from B than the Sun-Earth L1 point. The value is not exactly
conserved: the Moon's pull, the eccentricity of the Earth's orbit and the
planets all change it slowly, so the margin above the gateway should be large
next to those changes. The Earth-Moon Jacobi seal remains a check and an
optional constraint (``close_corridor``); with the Sun on it is no guarantee.

Reference: Koon, Lo, Marsden and Ross, *Dynamical Systems, the Three-Body
Problem and Space Mission Design* (2011), chapters 2 and 3, for the Jacobi
constant's energy surfaces and the necks at L1 and L2.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.bcr4bp import BCR4BP
from orbitect.models.cr3bp import jacobi_constant, lagrange_points
from orbitect.verify.coast import CoastReport, coast_from

__all__ = [
    "DepartureOption",
    "DepartureTrade",
    "DisposalCheck",
    "DisposalVerdict",
    "Engine",
    "Gateway",
    "judge_disposal",
    "plan_departure",
    "sun_earth_gateway",
    "sun_earth_jacobi",
]

DEFAULT_SUN_PHASES_DEG = tuple(45.0 * k for k in range(8))


def _mean_motion(model: BCR4BP) -> float:
    return 1.0 + model.sun_rate


def sun_earth_jacobi(model: BCR4BP, t: ArrayLike, x: ArrayLike) -> NDArray[np.float64]:
    """Return the Sun-Earth Jacobi constant of states in the bicircular model.

    Parameters
    ----------
    model : BCR4BP
        The model the states belong to; its Sun's mass, circle and angle are used.
        Its Sun's mass must not be zero.
    t : array_like
        Times of the states, shape (k,) or a number, nondimensional (Earth-Moon TU).
    x : array_like
        States, shape (k, 6) or (6,), nondimensional, in the Earth-Moon rotating
        frame with the origin at the Earth-Moon barycenter.

    Returns
    -------
    numpy.ndarray
        The Sun-Earth Jacobi constant, in the Sun-Earth problem's own units
        (dimensionless), shape (k,) or a number.
    """
    if model.sun_mass <= 0.0:
        raise ValueError("the Sun-Earth Jacobi constant needs a model with the Sun's mass")
    t = np.asarray(t, dtype=float)
    states = np.atleast_2d(np.asarray(x, dtype=float))
    times = np.broadcast_to(np.atleast_1d(t), (states.shape[0],))
    m_s, a_s, n_s = model.sun_mass, model.sun_distance, _mean_motion(model)
    sun = np.atleast_2d(model.sun_position(times))
    r, v = states[:, :3], states[:, 3:6]
    rho = r - (m_s / (1.0 + m_s)) * sun
    spin = 1.0 - n_s
    w = v + spin * np.column_stack([-r[:, 1], r[:, 0], np.zeros(len(r))])
    two_omega = (
        n_s**2 * (rho[:, 0] ** 2 + rho[:, 1] ** 2)
        + 2.0 * m_s / np.linalg.norm(r - sun, axis=1)
        + 2.0 / np.linalg.norm(r, axis=1)
    )
    value = (two_omega - np.sum(w**2, axis=1)) / (n_s * a_s) ** 2
    return value if np.ndim(x) > 1 else value[0]


@dataclass(frozen=True)
class Gateway:
    """The Sun-Earth L1 and L2 points of a bicircular model.

    Attributes
    ----------
    jacobi_l1, jacobi_l2 : float
        Jacobi constants at the two points, Sun-Earth units. The way back to the
        Earth is closed for a vehicle outside the Earth's region whose constant is
        above ``jacobi_l1``, the higher of the two.
    distance_l1, distance_l2 : float
        Distances of the points from the Earth-Moon barycenter, Earth-Moon units.
    mu : float
        The Sun-Earth mass ratio, ``1 / (1 + sun_mass)``.
    """

    jacobi_l1: float
    jacobi_l2: float
    distance_l1: float
    distance_l2: float
    mu: float


def sun_earth_gateway(model: BCR4BP) -> Gateway:
    """Return the Sun-Earth gateway values of a bicircular model.

    Parameters
    ----------
    model : BCR4BP
        A model with the Sun's mass.

    Returns
    -------
    Gateway
        Jacobi constants at the Sun-Earth L1 and L2 points, and their distances
        from the Earth-Moon barycenter.
    """
    if model.sun_mass <= 0.0:
        raise ValueError("the Sun-Earth gateway needs a model with the Sun's mass")
    mu = 1.0 / (1.0 + model.sun_mass)
    points = lagrange_points(mu)
    smaller = 1.0 - mu
    scale = model.sun_distance
    l1, l2 = points[0], points[1]
    return Gateway(
        jacobi_l1=float(jacobi_constant(np.array([*l1, 0.0, 0.0, 0.0]), mu)),
        jacobi_l2=float(jacobi_constant(np.array([*l2, 0.0, 0.0, 0.0]), mu)),
        distance_l1=float(abs(l1[0] - smaller) * scale),
        distance_l2=float(abs(l2[0] - smaller) * scale),
        mu=mu,
    )


@dataclass(frozen=True)
class DisposalCheck:
    """The end of a disposal, judged at one Sun angle.

    Attributes
    ----------
    sun_phase_deg : float
        The Sun's angle at the end of the flight, degrees from the Earth-Moon +x axis.
    sun_earth_jacobi : float
        The Sun-Earth Jacobi constant of the end state, Sun-Earth units.
    outside_earth_region : bool
        True if the end state is farther from the Earth-Moon barycenter than
        the Sun-Earth L1 point.
    coast : CoastReport or None
        The long coast from the end state; None if it was not flown.
    """

    sun_phase_deg: float
    sun_earth_jacobi: float
    outside_earth_region: bool
    coast: CoastReport | None


@dataclass(frozen=True)
class DisposalVerdict:
    """A disposal judged by the Sun-Earth gateway, by long coasts and by the Earth-Moon seal.

    Attributes
    ----------
    checks : list of DisposalCheck
        One per Sun angle.
    gateway : Gateway
        The Sun-Earth L1 and L2 values.
    earth_moon_jacobi : float
        The Earth-Moon Jacobi constant of the end state.
    earth_moon_l2 : float
        The Earth-Moon Jacobi constant at L2: the seal's value.
    scales : System
        Units for km and days.
    complete : bool
        False if a time limit cut the checks short.
    """

    checks: list[DisposalCheck] = field(repr=False)
    gateway: Gateway
    earth_moon_jacobi: float
    earth_moon_l2: float
    scales: System = EARTH_MOON
    complete: bool = True

    @property
    def closed(self) -> bool:
        """True if, at every Sun angle, the Sun-Earth gateway is shut behind the vehicle."""
        return bool(self.checks) and all(
            check.outside_earth_region and check.sun_earth_jacobi > self.gateway.jacobi_l1
            for check in self.checks
        )

    @property
    def stayed_away(self) -> bool:
        """True if every coast was flown in full and none came back."""
        coasts = [check.coast for check in self.checks]
        return bool(coasts) and all(coast is not None and coast.passed for coast in coasts)

    @property
    def sealed(self) -> bool:
        """True if the end state is above the Earth-Moon L2 value: the three-body seal."""
        return self.earth_moon_jacobi > self.earth_moon_l2

    @property
    def passed(self) -> bool:
        """True if the vehicle stayed away in every coast flown.

        The coasts are the test; the gateway and the seal are reported beside
        them as the reasons one would expect it.
        """
        return self.stayed_away and self.complete

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per Sun angle.

        Returns
        -------
        list of dict
            ``sun_phase_deg``, ``sun_earth_jacobi``, ``gateway_margin`` (the
            Sun-Earth constant minus its L1 value; positive is closed),
            ``outside_earth_region``, ``gateway`` ("closed" or "open"),
            ``coast`` ("stayed away", "came back", "cut short" or "not flown"),
            ``return_days`` (None if it did not come back) and ``closest_km``.
        """
        rows = []
        for check in self.checks:
            margin = check.sun_earth_jacobi - self.gateway.jacobi_l1
            closed = check.outside_earth_region and margin > 0.0
            coast = check.coast
            if coast is None:
                outcome, back, closest = "not flown", None, float("nan")
            else:
                outcome = (
                    "came back"
                    if coast.returned
                    else ("stayed away" if coast.complete else "cut short")
                )
                back, closest = coast.return_days, coast.closest_km
            rows.append(
                {
                    "sun_phase_deg": check.sun_phase_deg,
                    "sun_earth_jacobi": check.sun_earth_jacobi,
                    "gateway_margin": margin,
                    "outside_earth_region": check.outside_earth_region,
                    "gateway": "closed" if closed else "open",
                    "coast": outcome,
                    "return_days": back,
                    "closest_km": closest,
                }
            )
        return rows

    def summary(self) -> dict[str, Any]:
        """Headline numbers of the verdict.

        Returns
        -------
        dict
            ``check`` ("pass" or "fail": the vehicle stayed away in every
            coast), ``stayed_away``, ``gateway_closed`` (at every Sun angle),
            ``sun_angles``, ``came_back`` (how many coasts came back),
            ``lowest_gateway_margin``, ``gateway_jacobi_l1``,
            ``gateway_jacobi_l2``, ``earth_moon_jacobi``, ``earth_moon_l2``,
            ``earth_moon_sealed`` and ``complete``.
        """
        margins = [check.sun_earth_jacobi - self.gateway.jacobi_l1 for check in self.checks]
        back = sum(1 for check in self.checks if check.coast is not None and check.coast.returned)
        return {
            "check": "pass" if self.passed else "fail",
            "stayed_away": self.stayed_away,
            "gateway_closed": self.closed,
            "sun_angles": len(self.checks),
            "came_back": back,
            "lowest_gateway_margin": min(margins) if margins else float("nan"),
            "gateway_jacobi_l1": self.gateway.jacobi_l1,
            "gateway_jacobi_l2": self.gateway.jacobi_l2,
            "earth_moon_jacobi": self.earth_moon_jacobi,
            "earth_moon_l2": self.earth_moon_l2,
            "earth_moon_sealed": self.sealed,
            "complete": self.complete,
        }


def judge_disposal(
    t: float,
    x: ArrayLike,
    model: BCR4BP | None = None,
    *,
    sun_phases_deg: Sequence[float] | None = None,
    days: float = 3652.5,
    coast: bool = True,
    system: System = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> DisposalVerdict:
    """Judge the end of a disposal by the Sun-Earth gateway and by long coasts.

    Parameters
    ----------
    t : float
        Time of the end state, nondimensional (Earth-Moon TU).
    x : array_like
        The end state, nondimensional, Earth-Moon rotating frame; only the
        position and velocity are used.
    model : BCR4BP, optional
        The model the flight was designed in, when it has the Sun: the end state
        is judged at its Sun angle only. Without it, as for a flight designed in
        the CR3BP, the end state is judged with the real Sun at each angle of
        ``sun_phases_deg``.
    sun_phases_deg : sequence of float, optional
        The Sun's angles at the end of the flight to judge at, degrees, when no
        model with the Sun is given. Defaults to every 45 degrees: eight angles,
        since results nearly repeat every 180.
    days : float
        Length of each coast, in days.
    coast : bool
        Fly the coasts. False gives the gateway and seal values alone, at once.
    system : System
        The Earth-Moon system and its units.
    max_seconds : float, optional
        Wall-clock limit for all the coasts; reaches into each one.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each coast.

    Returns
    -------
    DisposalVerdict
    """
    state = np.asarray(x, dtype=float)[:6]
    if model is not None:
        if model.sun_mass <= 0.0:
            raise ValueError("give a model with the Sun, or None to judge with the real Sun")
        angle = float(np.degrees(model.sun_angle(t)))
        cases = [(angle, model)]
    else:
        phases = DEFAULT_SUN_PHASES_DEG if sun_phases_deg is None else tuple(sun_phases_deg)
        if not phases:
            raise ValueError("sun_phases_deg must name at least one angle")
        base = BCR4BP.from_system(system)
        # A model whose Sun is at each angle at time t.
        cases = [
            (
                float(phase),
                base.with_sun_phase(math.radians(phase) - base.sun_rate * t),
            )
            for phase in phases
        ]
    gateway = sun_earth_gateway(cases[0][1])
    watch = Watch(max_seconds, progress)
    duration = float(units.days_to_nd(days, system))
    checks: list[DisposalCheck] = []
    complete = True
    for k, (phase, case) in enumerate(cases):
        report = None
        if coast:
            if watch.expired:
                complete = False
                break
            report = coast_from(
                case, t, state, duration, scales=system, max_seconds=watch.remaining
            )
            complete = complete and report.complete
        checks.append(
            DisposalCheck(
                sun_phase_deg=phase % 360.0,
                sun_earth_jacobi=float(sun_earth_jacobi(case, t, state)),
                outside_earth_region=bool(np.linalg.norm(state[:3]) > gateway.distance_l1),
                coast=report,
            )
        )
        watch.tell(k + 1, len(cases), f"judged with the Sun at {phase:g} degrees")
    mu = system.mu
    em = float(jacobi_constant(state, mu))
    l2 = lagrange_points(mu)[1]
    em_l2 = float(jacobi_constant(np.array([*l2, 0.0, 0.0, 0.0]), mu))
    return DisposalVerdict(checks, gateway, em, em_l2, system, complete)


@dataclass(frozen=True)
class Engine:
    """An engine for the departure planner.

    Attributes
    ----------
    name : str
        A plain label.
    exhaust_velocity_ms : float
        Exhaust velocity, in m/s; gives the propellant by the rocket equation.
    a_max_ms2 : float or None
        Largest thrust per unit of initial mass, in m/s^2, for an engine that
        burns over time; None for instant burns.
    carry_mass : bool
        For an engine that burns over time: carry the vehicle's mass in the
        dynamics, so the thrust's push grows as propellant is spent. Without it
        the acceleration limit is fixed and the propellant follows from the
        delta-v by the rocket equation.
    """

    name: str
    exhaust_velocity_ms: float = 3000.0
    a_max_ms2: float | None = None
    carry_mass: bool = True

    @property
    def impulsive(self) -> bool:
        """True for instant burns."""
        return self.a_max_ms2 is None


DEFAULT_ENGINES = (
    Engine("Chemical, instant burns"),
    Engine("Low thrust, 2 mm/s^2", a_max_ms2=2e-3),
)


@dataclass(frozen=True)
class DepartureOption:
    """One way out: an engine's optimized departure, or the low-energy baseline.

    Attributes
    ----------
    name : str
        The engine's name, or "Low-energy baseline".
    kind : str
        ``"direct"`` (optimized) or ``"low-energy"`` (a small burn and a long coast).
    found : bool
        True if the solve converged or the scan found an arrival.
    delta_v_ms, propellant_kg, flight_days : float
        Its cost and time; NaN if not found.
    verdict : DisposalVerdict or None
        The end judged; None if not found.
    solution : object
        The optimizer's solution or the scan's candidate, for further work.
    """

    name: str
    kind: str
    found: bool
    delta_v_ms: float
    propellant_kg: float
    flight_days: float
    verdict: DisposalVerdict | None
    solution: Any = field(default=None, repr=False)


@dataclass(frozen=True)
class DepartureTrade:
    """Ways out of the Earth-Moon system from one orbit, each judged as a disposal.

    Attributes
    ----------
    options : list of DepartureOption
        One per engine, then the low-energy baseline.
    orbit : str
        The orbit left.
    keepout_km : float or None
        The keepout sphere's radius, or None without one.
    mass_kg : float
        The vehicle's starting mass.
    complete : bool
        False if a time limit cut the work short.
    """

    options: list[DepartureOption] = field(repr=False)
    orbit: str
    keepout_km: float | None
    mass_kg: float
    complete: bool = True

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per option.

        Returns
        -------
        list of dict
            ``name``, ``kind``, ``found``, ``delta_v_ms``, ``propellant_kg``,
            ``flight_days``, ``check`` ("pass", "fail" or "not judged"),
            ``came_back`` (coasts out of ``sun_angles`` that came back),
            ``sun_angles``, ``gateway_closed``, ``lowest_gateway_margin`` and
            ``earth_moon_sealed``.
        """
        rows = []
        for option in self.options:
            row: dict[str, Any] = {
                "name": option.name,
                "kind": option.kind,
                "found": option.found,
                "delta_v_ms": option.delta_v_ms,
                "propellant_kg": option.propellant_kg,
                "flight_days": option.flight_days,
            }
            if option.verdict is None:
                row.update(
                    check="not judged",
                    came_back=None,
                    sun_angles=0,
                    gateway_closed=None,
                    lowest_gateway_margin=float("nan"),
                    earth_moon_sealed=None,
                )
            else:
                summary = option.verdict.summary()
                row.update(
                    check=summary["check"],
                    came_back=summary["came_back"],
                    sun_angles=summary["sun_angles"],
                    gateway_closed=summary["gateway_closed"],
                    lowest_gateway_margin=summary["lowest_gateway_margin"],
                    earth_moon_sealed=summary["earth_moon_sealed"],
                )
            rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
        """Headline numbers.

        Returns
        -------
        dict
            ``orbit``, ``keepout_km``, ``mass_kg``, ``cheapest`` (the name of
            the cheapest option found that passes), ``cheapest_delta_v_ms``,
            ``cheapest_propellant_kg``, ``low_energy_found`` and ``complete``.
        """
        passing = [o for o in self.options if o.found and o.verdict and o.verdict.passed]
        best = min(passing, key=lambda o: o.delta_v_ms) if passing else None
        low = [o for o in self.options if o.kind == "low-energy"]
        return {
            "orbit": self.orbit,
            "keepout_km": self.keepout_km,
            "mass_kg": self.mass_kg,
            "cheapest": best.name if best else None,
            "cheapest_delta_v_ms": best.delta_v_ms if best else float("nan"),
            "cheapest_propellant_kg": best.propellant_kg if best else float("nan"),
            "low_energy_found": bool(low and low[0].found),
            "complete": self.complete,
        }


def _rocket_kg(delta_v_ms: float, exhaust_velocity_ms: float, mass_kg: float) -> float:
    return mass_kg * (1.0 - math.exp(-delta_v_ms / exhaust_velocity_ms))


def plan_departure(
    *,
    orbit: str = "halo_l2_southern",
    engines: Sequence[Engine] = DEFAULT_ENGINES,
    keepout_km: float | None = 62112.0,
    seal: bool = False,
    max_days: float = 50.0,
    mass_kg: float = 1000.0,
    baseline: bool = True,
    baseline_burns_ms: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0),
    baseline_points: int = 16,
    baseline_days: float = 150.0,
    judge: bool = True,
    sun_phases_deg: Sequence[float] | None = None,
    coast_days: float = 3652.5,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> DepartureTrade:
    """Plan a departure from the Earth-Moon system, or a disposal, from any orbit.

    Each engine's departure is optimized as a direct exit to 1.5 million km
    from the barycenter. Beside them, a burn scan looks for the low-energy way
    out: one small burn somewhere on the orbit and a long coast. Every end is
    judged as a disposal: long coasts with the real Sun at several angles, the
    Sun-Earth gateway and the Earth-Moon seal.

    Parameters
    ----------
    orbit : str
        The orbit left: a shipped orbit's name.
    engines : sequence of Engine
        The engines to compare. Defaults to instant chemical burns and a low
        thrust of 2 mm/s^2 (2 N on 1,000 kg), both at 3,000 m/s.
    keepout_km : float or None
        Radius of the keepout sphere around the Moon, in km; None for none.
    seal : bool
        Also require the Earth-Moon seal (a final Jacobi constant above L2's)
        on the direct exits, as an optional constraint.
    max_days : float
        Longest direct flight, in days. A long limit lets a finite-thrust solve
        wander toward slow flights without settling; 50 days suits the halo
        escapes.
    mass_kg : float
        The vehicle's starting mass, in kg.
    baseline : bool
        Scan for the low-energy way out.
    baseline_burns_ms : sequence of float
        Burn sizes the scan tries, in m/s.
    baseline_points : int
        Points around the orbit where the scan burns.
    baseline_days : float
        Longest coast the scan allows, in days.
    judge : bool
        Judge each end with long coasts. False reports the gateway and the
        seal alone.
    sun_phases_deg : sequence of float, optional
        The Sun's angles to judge at; every 45 degrees by default.
    coast_days : float
        Length of each judging coast, in days.
    max_seconds : float, optional
        Wall-clock limit for the whole plan; it reaches into each solve, the
        scan and each coast.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each step.

    Returns
    -------
    DepartureTrade
    """
    from orbitect.optimize import burn_coast_guess, scan_burns, solve
    from orbitect.verify.benchmarks import escape_problem

    if not engines and not baseline:
        raise ValueError("give at least one engine or ask for the baseline")
    watch = Watch(max_seconds, progress)
    total = len(engines) + (1 if baseline else 0)
    options: list[DepartureOption] = []
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, EARTH_MOON))
    to_days = float(units.time_to_days(1.0, EARTH_MOON))

    def judged(t: float, x: NDArray[np.float64]) -> DisposalVerdict:
        return judge_disposal(
            t,
            x,
            sun_phases_deg=sun_phases_deg,
            days=coast_days,
            coast=judge,
            max_seconds=watch.remaining,
        )

    def missing(name: str, kind: str, solution: Any = None) -> DepartureOption:
        nan = float("nan")
        return DepartureOption(name, kind, False, nan, nan, nan, None, solution)

    # Every engine starts from one seed: the escape with 1 mm/s^2 on each axis,
    # whose burn-then-coast guess is reliable. Instant burns need such a
    # finite-thrust answer to start from.
    seed = None
    if engines:
        reference = escape_problem(
            orbit=orbit, keepout_km=keepout_km, close_corridor=seal, max_days=max_days
        )
        try:
            seed = solve(reference, burn_coast_guess(reference), max_seconds=watch.remaining)
        except Exception:  # no seed: every engine is reported as not found
            seed = None

    for engine in engines:
        if watch.expired:
            return DepartureTrade(options, orbit, keepout_km, mass_kg, False)
        if engine.impulsive:
            problem = escape_problem(
                orbit=orbit,
                keepout_km=keepout_km,
                close_corridor=seal,
                single_thruster=True,
                impulsive=True,
                max_days=max_days,
            )
        else:
            assert engine.a_max_ms2 is not None
            problem = escape_problem(
                orbit=orbit,
                keepout_km=keepout_km,
                close_corridor=seal,
                single_thruster=True,
                a_max_ms2=engine.a_max_ms2,
                exhaust_velocity_ms=engine.exhaust_velocity_ms if engine.carry_mass else None,
                max_days=max_days,
            )
        solution = None
        if seed is not None and seed.success:
            # Instant burns settle fastest on Radau's mesh; finite burns on the
            # default transcription.
            start = _adapted(seed.as_guess(), problem)
            if engine.impulsive:
                solution = solve(
                    problem, start, mesh=30, method="radau", max_seconds=watch.remaining
                )
            else:
                solution = solve(problem, start, max_seconds=watch.remaining)
        if solution is None or not solution.success:
            options.append(missing(engine.name, "direct", solution))
        else:
            dv = float(solution.delta_v_ms)
            fraction = solution.propellant_fraction
            spent = (
                mass_kg * fraction
                if fraction is not None
                else _rocket_kg(dv, engine.exhaust_velocity_ms, mass_kg)
            )
            options.append(
                DepartureOption(
                    engine.name,
                    "direct",
                    True,
                    dv,
                    float(spent),
                    float(solution.duration_days),
                    judged(float(solution.t[-1]), solution.x[-1, :6]),
                    solution,
                )
            )
        watch.tell(len(options), total, f"solved: {engine.name}")

    if baseline:
        if watch.expired:
            return DepartureTrade(options, orbit, keepout_km, mass_kg, False)
        problem = escape_problem(
            orbit=orbit, keepout_km=keepout_km, single_thruster=True, max_days=baseline_days
        )
        period = float(load_period(orbit))
        scan = scan_burns(
            problem,
            np.asarray(baseline_burns_ms, dtype=float) / to_ms,
            np.linspace(0.0, period, baseline_points, endpoint=False),
            max_flight_time=baseline_days / to_days,
            max_seconds=watch.remaining,
        )
        arrivals = scan.arrivals()
        name = "Low-energy baseline"
        if not arrivals:
            options.append(missing(name, "low-energy", scan))
        else:
            best = arrivals[0]
            flown = scan.guess(best)
            dv = best.delta_v * to_ms
            exhaust = engines[0].exhaust_velocity_ms if engines else 3000.0
            options.append(
                DepartureOption(
                    name,
                    "low-energy",
                    True,
                    dv,
                    _rocket_kg(dv, exhaust, mass_kg),
                    float(flown.t[-1] - flown.t[0]) * to_days,
                    judged(float(flown.t[-1]), np.asarray(flown.x)[-1, :6]),
                    best,
                )
            )
        watch.tell(len(options), total, "scanned for the low-energy way out")
    return DepartureTrade(options, orbit, keepout_km, mass_kg, not watch.expired)


def _adapted(guess: Any, problem: Any) -> Any:
    """Fit a guess to another vehicle: add a full tank, keep the control in bounds."""
    from orbitect.optimize import Guess

    x = np.asarray(guess.x, dtype=float)
    n = len(problem.x0)
    if x.shape[1] < n:
        x = np.column_stack([x, np.ones((len(x), n - x.shape[1]))])
    u = np.clip(np.asarray(guess.u, dtype=float), problem.control_lower, problem.control_upper)
    if problem.control_norm_max is not None:
        size = np.linalg.norm(u, axis=1, keepdims=True)
        u = u * np.minimum(1.0, problem.control_norm_max / np.maximum(size, 1e-300))
    return Guess(guess.t, x[:, :n], u)


def load_period(orbit: str) -> float:
    """Return the period of a shipped orbit, nondimensional."""
    from orbitect.orbits.catalog import load_orbit

    return float(load_orbit(orbit).period)
