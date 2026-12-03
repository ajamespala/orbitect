r"""The trade calculator: a mission's delta-v and propellant, leg by leg.

**The idea.** A mission is a sequence of legs: departure, transfer,
insertion, station-keeping, disposal. Each has a delta-v and is flown by some
engine. The propellant of each leg follows from the mass it starts with, by
the rocket equation:

.. math::

    m_{k+1} = m_k\, e^{-\Delta v_k / v_{e,k}}, \qquad
    m_{p,k} = m_k - m_{k+1} .

The mass ratios multiply, so the final mass, and with it the total
propellant, does not depend on the order of the legs; each leg's share does.
With one engine the total is the rocket equation of the summed delta-v; with
several it is not. A margin on a leg multiplies its delta-v.

**Where the numbers come from.** A leg is a plain number in m/s, or it is
read from another app: a departure or disposal from the disposal planner,
station-keeping from the Monte Carlo (per year, times the years asked, at a
chosen percentile), a transfer from the transfer designer. Each leg says
where its number came from.

**Pitfalls.** Delta-v from a low-thrust solve that carried the vehicle's mass
already has that mass in it; flying it again through the rocket equation at
the same exhaust velocity gives the same propellant, which is the check.
Station-keeping scales with time on station: quote the years. A margin is a
setting, never hidden.

Reference: Wertz, Everett and Puschell (eds.), *Space Mission Engineering:
The New SMAD* (2011), chapter 19, on delta-v budgets.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "Leg",
    "MissionBudget",
    "disposal_leg",
    "mission_budget",
    "nrho_mission",
    "perilune_insertion_leg",
    "station_keeping_leg",
]


@dataclass(frozen=True)
class Leg:
    """One leg of a mission.

    Attributes
    ----------
    name : str
        A plain label, such as "Departure" or "Station-keeping, 5 years".
    delta_v_ms : float
        Its delta-v, in m/s, before any margin.
    exhaust_velocity_ms : float or None
        The engine's exhaust velocity for this leg, in m/s; None uses the
        budget's default.
    margin : float
        A fraction added to the delta-v: 0.1 is ten percent.
    source : str
        Where the number came from.
    check : str or None
        A verdict on the leg from the app that made it, ``"pass"`` or
        ``"fail"``; None where there is nothing to check.
    note : str
        What to know about the leg, such as why its check failed.
    """

    name: str
    delta_v_ms: float
    exhaust_velocity_ms: float | None = None
    margin: float = 0.0
    source: str = "given"
    check: str | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not (math.isfinite(self.delta_v_ms) and self.delta_v_ms >= 0.0):
            raise ValueError(f"{self.name}: delta_v_ms must be finite and not negative")
        if self.margin < 0.0:
            raise ValueError(f"{self.name}: margin must not be negative")
        if self.exhaust_velocity_ms is not None and not self.exhaust_velocity_ms > 0.0:
            raise ValueError(f"{self.name}: exhaust_velocity_ms must be positive")


def station_keeping_leg(
    result: Any,
    years: float,
    *,
    percentile: str = "p95",
    exhaust_velocity_ms: float | None = None,
    margin: float = 0.0,
) -> Leg:
    """Make a station-keeping leg from a station-keeping Monte Carlo.

    Parameters
    ----------
    result : StationKeeping
        The Monte Carlo (:func:`orbitect.apps.stationkeeping.station_keeping`).
    years : float
        Years on station.
    percentile : str
        ``"mean"`` or ``"p95"``: which statistic of the delta-v per year to use.
    exhaust_velocity_ms, margin
        As for :class:`Leg`.
    """
    if percentile not in ("mean", "p95"):
        raise ValueError("percentile must be 'mean' or 'p95'")
    summary = result.summary()
    per_year = float(summary[f"{percentile}_per_year_ms"])
    return Leg(
        f"Station-keeping, {years:g} years",
        per_year * years,
        exhaust_velocity_ms,
        margin,
        f"Monte Carlo, {summary['trials']} trials, {percentile} per year",
    )


@dataclass(frozen=True)
class MissionBudget:
    """Every leg's delta-v and propellant, in order.

    Attributes
    ----------
    legs : tuple of Leg
        The legs, in the order flown.
    mass_kg : float
        The vehicle's mass at the start of the first leg.
    exhaust_velocity_ms : float
        The default engine's exhaust velocity.
    propellant_kg : float or None
        Propellant on board; the budget fails if the legs need more.
    """

    legs: tuple[Leg, ...]
    mass_kg: float
    exhaust_velocity_ms: float
    propellant_kg: float | None = None

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per leg.

        Returns
        -------
        list of dict
            ``name``, ``source``, ``delta_v_ms`` (with its margin),
            ``margin_fraction``, ``exhaust_velocity_ms``, ``mass_before_kg``,
            ``propellant_kg``, ``mass_after_kg``, ``check`` (the leg's own
            verdict, or None) and ``note``.
        """
        mass = self.mass_kg
        rows = []
        for leg in self.legs:
            exhaust = leg.exhaust_velocity_ms or self.exhaust_velocity_ms
            dv = leg.delta_v_ms * (1.0 + leg.margin)
            after = mass * math.exp(-dv / exhaust)
            rows.append(
                {
                    "name": leg.name,
                    "source": leg.source,
                    "delta_v_ms": dv,
                    "margin_fraction": leg.margin,
                    "exhaust_velocity_ms": exhaust,
                    "mass_before_kg": mass,
                    "propellant_kg": mass - after,
                    "mass_after_kg": after,
                    "check": leg.check,
                    "note": leg.note,
                }
            )
            mass = after
        return rows

    def summary(self) -> dict[str, Any]:
        """Totals.

        Returns
        -------
        dict
            ``legs``, ``delta_v_ms`` (summed, with margins), ``propellant_kg``,
            ``final_mass_kg``, ``propellant_fraction``, ``propellant_on_board_kg``
            (None if not given), ``propellant_left_kg``, ``legs_failing``
            (names of legs whose own check failed) and ``check`` ("pass" if
            the propellant on board covers the legs, or none was given, and no
            leg's own check failed).
        """
        rows = self.rows()
        spent = sum(row["propellant_kg"] for row in rows)
        final = rows[-1]["mass_after_kg"] if rows else self.mass_kg
        left = None if self.propellant_kg is None else self.propellant_kg - spent
        return {
            "legs": len(rows),
            "delta_v_ms": sum(row["delta_v_ms"] for row in rows),
            "propellant_kg": spent,
            "final_mass_kg": final,
            "propellant_fraction": spent / self.mass_kg,
            "propellant_on_board_kg": self.propellant_kg,
            "propellant_left_kg": left,
            "legs_failing": [row["name"] for row in rows if row["check"] == "fail"],
            "check": (
                "pass"
                if (left is None or left >= 0.0) and all(row["check"] != "fail" for row in rows)
                else "fail"
            ),
        }


def mission_budget(
    legs: Sequence[Leg],
    *,
    mass_kg: float = 1000.0,
    exhaust_velocity_ms: float = 3000.0,
    propellant_kg: float | None = None,
) -> MissionBudget:
    """Build a mission's budget from its legs.

    Parameters
    ----------
    legs : sequence of Leg
        The legs in the order flown.
    mass_kg : float
        The vehicle's mass at the start, in kg.
    exhaust_velocity_ms : float
        The engine's exhaust velocity for legs that name none, in m/s.
    propellant_kg : float, optional
        Propellant on board, in kg, to check the legs against.

    Returns
    -------
    MissionBudget
    """
    if not legs:
        raise ValueError("give at least one leg")
    if not (mass_kg > 0.0 and exhaust_velocity_ms > 0.0):
        raise ValueError("mass_kg and exhaust_velocity_ms must be positive")
    if propellant_kg is not None and not 0.0 < propellant_kg < mass_kg:
        raise ValueError("propellant_kg must be positive and less than mass_kg")
    return MissionBudget(tuple(legs), mass_kg, exhaust_velocity_ms, propellant_kg)


def perilune_insertion_leg(
    orbit: str,
    v_infinity_kms: float,
    *,
    exhaust_velocity_ms: float | None = None,
    margin: float = 0.0,
    system: Any = None,
) -> Leg:
    r"""Make an insertion leg: arrival on a hyperbola at the orbit's perilune, one burn.

    A patched-conic estimate. A trans-lunar trajectory arrives at the Moon with
    a speed :math:`v_\infty` relative to it, and passes the orbit's closest
    point to the Moon at :math:`\sqrt{v_\infty^2 + 2 GM / r_p}`. One burn
    there, along the motion, brings it to the orbit's own speed relative to the
    Moon at that point:

    .. math::

        \Delta v = \sqrt{v_\infty^2 + 2 GM_{Moon} / r_p} - v_p .

    It is a direct arrival, not an optimized one, and it ignores the Earth
    while near the Moon. A low-energy arrival along the orbit's stable
    manifold costs far less and takes months; compare the two before choosing.

    Parameters
    ----------
    orbit : str
        A shipped orbit's name.
    v_infinity_kms : float
        Arrival speed relative to the Moon, far from it, in km/s: about 0.8 to
        1.0 for a trans-lunar trajectory of three to five days.
    exhaust_velocity_ms, margin
        As for :class:`Leg`.
    system : System, optional
        The Earth-Moon system; the default is the package's.

    Returns
    -------
    Leg
    """
    import numpy as np

    from orbitect.core import units
    from orbitect.core.bodies import MOON
    from orbitect.core.systems import EARTH_MOON
    from orbitect.models.cr3bp import CR3BP
    from orbitect.orbits.catalog import load_orbit
    from orbitect.propagate import propagate

    if not v_infinity_kms >= 0.0:
        raise ValueError("v_infinity_kms must not be negative")
    em = system or EARTH_MOON
    reference = load_orbit(orbit)
    flight = propagate(
        CR3BP(em.mu),
        reference.x0,
        (0.0, reference.period),
        t_eval=np.linspace(0.0, reference.period, 20001),
        rtol=1e-12,
        atol=1e-13,
    )
    moon = np.array([1.0 - em.mu, 0.0, 0.0])
    gaps = np.linalg.norm(flight.x[:, :3] - moon, axis=1)
    k = int(gaps.argmin())
    spin = np.array([0.0, 0.0, 1.0])
    # Velocity relative to the Moon, in the inertial frame at that instant.
    relative = flight.x[k, 3:] + np.cross(spin, flight.x[k, :3] - moon)
    r_km = float(units.length_to_km(gaps[k], em))
    v_kms = float(units.velocity_to_kms(np.linalg.norm(relative), em))
    arriving = math.sqrt(v_infinity_kms**2 + 2.0 * MOON.mu_km3s2 / r_km)
    return Leg(
        f"Insertion at perilune ({r_km - MOON.radius_km:,.0f} km up)",
        1e3 * (arriving - v_kms),
        exhaust_velocity_ms,
        margin,
        f"patched conic, arriving at {v_infinity_kms:g} km/s",
    )


def disposal_leg(
    orbit: str,
    *,
    burns_ms: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0),
    points: int = 12,
    days: float = 150.0,
    coast_days: float = 3652.5,
    sun_phases_deg: Sequence[float] | None = None,
    candidates: int = 8,
    exhaust_velocity_ms: float | None = None,
    margin: float = 0.0,
    max_seconds: float | None = None,
) -> Leg:
    """Make a disposal leg: the cheapest burn that leaves and stays gone.

    A burn scan from the orbit (one burn along or against the velocity at
    ``points`` places, then a coast of up to ``days``, aiming for 1.5 million
    km from the barycenter without a keepout sphere) gives the exits, cheapest
    first. Each is judged as the disposal planner judges an ending
    (:func:`orbitect.apps.disposal.judge_disposal`): a coast of ``coast_days``
    with the real Sun at each angle, and the Sun-Earth gateway. The leg is the
    cheapest exit that stays away at every angle. If none of the first
    ``candidates`` does, it is the cheapest exit with its check failed, and
    the note says how often it came back.

    Parameters
    ----------
    orbit : str
        A shipped orbit's name.
    burns_ms, points, days
        The scan: burn sizes in m/s, places around the orbit, and the longest
        coast to leave, in days.
    coast_days : float
        Length of each judging coast, in days: the disposal's horizon. Ten
        years by default; the criterion is a project decision still open.
    sun_phases_deg : sequence of float, optional
        Sun angles to judge at; every 45 degrees by default.
    candidates : int
        Most exits to judge, cheapest first.
    exhaust_velocity_ms, margin
        As for :class:`Leg`.
    max_seconds : float, optional
        Time limit for the scan and the judging.

    Returns
    -------
    Leg
        With ``check`` "pass" or "fail" and a ``note`` giving the coasts'
        outcome and the lowest Sun-Earth gateway margin.

    Raises
    ------
    ValueError
        If no burn tried leaves within ``days``.
    """
    import numpy as np

    from orbitect.apps.disposal import judge_disposal
    from orbitect.core import units
    from orbitect.core.progress import Watch
    from orbitect.optimize import scan_burns
    from orbitect.orbits.catalog import load_orbit
    from orbitect.verify.benchmarks import escape_problem

    if candidates < 1:
        raise ValueError("candidates must be at least one")
    watch = Watch(max_seconds)
    problem = escape_problem(orbit=orbit, keepout_km=None, single_thruster=True, max_days=days)
    to_nd = float(units.velocity_to_nd(1e-3))
    period = float(load_orbit(orbit).period)
    scan = scan_burns(
        problem,
        [size * to_nd for size in burns_ms],
        np.linspace(0.0, period, points, endpoint=False),
        max_flight_time=float(units.days_to_nd(days)),
        max_seconds=watch.remaining,
    )
    arrivals = scan.arrivals()
    if not arrivals:
        raise ValueError(f"no burn tried leaves {orbit} within {days:g} days")
    first: Leg | None = None
    for candidate in arrivals[:candidates]:
        if watch.expired:
            break
        flown = scan.guess(candidate)
        verdict = judge_disposal(
            float(flown.t[-1]),
            np.asarray(flown.x)[-1, :6],
            sun_phases_deg=sun_phases_deg,
            days=coast_days,
            max_seconds=watch.remaining,
        )
        summary = verdict.summary()
        out_days = float(units.time_to_days(candidate.flight_time))
        facts = (
            f"came back in {summary['came_back']} of {summary['sun_angles']} "
            f"{coast_days / 365.25:g}-year coasts; lowest Sun-Earth gateway margin "
            f"{summary['lowest_gateway_margin']:.2g}"
        )
        leg = Leg(
            "Disposal",
            candidate.delta_v / to_nd,
            exhaust_velocity_ms,
            margin,
            f"burn scan judged by the disposal planner, out in {out_days:.0f} days",
            check=summary["check"],
            note=facts,
        )
        if first is None:
            first = leg
        if verdict.passed:
            if leg is not first:
                leg = dataclasses.replace(
                    leg,
                    note=f"{facts}. The cheapest exit, {first.delta_v_ms:g} m/s, "
                    f"fails: it {first.note}",
                )
            return leg
    assert first is not None
    return dataclasses.replace(
        first,
        note=f"No exit tried stays gone at every Sun angle. The cheapest {first.note}",
    )


def nrho_mission(
    *,
    orbit: str = "nrho_9_2_l2_southern",
    v_infinity_kms: float = 0.9,
    years: float = 1.0,
    station_keeping: Any = None,
    percentile: str = "p95",
    mass_kg: float = 1000.0,
    exhaust_velocity_ms: float = 3000.0,
    propellant_kg: float | None = None,
    margin: float = 0.0,
    coast_days: float = 3652.5,
) -> MissionBudget:
    """Build a mission on a near-rectilinear halo orbit: arrive, stay, leave.

    Three legs: a direct insertion at perilune from a trans-lunar trajectory
    (:func:`perilune_insertion_leg`), station-keeping for ``years`` from the
    x-axis crossing Monte Carlo (:func:`station_keeping_leg`), and disposal
    by the cheapest burn that leaves the system and stays gone, as the disposal
    planner judges it (:func:`disposal_leg`).
    It is the scenario a published transfer and maintenance cost is checked
    against.

    Parameters
    ----------
    orbit : str
        A shipped near-rectilinear halo orbit.
    v_infinity_kms : float
        Arrival speed relative to the Moon, in km/s.
    years : float
        Years on station.
    station_keeping : StationKeeping, optional
        A Monte Carlo already run on ``orbit``. Without one, 20 trials of 12
        revolutions are run with the default errors, which takes minutes.
    percentile : str
        ``"mean"`` or ``"p95"``, for station-keeping.
    mass_kg, exhaust_velocity_ms, propellant_kg
        As for :func:`mission_budget`.
    margin : float
        A margin on every leg's delta-v.
    coast_days : float
        The disposal's horizon: the length of each judging coast, in days.

    Returns
    -------
    MissionBudget
    """
    if station_keeping is None:
        from orbitect.apps.stationkeeping import station_keeping as run

        station_keeping = run(orbit, mass_kg=mass_kg, exhaust_velocity_ms=exhaust_velocity_ms)
    legs = [
        perilune_insertion_leg(orbit, v_infinity_kms, margin=margin),
        station_keeping_leg(station_keeping, years, percentile=percentile, margin=margin),
        disposal_leg(orbit, coast_days=coast_days, margin=margin),
    ]
    return mission_budget(
        legs, mass_kg=mass_kg, exhaust_velocity_ms=exhaust_velocity_ms, propellant_kg=propellant_kg
    )
