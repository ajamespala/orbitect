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

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["Leg", "MissionBudget", "mission_budget", "station_keeping_leg"]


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
    """

    name: str
    delta_v_ms: float
    exhaust_velocity_ms: float | None = None
    margin: float = 0.0
    source: str = "given"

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
            ``propellant_kg`` and ``mass_after_kg``.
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
            (None if not given), ``propellant_left_kg`` and ``check`` ("pass"
            if the propellant on board covers the legs, or none was given).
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
            "check": "pass" if left is None or left >= 0.0 else "fail",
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
