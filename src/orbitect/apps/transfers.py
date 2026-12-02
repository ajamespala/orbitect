"""Free transfers between the orbits on either side of the Moon, and the section that finds them.

An unstable orbit around L1 has trajectories that leave it with no thrust, and
one around L2 at the same Jacobi constant has trajectories that arrive at it.
Where the two tubes cross, a spacecraft can coast from one orbit to the other
for nothing. To find the crossing, both tubes are cut by the plane through the
Moon perpendicular to the Earth-Moon line, a Poincaré section. On that plane each
tube is a closed curve, and each point where the curves meet is a free transfer
(:func:`orbitect.orbits.connections.find_connections`).

:func:`find_free_transfers` takes an orbit of one of the six families that come
in L1 and L2 pairs (the Lyapunov orbits and the northern and southern halos),
computes the orbit of the partner family with the same Jacobi constant from the
model, cuts both tubes and refines every crossing into a transfer, which it then
flies in one piece as its own check.

A transfer from the L1 side leaves forward through the plane below the Moon
(``y < 0``), stepping off its orbit toward the Moon; one from the L2 side is its
mirror image in time, through the plane above the Moon. States are
nondimensional and in the rotating frame; results are in km, m/s and days.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orbitect.apps.missions import (
    CLOSURE_LIMIT_KM,
    MissionError,
    Progress,
    _Watch,
    family_infos,
)
from orbitect.core import units
from orbitect.core.bodies import MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import PeriodicOrbit
from orbitect.orbits.connections import Connection, find_connections
from orbitect.orbits.hill import gateways
from orbitect.orbits.manifolds import SphereRegion, manifold
from orbitect.orbits.poincare import Cut, Section, cut_manifold
from orbitect.propagate.propagator import propagate

__all__ = [
    "PARTNERS",
    "TRANSFER_DAYS_RANGE",
    "FreeTransfers",
    "Transfer",
    "check_transfer_request",
    "find_free_transfers",
]

PARTNERS: dict[str, str] = {
    "lyapunov-l1": "lyapunov-l2",
    "lyapunov-l2": "lyapunov-l1",
    "halo-l1-n": "halo-l2-n",
    "halo-l2-n": "halo-l1-n",
    "halo-l1-s": "halo-l2-s",
    "halo-l2-s": "halo-l1-s",
}
"""Each family that comes in an L1 and L2 pair, with its partner."""

TRANSFER_DAYS_RANGE = (5.0, 60.0)
SAMPLES_RANGE = (12, 120)
OFFSET_KM = 20.0
POINTS_PER_PATH = 400
FREE_MS = 1e-5
"""Largest burn at the section, in m/s, for a transfer to count as free."""


def _model() -> CR3BP:
    return CR3BP(EARTH_MOON.mu)


@dataclass(frozen=True)
class Transfer:
    """One transfer, flown as its own check.

    Attributes
    ----------
    connection : Connection
        The engine's account: where it leaves and arrives, its flight time, and
        the gap and burn left at the section.
    t, x : numpy.ndarray
        The transfer flown in one piece from its start, with no burn:
        nondimensional times from 0, and states, rotating frame, shape (n, 6).
        Points are picked from the integrator's steps, evenly in distance.
    miss_km : float
        How far the one-piece flight ends from where the arrival leg says it
        should, in km: the check that the transfer really is one trajectory.
    moon_closest_km : float
        Closest pass of the Moon's center, in km.
    """

    connection: Connection
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    miss_km: float
    moon_closest_km: float

    @property
    def free(self) -> bool:
        """True if the two legs meet at the section with no burn and no gap."""
        return self.connection.is_free(tolerance_ms=FREE_MS)


@dataclass(frozen=True)
class FreeTransfers:
    """The transfers from one orbit to its partner across the Moon, and their section.

    Attributes
    ----------
    departure, arrival : PeriodicOrbit
        The orbit left and the orbit reached, at one Jacobi constant.
    departure_family, arrival_family : str
        Their families' ids.
    section : Section
        The plane through the Moon, and the half of it the tubes are cut on.
    leaving, arriving : Cut
        Where the departure orbit's leaving tube and the arrival orbit's
        arriving tube cross the section.
    transfers : tuple of Transfer
        Every crossing of the two cuts the engine refined, free ones first.
    days : float
        Longest flight of either leg to the section, in days.
    """

    departure: PeriodicOrbit
    arrival: PeriodicOrbit
    departure_family: str
    arrival_family: str
    section: Section
    leaving: Cut
    arriving: Cut
    transfers: tuple[Transfer, ...]
    days: float

    @property
    def below(self) -> bool:
        """True if the tubes are cut on the half of the plane below the Moon (``y < 0``)."""
        return bool(self.section.keep is not None and self.section.keep(np.array([0, -1.0])))


def _pick_along(x: NDArray[np.float64], points: int) -> list[int]:
    """Return the indices of about ``points`` steps, evenly spaced in distance along a path."""
    if len(x) <= points:
        return list(range(len(x)))
    covered = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1))])
    picked = np.searchsorted(covered, np.linspace(0.0, covered[-1], points))
    return sorted({0, *np.clip(picked, 0, len(x) - 1).tolist(), len(x) - 1})


def _check(state: NDArray[np.float64], period_days: float, days: float, samples: int) -> None:
    if state.shape != (6,) or not np.all(np.isfinite(state)):
        raise MissionError("invalid_value", "An orbit's state is six finite numbers.")
    if not (np.isfinite(period_days) and period_days > 0.0):
        raise MissionError("invalid_value", "An orbit's period must be a positive number.")
    low, high = TRANSFER_DAYS_RANGE
    if not (np.isfinite(days) and low <= days <= high):
        raise MissionError("invalid_value", f"Each leg is flown for {low:g} to {high:g} days.")
    low_n, high_n = SAMPLES_RANGE
    if not low_n <= samples <= high_n:
        raise MissionError(
            "invalid_value", f"Each tube is cut from {low_n} to {high_n} points of its orbit."
        )


def check_transfer_request(
    state: NDArray[np.float64], period_days: float, family: str, days: float, samples: int
) -> None:
    """Refuse a request for free transfers that cannot be posed, in plain words.

    Raises
    ------
    MissionError
        With code ``no_partner`` for a family that has no partner across the
        Moon, or ``invalid_value``.
    """
    if family not in PARTNERS:
        raise MissionError(
            "no_partner",
            "Free transfers are offered between orbits around L1 and L2 of one kind: "
            "the Lyapunov orbits, or the northern or the southern halos.",
        )
    _check(np.asarray(state, dtype=np.float64), period_days, days, samples)


def find_free_transfers(
    state: NDArray[np.float64],
    period_days: float,
    family: str,
    *,
    days: float = 30.0,
    samples: int = 60,
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> FreeTransfers:
    """Find the free transfers from an orbit to its partner on the other side of the Moon.

    Parameters
    ----------
    state : array_like
        A state on the departure orbit, nondimensional, rotating frame, shape (6,).
    period_days : float
        Its period, in days.
    family : str
        Its family: one of :data:`PARTNERS`.
    days : float
        Longest flight of either leg to the section, in days.
    samples : int
        Points round each orbit its tube is cut from.
    progress : callable, optional
        Called with a :class:`~orbitect.apps.missions.Progress` as the work goes.
    time_limit_s : float, optional
        Longest the search may take, in seconds.

    Raises
    ------
    MissionError
        If the request cannot be posed, the way past L2 is shut at this
        energy, the partner family does not reach it, or the time runs out.
    """
    x0 = np.asarray(state, dtype=np.float64)
    check_transfer_request(x0, period_days, family, days, samples)
    watch = _Watch(progress, time_limit_s)
    model = _model()
    system = EARTH_MOON
    infos = family_infos()
    partner = PARTNERS[family]
    jacobi = float(model.jacobi_constant(x0))
    if jacobi >= gateways(model)["L2"]:
        raise MissionError(
            "closed",
            "At this orbit's energy the way past L2 is shut, so nothing can coast between "
            "the two sides of the Moon. Choose an orbit with a lower Jacobi constant.",
        )
    period = float(units.days_to_nd(period_days, system))
    end = propagate(model, x0, (0.0, period)).x[-1]
    if float(units.length_to_km(np.linalg.norm(end[:3] - x0[:3]), system)) > CLOSURE_LIMIT_KM:
        raise MissionError(
            "not_periodic", "This state does not come back to itself after one period."
        )
    departure = PeriodicOrbit(
        name=f"{family} orbit",
        family=infos[family].family,
        system=system,
        x0=x0,
        period=period,
        jacobi=jacobi,
        stability=0.0,
    )

    info = infos[partner]
    watch.tell("measure", f"Finding the {info.label} at this energy", 0.0)
    followed = compute_family(
        info.family,
        libration_point=info.libration_point,
        branch=info.branch,
        stability=False,
        stop=lambda x, _: bool(model.jacobi_constant(x) < jacobi - 0.01),
        max_seconds=watch.remaining,
    )
    found = followed.at(jacobi=jacobi)
    if not found:
        raise MissionError(
            "no_partner_orbit",
            f"The {info.label} do not reach this orbit's energy, so there is no orbit to "
            "transfer to.",
        )
    arrival = found[0]

    from_l1 = infos[family].libration_point == 1
    duration = float(units.days_to_nd(days, system))
    sign = -1.0 if from_l1 else 1.0
    section = Section(
        "x",
        system.x_secondary,
        direction=1 if from_l1 else -1,
        keep=lambda s: bool(sign * s[1] > 0.0),
        name="the plane through the Moon",
    )
    out_side, in_side = (1, -1) if from_l1 else (-1, 1)
    moon = np.array([system.x_secondary, 0.0, 0.0])
    surface = SphereRegion("Moon surface", moon, float(units.length_to_nd(MOON.radius_km, system)))

    cuts = []
    for n, (kind, orbit, side) in enumerate(
        (("unstable", departure, out_side), ("stable", arrival, in_side))
    ):
        word = "leaving the first orbit" if kind == "unstable" else "arriving at the second"
        watch.tell("measure", f"Cutting the tube {word}", 0.1 + 0.3 * n)
        tube = manifold(
            model,
            orbit.x0,
            orbit.period,
            kind=kind,  # type: ignore[arg-type]
            duration=duration,
            starts=samples,
            sides=(side,),
            offset_km=OFFSET_KM,
            max_seconds=watch.remaining,
        )
        cuts.append(cut_manifold(model, tube, section, duration, stay_in=[surface]))

    watch.tell("measure", "Refining where the two tubes cross", 0.7)
    connections = find_connections(
        model,
        departure,
        arrival,
        section,
        duration=duration,
        departure_side=out_side,
        arrival_side=in_side,
        samples=samples,
        offset_km=OFFSET_KM,
        candidates=4,
        stay_in=[surface],
    )
    watch.tell("measure", "Flying each transfer in one piece", 0.95)
    transfers = []
    for connection in connections:
        flown = connection.fly(model)
        keep = _pick_along(flown.x, POINTS_PER_PATH)
        miss = np.linalg.norm(flown.x[-1, :3] - connection.end[:3])
        nearest = np.linalg.norm(flown.x[:, :3] - moon, axis=1).min()
        transfers.append(
            Transfer(
                connection=connection,
                t=flown.t[keep],
                x=flown.x[keep],
                miss_km=float(units.length_to_km(miss, system)),
                moon_closest_km=float(units.length_to_km(nearest, system)),
            )
        )
    return FreeTransfers(
        departure=departure,
        arrival=arrival,
        departure_family=family,
        arrival_family=partner,
        section=section,
        leaving=cuts[0],
        arriving=cuts[1],
        transfers=tuple(transfers),
        days=days,
    )
