r"""Porkchop plots: what a two-burn transfer costs for every departure and arrival time.

Two vehicles, or a vehicle and a target, are on known orbits about the same
body. Leave the first orbit at time :math:`t_d` and arrive on the second at
:math:`t_a`: the two positions and the time between them fix the connecting
orbit (Lambert's problem), and with it the two burns,

.. math::

    \Delta v_1 = |v_L(t_d) - v_1(t_d)|, \qquad \Delta v_2 = |v_2(t_a) - v_L(t_a)| .

Doing this for a grid of departure times and flight times gives a map of
delta-v whose contours have the shape that names the plot. Its valleys are the
launch windows; its ridges are where the transfer would turn through close to
180 degrees and has to leave the plane of the two orbits.

What it is good for: seeing at a glance when to leave, how long to take, and
what a day's slip costs, and seeding an optimizer with a transfer in the right
valley. What it leaves out: it is two-body motion with burns that act in an
instant, one revolution at most, with no third body.

Pitfalls. The valley floor is flat along some directions and steep along
others, so a coarse grid can miss the minimum by a wide margin; refine around
the best cell. Transfers of more than one revolution are not searched, and for
orbits that are close together they can be cheaper.

Reference: Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.
(2013), section 7.6; Battin, *An Introduction to the Mathematics and Methods of
Astrodynamics* (1999), chapter 7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.orbits.kepler import KeplerError, kepler_propagate, lambert

__all__ = ["Porkchop", "porkchop"]


@dataclass(frozen=True)
class Porkchop:
    """Delta-v of a two-burn transfer over a grid of departure and flight times.

    All values are in the units the orbits were given in.

    Attributes
    ----------
    departures : numpy.ndarray
        Departure times, shape (d,).
    flight_times : numpy.ndarray
        Times of flight, shape (f,).
    departure_delta_v, arrival_delta_v : numpy.ndarray
        Size of the first and the second burn, shape (d, f); NaN where no
        transfer was found or the grid was not reached.
    prograde : numpy.ndarray of bool
        Whether the cheaper transfer in each cell goes the way of the first orbit.
    complete : bool
        False if a time limit ended the grid early.
    """

    departures: NDArray[np.float64]
    flight_times: NDArray[np.float64]
    departure_delta_v: NDArray[np.float64]
    arrival_delta_v: NDArray[np.float64]
    prograde: NDArray[np.bool_]
    complete: bool

    @property
    def delta_v(self) -> NDArray[np.float64]:
        """Total delta-v of each cell, shape (d, f)."""
        return np.asarray(self.departure_delta_v + self.arrival_delta_v)

    def best(self) -> dict[str, float]:
        """Return the cheapest cell: its times, its two burns and their total."""
        total = self.delta_v
        if not np.any(np.isfinite(total)):
            raise ValueError("no cell of the grid holds a transfer")
        i, j = np.unravel_index(int(np.nanargmin(total)), total.shape)
        return {
            "departure": float(self.departures[i]),
            "flight_time": float(self.flight_times[j]),
            "departure_delta_v": float(self.departure_delta_v[i, j]),
            "arrival_delta_v": float(self.arrival_delta_v[i, j]),
            "delta_v": float(total[i, j]),
        }

    def rows(self, velocity_ms: float = 1.0, time_days: float = 1.0) -> list[dict[str, Any]]:
        """One plain dictionary per cell that holds a transfer, in m/s and days.

        Parameters
        ----------
        velocity_ms, time_days : float
            What one unit of the orbits' velocity is in m/s, and of time in days.

        Returns
        -------
        list of dict
            ``departure_days``, ``flight_days``, ``arrival_days``,
            ``departure_delta_v_ms``, ``arrival_delta_v_ms``, ``delta_v_ms``
            and ``prograde``.
        """
        rows = []
        total = self.delta_v
        for i, departure in enumerate(self.departures):
            for j, flight in enumerate(self.flight_times):
                if not np.isfinite(total[i, j]):
                    continue
                rows.append(
                    {
                        "departure_days": float(departure) * time_days,
                        "flight_days": float(flight) * time_days,
                        "arrival_days": float(departure + flight) * time_days,
                        "departure_delta_v_ms": float(self.departure_delta_v[i, j]) * velocity_ms,
                        "arrival_delta_v_ms": float(self.arrival_delta_v[i, j]) * velocity_ms,
                        "delta_v_ms": float(total[i, j]) * velocity_ms,
                        "prograde": bool(self.prograde[i, j]),
                    }
                )
        return rows

    def summary(self, velocity_ms: float = 1.0, time_days: float = 1.0) -> dict[str, Any]:
        """Return the grid's size and its cheapest transfer, in m/s and days.

        Returns
        -------
        dict
            ``complete``, ``cells``, ``transfers`` (cells that hold one) and,
            when there is one, ``best_delta_v_ms``, ``best_departure_days``,
            ``best_flight_days``, ``best_departure_delta_v_ms`` and
            ``best_arrival_delta_v_ms``.
        """
        total = self.delta_v
        summary: dict[str, Any] = {
            "complete": bool(self.complete),
            "cells": int(total.size),
            "transfers": int(np.isfinite(total).sum()),
        }
        if summary["transfers"]:
            best = self.best()
            summary |= {
                "best_delta_v_ms": best["delta_v"] * velocity_ms,
                "best_departure_days": best["departure"] * time_days,
                "best_flight_days": best["flight_time"] * time_days,
                "best_departure_delta_v_ms": best["departure_delta_v"] * velocity_ms,
                "best_arrival_delta_v_ms": best["arrival_delta_v"] * velocity_ms,
            }
        return summary


def porkchop(
    start: tuple[ArrayLike, ArrayLike],
    target: tuple[ArrayLike, ArrayLike],
    mu: float,
    departures: ArrayLike,
    flight_times: ArrayLike,
    *,
    directions: str = "both",
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Porkchop:
    """Map the delta-v of two-burn transfers between two orbits about one body.

    Parameters
    ----------
    start, target : tuple of array_like
        Position and velocity, each of shape (3,), of the departing vehicle and
        of the target at time zero, in one inertial frame. Each orbit is
        carried to the times asked by Kepler propagation.
    mu : float
        Gravitational parameter, in units consistent with the states.
    departures : array_like
        Departure times, measured from time zero.
    flight_times : array_like
        Times of flight, positive.
    directions : {"both", "prograde", "retrograde"}
        Which way round the transfer may go, seen from the +z axis. With
        ``"both"`` each cell keeps the cheaper.
    max_seconds : float, optional
        Wall-clock limit; the clock is checked after each departure time.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each
        departure time.

    Returns
    -------
    Porkchop
    """
    if directions not in ("both", "prograde", "retrograde"):
        raise ValueError(
            f"directions must be 'both', 'prograde' or 'retrograde', got {directions!r}"
        )
    leave = np.atleast_1d(np.asarray(departures, dtype=np.float64))
    flights = np.atleast_1d(np.asarray(flight_times, dtype=np.float64))
    if np.any(flights <= 0.0):
        raise ValueError("every flight time must be positive")
    r1, v1 = (np.asarray(part, dtype=np.float64) for part in start)
    r2, v2 = (np.asarray(part, dtype=np.float64) for part in target)
    ways = {"both": (True, False), "prograde": (True,), "retrograde": (False,)}[directions]
    shape = (leave.size, flights.size)
    first, second = np.full(shape, np.nan), np.full(shape, np.nan)
    forward = np.ones(shape, dtype=np.bool_)
    watch = Watch(max_seconds, progress)
    complete = True
    for i, departure in enumerate(leave):
        if watch.expired:
            complete = False
            break
        ra, va = kepler_propagate(r1, v1, float(departure), mu)
        for j, flight in enumerate(flights):
            rb, vb = kepler_propagate(r2, v2, float(departure + flight), mu)
            for way in ways:
                try:
                    out, into = lambert(ra, rb, float(flight), mu, prograde=way)
                except (KeplerError, ValueError):
                    continue
                burns = float(np.linalg.norm(out - va)), float(np.linalg.norm(vb - into))
                if not np.isfinite(sum(burns)):
                    continue
                if np.isnan(first[i, j]) or sum(burns) < first[i, j] + second[i, j]:
                    first[i, j], second[i, j] = burns
                    forward[i, j] = way
        watch.tell(i + 1, leave.size, f"departure {i + 1} of {leave.size}")
    return Porkchop(leave, flights, first, second, forward, complete)
