r"""Closed-form transfers between circular orbits: Hohmann, bi-elliptic and Edelbaum.

Three textbook answers to one question, how to go from a circular orbit of
radius :math:`r_1` to one of radius :math:`r_2` about a body of gravitational
parameter :math:`\mu`. Circular speed at radius :math:`r` is :math:`v_c =
\sqrt{\mu / r}`, and on an ellipse of semi-major axis :math:`a` the speed at
radius :math:`r` is :math:`v = \sqrt{\mu (2 / r - 1 / a)}` (vis-viva).

**Hohmann.** Two burns that act in an instant, joined by half an ellipse that
touches both orbits, :math:`a = (r_1 + r_2) / 2`:

.. math::

    \Delta v_1 = \sqrt{\mu \Big(\frac{2}{r_1} - \frac{1}{a}\Big)} - \sqrt{\frac{\mu}{r_1}},
    \qquad
    \Delta v_2 = \sqrt{\frac{\mu}{r_2}} - \sqrt{\mu \Big(\frac{2}{r_2} - \frac{1}{a}\Big)},
    \qquad T = \pi \sqrt{a^3 / \mu} .

Among two-burn transfers between coplanar circles it spends the least.

**Bi-elliptic.** Three burns and two half ellipses, by way of a far point at
radius :math:`r_b` beyond both orbits. It takes much longer, and it spends less
than Hohmann only when the orbits are far apart: for :math:`r_2 / r_1 > 15.58`
with any :math:`r_b > r_2`, and for :math:`r_2 / r_1 > 11.94` with :math:`r_b`
large enough. Low Earth orbit to geostationary is a ratio near 6.3, so there it
costs more. It also makes a change of orbital plane cheap, because at the far
point the vehicle is slow.

**Edelbaum.** A thrust so small that the orbit stays nearly circular while it
slowly widens over many revolutions. With a constant acceleration :math:`f`,
thrust along the velocity, and the plane turned by yawing the thrust out of
plane with a sign that follows the orbit,

.. math::

    \Delta v = \sqrt{v_1^2 - 2 v_1 v_2 \cos\!\Big(\frac{\pi}{2} \Delta i\Big) + v_2^2},
    \qquad T = \Delta v / f ,

with :math:`v_1`, :math:`v_2` the circular speeds. With no plane change it is
:math:`|v_1 - v_2|`: a spiral spends the whole difference in circular speed,
more than Hohmann's two burns, because it thrusts all the way around instead
of only where thrust pays most. That difference is gravity loss. The formula
holds for a plane change of up to 114.6 degrees.

A change of plane :math:`\Delta i` at a burn where the speeds before and after
are :math:`v_a` and :math:`v_b` costs :math:`\sqrt{v_a^2 + v_b^2 - 2 v_a v_b
\cos \Delta i}`. A transfer with a plane change shares the turn among its
burns so that the total is least, which is found numerically here.

Pitfalls. These are two-body answers for circular orbits: no oblateness, no
drag, no finite burn time. Edelbaum assumes the thrust acceleration is small
beside gravity; as it grows, the true minimum-time transfer leaves the spiral
and its delta-v falls below the formula. Units need only be consistent.

References: Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed.
(2013), sections 6.3 and 6.6; Edelbaum, "Propulsion requirements for
controllable satellites", *ARS Journal* 31 (1961).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

__all__ = ["CircularTransfer", "bi_elliptic", "edelbaum", "edelbaum_profile", "hohmann"]


@dataclass(frozen=True)
class CircularTransfer:
    """A transfer between two circular orbits, in the units it was asked in.

    Attributes
    ----------
    kind : str
        ``"Hohmann"``, ``"Bi-elliptic"`` or ``"Edelbaum"``.
    delta_v : float
        Total velocity change.
    duration : float
        Flight time from the first burn to the last, or the length of the spiral.
    burns : tuple of float
        Size of each burn, in order. Empty for a spiral.
    plane_changes : tuple of float
        The part of the plane change made at each burn, rad. Empty for a spiral.
    radii : tuple of float
        Radius at each burn; for a spiral, the first and the last radius.
    """

    kind: str
    delta_v: float
    duration: float
    burns: tuple[float, ...]
    plane_changes: tuple[float, ...]
    radii: tuple[float, ...]

    def summary(self, velocity_ms: float = 1.0, time_days: float = 1.0) -> dict[str, Any]:
        """Return the transfer as plain data in m/s and days.

        Parameters
        ----------
        velocity_ms : float
            What one unit of the transfer's velocity is in m/s.
        time_days : float
            What one unit of its time is in days.

        Returns
        -------
        dict
            ``kind``, ``delta_v_ms``, ``flight_days``, ``burns_ms`` and
            ``plane_changes_deg``.
        """
        return {
            "kind": self.kind,
            "delta_v_ms": self.delta_v * velocity_ms,
            "flight_days": self.duration * time_days,
            "burns_ms": [burn * velocity_ms for burn in self.burns],
            "plane_changes_deg": [math.degrees(turn) for turn in self.plane_changes],
        }


def _check(mu: float, *radii: float) -> None:
    if not (math.isfinite(mu) and mu > 0.0):
        raise ValueError(f"mu must be finite and positive, got {mu!r}")
    for radius in radii:
        if not (math.isfinite(radius) and radius > 0.0):
            raise ValueError(f"every radius must be finite and positive, got {radius!r}")


def _turning_burn(before: float, after: float, turn: float) -> float:
    """Size of a burn that changes the speed and turns the plane together."""
    return math.sqrt(max(before**2 + after**2 - 2.0 * before * after * math.cos(turn), 0.0))


def _share(speeds: list[tuple[float, float]], turn: float) -> tuple[float, ...]:
    """Share a plane change among burns so that their total is least.

    ``speeds`` holds the speed before and after each burn. The total is smooth
    and convex in the shares over the range that matters, so a local search
    from an even split finds it.
    """
    count = len(speeds)
    if turn == 0.0 or count == 1:
        return (turn,) + (0.0,) * (count - 1) if turn == 0.0 else (turn,)

    def total(parts: NDArray[np.float64]) -> float:
        shares = [*parts, turn - float(np.sum(parts))]
        return sum(_turning_burn(a, b, s) for (a, b), s in zip(speeds, shares, strict=True))

    best = minimize(
        total,
        np.full(count - 1, turn / count),
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 4000},
    )
    shares = [float(v) for v in best.x]
    return (*shares, turn - sum(shares))


def hohmann(r1: float, r2: float, mu: float, plane_change: float = 0.0) -> CircularTransfer:
    """Two-burn transfer between circular orbits along half an ellipse.

    Parameters
    ----------
    r1, r2 : float
        Radii of the first and the second orbit.
    mu : float
        Gravitational parameter, in units consistent with the radii.
    plane_change : float
        Angle between the two orbits' planes, rad. It is shared between the two
        burns so that the total is least; most of it goes to the burn farther
        out, where the vehicle is slower.

    Returns
    -------
    CircularTransfer
    """
    _check(mu, r1, r2)
    a = 0.5 * (r1 + r2)
    first = (math.sqrt(mu / r1), math.sqrt(mu * (2.0 / r1 - 1.0 / a)))
    second = (math.sqrt(mu * (2.0 / r2 - 1.0 / a)), math.sqrt(mu / r2))
    shares = _share([first, second], abs(plane_change))
    burns = (_turning_burn(*first, shares[0]), _turning_burn(*second, shares[1]))
    return CircularTransfer(
        "Hohmann", sum(burns), math.pi * math.sqrt(a**3 / mu), burns, shares, (r1, r2)
    )


def bi_elliptic(
    r1: float, r2: float, rb: float, mu: float, plane_change: float = 0.0
) -> CircularTransfer:
    """Three-burn transfer between circular orbits by way of a far point.

    Parameters
    ----------
    r1, r2 : float
        Radii of the first and the second orbit.
    rb : float
        Radius of the far point, at least as large as both orbits.
    mu : float
        Gravitational parameter, in units consistent with the radii.
    plane_change : float
        Angle between the two orbits' planes, rad, shared among the three burns
        so that the total is least; nearly all of it goes to the far point.

    Returns
    -------
    CircularTransfer
    """
    _check(mu, r1, r2, rb)
    if rb < max(r1, r2):
        raise ValueError(f"rb must be at least as large as both orbits, got {rb!r}")
    a1, a2 = 0.5 * (r1 + rb), 0.5 * (r2 + rb)
    speeds = [
        (math.sqrt(mu / r1), math.sqrt(mu * (2.0 / r1 - 1.0 / a1))),
        (math.sqrt(mu * (2.0 / rb - 1.0 / a1)), math.sqrt(mu * (2.0 / rb - 1.0 / a2))),
        (math.sqrt(mu * (2.0 / r2 - 1.0 / a2)), math.sqrt(mu / r2)),
    ]
    shares = _share(speeds, abs(plane_change))
    burns = tuple(_turning_burn(a, b, s) for (a, b), s in zip(speeds, shares, strict=True))
    duration = math.pi * (math.sqrt(a1**3 / mu) + math.sqrt(a2**3 / mu))
    return CircularTransfer("Bi-elliptic", sum(burns), duration, burns, shares, (r1, rb, r2))


def edelbaum(
    r1: float, r2: float, mu: float, acceleration: float, plane_change: float = 0.0
) -> CircularTransfer:
    """Many-revolution spiral between circular orbits under a small constant acceleration.

    Parameters
    ----------
    r1, r2 : float
        Radii of the first and the second orbit.
    mu : float
        Gravitational parameter, in units consistent with the radii.
    acceleration : float
        Thrust acceleration, held constant; small beside gravity at both orbits.
    plane_change : float
        Angle between the two orbits' planes, rad; at most 2 rad (114.6 degrees).

    Returns
    -------
    CircularTransfer
        Its ``duration`` is the delta-v over the acceleration.
    """
    _check(mu, r1, r2)
    if not (math.isfinite(acceleration) and acceleration > 0.0):
        raise ValueError(f"acceleration must be finite and positive, got {acceleration!r}")
    turn = abs(plane_change)
    if turn > 2.0:
        raise ValueError("Edelbaum's formula holds for a plane change of at most 2 rad")
    v1, v2 = math.sqrt(mu / r1), math.sqrt(mu / r2)
    delta_v = math.sqrt(v1**2 - 2.0 * v1 * v2 * math.cos(0.5 * math.pi * turn) + v2**2)
    return CircularTransfer("Edelbaum", delta_v, delta_v / acceleration, (), (), (r1, r2))


def edelbaum_profile(
    r1: float,
    r2: float,
    mu: float,
    acceleration: float,
    plane_change: float = 0.0,
    points: int = 101,
) -> dict[str, NDArray[np.float64]]:
    r"""Radius, plane change and thrust yaw along Edelbaum's spiral, for a starting guess.

    With :math:`\beta_0` the yaw at the start, :math:`\tan \beta_0 = \sin(\pi
    \Delta i / 2) / (v_1 / v_2 - \cos(\pi \Delta i / 2))`, the circular speed
    and the yaw at time :math:`t` are

    .. math::

        v(t) = \sqrt{v_1^2 - 2 v_1 f t \cos\beta_0 + f^2 t^2}, \qquad
        \tan\beta(t) = \frac{v_1 \sin\beta_0}{v_1 \cos\beta_0 - f t} .

    Parameters
    ----------
    r1, r2, mu, acceleration, plane_change
        As for :func:`edelbaum`.
    points : int
        Number of evenly spaced times.

    Returns
    -------
    dict of numpy.ndarray
        ``t``, ``radius``, ``plane_change`` (rad turned so far) and ``yaw`` (rad;
        the size of the angle between the thrust and the orbit plane), each of
        shape (points,).
    """
    spiral = edelbaum(r1, r2, mu, acceleration, plane_change)
    turn = abs(plane_change)
    v1, v2 = math.sqrt(mu / r1), math.sqrt(mu / r2)
    half = 0.5 * math.pi * turn
    yaw0 = math.atan2(math.sin(half), v1 / v2 - math.cos(half))
    t = np.linspace(0.0, spiral.duration, points)
    push = acceleration * t
    speed = np.sqrt(v1**2 - 2.0 * v1 * push * math.cos(yaw0) + push**2)
    yaw = np.arctan2(v1 * math.sin(yaw0), v1 * math.cos(yaw0) - push)
    turned = (2.0 / math.pi) * (
        np.arctan2(push - v1 * math.cos(yaw0), v1 * math.sin(yaw0)) + 0.5 * math.pi - yaw0
    )
    if turn == 0.0:
        yaw, turned = np.zeros(points), np.zeros(points)
        # Thrust is along the velocity going out and against it coming in.
        speed = v1 + (v2 - v1) * t / spiral.duration
    return {"t": t, "radius": mu / speed**2, "plane_change": turned, "yaw": yaw}
