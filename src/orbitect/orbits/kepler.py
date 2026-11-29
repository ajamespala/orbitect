r"""Analytic two-body propagation and Lambert's problem with universal variables.

Both use the universal anomaly and the Stumpff functions :math:`C(z)` and
:math:`S(z)`, so one formula covers elliptic, parabolic and hyperbolic motion. Any
consistent units work.

Reference: Curtis, *Orbital Mechanics for Engineering Students*, algorithms 3.3,
3.4 and 5.2; Bate, Mueller and White, chapters 4 and 5.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

__all__ = ["KeplerError", "kepler_propagate", "lambert", "stumpff_c", "stumpff_s"]


class KeplerError(RuntimeError):
    """A universal-variable iteration failed or the problem has no unique answer."""


def stumpff_c(z: float) -> float:
    """Stumpff function ``C(z) = (1 - cos(sqrt(z))) / z``, continued through ``z <= 0``."""
    if z > 1e-6:
        return (1.0 - math.cos(math.sqrt(z))) / z
    if z < -1e-6:
        return (math.cosh(math.sqrt(-z)) - 1.0) / -z
    return 1.0 / 2.0 - z / 24.0 + z * z / 720.0


def stumpff_s(z: float) -> float:
    """Stumpff function ``S(z) = (sqrt(z) - sin(sqrt(z))) / sqrt(z)^3``, continued likewise."""
    if z > 1e-6:
        s = math.sqrt(z)
        return (s - math.sin(s)) / s**3
    if z < -1e-6:
        s = math.sqrt(-z)
        return (math.sinh(s) - s) / s**3
    return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0


def kepler_propagate(
    r0: ArrayLike, v0: ArrayLike, dt: float, mu: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Propagate a two-body state by ``dt`` without numerical integration.

    Parameters
    ----------
    r0, v0 : array_like
        Initial inertial position and velocity, shape (3,), consistent units.
    dt : float
        Time to propagate; may be negative.
    mu : float
        Gravitational parameter in the same units.

    Returns
    -------
    r, v : numpy.ndarray
        Position and velocity after ``dt``, shape (3,).

    Raises
    ------
    KeplerError
        If the universal anomaly iteration does not converge.
    """
    r0v = np.asarray(r0, dtype=np.float64)
    v0v = np.asarray(v0, dtype=np.float64)
    if dt == 0.0:
        return r0v.copy(), v0v.copy()
    r0n = float(np.linalg.norm(r0v))
    vr0 = float(r0v @ v0v) / r0n
    alpha = 2.0 / r0n - float(v0v @ v0v) / mu
    sqrt_mu = math.sqrt(mu)

    chi = sqrt_mu * abs(alpha) * dt
    for _ in range(100):
        z = alpha * chi * chi
        c, s = stumpff_c(z), stumpff_s(z)
        f = r0n * vr0 / sqrt_mu * chi * chi * c + (1.0 - alpha * r0n) * chi**3 * s
        f += r0n * chi - sqrt_mu * dt
        df = r0n * vr0 / sqrt_mu * chi * (1.0 - z * s) + (1.0 - alpha * r0n) * chi * chi * c + r0n
        step = f / df
        chi -= step
        if abs(step) <= 1e-14 * max(1.0, abs(chi)):
            break
    else:
        raise KeplerError("universal anomaly iteration did not converge")

    z = alpha * chi * chi
    c, s = stumpff_c(z), stumpff_s(z)
    f_lagrange = 1.0 - chi * chi / r0n * c
    g_lagrange = dt - chi**3 * s / sqrt_mu
    r = f_lagrange * r0v + g_lagrange * v0v
    rn = float(np.linalg.norm(r))
    f_dot = sqrt_mu / (rn * r0n) * (z * s - 1.0) * chi
    g_dot = 1.0 - chi * chi / rn * c
    return r, f_dot * r0v + g_dot * v0v


def lambert(
    r1: ArrayLike, r2: ArrayLike, dt: float, mu: float, *, prograde: bool = True
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Solve Lambert's problem: the orbit joining two positions in a given time.

    Single-revolution solutions only (less than one full orbit). Accuracy degrades
    for flight times of many thousands of orbital periods, where the transfer is a
    nearly unbound ellipse.

    Parameters
    ----------
    r1, r2 : array_like
        Initial and final inertial positions, shape (3,), consistent units.
    dt : float
        Time of flight, positive.
    mu : float
        Gravitational parameter in the same units.
    prograde : bool
        Choose the transfer that moves counterclockwise seen from +z (True) or
        clockwise (False).

    Returns
    -------
    v1, v2 : numpy.ndarray
        Velocities at ``r1`` and ``r2``, shape (3,).

    Raises
    ------
    ValueError
        If ``dt`` is not positive.
    KeplerError
        If the positions are collinear with the central body (the transfer plane is
        undefined) or no single-revolution solution exists.
    """
    if not dt > 0.0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    r1v = np.asarray(r1, dtype=np.float64)
    r2v = np.asarray(r2, dtype=np.float64)
    r1n = float(np.linalg.norm(r1v))
    r2n = float(np.linalg.norm(r2v))
    cos_dtheta = max(-1.0, min(1.0, float(r1v @ r2v) / (r1n * r2n)))
    dtheta = math.acos(cos_dtheta)
    if (np.cross(r1v, r2v)[2] < 0.0) == prograde:
        dtheta = 2.0 * math.pi - dtheta
    if abs(math.sin(dtheta)) < 1e-12:
        raise KeplerError("positions are collinear with the central body")
    a_const = math.sin(dtheta) * math.sqrt(r1n * r2n / (1.0 - cos_dtheta))
    sqrt_mu = math.sqrt(mu)

    def y(z: float) -> float:
        return float(r1n + r2n + a_const * (z * stumpff_s(z) - 1.0) / math.sqrt(stumpff_c(z)))

    def time_error(z: float) -> float:
        yz = y(z)
        flight = math.pow(yz / stumpff_c(z), 1.5) * stumpff_s(z) + a_const * math.sqrt(yz)
        return flight - sqrt_mu * dt

    # z < (2 pi)^2 keeps the transfer under one revolution. The lower end must keep
    # y positive; time of flight rises monotonically with z between the two.
    upper = (2.0 * math.pi) ** 2 * (1.0 - 1e-6)
    lower = -4.0 * math.pi**2
    if a_const > 0.0:
        while y(lower) <= 0.0:
            lower = 0.5 * (lower + upper) if lower > 0.0 else lower / 2.0 + 1e-3
    else:
        while time_error(lower) > 0.0:
            lower *= 2.0
            if lower < -1e6:
                raise KeplerError("time of flight is too short for a solution")
    if a_const > 0.0 and time_error(lower) > 0.0:
        raise KeplerError("time of flight is too short for a solution")
    if time_error(upper) < 0.0:
        raise KeplerError("time of flight needs more than one revolution")
    z = brentq(time_error, lower, upper, xtol=1e-14, rtol=8 * np.finfo(float).eps)

    yz = y(z)
    f = 1.0 - yz / r1n
    g = a_const * math.sqrt(yz / mu)
    g_dot = 1.0 - yz / r2n
    return (r2v - f * r1v) / g, (g_dot * r2v - r1v) / g
