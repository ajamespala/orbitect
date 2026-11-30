"""Conversions between dimensional units (km, s) and nondimensional CR3BP units.

Everything inside the package is nondimensional. These functions are the API edge:
they scale lengths, times, velocities and accelerations, and nothing else. They do
not change frames; a rotating-frame velocity in km/s is still a rotating-frame
velocity.

Every function takes the unit set as ``system``: a three-body
:class:`~orbitect.core.systems.System` (the default is Earth-Moon) or a
:class:`~orbitect.core.bodies.Body` for its canonical two-body units.

Scalar inputs return ``float``; array inputs return ``numpy.ndarray`` of the same
shape.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.systems import EARTH_MOON, UnitScales

__all__ = [
    "FloatOrArray",
    "accel_to_kms2",
    "accel_to_nd",
    "days_to_nd",
    "length_to_km",
    "length_to_nd",
    "specific_power_to_nd",
    "specific_power_to_wkg",
    "state_to_dim",
    "state_to_nd",
    "time_to_days",
    "time_to_nd",
    "time_to_s",
    "velocity_to_kms",
    "velocity_to_nd",
]

FloatOrArray = float | NDArray[np.float64]

SECONDS_PER_DAY = 86400.0


def _scale(value: ArrayLike, factor: float) -> FloatOrArray:
    out = np.asarray(value, dtype=np.float64) * factor
    return out if out.ndim else float(out)


def length_to_nd(r_km: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a length from km to length units."""
    return _scale(r_km, 1.0 / system.LU_km)


def length_to_km(r_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a length from length units to km."""
    return _scale(r_nd, system.LU_km)


def time_to_nd(t_s: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a time from s to time units."""
    return _scale(t_s, 1.0 / system.TU_s)


def time_to_s(t_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a time from time units to s."""
    return _scale(t_nd, system.TU_s)


def days_to_nd(t_days: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a time from days (86,400 s) to time units."""
    return _scale(t_days, SECONDS_PER_DAY / system.TU_s)


def time_to_days(t_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a time from time units to days (86,400 s)."""
    return _scale(t_nd, system.TU_s / SECONDS_PER_DAY)


def velocity_to_nd(v_kms: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a velocity from km/s to velocity units."""
    return _scale(v_kms, 1.0 / system.VU_kms)


def velocity_to_kms(v_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert a velocity from velocity units to km/s."""
    return _scale(v_nd, system.VU_kms)


def accel_to_nd(a_kms2: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert an acceleration from km/s^2 to acceleration units."""
    return _scale(a_kms2, 1.0 / system.AU_kms2)


def accel_to_kms2(a_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert an acceleration from acceleration units to km/s^2."""
    return _scale(a_nd, system.AU_kms2)


def specific_power_to_nd(p_wkg: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert power per unit mass from W/kg (m^2/s^3) to nondimensional units."""
    return _scale(p_wkg, 1e-6 / (system.AU_kms2 * system.VU_kms))


def specific_power_to_wkg(p_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> FloatOrArray:
    """Convert power per unit mass from nondimensional units to W/kg (m^2/s^3)."""
    return _scale(p_nd, 1e6 * system.AU_kms2 * system.VU_kms)


def _split_state(x: ArrayLike) -> NDArray[np.float64]:
    arr = np.array(x, dtype=np.float64)
    if arr.shape[-1:] != (6,):
        raise ValueError(f"state must have last dimension 6, got shape {arr.shape}")
    return arr


def state_to_nd(x_dim: ArrayLike, system: UnitScales = EARTH_MOON) -> NDArray[np.float64]:
    """Convert states ``[x, y, z, vx, vy, vz]`` from km and km/s to nondimensional units.

    Parameters
    ----------
    x_dim : array_like, shape (..., 6)
        Positions in km followed by velocities in km/s.
    system : UnitScales
        System or body whose units to use.

    Returns
    -------
    numpy.ndarray, shape (..., 6)
        Nondimensional states, in the same frame as the input.
    """
    arr = _split_state(x_dim)
    arr[..., :3] /= system.LU_km
    arr[..., 3:] /= system.VU_kms
    return arr


def state_to_dim(x_nd: ArrayLike, system: UnitScales = EARTH_MOON) -> NDArray[np.float64]:
    """Convert nondimensional states ``[x, y, z, vx, vy, vz]`` to km and km/s.

    Parameters
    ----------
    x_nd : array_like, shape (..., 6)
        Nondimensional states.
    system : UnitScales
        System or body whose units to use.

    Returns
    -------
    numpy.ndarray, shape (..., 6)
        Positions in km followed by velocities in km/s, in the same frame as the input.
    """
    arr = _split_state(x_nd)
    arr[..., :3] *= system.LU_km
    arr[..., 3:] *= system.VU_kms
    return arr
