"""Three-body systems and their characteristic units.

A :class:`System` holds the mass ratio and the characteristic length and time that
nondimensionalize the circular restricted three-body problem (CR3BP). In
nondimensional units the primaries are one length unit apart, their total mass is
one and the rotating frame turns at one radian per time unit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

__all__ = ["EARTH_MOON", "System", "UnitScales"]


class UnitScales(Protocol):
    """Anything that defines a length, time, velocity and acceleration unit."""

    @property
    def LU_km(self) -> float:
        """Length unit, in km."""
        ...

    @property
    def TU_s(self) -> float:
        """Time unit, in s."""
        ...

    @property
    def VU_kms(self) -> float:
        """Velocity unit, in km/s."""
        ...

    @property
    def AU_kms2(self) -> float:
        """Acceleration unit, in km/s^2."""
        ...


@dataclass(frozen=True, slots=True)
class System:
    """A CR3BP system and its characteristic units.

    Parameters
    ----------
    name : str
        Human-readable name, for example ``"Earth-Moon"``.
    mu : float
        Mass ratio ``m2 / (m1 + m2)``, dimensionless, in ``(0, 0.5]``.
    LU_km : float
        Length unit: the distance between the primaries, in km.
    TU_s : float
        Time unit: the inverse of the primaries' mean motion, in s.
    """

    name: str
    mu: float
    LU_km: float
    TU_s: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu) and 0.0 < self.mu <= 0.5):
            raise ValueError(f"mu must be finite and in (0, 0.5], got {self.mu!r}")
        for label, value in (("LU_km", self.LU_km), ("TU_s", self.TU_s)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{label} must be finite and positive, got {value!r}")

    @property
    def VU_kms(self) -> float:
        """Velocity unit ``LU / TU``, in km/s."""
        return self.LU_km / self.TU_s

    @property
    def AU_kms2(self) -> float:
        """Acceleration unit ``LU / TU**2``, in km/s^2."""
        return self.LU_km / self.TU_s**2

    @property
    def x_primary(self) -> float:
        """Position of the larger primary on the rotating x-axis, nondimensional."""
        return -self.mu

    @property
    def x_secondary(self) -> float:
        """Position of the smaller primary on the rotating x-axis, nondimensional."""
        return 1.0 - self.mu


EARTH_MOON = System(
    name="Earth-Moon",
    mu=1.215058560962404e-2,
    LU_km=389703.264829278,
    TU_s=382981.289129055,
)
"""Earth-Moon system with the values used by JPL's Three-Body Periodic Orbits catalog."""
