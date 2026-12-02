"""Central bodies for two-body work.

Two-body tools accept any consistent set of units. A :class:`Body` supplies the
constants in km and s, plus canonical units (the body's radius as the length unit
and a time unit that makes the gravitational parameter 1) for well-scaled numerics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["AU_KM", "EARTH", "MOON", "SUN", "Body"]


@dataclass(frozen=True, slots=True)
class Body:
    """A central body.

    Parameters
    ----------
    name : str
        Human-readable name.
    mu_km3s2 : float
        Gravitational parameter ``GM``, in km^3/s^2.
    radius_km : float
        Equatorial radius, in km.
    j2 : float
        Second zonal harmonic (oblateness), dimensionless.
    """

    name: str
    mu_km3s2: float
    radius_km: float
    j2: float

    def __post_init__(self) -> None:
        for label, value in (("mu_km3s2", self.mu_km3s2), ("radius_km", self.radius_km)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{label} must be finite and positive, got {value!r}")

    @property
    def LU_km(self) -> float:
        """Canonical length unit: the equatorial radius, in km."""
        return self.radius_km

    @property
    def TU_s(self) -> float:
        """Canonical time unit ``sqrt(R^3 / GM)``, in s. In these units ``GM = 1``."""
        return math.sqrt(self.radius_km**3 / self.mu_km3s2)

    @property
    def VU_kms(self) -> float:
        """Canonical velocity unit ``LU / TU``, in km/s."""
        return self.LU_km / self.TU_s

    @property
    def AU_kms2(self) -> float:
        """Canonical acceleration unit ``LU / TU**2``, in km/s^2."""
        return self.LU_km / self.TU_s**2


EARTH = Body(
    name="Earth",
    mu_km3s2=398600.4418,
    radius_km=6378.137,
    j2=1.08262668e-3,
)
"""Earth with WGS 84 and EGM96 values."""

MOON = Body(
    name="Moon",
    mu_km3s2=4902.800118,
    radius_km=1737.4,
    j2=2.033e-4,
)
"""The Moon: gravitational parameter from JPL's DE440 ephemeris, IAU mean radius,
and the second zonal harmonic to four figures."""

SUN = Body(
    name="Sun",
    mu_km3s2=132712440041.27942,
    radius_km=695700.0,
    j2=0.0,
)
"""The Sun: gravitational parameter from JPL's DE440 ephemeris and the IAU nominal
radius. Its oblateness is not modeled."""

AU_KM = 149597870.7
"""The astronomical unit, in km (IAU 2012, exact)."""
