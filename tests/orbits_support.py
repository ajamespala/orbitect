"""Helpers shared by the orbit tests."""

import numpy as np

from orbitect.core.bodies import MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.family import closest_approach

CR = CR3BP(EARTH_MOON.mu)
MOON_CENTER = np.array([EARTH_MOON.x_secondary, 0.0, 0.0])
MOON_RADIUS = MOON.radius_km / EARTH_MOON.LU_km


def on_plane(x0: np.ndarray) -> np.ndarray:
    """A catalog state with its rounding-level off-plane components set to zero."""
    return np.array([x0[0], 0.0, x0[2], 0.0, x0[4], 0.0])


def hits_the_moon(x0: np.ndarray, period: float) -> bool:
    """Whether an orbit passes below the lunar surface."""
    return closest_approach(CR, x0, period, MOON_CENTER) < MOON_RADIUS
