"""The Hill region in plain terms: where a spacecraft can never go, and which ways are open.

In the three-body model a coasting spacecraft keeps its Jacobi constant, so it
can only be where its speed squared, ``2 Omega(x, y, z) - C``, is not negative.
The rest of space is forbidden to it, and the boundary is the zero-velocity
surface. The libration points are its gateways: as the energy rises (the Jacobi
constant falls) the way between the Earth and the Moon opens at L1, the way out
past the Moon at L2, the way out on the far side of the Earth at L3, and last the
regions around L4 and L5 shrink away from the plane of the Moon's orbit.

:func:`hill_region` gathers everything a viewer needs for one Jacobi constant
from :mod:`orbitect.orbits.hill`: the gateway values, which are open with plain
labels, the surface as a mesh, and its outline in the plane of the Moon's orbit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orbitect.apps.missions import MissionError
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.hill import (
    ZeroVelocitySurface,
    gateways,
    open_gateways,
    zero_velocity_curve,
    zero_velocity_surface,
)

__all__ = [
    "GATEWAY_LABELS",
    "HILL_SAMPLES",
    "SAMPLES_RANGE",
    "HillRegion",
    "hill_region",
    "regime_jacobis",
]

HILL_SAMPLES = 25
"""Grid points along each side of the surface's grid: about 0.05 s, 19,000
triangles and 580 kB of JSON."""

SAMPLES_RANGE = (9, 61)

# What it means for each gateway to be open, and shut.
GATEWAY_LABELS: dict[str, tuple[str, str]] = {
    "L1": (
        "The way between the Earth and the Moon is open",
        "The way between the Earth and the Moon is shut",
    ),
    "L2": (
        "The way out past the Moon is open",
        "The way out past the Moon is shut",
    ),
    "L3": (
        "The way out on the far side of the Earth is open",
        "The way out on the far side of the Earth is shut",
    ),
    "L4": (
        "Nothing in the plane of the Moon's orbit is out of reach",
        "Two regions around L4 and L5 are out of reach",
    ),
}


def _model() -> CR3BP:
    return CR3BP(EARTH_MOON.mu)


@dataclass(frozen=True)
class HillRegion:
    """The space a spacecraft with one Jacobi constant can never enter.

    Attributes
    ----------
    jacobi : float
        The Jacobi constant, nondimensional.
    gateways : dict
        Jacobi constant at which each libration point opens, ``"L1"`` to ``"L5"``.
    open : dict
        Which libration points a spacecraft with this Jacobi constant can pass.
    surface : ZeroVelocitySurface
        The boundary of the forbidden region in 3D, nondimensional, rotating frame.
    curves : list of numpy.ndarray
        The same boundary in the plane of the Moon's orbit: closed lines, each of
        shape (n, 3), nondimensional, rotating frame.
    """

    jacobi: float
    gateways: dict[str, float]
    open: dict[str, bool]
    surface: ZeroVelocitySurface
    curves: list[NDArray[np.float64]]

    @property
    def labels(self) -> list[str]:
        """The gateways in plain words, from the way between the Earth and Moon outward."""
        return [GATEWAY_LABELS[name][0 if self.open[name] else 1] for name in GATEWAY_LABELS]


def hill_region(jacobi: float, *, samples: int = HILL_SAMPLES) -> HillRegion:
    """Trace the forbidden region for a Jacobi constant.

    Parameters
    ----------
    jacobi : float
        Jacobi constant, nondimensional.
    samples : int
        Grid points along each side of the surface's grid, from 9 to 61.

    Raises
    ------
    MissionError
        If the Jacobi constant is not a finite number, or ``samples`` is out of
        range.
    """
    if not np.isfinite(jacobi):
        raise MissionError("invalid_value", "The Jacobi constant must be a number.")
    low, high = SAMPLES_RANGE
    if not low <= samples <= high:
        raise MissionError("invalid_value", f"A surface takes {low} to {high} samples a side.")
    model = _model()
    return HillRegion(
        jacobi=float(jacobi),
        gateways=gateways(model),
        open=open_gateways(model, jacobi),
        surface=zero_velocity_surface(model, jacobi, samples=samples),
        curves=[np.asarray(line) for line in zero_velocity_curve(model, jacobi)],
    )


def regime_jacobis() -> dict[str, float]:
    """One Jacobi constant inside each range between two gateways.

    Returns
    -------
    dict
        ``"closed"`` (every gateway shut), then ``"L1"``, ``"L2"``, ``"L3"`` and
        ``"L4"``, each the last gateway open. Each value sits midway between two
        gateways, or as far beyond the outermost as the next range is wide. A
        demo ships the region at these five values, one for each shape.
    """
    gates = gateways(_model())
    l1, l2, l3, l4 = gates["L1"], gates["L2"], gates["L3"], gates["L4"]
    return {
        "closed": l1 + (l1 - l2),
        "L1": 0.5 * (l1 + l2),
        "L2": 0.5 * (l2 + l3),
        "L3": 0.5 * (l3 + l4),
        "L4": l4 - (l3 - l4),
    }
