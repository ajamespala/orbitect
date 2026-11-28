"""Periodic orbits to start from.

Two ways to get an orbit:

* :func:`load_orbit` returns one of the named orbits shipped with the package.
  :func:`list_orbits` shows the names with a plain-language description of each.
* :func:`orbitect.orbits.jpl.fetch_family` downloads a whole family from JPL's
  Three-Body Periodic Orbits catalog and lets you pick any member.

Shipped orbits are stored exactly as JPL publishes them.
``tools/fetch_jpl_orbits.py`` regenerates the data file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.frames import Frame, State
from orbitect.core.systems import EARTH_MOON, System

__all__ = [
    "VALIDATION_ORBITS",
    "PeriodicOrbit",
    "jpl_lagrange_points",
    "list_orbits",
    "load_orbit",
    "validation_orbits",
]

_DATA_FILE = "jpl_orbits.json"

VALIDATION_ORBITS = (
    "halo_l2_southern",
    "low_prograde_eastern",
    "distant_retrograde",
    "butterfly_northern",
    "lyapunov_l1",
    "long_period_l4",
    "resonant_3_1",
)
"""Names of the seven orbits, one per family, used to validate the propagator."""


@dataclass(frozen=True)
class PeriodicOrbit:
    """A periodic orbit of the CR3BP with its catalog reference values.

    Attributes
    ----------
    name : str
        Identifier, for example ``"nrho_9_2_l2_southern"``.
    family : str
        JPL family name, for example ``"halo"``.
    system : System
        The three-body system the orbit belongs to.
    x0 : numpy.ndarray
        Initial state ``[x, y, z, vx, vy, vz]``, nondimensional, rotating frame,
        shape (6,). Read-only.
    period : float
        Orbital period, nondimensional time.
    jacobi : float
        Catalog Jacobi constant, nondimensional.
    stability : float
        Catalog stability index: ``(|l| + 1/|l|) / 2`` for the largest eigenvalue
        ``l`` of the monodromy matrix. 1 means linearly stable.
    description : str
        One plain-language sentence about the orbit.
    """

    name: str
    family: str
    system: System
    x0: NDArray[np.float64]
    period: float
    jacobi: float
    stability: float
    description: str = ""

    def __post_init__(self) -> None:
        x0 = np.array(self.x0, dtype=np.float64)
        if x0.shape != (6,):
            raise ValueError(f"x0 must have shape (6,), got {x0.shape}")
        x0.flags.writeable = False
        object.__setattr__(self, "x0", x0)

    @property
    def period_days(self) -> float:
        """Orbital period in days."""
        return float(units.time_to_days(self.period, self.system))

    @property
    def state(self) -> State:
        """Initial state as a frame-tagged :class:`~orbitect.core.frames.State` at t = 0."""
        return State(self.x0, 0.0, Frame.ROTATING, self.system)


@cache
def _document() -> dict[str, Any]:
    text = resources.files("orbitect.orbits.data").joinpath(_DATA_FILE).read_text()
    document: dict[str, Any] = json.loads(text)
    return document


@cache
def _orbits() -> dict[str, PeriodicOrbit]:
    document = _document()
    system = document["system"]
    # The file's constants must be the ones the package uses, or states would not
    # mean the same thing.
    if (
        float(system["mass_ratio"]) != EARTH_MOON.mu
        or float(system["lunit_km"]) != EARTH_MOON.LU_km
        or float(system["tunit_s"]) != EARTH_MOON.TU_s
    ):
        raise ValueError("catalog system constants do not match EARTH_MOON")
    return {
        name: PeriodicOrbit(
            name=name,
            family=entry["query"]["family"],
            system=EARTH_MOON,
            x0=np.array([float(v) for v in entry["state"]]),
            period=float(entry["period"]),
            jacobi=float(entry["jacobi"]),
            stability=float(entry["stability"]),
            description=entry["description"],
        )
        for name, entry in document["orbits"].items()
    }


def list_orbits() -> dict[str, str]:
    """Return the names of the shipped orbits with a one-sentence description of each."""
    return {name: orbit.description for name, orbit in _orbits().items()}


def load_orbit(name: str) -> PeriodicOrbit:
    """Return one shipped orbit by name.

    Raises
    ------
    KeyError
        If there is no orbit with that name; the message lists the valid names.
    """
    orbits = _orbits()
    if name not in orbits:
        raise KeyError(f"unknown orbit {name!r}; choose from {sorted(orbits)}")
    return orbits[name]


def validation_orbits() -> dict[str, PeriodicOrbit]:
    """Return the seven validation orbits (:data:`VALIDATION_ORBITS`), keyed by name."""
    orbits = _orbits()
    return {name: orbits[name] for name in VALIDATION_ORBITS}


def jpl_lagrange_points() -> NDArray[np.float64]:
    """Earth-Moon Lagrange points as published by JPL, rows L1 to L5, nondimensional."""
    points = _document()["system"]["lagrange_points"]
    return np.array([[float(v) for v in points[f"L{i}"]] for i in range(1, 6)])
