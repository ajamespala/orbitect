"""Periodic orbits from JPL's Three-Body Periodic Orbits catalog.

The package ships seven Earth-Moon validation orbits, one from each of seven
families, stored exactly as JPL publishes them. ``tools/fetch_jpl_orbits.py``
regenerates the data file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.frames import Frame, State
from orbitect.core.systems import EARTH_MOON, System

__all__ = ["PeriodicOrbit", "jpl_lagrange_points", "load_orbit", "validation_orbits"]

_DATA_FILE = "jpl_validation_orbits.json"


@dataclass(frozen=True)
class PeriodicOrbit:
    """A periodic orbit of the CR3BP with its catalog reference values.

    Attributes
    ----------
    name : str
        Identifier within this package, for example ``"halo_l2_southern"``.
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
    """

    name: str
    family: str
    system: System
    x0: NDArray[np.float64]
    period: float
    jacobi: float
    stability: float

    @property
    def period_days(self) -> float:
        """Orbital period in days."""
        return float(units.time_to_days(self.period, self.system))

    @property
    def state(self) -> State:
        """Initial state as a frame-tagged :class:`~orbitect.core.frames.State` at t = 0."""
        return State(self.x0, 0.0, Frame.ROTATING, self.system)


@cache
def _document() -> dict[str, object]:
    text = resources.files("orbitect.orbits.data").joinpath(_DATA_FILE).read_text()
    document: dict[str, object] = json.loads(text)
    return document


@cache
def _orbits() -> dict[str, PeriodicOrbit]:
    document = _document()
    system = document["system"]
    assert isinstance(system, dict)
    # The file's constants must be the ones the package uses, or states would not
    # mean the same thing.
    if (
        float(system["mass_ratio"]) != EARTH_MOON.mu
        or float(system["lunit_km"]) != EARTH_MOON.LU_km
        or float(system["tunit_s"]) != EARTH_MOON.TU_s
    ):
        raise ValueError("catalog system constants do not match EARTH_MOON")
    raw = document["orbits"]
    assert isinstance(raw, dict)
    orbits = {}
    for name, entry in raw.items():
        x0 = np.array([float(v) for v in entry["state"]])
        x0.flags.writeable = False
        orbits[name] = PeriodicOrbit(
            name=name,
            family=entry["query"]["family"],
            system=EARTH_MOON,
            x0=x0,
            period=float(entry["period"]),
            jacobi=float(entry["jacobi"]),
            stability=float(entry["stability"]),
        )
    return orbits


def validation_orbits() -> dict[str, PeriodicOrbit]:
    """Return the seven Earth-Moon validation orbits, keyed by name."""
    return dict(_orbits())


def load_orbit(name: str) -> PeriodicOrbit:
    """Return one validation orbit by name.

    Raises
    ------
    KeyError
        If there is no orbit with that name; the message lists the valid names.
    """
    orbits = _orbits()
    if name not in orbits:
        raise KeyError(f"unknown orbit {name!r}; choose from {sorted(orbits)}")
    return orbits[name]


def jpl_lagrange_points() -> NDArray[np.float64]:
    """Earth-Moon Lagrange points as published by JPL, rows L1 to L5, nondimensional."""
    system = _document()["system"]
    assert isinstance(system, dict)
    points = system["lagrange_points"]
    return np.array([[float(v) for v in points[f"L{i}"]] for i in range(1, 6)])
