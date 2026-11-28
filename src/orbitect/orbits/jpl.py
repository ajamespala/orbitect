"""Download orbit families from JPL's Three-Body Periodic Orbits catalog.

The catalog holds tens of thousands of periodic orbits in several three-body
systems. :func:`fetch_family` downloads one family and returns an
:class:`OrbitFamily`, from which any member can be picked by index or by the
period, Jacobi constant or stability index you want. Downloads are cached on disk,
so each family is fetched once.

API documentation: https://ssd-api.jpl.nasa.gov/doc/periodic_orbits.html
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.systems import System
from orbitect.orbits.catalog import PeriodicOrbit

__all__ = ["FAMILIES", "CatalogError", "OrbitFamily", "cache_dir", "fetch_family", "parse_family"]

API_URL = "https://ssd-api.jpl.nasa.gov/periodic_orbits.api"

FAMILIES = (
    "halo",
    "vertical",
    "axial",
    "lyapunov",
    "longp",
    "short",
    "butterfly",
    "dragonfly",
    "resonant",
    "dro",
    "dpo",
    "lpo",
)
"""Family names the catalog accepts."""


class CatalogError(RuntimeError):
    """The catalog could not be reached or rejected the request."""


@dataclass(frozen=True)
class OrbitFamily:
    """One family of periodic orbits from the catalog.

    Attributes
    ----------
    family : str
        JPL family name.
    system : System
        Three-body system, with the constants JPL uses for it.
    libration_point : int or None
        Lagrange point the family belongs to, where that applies.
    branch : str or None
        Branch label, where that applies (for example ``"S"`` or ``"31"``).
    x0 : numpy.ndarray
        Initial states, nondimensional, rotating frame, shape (n, 6).
    period : numpy.ndarray
        Periods, nondimensional time, shape (n,).
    jacobi : numpy.ndarray
        Jacobi constants, shape (n,).
    stability : numpy.ndarray
        Stability indices, shape (n,).
    """

    family: str
    system: System
    libration_point: int | None
    branch: str | None
    x0: NDArray[np.float64]
    period: NDArray[np.float64]
    jacobi: NDArray[np.float64]
    stability: NDArray[np.float64]

    def __len__(self) -> int:
        return int(self.period.size)

    @property
    def period_days(self) -> NDArray[np.float64]:
        """Periods in days, shape (n,)."""
        return np.asarray(units.time_to_days(self.period, self.system))

    def __getitem__(self, index: int) -> PeriodicOrbit:
        i = range(len(self))[index]
        label = "_".join(
            str(part)
            for part in (self.family, self.libration_point, self.branch, i)
            if part is not None
        )
        return PeriodicOrbit(
            name=label,
            family=self.family,
            system=self.system,
            x0=self.x0[i],
            period=float(self.period[i]),
            jacobi=float(self.jacobi[i]),
            stability=float(self.stability[i]),
            description=(
                f"Member {i} of {len(self)} in JPL's {self.system.name} {self.family} family."
            ),
        )

    def closest(
        self,
        *,
        period_days: float | None = None,
        jacobi: float | None = None,
        stability: float | None = None,
    ) -> PeriodicOrbit:
        """Return the member closest to the values given.

        Closeness is the sum of relative differences over the values you give.
        Period alone can be ambiguous, because some families pass through the same
        period twice; add the Jacobi constant or stability index to pin one down.

        Parameters
        ----------
        period_days : float, optional
            Target period in days.
        jacobi : float, optional
            Target Jacobi constant, nondimensional.
        stability : float, optional
            Target stability index.
        """
        targets = (
            (period_days, self.period_days),
            (jacobi, self.jacobi),
            (stability, self.stability),
        )
        if all(target is None for target, _ in targets):
            raise ValueError("give at least one of period_days, jacobi or stability")
        score = np.zeros(len(self))
        for target, values in targets:
            if target is not None:
                score += np.abs(values - target) / abs(target)
        return self[int(np.argmin(score))]


def cache_dir() -> Path:
    """Directory where downloaded families are kept.

    ``$ORBITECT_CACHE`` if set, otherwise ``~/.cache/orbitect``.
    """
    override = os.environ.get("ORBITECT_CACHE")
    return Path(override) if override else Path.home() / ".cache" / "orbitect"


def parse_family(reply: dict[str, Any]) -> OrbitFamily:
    """Build an :class:`OrbitFamily` from a decoded catalog reply."""
    if "data" not in reply or not reply["data"]:
        raise CatalogError(reply.get("message") or reply.get("warning") or "no orbits returned")
    fields = reply["fields"]
    columns = [fields.index(k) for k in ("x", "y", "z", "vx", "vy", "vz")]
    rows = reply["data"]
    info = reply["system"]
    system = System(
        name=info["name"],
        mu=float(info["mass_ratio"]),
        LU_km=float(info["lunit"]),
        TU_s=float(info["tunit"]),
    )
    libration_point = reply.get("libration_point")

    def column(name: str) -> NDArray[np.float64]:
        j = fields.index(name)
        return np.array([float(row[j]) for row in rows])

    return OrbitFamily(
        family=reply["family"],
        system=system,
        libration_point=int(libration_point) if libration_point else None,
        branch=reply.get("branch") or None,
        x0=np.array([[float(row[j]) for j in columns] for row in rows]),
        period=column("period"),
        jacobi=column("jacobi"),
        stability=column("stability"),
    )


def _download(url: str, timeout: float) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            reply: dict[str, Any] = json.load(response)
            return reply
    except urllib.error.HTTPError as error:
        try:
            message = json.load(error).get("message", str(error))
        except ValueError:
            message = str(error)
        raise CatalogError(f"JPL catalog rejected the request: {message}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise CatalogError(f"could not reach the JPL catalog: {error}") from error


def fetch_family(
    family: str,
    *,
    system: str = "earth-moon",
    libration_point: int | None = None,
    branch: str | None = None,
    use_cache: bool = True,
    timeout: float = 120.0,
) -> OrbitFamily:
    """Download one family of periodic orbits from JPL's catalog.

    Parameters
    ----------
    family : str
        One of :data:`FAMILIES`.
    system : str
        Three-body system as the catalog names it, for example ``"earth-moon"``,
        ``"sun-earth"`` or ``"mars-phobos"``.
    libration_point : int, optional
        Lagrange point, 1 to 5. Required for the halo, vertical, axial and Lyapunov
        families (1 to 3) and for the long and short period families (4 or 5).
    branch : str, optional
        ``"N"`` or ``"S"`` for halo, butterfly and dragonfly; ``"E"`` or ``"W"`` for
        low prograde; the resonance as two digits, such as ``"31"`` for 3:1, for
        resonant orbits.
    use_cache : bool
        Reuse a previous download of the same request if there is one.
    timeout : float
        Seconds to wait for the catalog.

    Returns
    -------
    OrbitFamily

    Raises
    ------
    ValueError
        If ``family`` is not a catalog family.
    CatalogError
        If the catalog cannot be reached or rejects the request, for example when a
        required libration point or branch is missing.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {sorted(FAMILIES)}")
    query = {"sys": system, "family": family}
    if libration_point is not None:
        query["libr"] = str(libration_point)
    if branch is not None:
        query["branch"] = branch
    url = API_URL + "?" + urllib.parse.urlencode(query)

    digest = hashlib.sha256(url.encode()).hexdigest()[:12]
    path = cache_dir() / f"{system}_{family}_{digest}.json"
    if use_cache and path.exists():
        return parse_family(json.loads(path.read_text()))

    reply = _download(url, timeout)
    result = parse_family(reply)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reply))
    return result
