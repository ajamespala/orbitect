"""Download orbit families from JPL's Three-Body Periodic Orbits catalog.

The catalog holds tens of thousands of periodic orbits in several three-body
systems. :func:`fetch_family` downloads one family and returns an
:class:`OrbitFamily`, from which any member can be picked by index or by the
period, Jacobi constant or stability index you want. Downloads are cached on disk,
so each family is fetched once.

A few members of every Earth-Moon family ship with the package and need no
connection: :func:`list_families` names the families and :func:`sample_family`
returns the shipped members of one. ``tools/fetch_jpl_families.py`` regenerates
that file.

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
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, System
from orbitect.orbits.catalog import PeriodicOrbit

__all__ = [
    "FAMILIES",
    "CatalogError",
    "OrbitFamily",
    "cache_dir",
    "fetch_family",
    "list_families",
    "parse_family",
    "sample_family",
]

_SAMPLE_FILE = "jpl_families.json"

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

    def _points(self) -> NDArray[np.float64]:
        """Each member as a point: its state and its period."""
        return np.column_stack([self.x0, self.period])

    @property
    def arclength(self) -> NDArray[np.float64]:
        """Distance along the family to each member, in the order they are held.

        The sum of the straight-line distances between consecutive members,
        each taken as a point of its state and period, nondimensional, from
        zero at the first. It is a slider position only when the members are
        in order along the family; see :meth:`along`.
        """
        steps = np.linalg.norm(np.diff(self._points(), axis=0), axis=1)
        return np.concatenate([[0.0], np.cumsum(steps)])

    def along(self) -> OrbitFamily:
        """Return the family with its members in order along it.

        The catalog lists members by Jacobi constant, and along a family the
        Jacobi constant can rise and fall again, so that order can jump back
        and forth between two stretches. Here each member is followed by its
        nearest neighbor not yet taken, starting from the end of the family
        that gives the shortest path.
        """
        points = self._points()
        count = len(self)
        if count < 3:
            return self
        candidates = {
            int(np.argmin(self.jacobi)),
            int(np.argmax(self.jacobi)),
            int(np.argmin(self.period)),
            int(np.argmax(self.period)),
        }
        best_order: list[int] = []
        best_length = np.inf
        for first in sorted(candidates):
            order, length = [first], 0.0
            left = np.ones(count, dtype=bool)
            left[first] = False
            while left.any():
                gaps = np.linalg.norm(points - points[order[-1]], axis=1)
                gaps[~left] = np.inf
                nearest = int(np.argmin(gaps))
                length += float(gaps[nearest])
                order.append(nearest)
                left[nearest] = False
            if length < best_length:
                best_order, best_length = order, length
        index = np.array(best_order)
        return OrbitFamily(
            self.family,
            self.system,
            self.libration_point,
            self.branch,
            self.x0[index],
            self.period[index],
            self.jacobi[index],
            self.stability[index],
        )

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


@cache
def _samples() -> dict[tuple[str, int | None, str | None], OrbitFamily]:
    text = resources.files("orbitect.orbits.data").joinpath(_SAMPLE_FILE).read_text()
    document: dict[str, Any] = json.loads(text)
    system = document["system"]
    # The file's constants must be the ones the package uses, or states would not
    # mean the same thing.
    if (
        float(system["mass_ratio"]) != EARTH_MOON.mu
        or float(system["lunit_km"]) != EARTH_MOON.LU_km
        or float(system["tunit_s"]) != EARTH_MOON.TU_s
    ):
        raise ValueError("family sample constants do not match EARTH_MOON")
    column = {name: j for j, name in enumerate(document["fields"])}
    state = [column[name] for name in ("x", "y", "z", "vx", "vy", "vz")]
    samples = {}
    for entry in document["families"]:
        rows = np.array([[float(value) for value in row] for row in entry["members"]])
        key = (entry["family"], entry["libration_point"], entry["branch"])
        samples[key] = OrbitFamily(
            family=entry["family"],
            system=EARTH_MOON,
            libration_point=entry["libration_point"],
            branch=entry["branch"],
            x0=rows[:, state],
            period=rows[:, column["period"]],
            jacobi=rows[:, column["jacobi"]],
            stability=rows[:, column["stability"]],
        )
    return samples


def list_families() -> list[tuple[str, int | None, str | None]]:
    """Return every Earth-Moon family with shipped members.

    Each entry is ``(family, libration_point, branch)``, the arguments
    :func:`sample_family` and :func:`fetch_family` take. The libration point and
    the branch are ``None`` where the family has none.
    """
    return list(_samples())


def sample_family(
    family: str,
    *,
    libration_point: int | None = None,
    branch: str | None = None,
    order: str = "jacobi",
) -> OrbitFamily:
    """Return the shipped members of one Earth-Moon family. Needs no connection.

    The members are a few of the catalog's, spread evenly through the family in
    the catalog's own order (by Jacobi constant) and stored exactly as JPL
    publishes them. :func:`fetch_family` downloads the whole family.

    Parameters
    ----------
    family : str
        One of :data:`FAMILIES`.
    libration_point : int, optional
        Lagrange point, where the family has one.
    branch : str, optional
        Branch label, where the family has one; see :func:`fetch_family`.
    order : {"jacobi", "along"}
        ``"jacobi"`` is the catalog's order, by Jacobi constant. ``"along"``
        puts the members in order along the family, so that
        :attr:`OrbitFamily.arclength` is a slider position; the two differ
        where the Jacobi constant turns around along the family.

    Raises
    ------
    KeyError
        If no such family is shipped; the message lists the choices for ``family``.
    ValueError
        For an unknown ``order``.
    """
    if order not in ("jacobi", "along"):
        raise ValueError(f"order must be 'jacobi' or 'along', got {order!r}")
    samples = _samples()
    key = (family, libration_point, branch)
    if key not in samples:
        shipped = [(point, label) for name, point, label in samples if name == family]
        if not shipped:
            raise KeyError(f"unknown family {family!r}; choose from {sorted(FAMILIES)}")
        raise KeyError(
            f"no {family!r} family with libration_point={libration_point!r} and "
            f"branch={branch!r}; shipped (libration_point, branch) pairs: {shipped}"
        )
    return samples[key].along() if order == "along" else samples[key]
