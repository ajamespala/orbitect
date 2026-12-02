r"""Gravity fields from data: the Moon's, as measured by GRAIL, and any other.

A :class:`GravityField` holds a body's spherical harmonic coefficients with
where they came from, and turns into a term that
:class:`~orbitect.models.perturbations.Perturbed` adds to a model. A lunar
field ships with the package: Goddard's GRGM1200A from the GRAIL mission, cut
to degree and order 100 (:func:`lunar_field`). Any other field, or a higher
degree, is read from the product's own file (:func:`read_shadr`), and
:func:`fetch_field` downloads the full files to a cache.

**How far each degree reaches.** The terms of degree :math:`n` fall off as
:math:`(R/r)^n` against the point mass. The Moon's field is rough: its power at
degree :math:`n` follows Kaula's rule, about :math:`3.6\times10^{-4}/n^2`,
ten times the Earth's in proportion. At an altitude :math:`h` the field is
resolved to features about :math:`h` across, which is degree
:math:`n \approx \pi R / h`: 100 km wants degree 55, 50 km degree 110, 30 km
degree 180. The shipped degree 100 serves orbits down to about 50 km; below
that, read the full file.

**High degree needs normalized arithmetic.** The plain recursion of
:class:`~orbitect.models.perturbations.GravityHarmonics` multiplies numbers
that grow like factorials, and overflows near degree 85. Here the same
recursion (Cunningham's) is run on normalized quantities,
:math:`\tilde V_{nm} = N_{nm} V_{nm}`, with every factor a ratio of
normalization constants that stays of order :math:`n`. The two agree to
rounding where both work, and that is tested.

**The body's axes.** Coefficients are given in the body's own frame. For the
Moon that is the principal-axes frame of the ephemeris the field was solved
with. The orientation is an input to the term; see
:mod:`orbitect.models.lunar_orientation`.

**Pitfalls.**

- **GM and radius belong to the field.** The coefficients mean what they mean
  only with the product's own reference radius, 1738.0 km for GRGM1200A, not
  the Moon's mean radius of 1737.4.
- **Truncation is not smoothing.** Cutting a field at degree 100 drops real
  signal above it; close to the surface the dropped part is not small.
- **Degree 1 is zero** because the frame is centered on the center of mass,
  and :math:`C_{21}, S_{21}, S_{22}` are nearly zero because the axes are the
  principal ones. They are tiny, not exactly zero, in a measured field.

Reference: Lemoine et al., "GRGM900C: A degree 900 lunar gravity model from
GRAIL primary and extended mission data", *Geophysical Research Letters* 41
(2014), doi:10.1002/2014GL060027.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, System

__all__ = [
    "FIELDS",
    "FieldHarmonics",
    "GravityField",
    "fetch_field",
    "lunar_field",
    "read_shadr",
]

_PDS = "https://pds-geosciences.wustl.edu/grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/"

#: Full lunar fields that :func:`fetch_field` knows: file URL, size in bytes and SHA-256.
FIELDS: dict[str, dict[str, Any]] = {
    "GRGM1200A": {
        "url": _PDS + "gggrx_1200a_sha.tab",
        "bytes": 88059844,
        "sha256": "fa04c3dce9376948ad243f3df74144e2602f12d183ea4d179604ed0a79da7ded",
    },
}

Position = Callable[[Any], tuple[Any, Any, Any]]
Axes = Callable[[Any], Sequence[Sequence[Any]]]


def _log_norm(n: int, m: int) -> float:
    """Logarithm of the factor that turns a fully normalized coefficient into a plain one."""
    return 0.5 * (
        math.lgamma(n - m + 1)
        - math.lgamma(n + m + 1)
        + math.log((2 * n + 1) * (1 if m == 0 else 2))
    )


def _ratio(n: int, m: int, n2: int, m2: int) -> float:
    return math.exp(_log_norm(n, m) - _log_norm(n2, m2))


@dataclass(frozen=True)
class GravityField:
    """Spherical harmonic coefficients of a body's gravity, with their provenance.

    Attributes
    ----------
    name : str
        The field's name, such as ``"GRGM1200A"``.
    gm_km3s2 : float
        Gravitational parameter the coefficients go with, in km^3/s^2.
    radius_km : float
        Reference radius the coefficients go with, in km.
    c, s : numpy.ndarray, shape (N + 1, N + 1)
        Fully normalized coefficients, indexed ``[degree, order]``.
    provenance : dict
        Where the numbers came from: product, source URL, checksum, frame,
        citation.
    """

    name: str
    gm_km3s2: float
    radius_km: float
    c: NDArray[np.float64]
    s: NDArray[np.float64]
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        c = np.array(self.c, dtype=np.float64)
        s = np.array(self.s, dtype=np.float64)
        if c.ndim != 2 or c.shape[0] != c.shape[1] or s.shape != c.shape:
            raise ValueError("c and s must be two square arrays of the same shape")
        if not (self.gm_km3s2 > 0.0 and self.radius_km > 0.0):
            raise ValueError("gm_km3s2 and radius_km must be positive")
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "s", s)

    @property
    def degree(self) -> int:
        """Highest degree and order held."""
        return int(self.c.shape[0] - 1)

    def truncated(self, degree: int) -> GravityField:
        """Return the field cut to a lower degree and order."""
        if not 0 <= degree <= self.degree:
            raise ValueError(f"degree must be between 0 and {self.degree}, got {degree}")
        keep = slice(0, degree + 1)
        return GravityField(
            self.name,
            self.gm_km3s2,
            self.radius_km,
            self.c[keep, keep],
            self.s[keep, keep],
            self.provenance,
        )

    @property
    def j2(self) -> float:
        r"""The oblateness :math:`J_2 = -\sqrt{5}\,\bar C_{20}`, unnormalized."""
        return float(-math.sqrt(5.0) * self.c[2, 0])

    @property
    def c22(self) -> float:
        r"""The unnormalized :math:`C_{22} = \sqrt{5/12}\,\bar C_{22}`."""
        return float(math.sqrt(5.0 / 12.0) * self.c[2, 2])

    def resolved_altitude_km(self, degree: int | None = None) -> float:
        r"""Altitude above the reference radius down to which a degree serves, in km.

        The rule of thumb :math:`h \approx \pi R / n`: features of that size
        are the smallest the degree holds, and they are what an orbit at that
        height feels.
        """
        n = self.degree if degree is None else degree
        if n < 1:
            raise ValueError("degree must be at least 1")
        return math.pi * self.radius_km / n

    def summary(self) -> dict[str, Any]:
        """Return the field's description as plain data; keys end in their unit."""
        return {
            "name": self.name,
            "degree": self.degree,
            "gm_km3s2": self.gm_km3s2,
            "radius_km": self.radius_km,
            "j2": self.j2,
            "c22": self.c22,
            "resolved_altitude_km": self.resolved_altitude_km(),
            **{
                k: v
                for k, v in self.provenance.items()
                if k in ("source_url", "citation", "frame")
            },
        }

    def term(
        self,
        *,
        position: Position | None = None,
        axes: Axes | None = None,
        degree: int | None = None,
        system: System = EARTH_MOON,
    ) -> FieldHarmonics:
        """Build the acceleration term for a model in the given units.

        Parameters
        ----------
        position : callable, optional
            The body's position at a time, three components in the model's
            frame and length unit, on numbers and symbols. Defaults to the
            origin.
        axes : callable, optional
            The body's own axes at a time, three rows in the model's frame.
            Defaults to the model's axes.
        degree : int, optional
            Use the field only up to this degree and order.
        system : System
            The model's units.

        Returns
        -------
        FieldHarmonics
            The pull beyond the point mass, which the base model already has.
        """
        used = self if degree is None else self.truncated(degree)
        unit_gm = system.LU_km**3 / system.TU_s**2
        return FieldHarmonics(
            used.gm_km3s2 / unit_gm, used.radius_km / system.LU_km, used.c, used.s, position, axes
        )


class FieldHarmonics:
    """The pull of a gravity field beyond its point mass, from normalized coefficients.

    Parameters
    ----------
    gm : float
        Gravitational parameter, nondimensional.
    radius : float
        Reference radius, nondimensional.
    c, s : array_like, shape (N + 1, N + 1)
        Fully normalized coefficients. Degree 0 is ignored.
    position, axes : callable, optional
        Where the body is and how it is turned; see :meth:`GravityField.term`.
    """

    def __init__(
        self,
        gm: float,
        radius: float,
        c: ArrayLike,
        s: ArrayLike,
        position: Position | None = None,
        axes: Axes | None = None,
    ) -> None:
        self.gm, self.radius = float(gm), float(radius)
        self.c = np.array(c, dtype=np.float64)
        self.s = np.array(s, dtype=np.float64)
        if self.c.ndim != 2 or self.c.shape[0] != self.c.shape[1] or self.s.shape != self.c.shape:
            raise ValueError("c and s must be two square arrays of the same shape")
        self.position, self.axes = position, axes
        degree = self.c.shape[0] - 1
        size = degree + 2
        # Factors of the recursion on normalized quantities, each a ratio of
        # normalization constants so that nothing overflows.
        self._diagonal = [0.0] + [
            (2 * m - 1) * _ratio(m, m, m - 1, m - 1) for m in range(1, size + 1)
        ]
        self._first = np.zeros((size + 1, size + 1))
        self._second = np.zeros((size + 1, size + 1))
        for m in range(size + 1):
            for n in range(m + 1, size + 1):
                self._first[n, m] = (2 * n - 1) / (n - m) * _ratio(n, m, n - 1, m)
                if n - 2 >= m:
                    self._second[n, m] = (n + m - 1) / (n - m) * _ratio(n, m, n - 2, m)

    @property
    def degree(self) -> int:
        """Highest degree and order used."""
        return int(self.c.shape[0] - 1)

    def body_acceleration(self, px: Any, py: Any, pz: Any) -> tuple[Any, Any, Any]:
        """Acceleration in the body's axes at a body-fixed position, nondimensional."""
        degree = self.degree
        R = self.radius
        r2 = px * px + py * py + pz * pz
        rho = R * R / r2
        x0, y0, z0 = R * px / r2, R * py / r2, R * pz / r2
        size = degree + 2
        V: list[list[Any]] = [[0.0] * (size + 1) for _ in range(size + 1)]
        W: list[list[Any]] = [[0.0] * (size + 1) for _ in range(size + 1)]
        V[0][0] = R * r2**-0.5
        for m in range(size):
            if m > 0:
                d = self._diagonal[m]
                V[m][m] = d * (x0 * V[m - 1][m - 1] - y0 * W[m - 1][m - 1])
                W[m][m] = d * (x0 * W[m - 1][m - 1] + y0 * V[m - 1][m - 1])
            for n in range(m + 1, size):
                a = float(self._first[n, m])
                V[n][m] = a * z0 * V[n - 1][m]
                W[n][m] = a * z0 * W[n - 1][m]
                if n - 2 >= m:
                    b = float(self._second[n, m])
                    V[n][m] = V[n][m] - b * rho * V[n - 2][m]
                    W[n][m] = W[n][m] - b * rho * W[n - 2][m]
        ax: Any = 0.0
        ay: Any = 0.0
        az: Any = 0.0
        for n in range(1, degree + 1):
            for m in range(n + 1):
                cnm, snm = float(self.c[n, m]), float(self.s[n, m])
                if cnm == 0.0 and snm == 0.0:
                    continue
                up = _ratio(n, m, n + 1, m + 1)
                same = _ratio(n, m, n + 1, m)
                if m == 0:
                    ax = ax - up * cnm * V[n + 1][1]
                    ay = ay - up * cnm * W[n + 1][1]
                else:
                    down = (n - m + 2) * (n - m + 1) * _ratio(n, m, n + 1, m - 1)
                    ax = ax + 0.5 * (
                        up * (-cnm * V[n + 1][m + 1] - snm * W[n + 1][m + 1])
                        + down * (cnm * V[n + 1][m - 1] + snm * W[n + 1][m - 1])
                    )
                    ay = ay + 0.5 * (
                        up * (-cnm * W[n + 1][m + 1] + snm * V[n + 1][m + 1])
                        + down * (-cnm * W[n + 1][m - 1] + snm * V[n + 1][m - 1])
                    )
                az = az + (n - m + 1) * same * (-cnm * V[n + 1][m] - snm * W[n + 1][m])
        k = self.gm / (R * R)
        return k * ax, k * ay, k * az

    def acceleration(self, t: Any, x: Sequence[Any]) -> tuple[Any, Any, Any]:
        """Acceleration in the model's frame, nondimensional."""
        center = (0.0, 0.0, 0.0) if self.position is None else self.position(t)
        rows = (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            if self.axes is None
            else self.axes(t)
        )
        e1, e2, e3 = rows
        d = (x[0] - center[0], x[1] - center[1], x[2] - center[2])
        local = [axis[0] * d[0] + axis[1] * d[1] + axis[2] * d[2] for axis in (e1, e2, e3)]
        bx, by, bz = self.body_acceleration(local[0], local[1], local[2])
        return (
            e1[0] * bx + e2[0] * by + e3[0] * bz,
            e1[1] * bx + e2[1] * by + e3[1] * bz,
            e1[2] * bx + e2[2] * by + e3[2] * bz,
        )


def read_shadr(path: str | os.PathLike[str], degree: int | None = None) -> GravityField:
    r"""Read a gravity field from a PDS spherical-harmonics ASCII table (SHADR ``.tab``).

    The format of the GRAIL products: a header line with the reference radius
    in km, GM in km^3/s^2, its uncertainty, the degree, the order and a
    normalization flag, then one line per coefficient pair: degree, order,
    :math:`\bar C`, :math:`\bar S` and their uncertainties.

    Parameters
    ----------
    path : path
        The ``.tab`` file.
    degree : int, optional
        Read only up to this degree and order. The files are ordered by
        degree, so reading stops early.

    Returns
    -------
    GravityField
        Named after the file.

    Raises
    ------
    ValueError
        If the file is not fully normalized, or holds less than was asked for.
    """
    source = Path(path)
    with source.open() as handle:
        head = [part.strip() for part in handle.readline().split(",")]
        radius, gm = float(head[0]), float(head[1])
        top = int(head[3])
        if int(head[5]) != 1:
            raise ValueError("only fully normalized fields are read")
        size = top if degree is None else degree
        if size > top:
            raise ValueError(f"the file holds degree {top}, less than the {size} asked for")
        c = np.zeros((size + 1, size + 1))
        s = np.zeros((size + 1, size + 1))
        c[0, 0] = 1.0
        for line in handle:
            parts = line.split(",")
            if len(parts) < 4:
                continue
            n, m = int(parts[0]), int(parts[1])
            if n > size:
                break
            c[n, m], s[n, m] = float(parts[2]), float(parts[3])
    return GravityField(source.stem, gm, radius, c, s, {"file": str(source)})


def lunar_field(degree: int = 100) -> GravityField:
    """Return the Moon's gravity field that ships with the package.

    GRGM1200A, from the GRAIL mission, to degree and order 100 at most.

    Parameters
    ----------
    degree : int
        Degree and order to cut it to, from 2 to 100. Lower is faster: the
        cost grows with the square.

    Returns
    -------
    GravityField
        With ``gm_km3s2`` and ``radius_km`` as in the product's header line,
        4902.8001224453 and 1738.0, and its provenance.
    """
    data = resources.files("orbitect.models.data")
    provenance = json.loads((data / "grgm1200a_n100.json").read_text())
    with resources.as_file(data / "grgm1200a_n100.npz") as file, np.load(file) as arrays:
        c, s = arrays["c"], arrays["s"]
    full = GravityField(
        provenance["name"], provenance["gm_km3s2"], provenance["radius_km"], c, s, provenance
    )
    if not 2 <= degree <= full.degree:
        raise ValueError(f"degree must be between 2 and {full.degree}, got {degree}")
    return full.truncated(degree)


def fetch_field(
    name: str = "GRGM1200A",
    *,
    cache: str | os.PathLike[str] | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    """Download a full field file to a cache, once, and check it.

    Parameters
    ----------
    name : str
        One of :data:`FIELDS`.
    cache : path, optional
        Directory to keep the file in. Defaults to ``~/.cache/orbitect``.
    max_seconds : float, optional
        Wall-clock limit in seconds. A download cut short leaves no file.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` every
        few megabytes, counting bytes.

    Returns
    -------
    pathlib.Path
        The file, ready for :func:`read_shadr`.

    Raises
    ------
    KeyError
        For an unknown name.
    OSError
        If the download fails, runs out of time or does not match its checksum.
    """
    if name not in FIELDS:
        raise KeyError(f"unknown field {name!r}; choose from {sorted(FIELDS)}")
    entry = FIELDS[name]
    return fetch_to_cache(
        entry["url"], entry["sha256"], cache=cache, max_seconds=max_seconds, progress=progress
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_to_cache(
    url: str,
    sha256: str,
    *,
    cache: str | os.PathLike[str] | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Path:
    """Download a file to a cache unless it is already there, and verify its checksum."""
    folder = Path(cache) if cache is not None else Path.home() / ".cache" / "orbitect"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / url.rsplit("/", 1)[-1]
    if target.exists() and _sha256(target) == sha256:
        return target
    if not url.startswith("https://"):
        raise OSError("only https downloads are made")
    watch = Watch(max_seconds, progress)
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "orbitect"})
    last: OSError | None = None
    # A dropped connection is retried twice; anything else is reported at once.
    for _attempt in range(3):
        try:
            with (
                urllib.request.urlopen(request, timeout=60) as response,
                partial.open("wb") as out,
            ):
                total = int(response.headers.get("Content-Length") or 0) or None
                done = 0
                while True:
                    chunk = response.read(4 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    watch.tell(done, total, f"{done / 1e6:.0f} MB of {target.name}")
                    if watch.expired:
                        raise TimeoutError(f"{watch.reason} while downloading {target.name}")
            if _sha256(partial) != sha256:
                raise ValueError(
                    f"{target.name} does not match its checksum; the download is discarded"
                )
            partial.replace(target)
            return target
        except (TimeoutError, ValueError) as error:
            partial.unlink(missing_ok=True)
            raise OSError(str(error)) from error
        except OSError as error:
            partial.unlink(missing_ok=True)
            last = error
    raise OSError(f"could not download {target.name}: {last}")
