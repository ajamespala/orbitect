r"""How the Moon is turned: its principal axes against the inertial frame.

A gravity field is given in the body's own axes, so the terms of
:mod:`orbitect.models.gravity_field` need those axes at every instant. For
the Moon they are the principal axes of its inertia, the frame lunar
ephemerides integrate and GRAIL's fields are solved in.

The Moon keeps one face to the Earth only on average. Its rotation is steady
while its orbital speed is not, and its equator is tilted 6.7 degrees to its
orbit, so the Earth as seen from the Moon swings about 8 degrees east and
west and 7 north and south each month: the librations. A gravity field turned
with the mean face instead of the true one is displaced by that much.

Two sources are offered.

:func:`lunar_axes`
    The true orientation, from the binary kernel that goes with JPL's DE440
    (frame ``MOON_PA_DE440``), read through SPICE. The kernel is 12 MB, too
    large to ship, so :func:`fetch_lunar_kernels` downloads it to a cache
    with a checksum. SPICE gives numbers only, so the nine entries of the
    rotation are fitted once with Chebyshev polynomials over the span of a
    model, exactly as body positions are, and the model evaluates the
    polynomials on numbers and symbols alike.
:class:`IauLunarAxes`
    The offline fallback, with no kernel and no download: the IAU's rotation
    model for the Moon, a closed formula with the larger libration terms. It
    is within 12 arcseconds of the kernel, 100 m at the surface, and is
    refused for fields above degree 500.
:func:`locked_axes`
    A cruder picture kept for illustration and tests: the first axis toward
    the Earth, the third along the Moon's orbital angular momentum. It ignores
    the librations and the tilt and is off by up to 10 degrees, which makes
    every longitude-dependent term of a field simply wrong. Do not fly with it.

:func:`lunar_gravity` puts a field on the best orientation available and
warns when it has to fall back.

**Which principal axes.** GRGM1200A was solved in the principal axes of DE430;
the kernel here is DE440's. No DE430 kernel is distributed alongside it. The
two older-and-newer frames that are, DE421's and DE440's, differ by 0.2
arcseconds, 1.7 m at the surface, and DE430 lies between them in time. That
is far below what a field cut at degree 100 resolves, about 50 km.

**Pitfall.** The principal-axes frame is not the mean-Earth frame that maps
use; the two differ by a fixed rotation of 104 arcseconds, 875 m at the
surface. A field in one and an orientation in the other is a small, quiet
error.

Reference: Park, Folkner, Williams and Boggs, "The JPL Planetary and Lunar
Ephemerides DE440 and DE441", *The Astronomical Journal* 161 (2021).
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from orbitect.core.progress import ProgressCallback
from orbitect.core.systems import EARTH_MOON, System
from orbitect.core.time import Epoch
from orbitect.models.ephemeris import ChebyshevTrack, EphemerisModel, _load
from orbitect.models.functions import cos, sin
from orbitect.models.gravity_field import (
    FieldHarmonics,
    GravityField,
    fetch_to_cache,
    lunar_field,
)

__all__ = [
    "IAU_AXES_MAX_DEGREE",
    "LUNAR_KERNELS",
    "AxesTrack",
    "IauLunarAxes",
    "fetch_lunar_kernels",
    "locked_axes",
    "lunar_axes",
    "lunar_gravity",
    "rotating_lunar_gravity",
]

_NAIF = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/"

#: The lunar orientation kernels :func:`fetch_lunar_kernels` downloads: URL and SHA-256.
LUNAR_KERNELS: dict[str, dict[str, str]] = {
    "orientation": {
        "url": _NAIF + "pck/moon_pa_de440_200625.bpc",
        "sha256": "60cd55aa401ea2ea97360636f567554bfe4e37bb829f901b4460a455dfaf783f",
    },
    "frames": {
        "url": _NAIF + "fk/satellites/moon_de440_250416.tf",
        "sha256": "a47c71e9c9f33796bdafb2c9d69a7ee447b6016ecad80f71cd6f3e479f9cf768",
    },
}


class AxesTrack:
    """A body's axes over time, fitted so that they evaluate on numbers and symbols.

    Parameters
    ----------
    rows : sequence of three ChebyshevTrack
        One track per body axis, each giving that axis's three components in
        the model's frame.
    fit_error : float
        Largest error of any fitted component against its source, as an angle
        in radians.
    """

    def __init__(self, rows: Sequence[ChebyshevTrack], fit_error: float = 0.0) -> None:
        if len(rows) != 3:
            raise ValueError("three axes are needed")
        self.rows = tuple(rows)
        self.fit_error = float(fit_error)

    def __call__(self, t: Any) -> tuple[tuple[Any, Any, Any], ...]:
        """Return the three axes at time ``t``, each as three components."""
        return tuple(row.position(t) for row in self.rows)

    def matrix(self, t: float) -> np.ndarray:
        """Return the rotation from the model's frame to the body's at time ``t``, shape (3, 3)."""
        return np.array(self(t), dtype=np.float64)

    @classmethod
    def fit(
        cls,
        source: Any,
        start: float,
        end: float,
        *,
        segment: float,
        degree: int = 16,
    ) -> AxesTrack:
        """Fit a track to a function of time that returns a 3 by 3 rotation.

        Parameters
        ----------
        source : callable
            Returns the rotation from the model's frame to the body's, shape
            (3, 3): its rows are the body's axes.
        start, end, segment, degree
            As for :meth:`~orbitect.models.ephemeris.ChebyshevTrack.fit`.
        """

        def axis(k: int) -> Callable[[float], np.ndarray]:
            return lambda t: np.asarray(source(t))[k]

        rows = [
            ChebyshevTrack.fit(axis(k), start, end, segment=segment, degree=degree)
            for k in range(3)
        ]
        return cls(rows, max(row.fit_error for row in rows))


# The IAU model of the Moon's rotation: pole, prime meridian and their periodic
# terms, as in NAIF's planetary constants kernel pck00011.tpc (BODY301_* and
# BODY3_NUT_PREC_ANGLES), which carries the IAU working group's recommended
# values. Angles in degrees; rates per Julian century, or per day for the
# prime meridian.
_IAU_ANGLES = (
    (125.045, -1935.5364525),
    (250.089, -3871.0729050),
    (260.008, 475263.3328725),
    (176.625, 487269.6299850),
    (357.529, 35999.0509575),
    (311.589, 964468.4993100),
    (134.963, 477198.8693250),
    (276.617, 12006.3007650),
    (34.226, 63863.5132425),
    (15.134, -5806.6093575),
    (119.743, 131.8406400),
    (239.961, 6003.1503825),
    (25.053, 473327.7964200),
)
_IAU_POLE_RA = (269.9949, 0.0031)
_IAU_POLE_DEC = (66.5392, 0.0130)
_IAU_MERIDIAN = (38.3213, 13.17635815, -1.4e-12)
_IAU_RA_TERMS = (
    -3.8787,
    -0.1204,
    0.0700,
    -0.0172,
    0.0,
    0.0072,
    0.0,
    0.0,
    0.0,
    -0.0052,
    0.0,
    0.0,
    0.0043,
)
_IAU_DEC_TERMS = (
    1.5419,
    0.0239,
    -0.0278,
    0.0068,
    0.0,
    -0.0029,
    0.0009,
    0.0,
    0.0,
    0.0008,
    0.0,
    0.0,
    -0.0009,
)
_IAU_MERIDIAN_TERMS = (
    3.5610,
    0.1208,
    -0.0642,
    0.0158,
    0.0252,
    -0.0066,
    -0.0047,
    -0.0046,
    0.0028,
    0.0052,
    0.0040,
    0.0019,
    -0.0044,
)
# From the mean-Earth frame to the principal axes of DE440: the fixed rotation
# of NAIF's frame kernel moon_de440_250416.tf, in arcseconds about axes 3, 2, 1.
_ME_TO_PA_ARCSEC = (67.8526, 78.6944, 0.2785)

#: Highest degree of a gravity field the IAU orientation is offered for; see
#: :class:`IauLunarAxes`.
IAU_AXES_MAX_DEGREE = 500


def _turn(axis: int, angle: Any) -> list[list[Any]]:
    """Rotation of the frame about one of its axes, as SPICE's ROTATE defines it."""
    c, s = cos(angle), sin(angle)
    if axis == 1:
        return [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
    if axis == 2:
        return [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]
    return [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]


def _times(a: list[list[Any]], b: list[list[Any]]) -> list[list[Any]]:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


class IauLunarAxes:
    r"""The Moon's axes from the IAU rotation model: no kernel, no download.

    The IAU working group on cartographic coordinates gives the direction of
    the Moon's pole and the angle of its prime meridian as linear terms plus
    thirteen periodic ones, which carry the larger librations:

    .. math::

        \alpha_0 = 269.9949 + 0.0031\,T + \sum_i a_i \sin E_i, \quad
        \delta_0 = 66.5392 + 0.0130\,T + \sum_i d_i \cos E_i, \quad
        W = 38.3213 + 13.17635815\,d + \sum_i w_i \sin E_i ,

    in degrees, with :math:`T` in Julian centuries and :math:`d` in days of
    TDB from J2000. That places the mean-Earth frame; a fixed rotation of 104
    arcseconds then gives the principal axes a gravity field is solved in.

    Measured against the DE440 orientation kernel on every day of the year
    from 1 December 2026, the model is off by at most 11.8 arcseconds, 100 m
    at the surface: three thousand times better than a tidally locked guess.
    A feature of degree :math:`n` is about :math:`\pi R / n` across, so 100 m
    of misplacement is 0.2 percent of the finest feature at degree 100 and 1
    percent at degree 550. The model is offered for fields up to degree
    :data:`IAU_AXES_MAX_DEGREE`; above that the true orientation is needed,
    from :func:`lunar_axes`.

    Parameters
    ----------
    epoch : Epoch
        The date of the model's ``t = 0``.
    system : System
        The model's time unit.

    Notes
    -----
    The axes are written with sines and cosines of time, so they evaluate on
    numbers and symbols directly; nothing is fitted and no span is needed.
    """

    max_degree = IAU_AXES_MAX_DEGREE

    def __init__(self, epoch: Epoch, system: System = EARTH_MOON) -> None:
        self.epoch = epoch
        self.system = system
        arcsec = math.pi / (180.0 * 3600.0)
        fixed = _turn(3, _ME_TO_PA_ARCSEC[0] * arcsec)
        fixed = _times(fixed, _turn(2, _ME_TO_PA_ARCSEC[1] * arcsec))
        self._to_principal = _times(fixed, _turn(1, _ME_TO_PA_ARCSEC[2] * arcsec))

    def __call__(self, t: Any) -> tuple[tuple[Any, Any, Any], ...]:
        """Return the three principal axes at time ``t``, each as three components."""
        seconds = self.epoch.tdb + t * self.system.TU_s
        days = seconds / 86400.0
        centuries = days / 36525.0
        rad = math.pi / 180.0
        angles = [(a + b * centuries) * rad for a, b in _IAU_ANGLES]
        ra = _IAU_POLE_RA[0] + _IAU_POLE_RA[1] * centuries
        dec = _IAU_POLE_DEC[0] + _IAU_POLE_DEC[1] * centuries
        meridian = _IAU_MERIDIAN[0] + _IAU_MERIDIAN[1] * days + _IAU_MERIDIAN[2] * days * days
        for angle, a, d, w in zip(
            angles, _IAU_RA_TERMS, _IAU_DEC_TERMS, _IAU_MERIDIAN_TERMS, strict=True
        ):
            if a != 0.0:
                ra = ra + a * sin(angle)
            if d != 0.0:
                dec = dec + d * cos(angle)
            if w != 0.0:
                meridian = meridian + w * sin(angle)
        mean_earth = _times(
            _turn(3, meridian * rad),
            _times(_turn(1, (90.0 - dec) * rad), _turn(3, (90.0 + ra) * rad)),
        )
        rows = _times(self._to_principal, mean_earth)
        return tuple((row[0], row[1], row[2]) for row in rows)

    def matrix(self, t: float) -> np.ndarray:
        """Return the rotation from J2000 to the principal axes at time ``t``, shape (3, 3)."""
        return np.array(self(t), dtype=np.float64)


def fetch_lunar_kernels(
    *,
    cache: str | os.PathLike[str] | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> list[str]:
    """Download the Moon's orientation kernels to a cache, once, and check them.

    Returns
    -------
    list of str
        Paths of the binary orientation kernel and the frame kernel, for
        :func:`lunar_axes`.
    """
    return [
        str(
            fetch_to_cache(
                entry["url"],
                entry["sha256"],
                cache=cache,
                max_seconds=max_seconds,
                progress=progress,
            )
        )
        for entry in LUNAR_KERNELS.values()
    ]


def lunar_axes(
    model: EphemerisModel,
    days: float,
    *,
    kernels: Sequence[str] | None = None,
    frame: str = "MOON_PA_DE440",
    segment_days: float = 2.0,
    degree: int = 16,
    margin_days: float = 1.0,
) -> AxesTrack:
    """Fit the Moon's true orientation over a model's span, from SPICE.

    Needs the ``ephemeris`` extra and the lunar kernels.

    Parameters
    ----------
    model : EphemerisModel
        The model the axes are for: its epoch, units and J2000 axes.
    days : float
        Span to cover after the model's epoch, in days.
    kernels : sequence of str, optional
        The orientation and frame kernels. Defaults to
        :func:`fetch_lunar_kernels`, which downloads them on first use.
    frame : str
        SPICE name of the body frame.
    segment_days, degree, margin_days
        The fit: segment length, polynomial degree and extra coverage.

    Returns
    -------
    AxesTrack
        Pass it as ``axes`` to :meth:`~orbitect.models.gravity_field.GravityField.term`.
    """
    if model.epoch is None:
        raise ValueError("the model must be tied to a date")
    extra = list(kernels) if kernels is not None else fetch_lunar_kernels()
    import naif_de440
    import naif_leapseconds

    spice = _load([naif_leapseconds.leapseconds, naif_de440.de440, *extra])
    epoch, unit = model.epoch.tdb, model.system.TU_s
    day = 86400.0 / unit

    def rotation(t: float) -> np.ndarray:
        return np.asarray(spice.pxform(model.frame, frame, epoch + t * unit))

    return AxesTrack.fit(
        rotation,
        -margin_days * day,
        (days + margin_days) * day,
        segment=segment_days * day,
        degree=degree,
    )


def locked_axes(
    model: Any,
    start: float,
    end: float,
    *,
    body: str = "MOON",
    toward: str = "EARTH",
    segment: float = 0.5,
    degree: int = 16,
) -> AxesTrack:
    """Fit a tidally locked stand-in for a body's axes: no kernel needed.

    The first axis points from the body to the one it orbits, the third along
    the orbital angular momentum. For the Moon it is off the true orientation
    by up to 10 degrees; see the module's notes.

    Parameters
    ----------
    model : EphemerisModel
        A model with ``body_state``.
    start, end : float
        Span to cover, nondimensional time.
    body, toward : str
        The body, and the one its first axis points at.
    segment, degree
        The fit: segment length in nondimensional time and polynomial degree.
    """

    def rotation(t: float) -> np.ndarray:
        state = model.body_state(toward, t) - model.body_state(body, t)
        x = state[:3] / np.linalg.norm(state[:3])
        z = np.cross(state[:3], state[3:])
        z /= np.linalg.norm(z)
        return np.array([x, np.cross(z, x), z])

    return AxesTrack.fit(rotation, start, end, segment=segment, degree=degree)


def lunar_gravity(
    model: Any,
    days: float,
    *,
    degree: int = 20,
    field: GravityField | None = None,
    orientation: str = "auto",
    kernels: Sequence[str] | None = None,
) -> FieldHarmonics:
    """Build the Moon's gravity-field term for a dated model, on the best axes available.

    Parameters
    ----------
    model : EphemerisModel
        A dated model with the Moon as its center or as one of its bodies.
    days : float
        Span the term must cover after the model's epoch, in days.
    degree : int
        Degree and order of the field to use.
    field : GravityField, optional
        The field. Defaults to the shipped :func:`~orbitect.models.gravity_field.lunar_field`.
    orientation : {"auto", "kernel", "iau"}
        ``"kernel"`` uses the Moon's true orientation from the DE440 kernel and
        fails if SPICE or the kernel cannot be had. ``"iau"`` uses the IAU
        rotation model, offline. ``"auto"`` tries the kernel and, if that
        fails, warns and falls back to the IAU model.
    kernels : sequence of str, optional
        The orientation and frame kernels, if already on disk.

    Returns
    -------
    FieldHarmonics
        For :class:`~orbitect.models.perturbations.Perturbed`.

    Raises
    ------
    ValueError
        If the IAU model would be used above degree
        :data:`IAU_AXES_MAX_DEGREE`, where its 100 m error is no longer small
        beside the field's detail.

    Warns
    -----
    UserWarning
        When ``"auto"`` falls back to the IAU model, with the reason.
    """
    if orientation not in ("auto", "kernel", "iau"):
        raise ValueError(f"orientation must be 'auto', 'kernel' or 'iau', got {orientation!r}")
    if model.epoch is None:
        raise ValueError("the model must be tied to a date")
    chosen = lunar_field(degree) if field is None else field.truncated(degree)
    axes: Any = None
    if orientation in ("auto", "kernel"):
        try:
            axes = lunar_axes(model, days, kernels=kernels)
        except (ImportError, OSError) as error:
            if orientation == "kernel":
                raise
            warnings.warn(
                "the Moon's orientation kernel is not available "
                f"({error}); falling back to the IAU rotation model, which is "
                "within 12 arcseconds (100 m at the surface) of it",
                stacklevel=2,
            )
    if axes is None:
        if degree > IAU_AXES_MAX_DEGREE:
            raise ValueError(
                f"the IAU rotation model is offered up to degree {IAU_AXES_MAX_DEGREE}; "
                f"degree {degree} needs the Moon's orientation kernel"
            )
        axes = IauLunarAxes(model.epoch, model.system)
    moon = model.body("MOON")
    position = None if moon.track is None else moon.track.position
    return chosen.term(position=position, axes=axes, system=model.system)


def rotating_lunar_gravity(
    degree: int = 4,
    *,
    system: System = EARTH_MOON,
    field: GravityField | None = None,
) -> FieldHarmonics:
    r"""Build the Moon's gravity-field term for the Earth-Moon rotating frame.

    In the CR3BP's rotating frame a tidally locked Moon does not turn: it sits
    at :math:`(1 - \mu, 0, 0)` with its first principal axis toward the Earth
    (the frame's -x), its third along the orbit's normal (+z) and its second
    completing them (-y). With those fixed axes the term is a plain function of
    position, on numbers and on symbols, light enough for every solver at a low
    degree. It leaves out the librations (about 8 degrees each way) and the 1.5
    degree tilt of the Moon's equator to its orbit, so it is for design, not
    for precise work: use :func:`lunar_gravity` in a dated model for that.

    Parameters
    ----------
    degree : int
        Degree and order of the field, 2 to 100. The default, 4, has the
        Moon's oblateness, its elongation toward the Earth and the largest
        asymmetries; the cost grows with the square of the degree.
    system : System
        The Earth-Moon system and its units.
    field : GravityField, optional
        The field. Defaults to the shipped GRAIL field
        (:func:`~orbitect.models.gravity_field.lunar_field`).

    Returns
    -------
    FieldHarmonics
        For :class:`~orbitect.models.perturbations.Perturbed` around a
        :class:`~orbitect.models.cr3bp.CR3BP` of the same system.
    """
    used = (field or lunar_field(degree)).truncated(degree)
    moon = 1.0 - system.mu

    def position(t: Any) -> tuple[Any, Any, Any]:
        return (moon, 0.0, 0.0)

    def axes(t: Any) -> tuple[tuple[float, float, float], ...]:
        return ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))

    return used.term(position=position, axes=axes, system=system)
