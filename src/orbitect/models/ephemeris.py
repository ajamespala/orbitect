r"""Point-mass n-body dynamics with the bodies where an ephemeris says they are.

The CR3BP and the four-body model put the bodies on circles. Here they are
where they really are at each date: the Moon on its eccentric, tilted,
Sun-perturbed orbit, the Sun in its true direction. Positions come from JPL's
DE440 ephemeris through SPICE, or from any other source of tracks.

**Equations.** The state is the spacecraft's position and velocity relative to
a central body, along axes that do not turn (ICRF, which SPICE calls J2000).
The origin is not inertial: it falls with the central body, and that
acceleration is subtracted from every pull:

.. math::

    \ddot r = -\frac{\mu_c\, r}{|r|^3}
        + \sum_j \mu_j \left( \frac{r_j - r}{|r_j - r|^3} - \frac{r_j}{|r_j|^3} \right),

with :math:`r_j(t)` the position of body :math:`j` relative to the central
body. Each bracket is a difference of nearly equal vectors when the body is
far away; it is evaluated in Battin's form, as in
:mod:`orbitect.models.bcr4bp`. The Jacobian is the sum of the bodies' gravity
gradients, :math:`-\mu\,(I/d^3 - 3\,d\,d^T/d^5)`.

**Tracks.** A model's equations have to evaluate on the optimizer's symbols as
well as on numbers, and SPICE does neither symbols nor derivatives. So when a
model is built, each body's position over the span of the flight is sampled
from the ephemeris once and fitted with Chebyshev polynomials on segments of a
few days, which is also how the ephemeris itself stores it. From then on the
model evaluates those polynomials, on numbers and on symbols alike, and the
fit error against the ephemeris is measured and reported
(:attr:`ChebyshevTrack.fit_error`). The defaults hold the Moon to well under a
millimetre.

**Units and frame.** Nondimensional in the Earth-Moon length and time units,
as everywhere else, so a CR3BP state and an ephemeris state differ by a frame
and not by units. Time is counted from the model's ``epoch``. The frame is
inertial in orientation and centered on ``center``; :meth:`EphemerisModel.synodic_frame`
gives the rotating frame of two of the bodies at any time, and with it the
way to and from CR3BP coordinates.

**What is left out.** Bodies are points: no gravity harmonics, no radiation
pressure, no relativity. Those are separate terms. Positions are geometric,
with no light-time correction, which is right for dynamics.

**Pitfalls.**

- **A model covers a span.** Outside ``[0, span]`` the tracks are not valid
  and the numeric evaluation refuses. Build the model for the whole flight,
  with margin.
- **One ephemeris at a time.** SPICE keeps a single pool of kernels for the
  whole process. Building a model loads the kernels it names and unloads any
  others, so kernels loaded by other code in the same process do not survive
  it. A model already built is not affected: it carries its own tracks.
- **Which GM.** The gravitational parameters must be the ones the ephemeris
  was built with, or the Moon's orbit and the pull that keeps it there
  disagree. The defaults are DE440's. A comparison with another tool is only
  as good as the agreement of these constants.
- **The choice of center is a small modeling choice.** The origin is taken to
  fall under the pull of the modeled point masses. The real body does not
  quite: the Moon also feels the Earth's oblateness, the planets and tides,
  about 1e-9 m/s^2 in all, and the ephemeris has it moving accordingly. So the
  same flight computed about the Earth and about the Moon differs by some 30 m
  after three days, growing with the square of the time. The Earth, whose
  motion the Moon and the Sun account for more completely, is the better
  center and the default, and it is the convention of other tools.

Reference: Park, Folkner, Williams and Boggs, "The JPL Planetary and Lunar
Ephemerides DE440 and DE441", *The Astronomical Journal* 161 (2021).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.polynomial import chebyshev
from numpy.typing import ArrayLike, NDArray

from orbitect.core.synodic import SynodicFrame, synodic_frame
from orbitect.core.systems import EARTH_MOON, System
from orbitect.core.time import Epoch
from orbitect.models.functions import is_symbolic

__all__ = [
    "DE440_GM_KM3S2",
    "ChebyshevTrack",
    "CircularTrack",
    "EphemerisModel",
    "PointMass",
    "Track",
    "spice_position",
]

#: Gravitational parameters of DE440, in km^3/s^2 (Park et al. 2021, table 2).
DE440_GM_KM3S2: dict[str, float] = {
    "SUN": 132712440041.279419,
    "EARTH": 398600.435507,
    "MOON": 4902.800118,
    "MERCURY BARYCENTER": 22031.868551,
    "VENUS BARYCENTER": 324858.592000,
    "MARS BARYCENTER": 42828.375816,
    "JUPITER BARYCENTER": 126712764.100000,
    "SATURN BARYCENTER": 37940584.841800,
}


class Track(Protocol):
    """Where a body is over time, relative to a model's central body."""

    def position(self, t: Any) -> tuple[Any, Any, Any]:
        """Position components at time ``t``, numeric or symbolic, nondimensional."""
        ...

    def velocity(self, t: float) -> NDArray[np.float64]:
        """Velocity at time ``t``, nondimensional, shape (3,)."""
        ...

    def acceleration(self, t: float) -> NDArray[np.float64]:
        """Acceleration at time ``t``, nondimensional, shape (3,)."""
        ...


@dataclass(frozen=True)
class CircularTrack:
    """A body on a circle in the x-y plane, for models with a closed form and for tests.

    Parameters
    ----------
    radius : float
        Radius of the circle, nondimensional.
    rate : float
        Angular rate, rad per time unit, counterclockwise when positive.
    phase : float
        Angle at ``t = 0``, in radians.
    """

    radius: float
    rate: float
    phase: float = 0.0

    def position(self, t: Any) -> tuple[Any, Any, Any]:
        """Position components at time ``t``, numeric or symbolic."""
        from orbitect.models.functions import cos, sin

        angle = self.phase + self.rate * t
        return self.radius * cos(angle), self.radius * sin(angle), 0.0 * t

    def velocity(self, t: float) -> NDArray[np.float64]:
        """Velocity at time ``t``, shape (3,)."""
        angle = self.phase + self.rate * t
        return self.radius * self.rate * np.array([-math.sin(angle), math.cos(angle), 0.0])

    def acceleration(self, t: float) -> NDArray[np.float64]:
        """Acceleration at time ``t``, shape (3,)."""
        angle = self.phase + self.rate * t
        return -self.radius * self.rate**2 * np.array([math.cos(angle), math.sin(angle), 0.0])


def _clenshaw(coefficients: Sequence[Any], s: Any) -> Any:
    """Evaluate a Chebyshev series at ``s`` in [-1, 1] with arithmetic only."""
    b1: Any = 0.0
    b2: Any = 0.0
    for c in reversed(coefficients[1:]):
        b1, b2 = 2.0 * s * b1 - b2 + c, b1
    return s * b1 - b2 + coefficients[0]


class ChebyshevTrack:
    """A body's position as Chebyshev polynomials on equal segments of time.

    Parameters
    ----------
    start : float
        Time at which the track begins, nondimensional.
    segment : float
        Length of each segment, nondimensional time.
    coefficients : array_like, shape (segments, degree + 1, 3)
        Chebyshev coefficients of each coordinate on each segment,
        nondimensional length.
    fit_error : float
        Largest distance between the fit and the source it was fitted to,
        over the points checked, nondimensional. Zero if not measured.

    See Also
    --------
    ChebyshevTrack.fit : build one from any function of time.
    """

    def __init__(
        self, start: float, segment: float, coefficients: ArrayLike, fit_error: float = 0.0
    ) -> None:
        c = np.array(coefficients, dtype=np.float64)
        if c.ndim != 3 or c.shape[2] != 3 or c.shape[0] < 1 or c.shape[1] < 1:
            raise ValueError(
                f"coefficients must have shape (segments, degree + 1, 3), got {c.shape}"
            )
        if not segment > 0.0:
            raise ValueError(f"segment must be positive, got {segment!r}")
        self.start = float(start)
        self.segment = float(segment)
        self.coefficients = c
        self.fit_error = float(fit_error)
        scale = 2.0 / self.segment
        self._velocity = np.stack([chebyshev.chebder(part, axis=0) * scale for part in c])
        self._acceleration = np.stack(
            [chebyshev.chebder(part, 2, axis=0) * scale**2 for part in c]
        )

    @property
    def end(self) -> float:
        """Time at which the track ends, nondimensional."""
        return float(self.start + self.segment * self.coefficients.shape[0])

    @classmethod
    def fit(
        cls,
        source: Callable[[float], ArrayLike],
        start: float,
        end: float,
        *,
        segment: float,
        degree: int = 16,
        checks: int = 5,
    ) -> ChebyshevTrack:
        """Fit a track to a function of time.

        Parameters
        ----------
        source : callable
            Returns the position, shape (3,), at a time. Called
            ``degree + 1 + checks`` times a segment.
        start, end : float
            The span to cover, nondimensional time. The track is extended to a
            whole number of segments.
        segment : float
            Length of each segment, nondimensional time. A few days suits the
            Moon.
        degree : int
            Degree of the polynomial on each segment.
        checks : int
            Points in each segment, between the fitting points, at which the
            fit is compared with the source. The largest gap is kept as
            ``fit_error``.

        Returns
        -------
        ChebyshevTrack
        """
        if not end > start:
            raise ValueError("end must be later than start")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        count = max(1, math.ceil((end - start) / segment - 1e-9))
        nodes = chebyshev.chebpts1(degree + 1)
        probes = np.linspace(-0.93, 0.93, checks) if checks > 0 else np.empty(0)
        coefficients = np.empty((count, degree + 1, 3))
        worst = 0.0
        for k in range(count):
            middle = start + (k + 0.5) * segment
            samples = np.array([source(middle + 0.5 * segment * s) for s in nodes])
            coefficients[k] = chebyshev.chebfit(nodes, samples, degree)
            for s in probes:
                truth = np.asarray(source(middle + 0.5 * segment * s), dtype=np.float64)
                gap = float(np.linalg.norm(chebyshev.chebval(s, coefficients[k]) - truth))
                worst = max(worst, gap)
        return cls(start, segment, coefficients, worst)

    def _locate(self, t: float) -> tuple[int, float]:
        """Segment index and the scaled time in [-1, 1] within it."""
        count = self.coefficients.shape[0]
        position = (float(np.real(t)) - self.start) / self.segment
        if position < -1e-9 or position > count + 1e-9:
            raise ValueError(
                f"time {float(np.real(t))!r} is outside the track's span "
                f"[{self.start!r}, {self.end!r}]"
            )
        k = min(max(math.floor(position), 0), count - 1)
        return k, 2.0 * ((t - self.start) / self.segment - k) - 1.0

    def position(self, t: Any) -> tuple[Any, Any, Any]:
        """Position components at time ``t``: a float, a complex number or a symbol.

        On a symbol every segment is evaluated and switched by a flag that is
        1 inside the segment, so the expression is valid for any time in the
        span; outside it the expression is zero.
        """
        if not is_symbolic(t):
            k, s = self._locate(t)
            c = self.coefficients[k]
            x, y, z = (_clenshaw(list(c[:, axis]), s) for axis in range(3))
            return x, y, z
        count = self.coefficients.shape[0]
        total: list[Any] = [0.0, 0.0, 0.0]
        for k in range(count):
            left = self.start + k * self.segment
            s = 2.0 * (t - left) / self.segment - 1.0
            if count == 1:
                flag: Any = 1.0
            elif k == 0:
                flag = t < left + self.segment
            elif k == count - 1:
                flag = t >= left
            else:
                flag = (t >= left) * (t < left + self.segment)
            for axis in range(3):
                series = [float(v) for v in self.coefficients[k, :, axis]]
                total[axis] = total[axis] + flag * _clenshaw(series, s)
        return total[0], total[1], total[2]

    def velocity(self, t: float) -> NDArray[np.float64]:
        """Velocity at time ``t``: the derivative of the fitted polynomials, shape (3,)."""
        k, s = self._locate(t)
        return np.asarray(chebyshev.chebval(float(s), self._velocity[k]), dtype=np.float64)

    def acceleration(self, t: float) -> NDArray[np.float64]:
        """Acceleration at time ``t``: their second derivative, shape (3,)."""
        k, s = self._locate(t)
        return np.asarray(chebyshev.chebval(float(s), self._acceleration[k]), dtype=np.float64)


@dataclass(frozen=True)
class PointMass:
    """One body of an n-body model.

    Parameters
    ----------
    name : str
        The body's name; for an ephemeris, its SPICE name.
    gm : float
        Gravitational parameter, nondimensional (LU^3/TU^2).
    track : Track or None
        Where the body is relative to the central body. None for the central
        body itself.
    """

    name: str
    gm: float
    track: Track | None = None


def _third_body(r: Sequence[Any], s: Sequence[Any], gm: float) -> tuple[Any, Any, Any]:
    """Pull of a body at ``s`` on a point at ``r``, minus its pull on the origin."""
    s2 = s[0] * s[0] + s[1] * s[1] + s[2] * s[2]
    q = (r[0] * (r[0] - 2.0 * s[0]) + r[1] * (r[1] - 2.0 * s[1]) + r[2] * (r[2] - 2.0 * s[2])) / s2
    root = (1.0 + q) ** 1.5
    f = q * (3.0 + 3.0 * q + q * q) / (1.0 + root)
    k = -gm / (s2**1.5 * root)
    return k * (r[0] + f * s[0]), k * (r[1] + f * s[1]), k * (r[2] + f * s[2])


@dataclass(frozen=True)
class EphemerisModel:
    """Unpowered point-mass n-body dynamics about a central body.

    Build one from SPICE with :meth:`from_spice`, or directly from bodies and
    tracks.

    Parameters
    ----------
    center : PointMass
        The central body; states are measured from it. Its ``track`` is None.
    others : tuple of PointMass
        The other bodies, each with a track relative to the center.
    epoch : Epoch or None
        The date of ``t = 0``, for a model tied to the calendar.
    system : System
        Units: the model's length and time units in km and s.
    frame : str
        Name of the axes the states are expressed along.
    """

    center: PointMass
    others: tuple[PointMass, ...]
    epoch: Epoch | None = None
    system: System = EARTH_MOON
    frame: str = "J2000"

    def __post_init__(self) -> None:
        if self.center.track is not None:
            raise ValueError("the central body has no track: states are measured from it")
        if not self.center.gm >= 0.0:
            raise ValueError("gm must not be negative")
        for body in self.others:
            if body.track is None:
                raise ValueError(f"{body.name} needs a track relative to the central body")
            if not body.gm >= 0.0:
                raise ValueError("gm must not be negative")

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    # --- The one interface ---------------------------------------------------------

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components.

        See :class:`~orbitect.models.base.SymbolicModel`. The same expressions
        on floats, complex numbers and CasADi symbols; :meth:`rhs` evaluates them.
        """
        r = (x[0], x[1], x[2])
        inverse_cube = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) ** -1.5
        k = -self.center.gm * inverse_cube
        acc = [k * r[0], k * r[1], k * r[2]]
        for body in self.others:
            assert body.track is not None
            pull = _third_body(r, body.track.position(t), body.gm)
            acc = [acc[0] + pull[0], acc[1] + pull[1], acc[2] + pull[2]]
        return x[3], x[4], x[5], acc[0], acc[1], acc[2]

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of a state.

        Parameters
        ----------
        t : float
            Nondimensional time from the model's epoch.
        x : array_like, shape (6,)
            Position and velocity relative to the central body, nondimensional,
            along the model's inertial axes.

        Returns
        -------
        numpy.ndarray, shape (6,)
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"x must have shape (6,), got {arr.shape}")
        return np.array(self.equations(t, list(arr)), dtype=np.float64)

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs` with respect to the state, shape (6, 6).

        The sum of the bodies' gravity gradients at the spacecraft. The pulls
        on the origin do not depend on the state.
        """
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"x must have shape (6,), got {arr.shape}")
        out = np.zeros((6, 6))
        out[0, 3] = out[1, 4] = out[2, 5] = 1.0
        gradient = np.zeros((3, 3))
        offsets = [(self.center.gm, arr[:3])]
        for body in self.others:
            assert body.track is not None
            where = np.array(body.track.position(t), dtype=np.float64)
            offsets.append((body.gm, arr[:3] - where))
        for gm, d in offsets:
            dist = math.sqrt(float(d @ d))
            gradient -= gm * (np.eye(3) / dist**3 - 3.0 * np.outer(d, d) / dist**5)
        out[3:, :3] = gradient
        return out

    # --- Bodies and frames ---------------------------------------------------------

    def body(self, name: str) -> PointMass:
        """Return a body of the model by name."""
        for candidate in (self.center, *self.others):
            if candidate.name.upper() == name.upper():
                return candidate
        raise KeyError(f"no body named {name!r} in this model")

    def body_state(self, name: str, t: float) -> NDArray[np.float64]:
        """Position and velocity of a body relative to the central body at time ``t``.

        Returns
        -------
        numpy.ndarray, shape (6,)
            Nondimensional, along the model's inertial axes. Zero for the
            central body.
        """
        body = self.body(name)
        if body.track is None:
            return np.zeros(6)
        position = np.array(body.track.position(t), dtype=np.float64)
        return np.concatenate([position, body.track.velocity(t)])

    def synodic_frame(
        self, t: float, primary: str = "EARTH", secondary: str = "MOON"
    ) -> SynodicFrame:
        """Return the rotating frame of two of the model's bodies at time ``t``.

        The frame's inertial side is this model's own: km and km/s relative to
        the central body, along its axes. So
        ``frame.to_inertial(x_rot)`` divided by the model's units is a state of
        this model. :meth:`from_rotating` and :meth:`to_rotating` do that.
        """
        length, speed = self.system.LU_km, self.system.VU_kms
        first, second = self.body_state(primary, t), self.body_state(secondary, t)
        acceleration = np.zeros(3)
        for name, sign in ((secondary, 1.0), (primary, -1.0)):
            track = self.body(name).track
            if track is not None:
                acceleration = acceleration + sign * track.acceleration(t)
        return synodic_frame(
            first[:3] * length,
            first[3:] * speed,
            second[:3] * length,
            second[3:] * speed,
            system=self.system,
            acceleration_kms2=acceleration * self.system.AU_kms2,
        )

    def from_rotating(
        self,
        x_rot: ArrayLike,
        t: float,
        *,
        units: str = "pulsating",
        primary: str = "EARTH",
        secondary: str = "MOON",
    ) -> NDArray[np.float64]:
        """Convert a CR3BP-style rotating-frame state to a state of this model.

        Parameters
        ----------
        x_rot : array_like, shape (6,)
            Nondimensional state in the rotating frame of ``primary`` and
            ``secondary``, origin at their barycenter.
        t : float
            Nondimensional time from the model's epoch.
        units : {"pulsating", "fixed"}
            How the rotating state is scaled; see :mod:`orbitect.core.synodic`.

        Returns
        -------
        numpy.ndarray, shape (6,)
            Nondimensional state of this model: relative to its central body,
            along its inertial axes.
        """
        dimensional = self.synodic_frame(t, primary, secondary).to_inertial(x_rot, units)  # type: ignore[arg-type]
        scale = np.array([self.system.LU_km] * 3 + [self.system.VU_kms] * 3)
        return np.asarray(dimensional / scale)

    def to_rotating(
        self,
        x: ArrayLike,
        t: float,
        *,
        units: str = "pulsating",
        primary: str = "EARTH",
        secondary: str = "MOON",
    ) -> NDArray[np.float64]:
        """Convert a state of this model to the rotating frame.

        The inverse of :meth:`from_rotating`, with the same settings.
        """
        scale = np.array([self.system.LU_km] * 3 + [self.system.VU_kms] * 3)
        dimensional = np.asarray(x, dtype=np.float64) * scale
        return self.synodic_frame(t, primary, secondary).to_rotating(dimensional, units)  # type: ignore[arg-type]

    def date(self, t: float) -> Epoch:
        """Return the date of nondimensional time ``t``.

        Raises
        ------
        ValueError
            For a model with no epoch.
        """
        if self.epoch is None:
            raise ValueError("this model is not tied to a date")
        return self.epoch + t * self.system.TU_s

    # --- Construction --------------------------------------------------------------

    @classmethod
    def from_spice(
        cls,
        epoch: Epoch,
        days: float,
        *,
        center: str = "EARTH",
        bodies: Sequence[str] = ("EARTH", "MOON", "SUN"),
        gm_km3s2: dict[str, float] | None = None,
        system: System = EARTH_MOON,
        segment_days: float = 4.0,
        degree: int = 16,
        margin_days: float = 1.0,
        kernels: Sequence[str] | None = None,
    ) -> EphemerisModel:
        """Build the model from SPICE kernels.

        Needs the optional ``ephemeris`` extra: ``pip install "orbitect[ephemeris]"``
        brings spiceypy and JPL's DE440 and leap-second kernels.

        Parameters
        ----------
        epoch : Epoch
            The date of ``t = 0``.
        days : float
            Span the model must cover after the epoch, in days.
        center : str
            SPICE name of the central body. One of ``bodies``.
        bodies : sequence of str
            SPICE names of every body that pulls on the spacecraft, the center
            included.
        gm_km3s2 : dict, optional
            Gravitational parameter of each body, in km^3/s^2. Defaults to
            DE440's for the bodies it lists.
        system : System
            The model's length and time units.
        segment_days, degree : float, int
            Length of each fitted segment and the degree of its polynomials.
            Four days and degree 16 hold the Moon to under a millimetre.
        margin_days : float
            Extra coverage before the epoch and after the span, in days.
        kernels : sequence of str, optional
            Paths of SPICE kernels to load. Defaults to the DE440 and
            leap-second kernels from the ``naif-de440`` and
            ``naif-leapseconds`` packages.

        Returns
        -------
        EphemerisModel
            Its states are relative to ``center``, along J2000 (ICRF) axes.
        """
        names = [name.upper() for name in bodies]
        if center.upper() not in names:
            raise ValueError(f"the center, {center!r}, must be one of the bodies")
        if not days > 0.0:
            raise ValueError("days must be positive")
        known = dict(DE440_GM_KM3S2)
        known.update({k.upper(): v for k, v in (gm_km3s2 or {}).items()})
        missing = [name for name in names if name not in known]
        if missing:
            raise ValueError(f"no gravitational parameter for {missing}; pass gm_km3s2")
        unit_gm = system.LU_km**3 / system.TU_s**2
        day = 86400.0 / system.TU_s
        start, end = -margin_days * day, (days + margin_days) * day
        others = []
        for name in names:
            if name == center.upper():
                continue

            def source(t: float, name: str = name) -> NDArray[np.float64]:
                seconds = epoch.tdb + t * system.TU_s
                return spice_position(name, seconds, center, kernels) / system.LU_km

            track = ChebyshevTrack.fit(
                source, start, end, segment=segment_days * day, degree=degree
            )
            others.append(PointMass(name, known[name] / unit_gm, track))
        return cls(
            center=PointMass(center.upper(), known[center.upper()] / unit_gm),
            others=tuple(others),
            epoch=epoch,
            system=system,
            frame="J2000",
        )


_LOADED: tuple[str, ...] = ()


def _load(kernels: Sequence[str] | None) -> Any:
    """Import spiceypy and make the given kernels the only ones loaded.

    SPICE keeps one pool of kernels for the whole process, and a later kernel
    overrides an earlier one. Two models built on different ephemerides would
    otherwise read each other's, so the pool is cleared whenever the set asked
    for differs from the set that is loaded.
    """
    global _LOADED
    try:
        import spiceypy
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            'SPICE is an optional dependency: pip install "orbitect[ephemeris]"'
        ) from error
    if kernels is None:
        try:
            import naif_de440
            import naif_leapseconds
        except ImportError as error:  # pragma: no cover
            raise ImportError(
                "no kernels given and the naif-de440 and naif-leapseconds packages are "
                'not installed: pip install "orbitect[ephemeris]"'
            ) from error
        kernels = [naif_leapseconds.leapseconds, naif_de440.de440]
    wanted = tuple(str(path) for path in kernels)
    # Other code may have cleared or added to the pool since: count what is there.
    if wanted != _LOADED or spiceypy.ktotal("ALL") != len(wanted):
        spiceypy.kclear()
        for path in wanted:
            spiceypy.furnsh(path)
        _LOADED = wanted
    return spiceypy


def spice_position(
    body: str, tdb_seconds: float, center: str = "EARTH", kernels: Sequence[str] | None = None
) -> NDArray[np.float64]:
    """Position of a body from SPICE, geometric, along J2000 axes.

    Parameters
    ----------
    body, center : str
        SPICE names, such as ``"MOON"`` and ``"EARTH"``.
    tdb_seconds : float
        TDB seconds past J2000: an :class:`~orbitect.core.time.Epoch`'s ``tdb``.
    kernels : sequence of str, optional
        Kernel files to load first; see :meth:`EphemerisModel.from_spice`.

    Returns
    -------
    numpy.ndarray, shape (3,)
        In km.
    """
    spiceypy = _load(kernels)
    position, _ = spiceypy.spkpos(body, float(tdb_seconds), "J2000", "NONE", center)
    return np.asarray(position, dtype=np.float64)
