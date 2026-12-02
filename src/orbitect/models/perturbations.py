r"""Forces beyond point-mass gravity, added to any model: sunlight and gravity harmonics.

:class:`Perturbed` wraps a ballistic model and adds accelerations to it. Each
added term writes its acceleration once, on scalar components, so the result
is still one model for the propagator and the optimizer. The Jacobian of the
terms comes from CasADi's automatic differentiation of those same expressions,
and is tested against finite differences.

**Solar radiation pressure.** Sunlight carries momentum. At one astronomical
unit it presses on a surface facing it with :math:`P_\odot = S/c =
4.54\times10^{-6}` N/m^2, where :math:`S = 1361` W/m^2 is the solar
constant. For a spacecraft treated as a sphere (the cannonball model),

.. math::

    a = \nu\; P_\odot \left(\frac{1\,\mathrm{AU}}{d}\right)^{2} C_R\,
        \frac{A}{m}\;\hat d ,

with :math:`d` the vector from the Sun to the spacecraft, :math:`A/m` its
area-to-mass ratio, :math:`C_R` between 1 (absorbs everything) and 2 (a
perfect mirror), and :math:`\nu` the fraction of the Sun's disk that is
visible. For 0.01 m^2/kg and :math:`C_R = 1.3` this is 6e-8 m/s^2: small, but
it never averages out, and near a libration point it is of the size of what
station-keeping fights.

**Shadow.** Behind a body the sunlight is cut. The body's shadow is a cone:
at a distance :math:`\ell` behind the body along the line from the Sun, the
umbra has radius :math:`r_u = R_b - \ell\,(R_s - R_b)/D` and the penumbra
:math:`r_p = R_b + \ell\,(R_s + R_b)/D`, with :math:`R_s, R_b` the radii of
the Sun and the body and :math:`D` their distance. A spacecraft at distance
:math:`\rho` from the axis is in full shadow inside :math:`r_u`, in full
sunlight outside :math:`r_p`, and between them the Sun's disk is partly
covered. :func:`shadow_factor` joins the two with the compact smooth step of
:mod:`orbitect.models.smooth` across the penumbra's true width, so
:math:`\nu` is exactly 0 and 1 where it should be and has two continuous
derivatives between. An optimizer can then move an eclipse instead of
tripping over it.

**Gravity harmonics.** A body that is not a sphere pulls unevenly. Its
potential outside the body is the series

.. math::

    U = \frac{GM}{r} \sum_{n=0}^{N} \sum_{m=0}^{n} \left(\frac{R}{r}\right)^{n}
        P_{nm}(\sin\phi)\,\bigl(C_{nm}\cos m\lambda + S_{nm}\sin m\lambda\bigr)

in the body's own rotating axes, with latitude :math:`\phi` and longitude
:math:`\lambda`. :math:`C_{00} = 1` is the point mass; :math:`C_{20} = -J_2`
is the oblateness; the Moon's :math:`C_{22}`, the elongation of its figure
toward the Earth, is an eighth of its :math:`J_2`, far larger in proportion
than the Earth's. The acceleration is evaluated by Cunningham's recursion,
which needs no trigonometry and no latitude, so it has no trouble at the
poles and runs on symbols.

**Pitfalls.**

- **Normalization.** Published coefficient sets are almost always fully
  normalized; the recursion here takes unnormalized ones.
  :func:`unnormalized` converts. Mixing them up is wrong by factors of 2 to
  10 in the low degrees, and nothing fails loudly.
- **The body's axes.** Tesseral terms (:math:`m > 0`) turn with the body.
  The orientation is an input, and an error in it is an error in the force.
- **Shadow width.** Close behind a body the true penumbra is thin, and a step
  that thin is a wall to a gradient-based solver. ``min_width`` sets the
  least width the smooth shadow may have.
- **A cannonball is not a spacecraft.** Real vehicles have panels that turn.
  The model is right to tens of percent, and the error is systematic.

Reference: Montenbruck and Gill, *Satellite Orbits* (2000), sections 3.2 and
3.4.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.bodies import AU_KM, SUN
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.base import SymbolicModel
from orbitect.models.functions import sqrt
from orbitect.models.smooth import smooth_step

__all__ = [
    "SOLAR_PRESSURE_1AU_NM2",
    "GravityHarmonics",
    "Perturbed",
    "Shadow",
    "SolarRadiationPressure",
    "Term",
    "shadow_factor",
    "unnormalized",
]

#: Radiation pressure of sunlight at 1 AU on an absorbing surface, in N/m^2:
#: the solar constant, 1361 W/m^2, over the speed of light.
SOLAR_PRESSURE_1AU_NM2 = 1361.0 / 299792458.0

#: A callable giving a position at a time, on numbers and symbols alike.
Position = Callable[[Any], tuple[Any, Any, Any]]


class Term(Protocol):
    """An acceleration added to a model."""

    def acceleration(self, t: Any, x: Sequence[Any]) -> tuple[Any, Any, Any]:
        """Acceleration components at time ``t`` and state ``x``, numeric or symbolic."""
        ...


def _origin(t: Any) -> tuple[Any, Any, Any]:
    return 0.0, 0.0, 0.0


class Perturbed:
    """A ballistic model with extra accelerations added.

    Parameters
    ----------
    model : SymbolicModel
        The base model, with state ``[x, y, z, vx, vy, vz]``.
    terms : sequence of Term
        Accelerations to add, each in the base model's frame and units.
    compiled : bool
        Evaluate the terms' acceleration on numbers through the same compiled
        expression the optimizer uses, instead of running their Python code.
        The values are the same. It is far faster for a term with thousands of
        operations, such as a gravity field of high degree, and slower for a
        model whose tracks cover years, where the compiled form evaluates
        every segment.

    Notes
    -----
    Attributes of the base model that this class does not define, such as
    ``jacobi_constant`` or ``from_rotating``, are passed through to it.
    """

    def __init__(
        self, model: SymbolicModel, terms: Sequence[Term], *, compiled: bool = False
    ) -> None:
        if model.state_dim != 6:
            raise ValueError("the base model must have a position and velocity state")
        self.model = model
        self.terms = tuple(terms)
        self.compiled = compiled
        t = ca.SX.sym("t")
        x = ca.SX.sym("x", 6)
        extra = ca.vertcat(*self._extra(t, [x[i] for i in range(6)]))
        self._gradient = ca.Function("gradient", [t, x], [ca.jacobian(extra, x)])
        self._value = ca.Function("value", [t, x], [extra])

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name in ("model", "terms", "compiled"):
            raise AttributeError(name)
        return getattr(self.model, name)

    @property
    def state_dim(self) -> int:
        """Number of state components: position and velocity."""
        return 6

    def _extra(self, t: Any, x: Sequence[Any]) -> tuple[Any, Any, Any]:
        total: list[Any] = [0.0, 0.0, 0.0]
        for term in self.terms:
            a = term.acceleration(t, x)
            total = [total[0] + a[0], total[1] + a[1], total[2] + a[2]]
        return total[0], total[1], total[2]

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components: the base model's plus every term."""
        base = self.model.equations(t, x)
        extra = self._extra(t, x)
        return (
            base[0],
            base[1],
            base[2],
            base[3] + extra[0],
            base[4] + extra[1],
            base[5] + extra[2],
        )

    def rhs(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Time derivative of a state, in the base model's frame and units."""
        arr = np.asarray(x, dtype=np.float64)
        out = np.array(self.model.rhs(t, arr), dtype=np.float64)
        if self.compiled:
            out[3:] += np.array(self._value(t, arr)).ravel()
        else:
            out[3:] += np.array(self._extra(t, list(arr)), dtype=np.float64)
        return out

    def jacobian(self, t: float, x: ArrayLike) -> NDArray[np.float64]:
        """Jacobian of :meth:`rhs`: the base model's plus the terms'.

        The terms' part is CasADi's automatic derivative of their expressions.
        """
        arr = np.asarray(x, dtype=np.float64)
        out = np.array(self.model.jacobian(t, arr), dtype=np.float64)
        out[3:, :] += np.array(self._gradient(t, arr))
        return out


# --- Shadow -----------------------------------------------------------------------------


def shadow_factor(
    r: Sequence[Any],
    body: Sequence[Any],
    sun: Sequence[Any],
    body_radius: float,
    sun_radius: float,
    min_width: float,
) -> Any:
    """Fraction of sunlight that reaches a point behind a body, from 0 to 1.

    Parameters
    ----------
    r, body, sun : sequences of 3 scalars
        Positions of the spacecraft, the shadowing body and the Sun, in one
        frame and one length unit, numeric or symbolic.
    body_radius, sun_radius : float
        Radii of the body and the Sun, in the same unit.
    min_width : float
        Least half-width of the transition from shadow to light, in the same
        unit. The true penumbra narrows to nothing at the body; this keeps the
        edge smooth there.

    Returns
    -------
    scalar
        0 in the umbra, 1 in full sunlight, a smooth rise across the penumbra.
        Exactly 1 on the sunward side.
    """
    ux, uy, uz = sun[0] - body[0], sun[1] - body[1], sun[2] - body[2]
    distance = sqrt(ux * ux + uy * uy + uz * uz)
    sx, sy, sz = r[0] - body[0], r[1] - body[1], r[2] - body[2]
    # Distance behind the body along the Sun's line, and distance from that line.
    behind = -(sx * ux + sy * uy + sz * uz) / distance
    off_axis = sqrt(sx * sx + sy * sy + sz * sz - behind * behind + (1e-9 * body_radius) ** 2)
    # The cone's edges at that depth: the middle of the penumbra, and its half-width.
    middle = body_radius + behind * body_radius / distance
    half = behind * sun_radius / distance
    half = sqrt(half * half + min_width * min_width)
    lit = smooth_step(off_axis - middle, half, compact=True)
    # In front of the body nothing is shadowed.
    in_back = smooth_step(behind, min_width, compact=True)
    return 1.0 - (1.0 - lit) * in_back


@dataclass(frozen=True)
class Shadow:
    """A body that can block the Sun.

    Parameters
    ----------
    radius : float
        The body's radius, nondimensional.
    position : callable, optional
        Position of the body at a time, as three components, on numbers and
        symbols alike; a track's ``position`` will do. Defaults to the origin.
    min_width : float
        Least half-width of the shadow's edge, nondimensional; see
        :func:`shadow_factor`. The default is 10 km in Earth-Moon units.
    """

    radius: float
    position: Position = _origin
    min_width: float = 10.0 / EARTH_MOON.LU_km


@dataclass(frozen=True)
class SolarRadiationPressure:
    """Sunlight pushing on a spacecraft treated as a sphere.

    Parameters
    ----------
    sun : callable
        Position of the Sun at a time, as three components in the model's
        frame and length unit, on numbers and symbols alike.
    area_to_mass_m2kg : float
        Area facing the Sun over the spacecraft's mass, in m^2/kg.
    reflectivity : float
        The coefficient :math:`C_R`: 1 for a surface that absorbs, 2 for a
        perfect mirror. Dimensionless.
    shadows : sequence of Shadow
        Bodies that can block the Sun. None by default: always in sunlight.
    system : System
        The model's units.
    pressure_1au_nm2 : float
        Radiation pressure at 1 AU, in N/m^2.
    sun_radius_km : float
        The Sun's radius, for the width of the penumbra.
    """

    sun: Position
    area_to_mass_m2kg: float
    reflectivity: float = 1.3
    shadows: Sequence[Shadow] = ()
    system: System = EARTH_MOON
    pressure_1au_nm2: float = SOLAR_PRESSURE_1AU_NM2
    sun_radius_km: float = SUN.radius_km
    _strength: float = field(init=False, repr=False, default=0.0)

    def __post_init__(self) -> None:
        if not self.area_to_mass_m2kg >= 0.0:
            raise ValueError("area_to_mass_m2kg must not be negative")
        if not 0.0 <= self.reflectivity <= 2.0:
            raise ValueError("reflectivity must be between 0 and 2")
        # Acceleration at 1 AU in m/s^2, then in the model's units, times AU^2
        # so that dividing by the squared distance gives the inverse-square law.
        at_1au = self.pressure_1au_nm2 * self.reflectivity * self.area_to_mass_m2kg
        nondimensional = at_1au * 1e-3 / self.system.AU_kms2
        object.__setattr__(self, "_strength", nondimensional * (AU_KM / self.system.LU_km) ** 2)

    def sunlight(self, t: Any, x: Sequence[Any]) -> Any:
        """Fraction of sunlight reaching the spacecraft, from 0 to 1."""
        sun = self.sun(t)
        fraction: Any = 1.0
        for shadow in self.shadows:
            fraction = fraction * shadow_factor(
                x[:3],
                shadow.position(t),
                sun,
                shadow.radius,
                self.sun_radius_km / self.system.LU_km,
                shadow.min_width,
            )
        return fraction

    def acceleration(self, t: Any, x: Sequence[Any]) -> tuple[Any, Any, Any]:
        """Acceleration away from the Sun, nondimensional, in the model's frame."""
        sun = self.sun(t)
        dx, dy, dz = x[0] - sun[0], x[1] - sun[1], x[2] - sun[2]
        k = self._strength * self.sunlight(t, x) * (dx * dx + dy * dy + dz * dz) ** -1.5
        return k * dx, k * dy, k * dz

    @property
    def acceleration_1au_ms2(self) -> float:
        """Size of the acceleration in full sunlight at 1 AU, in m/s^2."""
        return self.pressure_1au_nm2 * self.reflectivity * self.area_to_mass_m2kg


# --- Gravity harmonics --------------------------------------------------------------------


def unnormalized(
    c_bar: ArrayLike, s_bar: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Convert fully normalized harmonic coefficients to unnormalized ones.

    :math:`C_{nm} = N_{nm}\,\bar C_{nm}` with

    .. math::

        N_{nm} = \sqrt{\frac{(n - m)!\,(2n + 1)\,(2 - \delta_{0m})}{(n + m)!}} .

    Parameters
    ----------
    c_bar, s_bar : array_like, shape (N + 1, N + 1)
        Normalized coefficients, indexed ``[n, m]``; entries with ``m > n``
        are ignored.

    Returns
    -------
    tuple of numpy.ndarray
        The unnormalized ``C`` and ``S``, same shape.
    """
    c = np.array(c_bar, dtype=np.float64)
    s = np.array(s_bar, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or s.shape != c.shape:
        raise ValueError("coefficients must be two square arrays of the same shape")
    for n in range(c.shape[0]):
        for m in range(c.shape[1]):
            if m > n:
                c[n, m] = s[n, m] = 0.0
                continue
            factor = math.sqrt(
                math.factorial(n - m) * (2 * n + 1) * (1 if m == 0 else 2) / math.factorial(n + m)
            )
            c[n, m] *= factor
            s[n, m] *= factor
    return c, s


def _fixed_axes(t: Any) -> tuple[tuple[float, float, float], ...]:
    return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)


@dataclass(frozen=True)
class GravityHarmonics:
    """The pull of a body's uneven mass, beyond its point-mass term.

    Parameters
    ----------
    gm : float
        The body's gravitational parameter, nondimensional.
    radius : float
        Reference radius of the coefficients, nondimensional.
    c, s : array_like, shape (N + 1, N + 1)
        Unnormalized coefficients ``C[n, m]`` and ``S[n, m]``. The point-mass
        term ``C[0, 0]`` is ignored: the base model has it.
    position : callable, optional
        Position of the body at a time, three components, on numbers and
        symbols. Defaults to the origin.
    axes : callable, optional
        The body's own axes at a time: three rows, each the components of one
        body axis in the model's frame, on numbers and symbols. Defaults to
        the model's axes, which is right for zonal terms about the model's z.
    """

    gm: float
    radius: float
    c: ArrayLike
    s: ArrayLike
    position: Position = _origin
    axes: Callable[[Any], Sequence[Sequence[Any]]] = _fixed_axes

    def __post_init__(self) -> None:
        c = np.array(self.c, dtype=np.float64)
        s = np.array(self.s, dtype=np.float64)
        if c.ndim != 2 or c.shape[0] != c.shape[1] or s.shape != c.shape:
            raise ValueError("c and s must be two square arrays of the same shape")
        if not (self.gm > 0.0 and self.radius > 0.0):
            raise ValueError("gm and radius must be positive")
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "s", s)

    @classmethod
    def oblate(cls, gm: float, radius: float, j2: float, **settings: Any) -> GravityHarmonics:
        """Build the term for oblateness alone: ``C[2, 0] = -j2``."""
        c = np.zeros((3, 3))
        c[2, 0] = -j2
        return cls(gm, radius, c, np.zeros((3, 3)), **settings)

    def body_acceleration(self, px: Any, py: Any, pz: Any) -> tuple[Any, Any, Any]:
        """Acceleration in the body's own axes at a body-fixed position.

        Cunningham's recursion for the functions :math:`V_{nm}, W_{nm}`, then
        the sums of Montenbruck and Gill, equation 3.33.
        """
        c, s = np.asarray(self.c), np.asarray(self.s)
        degree = c.shape[0] - 1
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
                V[m][m] = (2 * m - 1) * (x0 * V[m - 1][m - 1] - y0 * W[m - 1][m - 1])
                W[m][m] = (2 * m - 1) * (x0 * W[m - 1][m - 1] + y0 * V[m - 1][m - 1])
            for n in range(m + 1, size + 1):
                a = (2 * n - 1) / (n - m)
                V[n][m] = a * z0 * V[n - 1][m]
                W[n][m] = a * z0 * W[n - 1][m]
                if n - 2 >= m:
                    b = (n + m - 1) / (n - m)
                    V[n][m] = V[n][m] - b * rho * V[n - 2][m]
                    W[n][m] = W[n][m] - b * rho * W[n - 2][m]
        ax: Any = 0.0
        ay: Any = 0.0
        az: Any = 0.0
        for n in range(1, degree + 1):
            for m in range(n + 1):
                cnm, snm = float(c[n, m]), float(s[n, m])
                if cnm == 0.0 and snm == 0.0:
                    continue
                if m == 0:
                    ax = ax - cnm * V[n + 1][1]
                    ay = ay - cnm * W[n + 1][1]
                else:
                    ratio = (n - m + 2) * (n - m + 1)
                    ax = ax + 0.5 * (
                        -cnm * V[n + 1][m + 1]
                        - snm * W[n + 1][m + 1]
                        + ratio * (cnm * V[n + 1][m - 1] + snm * W[n + 1][m - 1])
                    )
                    ay = ay + 0.5 * (
                        -cnm * W[n + 1][m + 1]
                        + snm * V[n + 1][m + 1]
                        + ratio * (-cnm * W[n + 1][m - 1] + snm * V[n + 1][m - 1])
                    )
                az = az + (n - m + 1) * (-cnm * V[n + 1][m] - snm * W[n + 1][m])
        k = self.gm / (R * R)
        return k * ax, k * ay, k * az

    def potential(self, px: float, py: float, pz: float) -> float:
        """Return the terms' potential at a body-fixed position, nondimensional.

        Positive where the pull is stronger than a point mass's, so the
        acceleration is its gradient. Used to check the acceleration.
        """
        c, s = np.asarray(self.c), np.asarray(self.s)
        degree = c.shape[0] - 1
        r = math.sqrt(px * px + py * py + pz * pz)
        sin_lat = pz / r
        longitude = math.atan2(py, px)
        from scipy.special import lpmv

        total = 0.0
        for n in range(1, degree + 1):
            for m in range(n + 1):
                # SciPy includes the Condon-Shortley phase; geodesy does not.
                legendre = (-1) ** m * float(lpmv(m, n, sin_lat))
                wave = c[n, m] * math.cos(m * longitude) + s[n, m] * math.sin(m * longitude)
                total += (self.radius / r) ** n * legendre * wave
        return self.gm / r * total

    def acceleration(self, t: Any, x: Sequence[Any]) -> tuple[Any, Any, Any]:
        """Acceleration in the model's frame, nondimensional."""
        center = self.position(t)
        e1, e2, e3 = self.axes(t)
        d = (x[0] - center[0], x[1] - center[1], x[2] - center[2])
        # Into the body's axes, the recursion, and back out.
        local = [axis[0] * d[0] + axis[1] * d[1] + axis[2] * d[2] for axis in (e1, e2, e3)]
        bx, by, bz = self.body_acceleration(local[0], local[1], local[2])
        return (
            e1[0] * bx + e2[0] * by + e3[0] * bz,
            e1[1] * bx + e2[1] * by + e3[1] * bz,
            e1[2] * bx + e2[2] * by + e3[2] * bz,
        )
