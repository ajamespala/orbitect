"""Conversion between position and velocity and classical orbital elements.

Works for elliptic and hyperbolic orbits in any consistent units. Angles are in
radians. Where an angle is undefined it is set by convention:

* Equatorial orbit (no node): ``raan = 0`` and ``argp`` is measured from the x-axis.
* Circular orbit (no periapsis): ``argp = 0`` and ``nu`` is measured from the node
  (or from the x-axis when the orbit is also equatorial).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Elements", "from_elements", "to_elements"]

# Below these, eccentricity and inclination are treated as exactly zero.
_SMALL = 1e-11


@dataclass(frozen=True, slots=True)
class Elements:
    """Classical orbital elements.

    Attributes
    ----------
    a : float
        Semi-major axis, in the length unit of the state. Negative for hyperbolas.
    e : float
        Eccentricity.
    i : float
        Inclination, rad, in ``[0, pi]``.
    raan : float
        Right ascension of the ascending node, rad, in ``[0, 2 pi)``.
    argp : float
        Argument of periapsis, rad, in ``[0, 2 pi)``.
    nu : float
        True anomaly, rad, in ``[0, 2 pi)``.
    """

    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float


def _angle(cos_value: float, flip: bool) -> float:
    angle = math.acos(max(-1.0, min(1.0, cos_value)))
    return (2.0 * math.pi - angle) % (2.0 * math.pi) if flip else angle


def to_elements(r: ArrayLike, v: ArrayLike, mu: float) -> Elements:
    """Convert position and velocity to classical elements.

    Parameters
    ----------
    r, v : array_like
        Inertial position and velocity, shape (3,), in consistent units.
    mu : float
        Gravitational parameter in the same units.

    Raises
    ------
    ValueError
        For rectilinear motion (no angular momentum) or a parabolic orbit, whose
        semi-major axis is infinite.
    """
    rv = np.asarray(r, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64)
    rn = float(np.linalg.norm(rv))
    h = np.cross(rv, vv)
    hn = float(np.linalg.norm(h))
    if hn <= _SMALL * rn * float(np.linalg.norm(vv)):
        raise ValueError("rectilinear motion has no orbital plane")

    e_vec = np.cross(vv, h) / mu - rv / rn
    e = float(np.linalg.norm(e_vec))
    energy = 0.5 * float(vv @ vv) - mu / rn
    if abs(energy) * rn / mu < _SMALL:
        raise ValueError("parabolic orbit: semi-major axis is infinite")
    a = -mu / (2.0 * energy)

    i = math.acos(max(-1.0, min(1.0, h[2] / hn)))
    node = np.array([-h[1], h[0], 0.0])
    nn = float(np.linalg.norm(node))
    equatorial = nn <= _SMALL * hn
    circular = e <= _SMALL
    retrograde_equatorial = equatorial and h[2] < 0.0

    raan = 0.0 if equatorial else _angle(node[0] / nn, node[1] < 0.0)
    if circular:
        argp = 0.0
        if equatorial:
            nu = _angle(rv[0] / rn, (rv[1] < 0.0) != retrograde_equatorial)
        else:
            nu = _angle(float(node @ rv) / (nn * rn), rv[2] < 0.0)
    else:
        if equatorial:
            argp = _angle(e_vec[0] / e, (e_vec[1] < 0.0) != retrograde_equatorial)
        else:
            argp = _angle(float(node @ e_vec) / (nn * e), e_vec[2] < 0.0)
        nu = _angle(float(e_vec @ rv) / (e * rn), float(rv @ vv) < 0.0)
    return Elements(a=a, e=0.0 if circular else e, i=i, raan=raan, argp=argp, nu=nu)


def from_elements(
    elements: Elements, mu: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Convert classical elements to inertial position and velocity.

    Parameters
    ----------
    elements : Elements
        Classical elements; angles in rad.
    mu : float
        Gravitational parameter in the units of ``elements.a``.

    Returns
    -------
    r, v : numpy.ndarray
        Position and velocity, shape (3,).
    """
    a, e = elements.a, elements.e
    p = a * (1.0 - e * e)
    if p <= 0.0:
        raise ValueError("a and e do not describe an ellipse or hyperbola")
    cnu, snu = math.cos(elements.nu), math.sin(elements.nu)
    if 1.0 + e * cnu <= 0.0:
        raise ValueError("true anomaly is beyond the hyperbola's asymptote")
    radius = p / (1.0 + e * cnu)
    speed = math.sqrt(mu / p)
    r_pf = np.array([radius * cnu, radius * snu, 0.0])
    v_pf = np.array([-speed * snu, speed * (e + cnu), 0.0])

    co, so = math.cos(elements.raan), math.sin(elements.raan)
    cw, sw = math.cos(elements.argp), math.sin(elements.argp)
    ci, si = math.cos(elements.i), math.sin(elements.i)
    rotation = np.array(
        [
            [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
            [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
            [sw * si, cw * si, ci],
        ]
    )
    return rotation @ r_pf, rotation @ v_pf
