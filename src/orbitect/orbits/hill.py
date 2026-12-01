r"""Hill regions and zero-velocity surfaces: where a coasting spacecraft cannot go.

The Jacobi constant of unpowered motion in the CR3BP is
:math:`C = 2\,\Omega(x, y, z) - v^2`, with :math:`\Omega` the pseudo-potential
of :mod:`orbitect.models.cr3bp`. A speed cannot be imaginary, so a spacecraft
with Jacobi constant :math:`C` can only be where

.. math::

    2\,\Omega(x, y, z) \ge C .

That set is its *Hill region*. Its boundary, where the speed would be exactly
zero, is the *zero-velocity surface* :math:`2\Omega = C`. Nothing has to be
integrated to draw it: it is a level set of a function of position, and it
bounds every trajectory with that Jacobi constant for all time.

The surface changes shape at the libration points, which are the stationary
points of :math:`\Omega`. Lowering :math:`C` from a large value:

* above :math:`C_{L1}` the region is three separate rooms: around the larger
  body, around the smaller one, and far outside. A spacecraft stays in its room;
* at :math:`C_{L1}` a neck opens between the two bodies;
* at :math:`C_{L2}` a second neck opens behind the smaller body, and a
  spacecraft can leave the system;
* at :math:`C_{L3}` the forbidden region breaks behind the larger body too;
* at :math:`C_{L4} = C_{L5}` it leaves the orbital plane altogether.

In three dimensions it never vanishes. Far along the axis the system turns
about, :math:`\Omega` falls to zero, so for any positive :math:`C` a column
around that axis, above and below the plane, stays out of reach.

:func:`gateways` gives the Jacobi constants at which each neck opens and
:func:`open_gateways` says which are open; :func:`speed` gives the speed a
spacecraft must have at a point; :func:`zero_velocity_curve` and
:func:`zero_velocity_surface` trace the boundary in a plane and in space.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.cr3bp import CR3BP, eom, pseudo_potential

__all__ = [
    "ZeroVelocitySurface",
    "gateways",
    "open_gateways",
    "speed",
    "zero_velocity_curve",
    "zero_velocity_surface",
]

_NAMES = ("L1", "L2", "L3", "L4", "L5")

# The six tetrahedra a cube splits into, as corners numbered by their offsets
# (i, j, k) read as a binary number 4i + 2j + k. All six share the diagonal 0-7.
_TETRAHEDRA = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)


def gateways(model: CR3BP) -> dict[str, float]:
    """Jacobi constant of each libration point: where the Hill region changes shape.

    A spacecraft with a Jacobi constant *below* a point's value can pass that
    point; above it, the way is shut.

    Returns
    -------
    dict
        ``"L1"`` to ``"L5"``, largest first. The values at L4 and L5 are equal.
    """
    points = model.lagrange_points()
    return {
        name: float(2.0 * pseudo_potential(point, model.mu))
        for name, point in zip(_NAMES, points, strict=True)
    }


def open_gateways(model: CR3BP, jacobi: float) -> dict[str, bool]:
    """Say which libration points a spacecraft with a given Jacobi constant can pass.

    Parameters
    ----------
    model : CR3BP
        The three-body model.
    jacobi : float
        Jacobi constant of the spacecraft.

    Returns
    -------
    dict
        ``"L1"`` to ``"L5"``, each True if the point lies inside the Hill
        region. L1 open joins the two bodies; L2 open lets a spacecraft near the
        smaller body leave the system; L3 open lets one near the larger body
        leave on the far side.
    """
    return {name: bool(jacobi < value) for name, value in gateways(model).items()}


def speed(model: CR3BP, positions: ArrayLike, jacobi: float) -> NDArray[np.float64]:
    r"""Speed in the rotating frame of a spacecraft at given positions.

    The Jacobi constant fixes it: :math:`v = \sqrt{2\Omega - C}`.

    Parameters
    ----------
    model : CR3BP
        The three-body model.
    positions : array_like, shape (..., 3)
        Positions in the rotating frame, nondimensional.
    jacobi : float
        Jacobi constant of the spacecraft.

    Returns
    -------
    numpy.ndarray
        Shape (...), nondimensional. NaN where the spacecraft cannot be.
    """
    margin = 2.0 * pseudo_potential(positions, model.mu) - jacobi
    with np.errstate(invalid="ignore"):
        result: NDArray[np.float64] = np.sqrt(np.where(margin >= 0.0, margin, np.nan))
    return result


def _field(model: CR3BP, positions: NDArray[np.float64], jacobi: float) -> NDArray[np.float64]:
    """Twice the pseudo-potential minus the Jacobi constant: positive where motion is allowed."""
    result: NDArray[np.float64] = 2.0 * pseudo_potential(positions, model.mu) - jacobi
    return result


def _onto_surface(
    model: CR3BP, points: NDArray[np.float64], jacobi: float, free: list[int]
) -> NDArray[np.float64]:
    """Move points onto the surface along the potential's gradient, within given axes."""
    moved = np.array(points, dtype=np.float64)
    if moved.size == 0:
        return moved
    for _ in range(4):
        value = _field(model, moved, jacobi)
        # The gradient of the pseudo-potential is the model's own acceleration
        # at rest in the rotating frame.
        rest = np.concatenate([moved, np.zeros_like(moved)], axis=-1)
        slope = 2.0 * eom(0.0, rest, model.mu)[..., 3:]
        slope[:, [axis for axis in range(3) if axis not in free]] = 0.0
        size = np.sum(slope * slope, axis=1)
        step = np.where(size > 0.0, value / np.where(size > 0.0, size, 1.0), 0.0)
        moved -= step[:, None] * slope
    return moved


def zero_velocity_curve(
    model: CR3BP,
    jacobi: float,
    *,
    plane: str = "xy",
    offset: float = 0.0,
    bounds: tuple[float, float, float, float] = (-1.5, 1.5, -1.5, 1.5),
    samples: int = 241,
) -> list[NDArray[np.float64]]:
    """Trace the zero-velocity curves in a plane.

    Parameters
    ----------
    model : CR3BP
        The three-body model.
    jacobi : float
        Jacobi constant of the spacecraft.
    plane : {"xy", "xz", "yz"}
        The plane to cut the surface with.
    offset : float
        Value of the third coordinate on that plane, nondimensional.
    bounds : (float, float, float, float)
        Lowest and highest value of the plane's first coordinate, then of its
        second, nondimensional.
    samples : int
        Grid points along each side. The curves are found on this grid and each
        point is then moved onto the surface exactly.

    Returns
    -------
    list of numpy.ndarray
        One array of positions per curve, shape (k, 3), in order along it. A
        closed curve ends where it starts. Empty if the surface does not cross
        the plane within the bounds.
    """
    if plane not in ("xy", "xz", "yz"):
        raise ValueError("plane must be 'xy', 'xz' or 'yz'")
    if samples < 3:
        raise ValueError("samples must be at least 3")
    first, second = ("xyz".index(letter) for letter in plane)
    third = 3 - first - second
    a = np.linspace(bounds[0], bounds[1], samples)
    b = np.linspace(bounds[2], bounds[3], samples)
    grid = np.zeros((samples, samples, 3))
    grid[..., first] = a[:, None]
    grid[..., second] = b[None, :]
    grid[..., third] = offset
    value = _field(model, grid, jacobi)

    def crossing(p: NDArray[np.intp], q: NDArray[np.intp]) -> NDArray[np.float64]:
        """Points where the field changes sign on grid edges from p to q, by indices."""
        fp, fq = value[p[:, 0], p[:, 1]], value[q[:, 0], q[:, 1]]
        t = fp / (fp - fq)
        start, end = grid[p[:, 0], p[:, 1]], grid[q[:, 0], q[:, 1]]
        found: NDArray[np.float64] = start + t[:, None] * (end - start)
        return found

    # Marching squares with each cell cut into two triangles, which leaves no
    # ambiguous cases: a triangle is crossed in exactly two edges or none.
    rows_i, rows_j = np.meshgrid(np.arange(samples - 1), np.arange(samples - 1), indexing="ij")
    i, j = rows_i.ravel(), rows_j.ravel()
    corners = {
        0: np.column_stack([i, j]),
        1: np.column_stack([i + 1, j]),
        2: np.column_stack([i + 1, j + 1]),
        3: np.column_stack([i, j + 1]),
    }
    segments = []
    for triangle in ((0, 1, 2), (0, 2, 3)):
        nodes = [corners[k] for k in triangle]
        signs = np.column_stack([value[n[:, 0], n[:, 1]] > 0.0 for n in nodes])
        count = signs.sum(axis=1)
        for lone in range(3):
            # The corner on its own side of the surface: the curve cuts the two
            # edges that meet there.
            others = [k for k in range(3) if k != lone]
            alone = ((count == 1) & signs[:, lone]) | ((count == 2) & ~signs[:, lone])
            if not alone.any():
                continue
            start = crossing(nodes[lone][alone], nodes[others[0]][alone])
            end = crossing(nodes[lone][alone], nodes[others[1]][alone])
            segments.append(np.stack([start, end], axis=1))
    if not segments:
        return []
    pieces = np.concatenate(segments)
    return [
        _onto_surface(model, curve, jacobi, [first, second])
        for curve in _chain(pieces, 1e-9 * max(bounds[1] - bounds[0], bounds[3] - bounds[2]))
    ]


def _chain(segments: NDArray[np.float64], tolerance: float) -> list[NDArray[np.float64]]:
    """Join segments that share end points into curves."""
    keys = np.round(segments / tolerance).astype(np.int64)
    ends: dict[tuple[int, ...], list[int]] = {}
    for index in range(len(segments)):
        for side in (0, 1):
            ends.setdefault(tuple(keys[index, side]), []).append(index)
    unused = set(range(len(segments)))
    curves = []
    while unused:
        index = unused.pop()
        points = [segments[index, 0], segments[index, 1]]
        tips = [tuple(keys[index, 0]), tuple(keys[index, 1])]
        for forward in (True, False):
            while True:
                tip = tips[1] if forward else tips[0]
                following = [k for k in ends.get(tip, []) if k in unused]
                if not following:
                    break
                k = following[0]
                unused.discard(k)
                far = 1 if tuple(keys[k, 0]) == tip else 0
                if forward:
                    points.append(segments[k, far])
                    tips[1] = tuple(keys[k, far])
                else:
                    points.insert(0, segments[k, far])
                    tips[0] = tuple(keys[k, far])
        curves.append(np.array(points))
    return sorted(curves, key=len, reverse=True)


@dataclass(frozen=True)
class ZeroVelocitySurface:
    """A zero-velocity surface as a mesh of triangles.

    Attributes
    ----------
    jacobi : float
        The Jacobi constant.
    vertices : numpy.ndarray
        Points on the surface, nondimensional, rotating frame, shape (n, 3).
    triangles : numpy.ndarray
        Indices into ``vertices`` of each triangle's corners, shape (m, 3).
    open : dict
        Which libration points are open at this Jacobi constant.
    system : UnitScales
        Unit scales, for reporting.
    """

    jacobi: float
    vertices: NDArray[np.float64]
    triangles: NDArray[np.int64]
    open: dict[str, bool]
    system: UnitScales = EARTH_MOON

    def summary(self) -> dict[str, Any]:
        """Return the mesh as plain data, for a front end; positions in km."""
        return {
            "jacobi": self.jacobi,
            "open": dict(self.open),
            "vertices_km": np.asarray(units.length_to_km(self.vertices, self.system)).tolist(),
            "triangles": self.triangles.tolist(),
        }


def zero_velocity_surface(
    model: CR3BP,
    jacobi: float,
    *,
    bounds: tuple[float, float, float, float, float, float] = (-1.5, 1.5, -1.5, 1.5, -1.2, 1.2),
    samples: int = 49,
    system: UnitScales = EARTH_MOON,
) -> ZeroVelocitySurface:
    """Trace the zero-velocity surface in three dimensions.

    The surface is found on a grid by cutting every cell into six tetrahedra,
    each of which the surface crosses in one triangle, two or none. Each vertex
    is then moved onto the surface exactly.

    Parameters
    ----------
    model : CR3BP
        The three-body model.
    jacobi : float
        Jacobi constant of the spacecraft.
    bounds : six floats
        Lowest and highest x, then y, then z, nondimensional.
    samples : int
        Grid points along each side. The mesh has of the order of ``samples``
        squared triangles.
    system : UnitScales
        Unit scales, for reporting.

    Returns
    -------
    ZeroVelocitySurface
        Empty if the surface does not pass through the box.
    """
    if samples < 3:
        raise ValueError("samples must be at least 3")
    axes = [np.linspace(bounds[2 * k], bounds[2 * k + 1], samples) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    value = _field(model, grid, jacobi)

    cells = np.stack(np.meshgrid(*(np.arange(samples - 1),) * 3, indexing="ij"), axis=-1).reshape(
        -1, 3
    )
    offsets = np.array([[(c >> 2) & 1, (c >> 1) & 1, c & 1] for c in range(8)])
    corner = cells[:, None, :] + offsets[None, :, :]
    corner_value = value[corner[..., 0], corner[..., 1], corner[..., 2]]
    # Skip cells the surface does not pass through before doing anything else.
    mixed = (corner_value > 0.0).any(axis=1) & (corner_value <= 0.0).any(axis=1)
    corner, corner_value = corner[mixed], corner_value[mixed]
    corner_point = grid[corner[..., 0], corner[..., 1], corner[..., 2]]

    triangles = []
    for tetrahedron in _TETRAHEDRA:
        points = corner_point[:, tetrahedron]
        values = corner_value[:, tetrahedron]
        inside = values > 0.0
        count = inside.sum(axis=1)

        def cut(
            rows: NDArray[np.bool_],
            p: int,
            q: int,
            points: NDArray[np.float64] = points,
            values: NDArray[np.float64] = values,
        ) -> NDArray[np.float64]:
            fp, fq = values[rows, p], values[rows, q]
            t = (fp / (fp - fq))[:, None]
            found: NDArray[np.float64] = points[rows, p] + t * (points[rows, q] - points[rows, p])
            return found

        for lone in range(4):
            others = [k for k in range(4) if k != lone]
            # One corner on its own side: a triangle across the three edges at it.
            rows = ((count == 1) & inside[:, lone]) | ((count == 3) & ~inside[:, lone])
            if rows.any():
                triangles.append(np.stack([cut(rows, lone, k) for k in others], axis=1))
        for pair in ((0, 1), (0, 2), (0, 3)):
            rest = [k for k in range(4) if k not in pair]
            # Two corners each side: a four-sided cut, as two triangles.
            same = inside[:, pair[0]] == inside[:, pair[1]]
            rows = (count == 2) & same
            if rows.any():
                a = cut(rows, pair[0], rest[0])
                b = cut(rows, pair[0], rest[1])
                c = cut(rows, pair[1], rest[1])
                d = cut(rows, pair[1], rest[0])
                triangles.append(np.stack([a, b, c], axis=1))
                triangles.append(np.stack([a, c, d], axis=1))
    still = open_gateways(model, jacobi)
    if not triangles:
        return ZeroVelocitySurface(
            float(jacobi), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), still, system
        )
    soup = np.concatenate(triangles).reshape(-1, 3)
    # Corners shared between triangles are stored once.
    spacing = min(axis[1] - axis[0] for axis in axes)
    _, first, index = np.unique(
        np.round(soup / (1e-7 * spacing)).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    vertices = _onto_surface(model, soup[first], jacobi, [0, 1, 2])
    faces = np.asarray(index, dtype=np.int64).reshape(-1, 3)
    # Drop triangles that collapsed to a line when their corners were merged.
    proper = (
        (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    )
    return ZeroVelocitySurface(float(jacobi), vertices, faces[proper], still, system)
