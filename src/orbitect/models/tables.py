r"""Interpolation tables in one and two dimensions, for numbers and symbols alike.

Engine performance, power against distance from the Sun, a shadow's depth:
much of what a model needs comes as a table. A :class:`Table1D` or
:class:`Table2D` turns the table into a function that a model can use inside
its equations, evaluated the same way on floats, on NumPy arrays and on CasADi
symbols, so the optimizer differentiates exactly the function the propagator
integrates.

**How it works.** Between grid points the table is a polynomial in the
distance from the left grid point,

.. math::

    f(x) = \sum_{k=0}^{K} c_{k,i}\,(x - x_i)^k \qquad x_i \le x < x_{i+1},

with the coefficients fixed when the table is built. On numbers the interval is
looked up and its polynomial evaluated. A symbol has no value to look up, so
there every interval's polynomial is evaluated and multiplied by an indicator
that is 1 inside the interval and 0 outside. Both are the same polynomial with
the same coefficients, and agree to rounding. In two dimensions the pieces are
products of the two one-dimensional forms.

**Kinds of interpolation.**

``"cubic"``
    A cubic spline through every point, with two continuous derivatives. The
    default, and the one to use inside an optimizer. It can overshoot between
    points where the data turn sharply.
``"pchip"``
    A cubic that never overshoots: between two points it stays between their
    values. One continuous derivative. One dimension only.
``"linear"``
    Straight lines between points. Continuous, with a corner at every grid
    point, which a gradient-based solver feels; use it for checks and for data
    that really is piecewise linear.

**Outside the grid** a table holds its edge value by default (``"hold"``), so
a model cannot wander into nonsense, at the price of a corner at the edge.
``"extend"`` continues the edge polynomials instead, which is smooth and can
run away. Make the grid cover the range the model will visit.

**Pitfalls.** A symbolic evaluation costs every interval, so its size grows
with the grid: 16 terms per cell in two dimensions. Tables of tens of points
per axis are fine; resample anything much larger. And the indicators make the
function piecewise, so CasADi's derivative at a grid point is one-sided.

Reference: de Boor, *A Practical Guide to Splines* (2001).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.interpolate import CubicSpline, PchipInterpolator

from orbitect.models.functions import is_symbolic
from orbitect.models.smooth import clip

__all__ = ["Table1D", "Table2D"]

Kind = Literal["cubic", "pchip", "linear"]
Outside = Literal["hold", "extend"]


def _grid(values: ArrayLike, label: str) -> NDArray[np.float64]:
    grid = np.array(values, dtype=np.float64)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError(f"{label} must be a list of at least 2 grid points")
    if not np.all(np.isfinite(grid)) or not np.all(np.diff(grid) > 0.0):
        raise ValueError(f"{label} must be finite and strictly increasing")
    return grid


def _pieces(
    grid: NDArray[np.float64], values: NDArray[np.float64], kind: str
) -> NDArray[np.float64]:
    """Polynomial coefficients along the first axis of ``values``.

    Returns an array of shape (K + 1, n - 1, ...): entry ``[k, i]`` multiplies
    ``(x - grid[i]) ** k`` on the interval that starts at ``grid[i]``.
    """
    if kind == "linear":
        steps = np.diff(grid).reshape((-1,) + (1,) * (values.ndim - 1))
        return np.stack([values[:-1], np.diff(values, axis=0) / steps])
    if kind == "cubic":
        if grid.size == 2:
            return _pieces(grid, values, "linear")
        # With three points the not-a-knot spline is the parabola through them.
        highest_first = CubicSpline(grid, values, axis=0, bc_type="not-a-knot").c
    elif kind == "pchip":
        highest_first = PchipInterpolator(grid, values, axis=0).c
    else:
        raise ValueError(f"kind must be 'cubic', 'pchip' or 'linear', got {kind!r}")
    # SciPy stores the highest power first.
    return np.asarray(highest_first[::-1], dtype=np.float64)


def _locate(grid: NDArray[np.float64], x: NDArray[Any]) -> NDArray[np.intp]:
    """Index of the interval each value falls in; the end intervals are open-ended."""
    return np.clip(np.searchsorted(grid, np.real(x), side="right") - 1, 0, grid.size - 2)


def _indicators(grid: NDArray[np.float64], x: Any) -> list[Any]:
    """One symbolic 0-or-1 flag per interval; the end intervals are open-ended."""
    last = grid.size - 2
    flags = []
    for i in range(last + 1):
        if last == 0:
            flags.append(1.0)
        elif i == 0:
            flags.append(x < grid[1])
        elif i == last:
            flags.append(x >= grid[last])
        else:
            flags.append((x >= grid[i]) * (x < grid[i + 1]))
    return flags


def _horner(coefficients: Any, offset: Any) -> Any:
    """Evaluate a polynomial whose coefficients run from the constant term up."""
    total = coefficients[-1]
    for k in range(len(coefficients) - 2, -1, -1):
        total = total * offset + coefficients[k]
    return total


def _hold(x: Any, lower: float, upper: float) -> Any:
    """Hold ``x`` inside the grid. A complex number is judged by its real part."""
    if is_symbolic(x):
        return clip(x, lower, upper)
    arr = np.asarray(x)
    real = np.real(arr)
    return np.where(real < lower, lower, np.where(real > upper, upper, arr))


def _check_outside(outside: str) -> None:
    if outside not in ("hold", "extend"):
        raise ValueError(f"outside must be 'hold' or 'extend', got {outside!r}")


class Table1D:
    """A function of one variable defined by a table.

    Parameters
    ----------
    x : array_like, shape (n,)
        Grid points, strictly increasing, in any units.
    values : array_like, shape (n,)
        The function's value at each grid point, in any units.
    kind : {"cubic", "pchip", "linear"}
        How to interpolate between points; see the module's notes.
    outside : {"hold", "extend"}
        What to return outside the grid: the edge value, or the edge
        polynomial continued.

    Examples
    --------
    >>> table = Table1D([0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 4.0, 9.0])
    >>> float(table(1.5))
    2.25
    """

    def __init__(
        self, x: ArrayLike, values: ArrayLike, *, kind: Kind = "cubic", outside: Outside = "hold"
    ) -> None:
        self.x = _grid(x, "x")
        data = np.array(values, dtype=np.float64)
        if data.shape != self.x.shape:
            raise ValueError(f"values must have shape {self.x.shape}, got {data.shape}")
        if not np.all(np.isfinite(data)):
            raise ValueError("values must be finite")
        _check_outside(outside)
        self.values = data
        self.kind = kind
        self.outside = outside
        self.coefficients = _pieces(self.x, data, kind)

    def _evaluate(self, coefficients: NDArray[np.float64], x: Any) -> Any:
        if self.outside == "hold":
            x = _hold(x, float(self.x[0]), float(self.x[-1]))
        if is_symbolic(x):
            total: Any = 0.0
            for i, flag in enumerate(_indicators(self.x, x)):
                total = total + flag * _horner(
                    [float(c) for c in coefficients[:, i]], x - float(self.x[i])
                )
            return total
        arr = np.asarray(x)
        where = _locate(self.x, arr)
        return _horner(coefficients[:, where], arr - self.x[where])

    def __call__(self, x: Any) -> Any:
        """Evaluate the table.

        Parameters
        ----------
        x : scalar, array or CasADi symbol
            Where to evaluate, in the grid's units. A complex number is
            located by its real part, so complex-step derivatives work.

        Returns
        -------
        Same kind as ``x``
            A NumPy value for numbers, a CasADi expression for symbols.
        """
        return self._evaluate(self.coefficients, x)

    def derivative(self, x: Any) -> Any:
        """Slope of the table with respect to ``x``, the derivative of each polynomial piece.

        Outside the grid with ``outside="hold"`` the slope is zero.
        """
        powers = np.arange(1, self.coefficients.shape[0]).reshape(-1, 1)
        slopes = self.coefficients[1:] * powers
        if slopes.shape[0] == 0:
            slopes = np.zeros((1, self.x.size - 1))
        value = self._evaluate(slopes, x)
        if self.outside == "extend":
            return value
        if is_symbolic(x):
            return value * (x >= float(self.x[0])) * (x <= float(self.x[-1]))
        inside = (np.real(x) >= self.x[0]) & (np.real(x) <= self.x[-1])
        return value * inside


class Table2D:
    """A function of two variables defined by a table on a rectangular grid.

    Parameters
    ----------
    x : array_like, shape (n,)
        Grid points of the first variable, strictly increasing.
    y : array_like, shape (m,)
        Grid points of the second variable, strictly increasing.
    values : array_like, shape (n, m)
        The function's value at each pair: ``values[i, j]`` at ``(x[i], y[j])``.
    kind : {"cubic", "linear"}
        A bicubic spline with two continuous derivatives in each variable, or
        straight lines along each axis.
    outside : {"hold", "extend"}
        What to return outside the grid, for each variable separately.
    """

    def __init__(
        self,
        x: ArrayLike,
        y: ArrayLike,
        values: ArrayLike,
        *,
        kind: Literal["cubic", "linear"] = "cubic",
        outside: Outside = "hold",
    ) -> None:
        self.x = _grid(x, "x")
        self.y = _grid(y, "y")
        data = np.array(values, dtype=np.float64)
        if data.shape != (self.x.size, self.y.size):
            raise ValueError(
                f"values must have shape {(self.x.size, self.y.size)}, got {data.shape}"
            )
        if not np.all(np.isfinite(data)):
            raise ValueError("values must be finite")
        if kind not in ("cubic", "linear"):
            raise ValueError(f"kind must be 'cubic' or 'linear', got {kind!r}")
        _check_outside(outside)
        self.values = data
        self.kind = kind
        self.outside = outside
        # Along x for every column, then along y for every coefficient. The
        # splines are linear in the data, so the order does not matter.
        along_x = _pieces(self.x, data, kind)  # (K, n - 1, m)
        along_y = _pieces(self.y, np.moveaxis(along_x, 2, 0), kind)  # (L, m - 1, K, n - 1)
        #: ``coefficients[k, l, i, j]`` multiplies ``(x - x_i)^k (y - y_j)^l``.
        self.coefficients = np.transpose(along_y, (2, 0, 3, 1))

    def _evaluate(self, coefficients: NDArray[np.float64], x: Any, y: Any) -> Any:
        if self.outside == "hold":
            x = _hold(x, float(self.x[0]), float(self.x[-1]))
            y = _hold(y, float(self.y[0]), float(self.y[-1]))
        if is_symbolic(x) or is_symbolic(y):
            flags_x = _indicators(self.x, x)
            flags_y = _indicators(self.y, y)
            total: Any = 0.0
            for i, flag_x in enumerate(flags_x):
                dx = x - float(self.x[i])
                row: Any = 0.0
                for j, flag_y in enumerate(flags_y):
                    dy = y - float(self.y[j])
                    in_y = [
                        _horner([float(c) for c in coefficients[k, :, i, j]], dy)
                        for k in range(coefficients.shape[0])
                    ]
                    row = row + flag_y * _horner(in_y, dx)
                total = total + flag_x * row
            return total
        ax, ay = np.broadcast_arrays(np.asarray(x), np.asarray(y))
        cell_x = _locate(self.x, ax)
        cell_y = _locate(self.y, ay)
        dx = ax - self.x[cell_x]
        dy = ay - self.y[cell_y]
        local = coefficients[:, :, cell_x, cell_y]  # (K, L, ...): one patch per point
        along_y = [_horner(local[k], dy) for k in range(local.shape[0])]
        return _horner(along_y, dx)

    def __call__(self, x: Any, y: Any) -> Any:
        """Evaluate the table.

        Parameters
        ----------
        x, y : scalar, array or CasADi symbol
            Where to evaluate, in the grids' units. Arrays broadcast against
            each other.

        Returns
        -------
        Same kind as the arguments
        """
        return self._evaluate(self.coefficients, x, y)

    def gradient(self, x: Any, y: Any) -> tuple[Any, Any]:
        """Slopes of the table with respect to ``x`` and to ``y``.

        Outside the grid with ``outside="hold"`` the slope across the edge is zero.
        """
        c = self.coefficients
        kx = np.arange(1, c.shape[0]).reshape(-1, 1, 1, 1)
        ly = np.arange(1, c.shape[1]).reshape(1, -1, 1, 1)
        by_x = self._evaluate(c[1:] * kx, x, y)
        by_y = self._evaluate(c[:, 1:] * ly, x, y)
        if self.outside == "extend":
            return by_x, by_y
        if is_symbolic(x) or is_symbolic(y):
            in_x = (x >= float(self.x[0])) * (x <= float(self.x[-1]))
            in_y = (y >= float(self.y[0])) * (y <= float(self.y[-1]))
        else:
            in_x = (np.real(x) >= self.x[0]) & (np.real(x) <= self.x[-1])
            in_y = (np.real(y) >= self.y[0]) & (np.real(y) <= self.y[-1])
        return by_x * in_x, by_y * in_y
