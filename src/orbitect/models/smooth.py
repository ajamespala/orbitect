r"""Smooth stand-ins for steps, signs and absolute values.

An optimizer that follows gradients needs models it can differentiate. A
shadow that switches sunlight off, a thruster that is on or off, a cost that
counts :math:`|u|`: each has a corner or a jump where the gradient is undefined
or says nothing. The functions here replace the corner with a curve over a
``width`` the caller chooses, and are exact in the limit of zero width:

.. math::

    \operatorname{step}_w(x) = \tfrac12\bigl(1 + \tanh(x / w)\bigr), \qquad
    \operatorname{sign}_w(x) = \tanh(x / w), \qquad
    |x|_w = \sqrt{x^2 + w^2} - w .

The step also comes in a form that is exactly 0 below :math:`-w` and exactly 1
above :math:`w`, joined by a quintic with two continuous derivatives:

.. math::

    \operatorname{step}_w(x) = 6 s^5 - 15 s^4 + 10 s^3, \qquad
    s = \operatorname{clip}\!\left(\frac{x + w}{2 w}, 0, 1\right).

**Choosing the width.** It is a modeling choice with a price on each side. Too
wide and the model is wrong: the smooth absolute value is off by up to ``w``,
and a tanh step is still 1 percent short of its limit at ``2.3 w``. Too narrow
and the corner is back as far as the optimizer can tell: the curvature is about
:math:`1/w`, and a solver taking steps longer than ``w`` never sees the curve.
A width a few times larger than the solver's step in that variable is the usual
compromise, tightened in stages if the answer needs it.

**Pitfall.** The tanh forms never reach their limits, so a model built on them
has a little sunlight in the deepest shadow. Where an exact zero matters, use
the compact step.

Every function takes numbers, NumPy arrays, complex numbers (for complex-step
derivative checks) and CasADi symbols; see :mod:`orbitect.models.functions`.
The compact step compares its argument with the width, so it does not take
complex numbers.

Reference: Betts, *Practical Methods for Optimal Control and Estimation Using
Nonlinear Programming* (2010), section 1.15 on what discontinuities do to a
gradient-based solver.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from orbitect.models.functions import is_symbolic, sqrt, tanh

__all__ = [
    "clip",
    "smooth_abs",
    "smooth_max",
    "smooth_min",
    "smooth_sign",
    "smooth_step",
]


def _check(width: Any) -> None:
    # A width that is itself a symbol or an array cannot be judged here.
    if isinstance(width, (int, float)) and not width > 0.0:
        raise ValueError(f"width must be positive, got {width!r}")


def clip(x: Any, lower: float, upper: float) -> Any:
    """Hold ``x`` between two limits. Not smooth: it has a corner at each limit.

    Parameters
    ----------
    x : scalar or array
        Numeric or symbolic.
    lower, upper : float
        The limits, in the units of ``x``.

    Returns
    -------
    Same kind as ``x``.
    """
    if is_symbolic(x):
        import casadi as ca

        return ca.fmin(ca.fmax(x, lower), upper)
    return np.clip(x, lower, upper)


def smooth_step(x: Any, width: float, *, compact: bool = False) -> Any:
    """Rise from 0 to 1 as ``x`` passes zero.

    Parameters
    ----------
    x : scalar or array
        Numeric or symbolic. The step is at zero; shift the argument to move it.
    width : float
        Half-width of the rise, in the units of ``x``; it may itself be an
        expression, for an edge whose width varies. The tanh form covers 76
        percent of the rise between ``-width`` and ``width``; the compact form
        covers all of it.
    compact : bool
        Use the quintic that is exactly 0 below ``-width`` and 1 above
        ``width``, with two continuous derivatives. The default is the tanh
        form, which is smooth to every order and never quite reaches 0 or 1.

    Returns
    -------
    Same kind as ``x``
        Between 0 and 1, and one half at zero.
    """
    _check(width)
    if not compact:
        return 0.5 * (1.0 + tanh(x / width))
    s = clip((x + width) / (2.0 * width), 0.0, 1.0)
    return s * s * s * (10.0 + s * (6.0 * s - 15.0))


def smooth_sign(x: Any, width: float) -> Any:
    """Go from -1 to 1 as ``x`` passes zero: ``tanh(x / width)``.

    Parameters
    ----------
    x : scalar or array
        Numeric or symbolic.
    width : float
        Scale of the transition, in the units of ``x``.

    Returns
    -------
    Same kind as ``x``
        Between -1 and 1, zero at zero, with slope ``1 / width`` there.
    """
    _check(width)
    return tanh(x / width)


def smooth_abs(x: Any, width: float) -> Any:
    """Absolute value with its corner rounded: ``sqrt(x^2 + width^2) - width``.

    Parameters
    ----------
    x : scalar or array
        Numeric or symbolic.
    width : float
        Radius of the rounding, in the units of ``x``.

    Returns
    -------
    Same kind as ``x``
        Zero at zero, never negative, and below ``|x|`` by at most ``width``.
    """
    _check(width)
    return sqrt(x * x + width * width) - width


def smooth_max(a: Any, b: Any, width: float) -> Any:
    """Larger of two values with the corner rounded.

    Parameters
    ----------
    a, b : scalar or array
        Numeric or symbolic.
    width : float
        Radius of the rounding, in the units of the values.

    Returns
    -------
    Same kind as the arguments
        At least the true maximum, and above it by at most ``width / 2``.
    """
    _check(width)
    return 0.5 * (a + b + sqrt((a - b) * (a - b) + width * width))


def smooth_min(a: Any, b: Any, width: float) -> Any:
    """Smaller of two values with the corner rounded.

    Parameters
    ----------
    a, b : scalar or array
        Numeric or symbolic.
    width : float
        Radius of the rounding, in the units of the values.

    Returns
    -------
    Same kind as the arguments
        At most the true minimum, and below it by at most ``width / 2``.
    """
    _check(width)
    return 0.5 * (a + b - sqrt((a - b) * (a - b) + width * width))
