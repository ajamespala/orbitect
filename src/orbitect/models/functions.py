"""Elementary functions that evaluate on numbers and on CasADi symbols alike.

A model writes its equations once (see
:meth:`orbitect.models.base.SymbolicModel.equations`). Arithmetic and powers work
on every kind of value already. The functions here do the same for the few
transcendental functions a model needs: on floats, complex numbers (for
complex-step derivative checks) and NumPy arrays they call NumPy, and on CasADi
symbols they call CasADi.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["cos", "exp", "is_symbolic", "log", "sin", "sqrt", "tanh"]


def is_symbolic(value: Any) -> bool:
    """Whether ``value`` is a CasADi object rather than a number or an array."""
    return type(value).__module__.startswith("casadi")


def _dispatch(name: str, value: Any) -> Any:
    if is_symbolic(value):
        import casadi as ca

        return getattr(ca, name)(value)
    return getattr(np, name)(value)


def sin(value: Any) -> Any:
    """Sine of an angle in radians."""
    return _dispatch("sin", value)


def cos(value: Any) -> Any:
    """Cosine of an angle in radians."""
    return _dispatch("cos", value)


def exp(value: Any) -> Any:
    """Exponential."""
    return _dispatch("exp", value)


def log(value: Any) -> Any:
    """Natural logarithm."""
    return _dispatch("log", value)


def sqrt(value: Any) -> Any:
    """Square root."""
    return _dispatch("sqrt", value)


def tanh(value: Any) -> Any:
    """Hyperbolic tangent."""
    return _dispatch("tanh", value)
