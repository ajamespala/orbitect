"""Symbolic (CasADi) forms of the shared dynamics models.

A model writes its equations once, on scalar components
(:meth:`orbitect.models.base.SymbolicModel.equations`). The functions here evaluate
those expressions on CasADi symbols, so the optimizer differentiates and solves
exactly the equations the propagator integrates. Nothing is re-derived.
"""

from __future__ import annotations

import casadi as ca

from orbitect.models.base import ControlledModel

__all__ = ["dynamics_function", "split"]


def split(v: ca.SX) -> list[ca.SX]:
    """Return the scalar components of a symbolic column vector."""
    return [v[i] for i in range(v.numel())]


def dynamics_function(model: ControlledModel) -> ca.Function:
    """Build the CasADi function ``f(t, x, u) -> dx/dt`` of a controlled model.

    Parameters
    ----------
    model : ControlledModel
        The dynamics, in nondimensional units.

    Returns
    -------
    casadi.Function
        Takes time (scalar), state (n) and control (m); returns the state rate (n).
        CasADi differentiates it exactly, so no Jacobian is written by hand.
    """
    t = ca.SX.sym("t")
    x = ca.SX.sym("x", model.state_dim)
    u = ca.SX.sym("u", model.control_dim)
    rate = ca.vertcat(*model.equations(t, split(x), split(u)))
    if rate.numel() != model.state_dim:
        raise ValueError(
            f"model.equations returned {rate.numel()} components, expected {model.state_dim}"
        )
    return ca.Function("f", [t, x, u], [rate], ["t", "x", "u"], ["xdot"])
