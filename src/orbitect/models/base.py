"""The interfaces dynamics models provide.

The propagator, every solver and every check take a model through these interfaces,
never a specific set of equations, so a higher-fidelity model can replace a simpler
one without changing the code that uses it.

:class:`Model`
    What the propagator needs: a numeric right-hand side and its Jacobian.
:class:`SymbolicModel`
    Adds :meth:`~SymbolicModel.equations`, the right-hand side written once on
    scalar components. The optimizer evaluates it on symbolic variables, so it
    solves the same equations the propagator integrates.
:class:`ControlledModel`
    Dynamics with a control input, ``dx/dt = f(t, x, u)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = ["ControlledModel", "Model", "SymbolicModel"]


@runtime_checkable
class Model(Protocol):
    """A first-order dynamics model ``dx/dt = f(t, x)`` in nondimensional units."""

    @property
    def state_dim(self) -> int:
        """Number of state components."""
        ...

    def rhs(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Time derivative of the state.

        Parameters
        ----------
        t : float
            Nondimensional time.
        x : numpy.ndarray
            Nondimensional state, one value per state component.

        Returns
        -------
        numpy.ndarray
            Same shape as ``x``.
        """
        ...

    def jacobian(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Jacobian ``df/dx`` of :meth:`rhs`.

        Parameters
        ----------
        t : float
            Nondimensional time.
        x : numpy.ndarray
            Nondimensional state, one value per state component.

        Returns
        -------
        numpy.ndarray
            Square matrix, one row and column per state component.
        """
        ...


@runtime_checkable
class SymbolicModel(Model, Protocol):
    """A :class:`Model` whose equations also evaluate on symbolic variables."""

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side written on scalar components.

        The expressions use only arithmetic and powers, so they evaluate on floats,
        complex numbers and CasADi symbols alike. They are the single source of the
        model: :meth:`Model.rhs` must return these expressions evaluated on floats.

        Parameters
        ----------
        t : scalar
            Nondimensional time, numeric or symbolic.
        x : sequence of scalars
            The state components, numeric or symbolic.

        Returns
        -------
        tuple of scalars
            One time derivative per state component.
        """
        ...


@runtime_checkable
class ControlledModel(Protocol):
    """Dynamics with a control input, ``dx/dt = f(t, x, u)``, in nondimensional units."""

    @property
    def state_dim(self) -> int:
        """Number of state components."""
        ...

    @property
    def control_dim(self) -> int:
        """Number of control components."""
        ...

    def rhs(self, t: float, x: NDArray[np.float64], u: NDArray[np.float64]) -> NDArray[np.float64]:
        """Time derivative of the state under control ``u``, same shape as ``x``."""
        ...

    def jacobians(
        self, t: float, x: NDArray[np.float64], u: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx``, shape (n, n), and ``B = df/du``, shape (n, m)."""
        ...

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        """Right-hand side on scalar components; see :meth:`SymbolicModel.equations`."""
        ...
