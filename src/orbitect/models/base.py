"""The interface every dynamics model provides.

The propagator, every solver and every check take a :class:`Model`, never a specific
set of equations, so a higher-fidelity model can replace a simpler one without
changing the code that uses it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

__all__ = ["Model"]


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
