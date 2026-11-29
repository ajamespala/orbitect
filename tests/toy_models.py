"""Small controlled models with known optimal solutions, shared by the optimizer tests."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DoubleIntegrator:
    """Position and velocity on a line with acceleration control: x'' = u."""

    state_dim: int = 2
    control_dim: int = 1

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[1], u[0]])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0], [1.0]])

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], u[0]


def rest_to_rest_guess(
    tf: float, distance: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A straight-line guess from rest at 0 to rest at ``distance``."""
    t = np.array([0.0, tf])
    return t, np.array([[0.0, 0.0], [distance, 0.0]]), np.zeros((2, 1))
