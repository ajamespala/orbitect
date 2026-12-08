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


@dataclass(frozen=True)
class PlanarIntegrator:
    """A point in the plane with acceleration control: (x, y)'' = (ux, uy)."""

    state_dim: int = 4
    control_dim: int = 2

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[2], x[3], u[0], u[1]])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.zeros((4, 4))
        A[0, 2] = A[1, 3] = 1.0
        B = np.zeros((4, 2))
        B[2, 0] = B[3, 1] = 1.0
        return A, B

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[2], x[3], u[0], u[1]


@dataclass(frozen=True)
class Oscillator:
    """A unit spring with a force on the mass: x'' = -x + u.

    Unpowered, it circles the origin of the (x, v) plane at unit rate, so the path
    through (1, 0) is (cos t, -sin t).
    """

    state_dim: int = 2
    control_dim: int = 1

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0] + u[0]])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([[0.0, 1.0], [-1.0, 0.0]]), np.array([[0.0], [1.0]])

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], -x[0] + u[0]


@dataclass(frozen=True)
class Saddle:
    """A mass balanced on a hilltop, with a force on it: x'' = x + u.

    Left alone at the top it stays; any push grows by a factor of e each time
    unit. From rest at the top, a push of dv puts it at dv sinh(t).
    """

    state_dim: int = 2
    control_dim: int = 1

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[1], x[0] + u[0]])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0], [1.0]])

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], x[0] + u[0]


@dataclass(frozen=True)
class StiffeningSpring:
    """A spring that stiffens with time, with a force on the mass: x'' = -(1 + t / 2) x + u.

    Its equations depend on time explicitly, so its Hamiltonian is not constant.
    """

    state_dim: int = 2
    control_dim: int = 1

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[1], -(1.0 + 0.5 * t) * x[0] + u[0]])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([[0.0, 1.0], [-(1.0 + 0.5 * t), 0.0]]), np.array([[0.0], [1.0]])

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], -(1.0 + 0.5 * t) * x[0] + u[0]


@dataclass(frozen=True)
class FreeParticle:
    """A point on a line with nothing acting on it: x'' = 0. A ballistic model to add thrust to."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], 0.0])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [0.0, 0.0]])

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], 0.0 * x[0]


@dataclass(frozen=True)
class FreePlane:
    """A point in the plane with nothing acting on it. A ballistic model to add thrust to."""

    state_dim: int = 4

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[2], x[3], 0.0, 0.0])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        A = np.zeros((4, 4))
        A[0, 2] = A[1, 3] = 1.0
        return A

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        return x[2], x[3], 0.0 * x[0], 0.0 * x[0]


@dataclass(frozen=True)
class Spring:
    """A mass on a spring with nothing else acting on it: x'' = -x. A ballistic model."""

    state_dim: int = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        return x[1], -x[0]


GRAVITY = 1.0


@dataclass(frozen=True)
class Falling:
    """A point in the plane falling under uniform gravity. A ballistic model to add thrust to."""

    state_dim: int = 4

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[2], x[3], 0.0, -GRAVITY])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        A = np.zeros((4, 4))
        A[0, 2] = A[1, 3] = 1.0
        return A

    def equations(self, t: Any, x: Sequence[Any]) -> tuple[Any, ...]:
        return x[2], x[3], 0.0 * x[0], -GRAVITY + 0.0 * x[0]


@dataclass(frozen=True)
class FallingWithThrust:
    """A point in the plane under uniform gravity with acceleration control."""

    state_dim: int = 4
    control_dim: int = 2

    def rhs(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.array([x[2], x[3], u[0], u[1] - GRAVITY])

    def jacobians(self, t: float, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        A = np.zeros((4, 4))
        A[0, 2] = A[1, 3] = 1.0
        B = np.zeros((4, 2))
        B[2, 0] = B[3, 1] = 1.0
        return A, B

    def equations(self, t: Any, x: Sequence[Any], u: Sequence[Any]) -> tuple[Any, ...]:
        return x[2], x[3], u[0], u[1] - GRAVITY
