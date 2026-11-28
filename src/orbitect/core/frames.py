r"""Reference frames and frame-tagged states.

Two frames are defined, both centered on the barycenter of the primaries:

``ROTATING``
    x points from the larger primary to the smaller one, z along the primaries'
    orbital angular momentum, y completes the right-handed set. The frame turns at
    one radian per time unit about z.
``INERTIAL``
    Fixed axes that coincide with the rotating axes at nondimensional time
    ``t = 0``. At time ``t`` the rotating frame has turned by ``theta = t``.

The transformation between them is

.. math::

    r_I = C(t)\, r_R, \qquad v_I = C(t)\, (v_R + \hat z \times r_R),

where :math:`C(t)` is the rotation by angle :math:`t` about z. All quantities here
are nondimensional.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON, System

__all__ = [
    "Frame",
    "FrameError",
    "State",
    "inertial_to_rotating",
    "rotating_to_inertial",
]


class Frame(Enum):
    """Reference frame of a state."""

    ROTATING = "rotating"
    INERTIAL = "inertial"


class FrameError(ValueError):
    """A state is in a different frame than the operation requires."""


def _as_states(x: ArrayLike) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    if arr.shape[-1:] != (6,):
        raise ValueError(f"state must have last dimension 6, got shape {arr.shape}")
    return arr


def _rotate(
    x: NDArray[np.float64], y: NDArray[np.float64], angle: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


def rotating_to_inertial(x_rot: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
    """Transform barycentric states from the rotating frame to the inertial frame.

    Parameters
    ----------
    x_rot : array_like, shape (..., 6)
        Nondimensional rotating-frame states ``[x, y, z, vx, vy, vz]``.
    t : array_like
        Nondimensional time of each state, broadcastable to ``x_rot.shape[:-1]``.

    Returns
    -------
    numpy.ndarray, shape (..., 6)
        Nondimensional inertial-frame states.
    """
    xr = _as_states(x_rot)
    angle = np.asarray(t, dtype=np.float64)
    x, y, z, vx, vy, vz = np.moveaxis(xr, -1, 0)
    xi, yi = _rotate(x, y, angle)
    # Transport theorem: add omega x r with omega = z-hat, then rotate.
    vxi, vyi = _rotate(vx - y, vy + x, angle)
    return np.stack(np.broadcast_arrays(xi, yi, z, vxi, vyi, vz), axis=-1)


def inertial_to_rotating(x_in: ArrayLike, t: ArrayLike) -> NDArray[np.float64]:
    """Transform barycentric states from the inertial frame to the rotating frame.

    Parameters
    ----------
    x_in : array_like, shape (..., 6)
        Nondimensional inertial-frame states ``[x, y, z, vx, vy, vz]``.
    t : array_like
        Nondimensional time of each state, broadcastable to ``x_in.shape[:-1]``.

    Returns
    -------
    numpy.ndarray, shape (..., 6)
        Nondimensional rotating-frame states.
    """
    xi = _as_states(x_in)
    angle = -np.asarray(t, dtype=np.float64)
    x, y, z, vx, vy, vz = np.moveaxis(xi, -1, 0)
    xr, yr = _rotate(x, y, angle)
    vxr, vyr = _rotate(vx, vy, angle)
    # Remove omega x r, now expressed in rotating components.
    return np.stack(np.broadcast_arrays(xr, yr, z, vxr + yr, vyr - xr, vz), axis=-1)


@dataclass(frozen=True, eq=False)
class State:
    """A single nondimensional state that knows its frame, time and system.

    Parameters
    ----------
    x : array_like, shape (6,)
        Nondimensional ``[x, y, z, vx, vy, vz]``. Stored as a read-only copy.
    t : float
        Nondimensional time.
    frame : Frame
        Frame the state is expressed in.
    system : System
        System whose units and frames apply. Defaults to Earth-Moon.
    """

    x: NDArray[np.float64]
    t: float
    frame: Frame
    system: System = field(default=EARTH_MOON)

    def __post_init__(self) -> None:
        arr = np.array(self.x, dtype=np.float64)
        if arr.shape != (6,):
            raise ValueError(f"state must have shape (6,), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("state must be finite")
        if not isinstance(self.frame, Frame):
            raise TypeError(f"frame must be a Frame, got {type(self.frame).__name__}")
        arr.flags.writeable = False
        object.__setattr__(self, "x", arr)
        object.__setattr__(self, "t", float(self.t))

    @classmethod
    def from_dimensional(
        cls,
        r_km: ArrayLike,
        v_kms: ArrayLike,
        t_s: float,
        frame: Frame,
        system: System = EARTH_MOON,
    ) -> State:
        """Build a state from position in km, velocity in km/s and time in s."""
        x = units.state_to_nd(np.concatenate([np.ravel(r_km), np.ravel(v_kms)]), system)
        return cls(x, float(units.time_to_nd(t_s, system)), frame, system)

    @property
    def r(self) -> NDArray[np.float64]:
        """Nondimensional position."""
        return self.x[:3]

    @property
    def v(self) -> NDArray[np.float64]:
        """Nondimensional velocity, relative to this state's frame."""
        return self.x[3:]

    @property
    def r_km(self) -> NDArray[np.float64]:
        """Position in km."""
        return units.state_to_dim(self.x, self.system)[:3]

    @property
    def v_kms(self) -> NDArray[np.float64]:
        """Velocity in km/s, relative to this state's frame."""
        return units.state_to_dim(self.x, self.system)[3:]

    @property
    def t_s(self) -> float:
        """Time in s."""
        return float(units.time_to_s(self.t, self.system))

    def require(self, frame: Frame) -> State:
        """Return this state if it is in ``frame``, otherwise raise :class:`FrameError`."""
        if self.frame is not frame:
            raise FrameError(f"expected a {frame.value} state, got {self.frame.value}")
        return self

    def to_frame(self, frame: Frame) -> State:
        """Return the same physical state expressed in ``frame``."""
        if frame is self.frame:
            return self
        convert = rotating_to_inertial if frame is Frame.INERTIAL else inertial_to_rotating
        return State(convert(self.x, self.t), self.t, frame, self.system)

    def __repr__(self) -> str:
        values = ", ".join(f"{v:.16g}" for v in self.x)
        return (
            f"State(x=[{values}], t={self.t!r}, frame={self.frame.name}, "
            f"system={self.system.name!r})"
        )
