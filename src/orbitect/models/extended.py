r"""Extra states that turn one optimal control problem into another.

Three things a mission asks for are not part of a trajectory's dynamics: a
constant the solver should choose (a thrust level, an exhaust velocity), a limit
on a total over the whole flight (engine-on time, time spent inside a region) and
a clock (so the date of departure can be chosen). Each becomes one more state
with a simple rate:

.. math::

    \dot c = 0, \qquad \dot q = r(t, x, u), \qquad \dot\tau = 1 .

A constant is a state that does not change and whose starting value is free. A
total is a state that starts at zero and grows at the rate :math:`r`, so a limit
on it is an ordinary condition on the final state. A clock is a state that
starts at the date of departure, and the model reads the time from it.

Nothing else in the package has to know. The propagator, every transcription and
both reports see one more model. The theory comes out the same way: the costate
of a total is constant and is the price of its limit, and the costate of a
constant, which must be zero at a free start, says :math:`\int \partial H /
\partial c \, dt = 0`, the classic condition for a parameter.

With burns that act in an instant a model takes constants and a clock, which
a burn leaves alone, but no totals.

Pitfalls. A rate that is not linear in the thrust (or in the thrust paid for)
takes the problem outside what the Pontryagin report covers. A total that the
problem never limits or prices costs unknowns for nothing. A constant with
nothing to trade against runs to one of its bounds, which is an answer, not a
failure.

Reference: Bryson and Ho, *Applied Optimal Control* (1975), sections 2.7 and 3.5.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import ControlledModel

__all__ = ["Extended", "Total", "mass_index", "position_dim"]


def position_dim(model: Any) -> int:
    """Count the position components at the front of a model's state.

    A model whose state is positions, as many velocities and then anything else
    says so with a ``position_dim`` attribute; without one, half the state.
    """
    return int(getattr(model, "position_dim", model.state_dim // 2))


def mass_index(model: Any) -> int | None:
    """Return the index of the mass in a model's state, or None if it carries none.

    A model that names its states says where the mass is; for any other, a
    state beyond positions and velocities is the mass.
    """
    if hasattr(model, "mass_index"):
        index = model.mass_index
        return None if index is None else int(index)
    half = position_dim(model)
    return 2 * half if model.state_dim > 2 * half else None


@dataclass(frozen=True)
class Total:
    """A quantity added up over the flight, carried as a state that starts at zero.

    Parameters
    ----------
    name : str
        Plain-language label, for example ``"Engine-on time"``.
    rate : callable
        ``rate(t, x, u, paid, constants)``: what is added per unit of
        nondimensional time, written with arithmetic on scalar components like a
        model's equations. ``x`` is the inner model's state and ``u`` its
        control, in its own units; ``paid`` is the thrust the vehicle pays for,
        or None for a model that carries no mass; ``constants`` maps each
        constant's name to its value.
    unit : str
        Unit the total is reported in.
    factor : float
        Multiplies the nondimensional total to give it in ``unit``.
    """

    name: str
    rate: Callable[[Any, Sequence[Any], Sequence[Any], Any, Mapping[str, Any]], Any]
    unit: str = ""
    factor: float = 1.0


@dataclass(frozen=True)
class Extended:
    """A controlled model with constants, totals and a clock as extra states.

    The state is the inner model's, then one component per constant, one per
    total and, last, the clock.

    Parameters
    ----------
    model : ControlledModel, optional
        The inner dynamics, when no constant changes them.
    build : callable, optional
        ``build(constants)`` returns the inner model for a mapping from each
        constant's name to its value, which is a number when flying and a symbol
        when solving. Give this instead of ``model`` when a constant is a
        setting of the model, such as an exhaust velocity.
    constants : mapping of str to float
        Names of the constants the solver may choose, each with a nominal value.
        The nominal values are used to read the inner model's sizes and as the
        default starting values.
    totals : sequence of Total
        Quantities added up over the flight.
    clock : bool
        Carry the time as a state, and evaluate the inner model at it. The date
        of departure is then the clock's starting value, which a problem may
        leave free.
    control_factor : callable, optional
        ``control_factor(constants)`` returns the number the control is
        multiplied by before it reaches the inner model. With it the control is
        a throttle, bounded by one, and the factor is the thrust level.
    """

    model: ControlledModel | None = None
    build: Callable[[Mapping[str, Any]], ControlledModel] | None = None
    constants: Mapping[str, float] | None = None
    totals: tuple[Total, ...] = ()
    clock: bool = False
    control_factor: Callable[[Mapping[str, Any]], Any] | None = None

    def __post_init__(self) -> None:
        if (self.model is None) == (self.build is None):
            raise ValueError("give exactly one of model and build")
        object.__setattr__(self, "constants", dict(self.constants or {}))
        object.__setattr__(self, "totals", tuple(self.totals))
        names = self.state_names[self.inner.state_dim :]
        if len(set(names)) != len(names):
            raise ValueError(f"constants and totals need distinct names, got {names}")
        if self.impulsive and (self.totals or self.control_factor is not None):
            raise ValueError(
                "burns that act in an instant take constants and a clock, "
                "not totals or a control factor"
            )

    # --- Layout -------------------------------------------------------------------
    @cached_property
    def inner(self) -> ControlledModel:
        """The inner model at the constants' nominal values."""
        return self._inner(self.constants or {})

    def _inner(self, constants: Mapping[str, Any]) -> ControlledModel:
        if self.build is not None:
            return self.build(constants)
        assert self.model is not None
        return self.model

    @property
    def state_names(self) -> tuple[str, ...]:
        """One label per state component; the inner model's are numbered."""
        inner = tuple(f"state {i}" for i in range(self.inner.state_dim))
        clock = ("Clock",) if self.clock else ()
        return (*inner, *(self.constants or {}), *(total.name for total in self.totals), *clock)

    @property
    def state_dim(self) -> int:
        """Number of state components: inner state, constants, totals, clock."""
        return self.inner.state_dim + len(self.constants or {}) + len(self.totals) + self.clock

    @property
    def control_dim(self) -> int:
        """Number of control components, the inner model's."""
        return self.inner.control_dim

    @property
    def position_dim(self) -> int:
        """Number of position components at the front of the state."""
        return position_dim(self.inner)

    @property
    def mass_index(self) -> int | None:
        """Index of the mass in the state, or None if the inner model carries none."""
        return getattr(self.inner, "mass_index", None)

    @property
    def effort(self) -> str | None:
        """What the inner model's propellant flow is proportional to, or None."""
        return getattr(self.inner, "effort", None)

    @property
    def impulsive(self) -> bool:
        """Whether the inner model's burns act in an instant."""
        return bool(getattr(self.inner, "impulsive", False))

    @property
    def kick_matrix(self) -> NDArray[np.float64]:
        """How an instant burn changes the state: the inner model's, and nothing else.

        Only for a model whose burns act in an instant.
        """
        inner = np.asarray(self.inner.kick_matrix)  # type: ignore[attr-defined]
        kick = np.zeros((self.state_dim, inner.shape[1]))
        kick[: inner.shape[0]] = inner
        return kick

    def index(self, name: str) -> int:
        """Index of a constant, a total or ``"Clock"`` in the state."""
        try:
            return self.state_names.index(name)
        except ValueError:
            raise KeyError(f"no constant or total named {name!r}") from None

    def start(self, x0: ArrayLike, t0: float = 0.0, **constants: float) -> NDArray[np.float64]:
        """Build a starting state from the inner model's.

        Constants start at their nominal values unless given by name, totals at
        zero and the clock at ``t0``.
        """
        chosen = {**(self.constants or {}), **constants}
        if set(chosen) != set(self.constants or {}):
            raise KeyError(f"unknown constants: {sorted(set(chosen) - set(self.constants or {}))}")
        inner = np.asarray(x0, dtype=np.float64)
        if inner.shape != (self.inner.state_dim,):
            raise ValueError(f"x0 must have shape ({self.inner.state_dim},), got {inner.shape}")
        tail = [chosen[name] for name in (self.constants or {})] + [0.0] * len(self.totals)
        return np.concatenate([inner, tail, [t0] if self.clock else []])

    def factor(self, x: ArrayLike) -> float:
        """Return what the control is multiplied by at a state; one without ``control_factor``."""
        if self.control_factor is None:
            return 1.0
        arr = np.asarray(x, dtype=np.float64)
        first = self.inner.state_dim
        names = list(self.constants or {})
        return float(self.control_factor(dict(zip(names, arr[first:], strict=False))))

    # --- Dynamics -----------------------------------------------------------------
    def equations(
        self, t: Any, x: Sequence[Any], u: Sequence[Any], effort: Any = None
    ) -> tuple[Any, ...]:
        """Right-hand side on scalar components.

        The inner model's equations at the chosen constants and under the scaled
        control, then zero for each constant, each total's rate, and one for the
        clock. ``effort`` is the thrust paid for, in the control's own units; it
        is needed, and only allowed, when the inner model carries mass.
        """
        first = self.inner.state_dim
        names = list(self.constants or {})
        chosen = dict(zip(names, x[first : first + len(names)], strict=True))
        inner = self._inner(chosen)
        gain = 1.0 if self.control_factor is None else self.control_factor(chosen)
        time = x[-1] if self.clock else t
        thrust = [gain * component for component in u]
        state = list(x[:first])
        paid = None
        if self.effort is not None:
            if effort is None:
                raise ValueError("a model that carries mass needs the thrust paid for")
            paid = gain * effort if self.effort != "energy" else gain * gain * effort
            rates = inner.equations(time, state, thrust, paid)  # type: ignore[call-arg]
        else:
            rates = inner.equations(time, state, thrust)
        zero = 0.0 * x[0]
        added = [total.rate(time, state, thrust, paid, chosen) + zero for total in self.totals]
        return (*rates, *([zero] * len(names)), *added, *([1.0 + zero] if self.clock else []))

    def spent(self, u: ArrayLike) -> float:
        """Thrust the vehicle pays for under control ``u``, in the control's units."""
        return float(self.inner.spent(u))  # type: ignore[attr-defined]

    @cached_property
    def _function(self) -> ca.Function:
        """The equations and their Jacobians as one CasADi function."""
        t = ca.SX.sym("t")
        x = ca.SX.sym("x", self.state_dim)
        u = ca.SX.sym("u", self.control_dim)
        paid = ca.SX.sym("paid")
        split = [x[i] for i in range(self.state_dim)]
        controls = [u[i] for i in range(self.control_dim)]
        extra = (paid,) if self.effort is not None else ()
        rate = ca.vertcat(*self.equations(t, split, controls, *extra))
        outputs = [rate, ca.jacobian(rate, x), ca.jacobian(rate, u), ca.jacobian(rate, paid)]
        return ca.Function("extended", [t, x, u, paid], outputs)

    def _evaluate(
        self, t: float, x: ArrayLike, u: ArrayLike, paid: float | None
    ) -> tuple[NDArray[np.float64], ...]:
        x_arr = np.asarray(x, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        if paid is None:
            paid = self.spent(u_arr) if self.effort is not None else 0.0
        rate, A, B, e = self._function(float(t), x_arr, u_arr, float(paid))
        return np.array(rate).ravel(), np.array(A), np.array(B), np.array(e).ravel()

    def rhs(
        self, t: float, x: ArrayLike, u: ArrayLike, paid: float | None = None
    ) -> NDArray[np.float64]:
        """Time derivative of the state under control ``u``.

        ``paid`` is the thrust the vehicle pays for, if it is commanded
        separately from the thrust delivered; see the inner model.
        """
        return self._evaluate(t, x, u, paid)[0]

    def jacobians(
        self, t: float, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx`` and ``B = df/du``, by automatic differentiation.

        They are derivatives of :meth:`equations` itself, so they include how
        the state rate changes with each constant. For a model that carries
        mass, ``B`` includes the slope of the thrust paid for, taken as zero
        where the thrust, or a component of it, is zero.
        """
        _, A, B, e = self._evaluate(t, x, u, None)
        u_arr = np.asarray(u, dtype=np.float64)
        if self.effort == "magnitude":
            size = float(np.linalg.norm(u_arr))
            slope = u_arr / size if size > 0.0 else np.zeros_like(u_arr)
        elif self.effort == "per_axis":
            slope = np.sign(u_arr)
        elif self.effort == "energy":
            slope = u_arr
        else:
            return A, B
        return A, B + np.outer(e, slope)

    def effort_jacobians(
        self, t: float, x: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """How the state rate depends on the control and on the thrust paid for.

        The dynamics are linear in both: ``f = f0 + B u + e E(u)``.
        """
        _, _, B, e = self._evaluate(t, x, np.zeros(self.control_dim), 0.0)
        return B, e
