r"""One thrust plan flown in several cases at once.

A plan that works only if everything goes as planned is fragile. An engine
delivers a little more or less than commanded, points a little off, starts
late, or drops out for some hours. To design a plan that survives such cases,
the plan is flown in all of them at once: the state becomes one copy of the
vehicle's state per case, every copy is driven by the same commanded control
:math:`u(t)`, and each copy sees it through its own case,

.. math::

    \dot x_s = f\bigl(t,\ x_s,\ w_s(t)\, G_s\, u\bigr), \qquad s = 1, \dots, S,

with :math:`G_s` a fixed matrix (the thrust delivered per unit commanded,
turned by the pointing error) and :math:`w_s(t)` a window that is zero while
that case's engine is out and one otherwise. A late start is a different
starting state: on an unpowered path, starting the same plan later is starting
it from further along the path.

The stack is a controlled model like any other, linear in the control wherever
the model inside is, so every transcription, the propagator, the feasibility
report and the Pontryagin report take it unchanged. Its state is ordered as
all positions, all velocities, then whatever else each copy carries (a mass),
so that tools that treat positions and velocities by kind still can.

Reference: G. C. Calafiore and M. C. Campi, "The scenario approach to robust
control design", IEEE Transactions on Automatic Control 51 (2006), 742-753,
on designing for a set of sampled cases at once.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import ControlledModel
from orbitect.models.extended import position_dim
from orbitect.models.smooth import smooth_step

__all__ = ["Case", "Cases"]


@dataclass(frozen=True)
class Case:
    """One way a flight can differ from the plan.

    Parameters
    ----------
    name : str
        Plain-language label, for tables.
    thrust : float
        Thrust delivered per unit commanded: 1.02 is an engine 2 percent strong.
    pointing : sequence of float
        Pointing error as a small rotation, radians about each axis of the
        frame of the state. Empty for none. Only for a control with three
        components.
    delay : float
        How late the plan starts, in nondimensional time. The vehicle coasts
        that long from the problem's start and then flies the plan unchanged.
    outage : tuple of float, optional
        A stretch with the engine out: when it begins and how long it lasts,
        in nondimensional time on the plan's clock. The plan goes on as
        written afterward; nothing is made up.
    """

    name: str = "As planned"
    thrust: float = 1.0
    pointing: tuple[float, ...] = ()
    delay: float = 0.0
    outage: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.thrust) and self.thrust > 0.0):
            raise ValueError(f"thrust must be finite and positive, got {self.thrust!r}")
        pointing = tuple(float(v) for v in self.pointing)
        if pointing and len(pointing) != 3:
            raise ValueError("pointing is a rotation about three axes, or empty")
        object.__setattr__(self, "pointing", pointing)
        if not self.delay >= 0.0:
            raise ValueError(f"delay must not be negative, got {self.delay!r}")
        if self.outage is not None:
            begin, length = (float(v) for v in self.outage)
            if not length > 0.0:
                raise ValueError(f"an outage needs a positive length, got {length!r}")
            object.__setattr__(self, "outage", (begin, length))

    @property
    def nominal(self) -> bool:
        """Whether this case is the plan itself, with nothing off."""
        return (
            self.thrust == 1.0
            and not any(self.pointing)
            and self.delay == 0.0
            and self.outage is None
        )

    def scaled(self, factor: float) -> Case:
        """Return the same case with every error ``factor`` times as large.

        The thrust error, the pointing error, the delay and the length of an
        outage are scaled; an outage begins when it did. Used to grow a
        spread of errors in steps.
        """
        outage = None if self.outage is None else (self.outage[0], factor * self.outage[1])
        return Case(
            self.name,
            1.0 + factor * (self.thrust - 1.0),
            tuple(factor * v for v in self.pointing),
            factor * self.delay,
            outage if outage is None or outage[1] > 0.0 else None,
        )

    def gain(self, m: int) -> NDArray[np.float64]:
        """Thrust delivered per unit commanded, as a matrix on the control, shape (m, m).

        The thrust factor times the rotation of the pointing error (Rodrigues'
        formula), so a pointing error turns the thrust and does not shrink it.
        """
        if not any(self.pointing):
            return self.thrust * np.eye(m)
        if m != 3:
            raise ValueError("a pointing error needs a control with three components")
        vector = np.array(self.pointing)
        angle = float(np.linalg.norm(vector))
        k = vector / angle
        cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        rotation = np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross
        return np.asarray(self.thrust * rotation)

    def window(self, t: Any, ramp: float) -> Any:
        """Share of the thrust that gets through at time ``t``: zero during an outage.

        The engine goes out and comes back over ``ramp`` times the outage's
        length at each end, on a curve with two continuous derivatives, so an
        optimizer can differentiate through it. It is exactly zero in between
        and exactly one outside. Takes numbers and CasADi symbols.
        """
        if self.outage is None:
            return 1.0 + 0.0 * t
        begin, length = self.outage
        width = 0.5 * ramp * length
        going = smooth_step(t - (begin + width), width, compact=True)
        back = smooth_step(t - (begin + length - width), width, compact=True)
        return 1.0 - going + back


@dataclass(frozen=True)
class Cases:
    """A controlled model flown in several cases at once under one commanded control.

    Parameters
    ----------
    model : ControlledModel
        The vehicle's dynamics: positions, as many velocities, then anything
        else it carries. Its burns must not act in an instant.
    cases : sequence of Case
        The cases, the plan itself first by convention.
    ramp : float
        Share of an outage's length over which the engine goes out and comes
        back, at each end.
    """

    model: ControlledModel
    cases: tuple[Case, ...]
    ramp: float = 0.1

    def __post_init__(self) -> None:
        object.__setattr__(self, "cases", tuple(self.cases))
        if not self.cases:
            raise ValueError("give at least one case")
        if getattr(self.model, "impulsive", False):
            raise ValueError(
                "cases need an engine of limited thrust: a burn that acts in an "
                "instant has no duration for an outage to interrupt"
            )
        if not 0.0 < self.ramp <= 1.0:
            raise ValueError(f"ramp must be above 0 and at most 1, got {self.ramp!r}")
        for case in self.cases:
            case.gain(self.model.control_dim)  # refuses a pointing error it cannot apply

    # --- Layout -------------------------------------------------------------------
    @property
    def count(self) -> int:
        """Number of cases."""
        return len(self.cases)

    @property
    def state_dim(self) -> int:
        """Number of state components: the inner model's, once per case."""
        return self.count * self.model.state_dim

    @property
    def control_dim(self) -> int:
        """Number of control components, the inner model's."""
        return self.model.control_dim

    @property
    def position_dim(self) -> int:
        """Number of position components at the front of the state: every case's."""
        return self.count * position_dim(self.model)

    @property
    def effort(self) -> str | None:
        """What the inner model's propellant flow is proportional to, or None."""
        return getattr(self.model, "effort", None)

    @property
    def mass_index(self) -> int | None:
        """Index of the first case's mass in the state, or None without a mass."""
        inner = getattr(self.model, "mass_index", None)
        return None if inner is None else int(self.columns(0)[int(inner)])

    @property
    def state_names(self) -> tuple[str, ...]:
        """One label per state component: the case and the inner component."""
        names = [""] * self.state_dim
        for index, case in enumerate(self.cases):
            for j, column in enumerate(self.columns(index)):
                names[int(column)] = f"{case.name}: state {j}"
        return tuple(names)

    def columns(self, case: int) -> NDArray[np.intp]:
        """Where one case's state sits in the stacked state, shape (inner state,)."""
        if not 0 <= case < self.count:
            raise IndexError(f"no case {case}; there are {self.count}")
        n, half, S = self.model.state_dim, position_dim(self.model), self.count
        rest = n - 2 * half
        return np.concatenate(
            [
                case * half + np.arange(half),
                S * half + case * half + np.arange(half),
                2 * S * half + case * rest + np.arange(rest),
            ]
        ).astype(np.intp)

    def stack(self, states: ArrayLike) -> NDArray[np.float64]:
        """Lay states of shape (..., cases, inner state) out as stacked states."""
        arr = np.asarray(states, dtype=np.float64)
        if arr.shape[-2:] != (self.count, self.model.state_dim):
            raise ValueError(
                f"states must end in shape {(self.count, self.model.state_dim)}, got {arr.shape}"
            )
        out = np.empty((*arr.shape[:-2], self.state_dim))
        for case in range(self.count):
            out[..., self.columns(case)] = arr[..., case, :]
        return out

    def unstack(self, x: ArrayLike) -> NDArray[np.float64]:
        """Split stacked states of shape (..., state) into (..., cases, inner state)."""
        arr = np.asarray(x, dtype=np.float64)
        return np.stack([arr[..., self.columns(case)] for case in range(self.count)], axis=-2)

    def lifted(self, function: Any, case: int) -> Any:
        """Return a function of the stacked state that applies ``function`` to one case.

        For constraints and end costs written on the inner state.
        """
        columns = [int(c) for c in self.columns(case)]
        return lambda x: function([x[c] for c in columns])

    # --- Dynamics -----------------------------------------------------------------
    def equations(
        self, t: Any, x: Sequence[Any], u: Sequence[Any], effort: Any = None
    ) -> tuple[Any, ...]:
        """Right-hand side on scalar components: every case's, each under its own thrust.

        ``effort`` is the thrust paid for under the commanded control. A case
        pays for what its engine delivers: the commanded amount times its
        thrust factor (its square for a model that pays for thrust energy),
        and nothing while its engine is out.
        """
        m = self.control_dim
        rates: list[Any] = [None] * self.state_dim
        for index, case in enumerate(self.cases):
            columns = [int(c) for c in self.columns(index)]
            through = case.window(t, self.ramp)
            gain = case.gain(m)
            thrust = [
                through * sum(float(gain[i, j]) * u[j] for j in range(m) if gain[i, j] != 0.0)
                for i in range(m)
            ]
            state = [x[c] for c in columns]
            if self.effort is None:
                inner = self.model.equations(t, state, thrust)
            else:
                if effort is None:
                    raise ValueError("a model that carries mass needs the thrust paid for")
                power = 2 if self.effort == "energy" else 1
                paid = through**power * case.thrust**power * effort
                inner = self.model.equations(t, state, thrust, paid)  # type: ignore[call-arg]
            for column, rate in zip(columns, inner, strict=True):
                rates[column] = rate
        return tuple(rates)

    def spent(self, u: ArrayLike) -> float:
        """Thrust paid for under the commanded control ``u``, in the control's units."""
        return float(self.model.spent(u))  # type: ignore[attr-defined]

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
        return ca.Function("cases", [t, x, u, paid], outputs)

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
        """Time derivative of the stacked state under the commanded control ``u``."""
        return self._evaluate(t, x, u, paid)[0]

    def jacobians(
        self, t: float, x: ArrayLike, u: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Jacobians ``A = df/dx`` and ``B = df/du``, by automatic differentiation.

        For a model that carries mass, ``B`` includes the slope of the thrust
        paid for, taken as zero where the thrust, or a component of it, is zero.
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
