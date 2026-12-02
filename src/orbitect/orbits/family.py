r"""Families of periodic orbits: built by continuation, then searched and measured.

:func:`continue_family` starts from one orbit and walks along its family with
:func:`orbitect.orbits.continuation.trace_curve`. The result is a
:class:`Family`: the members found, their periods, Jacobi constants and
stability indices, and the means to get any member in between.

A family is a curve, so a member is named by its distance :math:`s` along that
curve from the first one. :meth:`Family.member` returns the orbit at any
:math:`s`, corrected to the same tolerance as the members themselves, and
:meth:`Family.at` finds the members with a given period, Jacobi constant or
starting coordinate. A family can pass through the same value more than once, so
it returns all of them.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.base import Model
from orbitect.orbits.catalog import PeriodicOrbit
from orbitect.orbits.continuation import Curve, Method, trace_curve
from orbitect.orbits.shooting import ShootingEquations, correct
from orbitect.orbits.stability import multiplier_of, stability_indices
from orbitect.propagate.propagator import propagate
from orbitect.verify.propagation import monodromy

__all__ = ["Family", "closest_approach", "continue_family"]

Quantity = Callable[[NDArray[np.float64], float], float]


def closest_approach(model: Model, x0: ArrayLike, period: float, center: ArrayLike) -> float:
    """Smallest distance between an orbit and a fixed point, over one period.

    Parameters
    ----------
    model : Model
        Dynamics whose first three state components are the position.
    x0 : array_like
        A state on the orbit, nondimensional.
    period : float
        The orbit's period, nondimensional time.
    center : array_like
        The point, such as a body's position in the rotating frame, shape (3,).

    Returns
    -------
    float
        The distance, in the model's length unit. Every moment at which the
        orbit stops approaching the point is located, so a brief close pass is
        not missed between steps.
    """
    point = np.asarray(center, dtype=np.float64)

    def closing(t: float, x: NDArray[np.float64]) -> float:
        return float((x[:3] - point) @ x[3:6])

    closing.direction = 1  # type: ignore[attr-defined]
    flown = propagate(model, x0, (0.0, float(period)), events=[closing])
    candidates = [flown.x[0, :3], flown.x[-1, :3], *flown.x_events[0][:, :3]]
    return float(min(np.linalg.norm(position - point) for position in candidates))


@dataclass(frozen=True)
class Family:
    """A family of periodic orbits found by continuation.

    Attributes
    ----------
    name : str
        Label for the family, such as ``"halo"``.
    system : System
        The three-body system, for units.
    model : Model
        Dynamics the orbits are periodic in.
    equations : ShootingEquations
        The shooting equations the members solve.
    curve : Curve
        The walk that found the members: their unknowns, tangents and distance
        along the family.
    x0 : numpy.ndarray
        A state on each member, nondimensional, rotating frame, shape (n, d).
    period : numpy.ndarray
        Periods, nondimensional time, shape (n,).
    jacobi : numpy.ndarray
        Jacobi constants, shape (n,). NaN for a model without one.
    indices : numpy.ndarray or None
        Signed stability indices of each member, from the largest down, complex,
        shape (n, k). None if stability was not asked for.
    tol : float
        Tolerance the members were corrected to; members found later by
        :meth:`member` and :meth:`at` are held to the same.
    """

    name: str
    system: System
    model: Model
    equations: ShootingEquations
    curve: Curve
    x0: NDArray[np.float64]
    period: NDArray[np.float64]
    jacobi: NDArray[np.float64]
    indices: NDArray[np.complex128] | None = None
    tol: float = 1e-11

    def __len__(self) -> int:
        return int(self.period.size)

    @property
    def arclength(self) -> NDArray[np.float64]:
        """Distance of each member along the family from the first, shape (n,)."""
        return self.curve.arclength

    @property
    def period_days(self) -> NDArray[np.float64]:
        """Periods in days, shape (n,)."""
        return np.asarray(units.time_to_days(self.period, self.system))

    @property
    def stability(self) -> NDArray[np.float64]:
        """The catalog's unsigned stability index of each member, shape (n,).

        ``(|l| + 1/|l|) / 2`` for the largest multiplier ``l``; 1 means stable.
        """
        if self.indices is None:
            raise ValueError("this family was built without stability indices")
        growth = np.array([[abs(multiplier_of(nu)) for nu in row] for row in self.indices])
        largest = growth.max(axis=1)
        result: NDArray[np.float64] = 0.5 * (largest + 1.0 / largest)
        return result

    @property
    def stable(self) -> NDArray[np.bool_]:
        """Whether each member is linearly stable, to a tolerance of 1e-6, shape (n,)."""
        if self.indices is None:
            raise ValueError("this family was built without stability indices")
        inside = np.abs(self.indices.real) <= 1.0 + 1e-6
        real = np.abs(self.indices.imag) <= 1e-6
        result: NDArray[np.bool_] = np.all(inside & real, axis=1)
        return result

    @property
    def reason(self) -> str:
        """Why the walk along the family ended, in plain words."""
        return self.curve.reason

    @property
    def complete(self) -> bool:
        """False if a time limit ended the walk before the family did."""
        return self.curve.complete

    def _orbit(self, x0: NDArray[np.float64], period: float, label: str) -> PeriodicOrbit:
        matrix = monodromy(self.model, x0, period)
        growth = float(np.abs(np.linalg.eigvals(matrix)).max())
        if self.indices is not None:
            pairs = stability_indices(matrix, trivial=x0.size // 2 - self.indices.shape[1])
            growth = max(abs(multiplier_of(nu)) for nu in pairs)
        return PeriodicOrbit(
            name=label,
            family=self.name,
            system=self.system,
            x0=x0,
            period=float(period),
            jacobi=_jacobi(self.model, x0),
            stability=0.5 * (growth + 1.0 / growth),
            description=f"A member of the {self.system.name} {self.name} family.",
        )

    def __getitem__(self, index: int) -> PeriodicOrbit:
        i = range(len(self))[index]
        return self._orbit(self.x0[i], float(self.period[i]), f"{self.name}_{i}")

    # --- Members in between ---------------------------------------------------

    def _solve(self, s: float, tol: float | None = None) -> NDArray[np.float64]:
        """Unknowns of the member at distance ``s`` along the family."""
        lengths = self.curve.arclength
        if not lengths[0] <= s <= lengths[-1]:
            raise ValueError(f"s must be between {lengths[0]:g} and {lengths[-1]:g}, got {s:g}")
        k = min(int(np.searchsorted(lengths, s, side="right")) - 1, len(lengths) - 2)
        points = self.curve.points
        if len(lengths) == 1 or s == lengths[k]:
            return np.array(points[k])
        if s == lengths[k + 1]:
            return np.array(points[k + 1])
        span = lengths[k + 1] - lengths[k]
        u = (s - lengths[k]) / span
        # A cubic through both members with their tangents, then a correction
        # held at right angles to the family.
        guess = (
            (2 * u**3 - 3 * u**2 + 1) * self.curve.points[k]
            + (u**3 - 2 * u**2 + u) * span * self.curve.tangents[k]
            + (-2 * u**3 + 3 * u**2) * self.curve.points[k + 1]
            + (u**3 - u**2) * span * self.curve.tangents[k + 1]
        )
        along = (1 - u) * self.curve.tangents[k] + u * self.curve.tangents[k + 1]
        along /= np.linalg.norm(along)
        return correct(
            self.equations,
            guess,
            rows=along,
            targets=[float(along @ guess)],
            tol=self.tol if tol is None else tol,
        ).unknowns

    def member(self, s: float) -> PeriodicOrbit:
        """Return the orbit at distance ``s`` along the family.

        Between two members found by the walk it is interpolated and then
        corrected, so it closes as well as they do.

        Parameters
        ----------
        s : float
            Distance along the family from its first member, in the units of
            :attr:`arclength`.
        """
        x0, period = self.equations.orbit(self._solve(s))
        return self._orbit(x0, period, f"{self.name}_s{s:.6f}")

    def locate(
        self,
        quantity: Quantity,
        value: float,
        *,
        xtol: float = 1e-12,
        known: ArrayLike | None = None,
    ) -> list[float]:
        """Find where a quantity takes a value along the family.

        Parameters
        ----------
        quantity : callable
            ``quantity(x0, period)`` returns a number for an orbit, and varies
            continuously along the family.
        value : float
            The value to find.
        xtol : float
            Tolerance on the distance along the family.
        known : array_like, optional
            The quantity at each member, shape (n,), if it is already at hand.
            It saves evaluating a costly quantity on every member again.

        Returns
        -------
        list of float
            Distances along the family, in order, at which the quantity equals
            the value. Empty if it never does. A crossing is found only where
            the quantity is on opposite sides of the value at two neighboring
            members.
        """
        if known is not None:
            offsets = np.asarray(known, dtype=np.float64) - value
            if offsets.shape != (len(self),):
                raise ValueError(f"known must have shape ({len(self)},), got {offsets.shape}")
        else:
            offsets = np.array(
                [
                    quantity(x0, float(period)) - value
                    for x0, period in zip(self.x0, self.period, strict=True)
                ]
            )
        lengths = self.curve.arclength

        def offset(s: float) -> float:
            x0, period = self.equations.orbit(self._solve(s))
            return quantity(x0, period) - value

        found: list[float] = []
        for k in range(len(self) - 1):
            if offsets[k] == 0.0:
                found.append(float(lengths[k]))
            elif offsets[k] * offsets[k + 1] < 0.0:
                found.append(
                    float(brentq(offset, lengths[k], lengths[k + 1], xtol=xtol, rtol=1e-14))
                )
        if len(self) and offsets[-1] == 0.0:
            found.append(float(lengths[-1]))
        return found

    def at(self, **target: float) -> list[PeriodicOrbit]:
        """Return the members with a given value of one quantity.

        Give exactly one of: ``period_days``, ``period`` (nondimensional),
        ``jacobi``, or the name of one of the equations' unknowns, such as ``x``
        or ``z`` for the starting coordinates of a symmetric orbit.

        Returns
        -------
        list of PeriodicOrbit
            Every member with that value, in order along the family. A family
            can pass through a value more than once, or never.

        Examples
        --------
        The family members with the Gateway orbit's period::

            family.at(period_days=6.5625)
        """
        if len(target) != 1:
            raise ValueError("give exactly one quantity, such as period_days=6.56")
        ((key, value),) = target.items()
        names = self.equations.names
        if key == "period_days":
            key, value = "period", float(units.days_to_nd(value, self.system))
        if key in names:
            i = names.index(key)
            # For an unknown the members' own values are at hand, and one pinned
            # correction lands on the value exactly.
            values = self.curve.points[:, i]
            lengths = self.curve.arclength
            orbits = []
            for k in range(len(self) - 1):
                low, high = values[k] - value, values[k + 1] - value
                if low == 0.0 or low * high < 0.0:
                    s = lengths[k] + (lengths[k + 1] - lengths[k]) * low / (low - high)
                    guess = self._solve(float(s), tol=1e-6)
                    guess[i] = value
                    solved = correct(self.equations, guess, fix=key, tol=self.tol)
                    orbits.append(self._orbit(solved.x0, solved.period, f"{self.name}_{key}"))
            if len(self) and values[-1] == value:
                orbits.append(self[-1])
            return orbits
        if key == "jacobi":
            return [
                self.member(s) for s in self.locate(lambda x0, _: _jacobi(self.model, x0), value)
            ]
        raise ValueError(
            f"unknown quantity {key!r}; give period_days, period, jacobi or one of {list(names)}"
        )

    # --- Measures ---------------------------------------------------------------

    def closest_approach_km(self, body: str = "secondary") -> NDArray[np.float64]:
        """Closest distance of each member to the center of a body, in km.

        Parameters
        ----------
        body : {"secondary", "primary"}
            The smaller body (the Moon, for Earth-Moon) or the larger one.

        Returns
        -------
        numpy.ndarray
            Shape (n,). Compare it with a body's radius to see which members
            would hit the surface, or with a keepout radius.
        """
        if body not in ("secondary", "primary"):
            raise ValueError("body must be 'secondary' or 'primary'")
        x = self.system.x_secondary if body == "secondary" else self.system.x_primary
        center = np.array([x, 0.0, 0.0])
        nearest = [
            closest_approach(self.model, x0, float(period), center)
            for x0, period in zip(self.x0, self.period, strict=True)
        ]
        return np.asarray(units.length_to_km(np.array(nearest), self.system))

    def outside(self, radius_km: float, body: str = "secondary") -> NDArray[np.bool_]:
        """Whether each member stays outside a sphere around a body, shape (n,).

        Parameters
        ----------
        radius_km : float
            Radius of the sphere, in km: a keepout zone or the body's own radius.
        body : {"secondary", "primary"}
            The body at the sphere's center.
        """
        result: NDArray[np.bool_] = self.closest_approach_km(body) > radius_km
        return result

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per member, for a table or a front end.

        Keys end in their unit. States are nondimensional in the rotating frame.
        """
        rows = []
        for i in range(len(self)):
            row: dict[str, Any] = {
                "index": i,
                "arclength": float(self.curve.arclength[i]),
                "state": [float(v) for v in self.x0[i]],
                "period_days": float(self.period_days[i]),
                "jacobi": float(self.jacobi[i]),
            }
            if self.indices is not None:
                row["stability_indices"] = [
                    float(nu.real) if abs(nu.imag) <= 1e-6 else None for nu in self.indices[i]
                ]
                row["stability_index"] = float(self.stability[i])
                row["stable"] = bool(self.stable[i])
            rows.append(row)
        return rows


def _jacobi(model: Model, x0: NDArray[np.float64]) -> float:
    constant = getattr(model, "jacobi_constant", None)
    return float(constant(x0)) if constant is not None else math.nan


def _reversed(curve: Curve) -> Curve:
    """Return the same curve walked the other way."""
    lengths = curve.arclength[-1] - curve.arclength[::-1]
    return Curve(
        curve.points[::-1],
        -curve.tangents[::-1],
        lengths,
        curve.iterations[::-1],
        curve.reason,
        complete=curve.complete,
    )


def continue_family(
    equations: ShootingEquations,
    x0: ArrayLike,
    period: float,
    *,
    model: Model | None = None,
    system: System = EARTH_MOON,
    name: str = "family",
    toward: tuple[str, int] = ("period", 1),
    both_ways: bool = False,
    stability: bool = True,
    trivial: int = 1,
    stop: Callable[[NDArray[np.float64], float], bool] | None = None,
    stop_before: Callable[[NDArray[np.float64], float], bool] | None = None,
    method: Method = "pseudo_arclength",
    parameter: str | None = None,
    step: float = 0.01,
    min_step: float = 1e-7,
    max_step: float = 0.05,
    max_members: int = 500,
    max_turn_deg: float = 20.0,
    tol: float = 1e-11,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Family:
    """Build a family of periodic orbits by continuation from one member.

    Parameters
    ----------
    equations : ShootingEquations
        Shooting equations for the kind of orbit, such as
        :class:`~orbitect.orbits.shooting.SymmetricShooting`.
    x0 : array_like
        A state on the starting orbit, or close to one, nondimensional.
    period : float
        Its period, nondimensional time.
    model : Model, optional
        The dynamics. Defaults to ``equations.model``.
    system : System
        The three-body system, for units.
    name : str
        Label for the family.
    toward : (str, int)
        Which way to set off: an unknown's name and +1 or -1 for whether it
        rises or falls at first.
    both_ways : bool
        Also walk the other way from the start. The start then sits in the
        middle of the family, and the family runs in the direction of
        ``toward``.
    stability : bool
        Compute each member's stability indices. This takes one more
        propagation per member.
    trivial : int
        Number of multiplier pairs fixed at 1; see
        :func:`~orbitect.orbits.stability.stability_indices`.
    stop : callable, optional
        ``stop(x0, period)`` returns True to end the walk at that member, which
        is kept. With ``both_ways`` it applies in each direction.
    stop_before : callable, optional
        As ``stop``, but the member that meets it is left out: the family ends
        at the last member before it.
    method, parameter, step, min_step, max_step, max_turn_deg, tol
        Passed to :func:`~orbitect.orbits.continuation.trace_curve`.
    max_members : int
        Most members to find in each direction.
    max_seconds : float, optional
        Wall-clock limit in seconds, for the whole call. The walk stops within
        one member of it and the family is returned as far as it got, with
        ``complete`` False and the reason in ``reason``.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        member is found. The total is not known in advance.

    Returns
    -------
    Family
    """
    dynamics = model if model is not None else getattr(equations, "model", None)
    if dynamics is None:
        raise ValueError("give the model; these equations do not carry one")

    def halt(unknowns: NDArray[np.float64]) -> bool:
        assert stop is not None
        return stop(*equations.orbit(unknowns))

    watch = Watch(max_seconds, progress)
    known: dict[bytes, NDArray[np.complex128]] = {}

    def index_of(unknowns: NDArray[np.float64]) -> NDArray[np.complex128]:
        key = unknowns.tobytes()
        if key not in known:
            state, time = equations.orbit(unknowns)
            known[key] = stability_indices(monodromy(dynamics, state, time), trivial=trivial)
        return known[key]

    count = 0

    def record(unknowns: NDArray[np.float64]) -> None:
        # Stability is worked out as each member is found, so that a time limit
        # covers it and a partial family still has it.
        nonlocal count
        fresh = unknowns.tobytes() not in known
        if stability:
            index_of(unknowns)
        elif fresh:
            known[unknowns.tobytes()] = np.zeros(0, dtype=np.complex128)
        if fresh:
            count += 1
            _, time = equations.orbit(unknowns)
            days = float(units.time_to_days(time, system))
            watch.tell(count, None, f"{name} member {count}: period {days:.3f} days")

    options: dict[str, Any] = {
        "on_point": record,
        "method": method,
        "parameter": parameter,
        "step": step,
        "min_step": min_step,
        "max_step": max_step,
        "max_points": max_members,
        "stop": halt if stop is not None else None,
        "stop_before": (
            (lambda unknowns: stop_before(*equations.orbit(unknowns)))
            if stop_before is not None
            else None
        ),
        "max_turn_deg": max_turn_deg,
        "tol": tol,
    }
    start = equations.unknowns(x0, period)
    curve = trace_curve(equations, start, toward=toward, max_seconds=watch.remaining, **options)
    if both_ways and not curve.closed:
        other = trace_curve(
            equations,
            curve.points[0],
            toward=(toward[0], -toward[1]),
            max_seconds=watch.remaining,
            **options,
        )
        back = _reversed(other)
        curve = Curve(
            np.vstack([back.points[:-1], curve.points]),
            np.vstack([back.tangents[:-1], curve.tangents]),
            np.concatenate([back.arclength[:-1], back.arclength[-1] + curve.arclength]),
            np.concatenate([back.iterations[:-1], curve.iterations]),
            f"{curve.reason}; the other way, {other.reason}",
            complete=curve.complete and other.complete,
        )

    if not curve.complete:
        # Say the limit the caller set, not the share of it a walk was handed.
        curve = dataclasses.replace(curve, reason=watch.reason)
    orbits = [equations.orbit(point) for point in curve.points]
    states = np.array([state for state, _ in orbits])
    periods = np.array([time for _, time in orbits])
    constants = np.array([_jacobi(dynamics, state) for state in states])
    indices = None
    if stability:
        indices = np.array([index_of(point) for point in curve.points])
    return Family(
        name, system, dynamics, equations, curve, states, periods, constants, indices, tol
    )
