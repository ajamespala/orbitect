r"""Periodic orbits as roots of shooting equations.

A periodic orbit is written as a vector of unknowns :math:`X` and a set of
equations :math:`F(X) = 0` that hold exactly when the orbit closes. There is
always at least one more unknown than there are independent equations, because
periodic orbits come in families: the solutions form a curve, and
:mod:`orbitect.orbits.continuation` walks along it.

Two formulations are provided.

:class:`SymmetricShooting`
    For orbits with a mirror symmetry. The CR3BP is unchanged by reflecting
    through the x-z plane while reversing time, so an orbit that crosses that
    plane at a right angle twice is periodic: its second half mirrors its first.
    The unknowns are the three free components of the starting state and the
    period; the equations ask for a second right-angle crossing half a period
    later. Orbits that cross the x-axis at a right angle have the same property.

:class:`PeriodicShooting`
    For any periodic orbit of any autonomous model. The unknowns are states at
    several points around the orbit and the period; the equations ask each arc to
    end where the next begins.

Both can split the orbit into several arcs (multiple shooting). An error at the
start of one long arc is multiplied by that arc's whole state transition matrix,
which near a close pass of the Moon is enormous. Several short arcs each multiply
errors far less, and the corrector solves for all of them at once.

Every equation's derivative comes from the propagator's state transition matrix
and the model's right-hand side. Nothing is differentiated by hand.

:func:`correct` solves the equations by Newton's method, taking the smallest step
that satisfies the linearized equations. That handles both an underdetermined
system (more unknowns than equations: it finds the nearest orbit) and equations
that repeat each other. In a model with a conserved quantity the closure
equations of :class:`PeriodicShooting` are dependent, since an arc cannot end with
the wrong Jacobi constant, and a plain square solve would be singular at every
orbit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.models.base import Model
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, propagate

__all__ = [
    "PeriodicShooting",
    "ShootingEquations",
    "ShootingError",
    "ShootingResult",
    "SymmetricShooting",
    "correct",
]

Symmetry = Literal["xz_plane", "x_axis"]

# For each symmetry: the components of the starting state that are free, and the
# components that must vanish at a right-angle crossing.
_FREE = {"xz_plane": (0, 2, 4), "x_axis": (0, 4, 5)}
_ZERO = {"xz_plane": (1, 3, 5), "x_axis": (1, 2, 3)}
_NAMES = ("x", "y", "z", "vx", "vy", "vz")


class ShootingError(RuntimeError):
    """The corrector did not converge."""


class ShootingEquations(Protocol):
    """Equations whose roots are periodic orbits.

    Anything with these members can be corrected by :func:`correct` and followed
    by :func:`orbitect.orbits.continuation.trace_curve`.
    """

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each unknown; the last is ``"period"``."""
        ...

    def evaluate(
        self, unknowns: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the equations' values, shape (m,), and their Jacobian, shape (m, n)."""
        ...

    def orbit(self, unknowns: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """Return a state on the orbit and its period."""
        ...

    def unknowns(self, x0: ArrayLike, period: float) -> NDArray[np.float64]:
        """Return the unknowns for an approximate orbit through ``x0``."""
        ...


@dataclass(frozen=True)
class SymmetricShooting:
    """Shooting equations for an orbit that mirrors itself.

    The orbit starts at a right-angle crossing of the symmetry set and must make
    another one half a period later.

    Attributes
    ----------
    model : Model
        Six-state dynamics with the CR3BP's mirror symmetries.
    symmetry : {"xz_plane", "x_axis"}
        ``"xz_plane"``: the orbit crosses the x-z plane at a right angle, so its
        starting state is ``[x, 0, z, 0, vy, 0]``. Halo, Lyapunov, butterfly,
        distant retrograde and resonant orbits are of this kind. ``"x_axis"``:
        it crosses the x-axis at a right angle, starting from
        ``[x, 0, 0, 0, vy, vz]``, as axial orbits do.
    planar : bool
        Keep the orbit in the x-y plane: ``z`` and ``vz`` are left out of the
        unknowns and the equations. Use it for families that live in the plane,
        so the corrector cannot wander onto a family that leaves it.
    arcs : int
        Number of arcs the half orbit is split into.
    rtol, atol : float
        Integrator tolerances.

    Notes
    -----
    The unknowns are the free components of the starting state, then the states
    at the inner arc boundaries, then the full period.
    """

    model: Model
    symmetry: Symmetry = "xz_plane"
    planar: bool = False
    arcs: int = 1
    rtol: float = DEFAULT_RTOL
    atol: float = DEFAULT_ATOL

    def __post_init__(self) -> None:
        if self.model.state_dim != 6:
            raise ValueError("symmetric shooting needs a six-state model")
        if self.symmetry not in _FREE:
            raise ValueError(f"unknown symmetry {self.symmetry!r}; choose from {sorted(_FREE)}")
        if self.arcs < 1:
            raise ValueError("arcs must be at least 1")
        if self.planar and self.symmetry == "x_axis":
            raise ValueError("an orbit in the x-y plane crosses the x-z plane; use that symmetry")

    @property
    def _free(self) -> list[int]:
        return [i for i in _FREE[self.symmetry] if not (self.planar and i in (2, 5))]

    @property
    def _zero(self) -> list[int]:
        return [i for i in _ZERO[self.symmetry] if not (self.planar and i in (2, 5))]

    @property
    def _inner(self) -> list[int]:
        """Components of an inner boundary state that are unknowns."""
        return [0, 1, 3, 4] if self.planar else [0, 1, 2, 3, 4, 5]

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each unknown; the last is ``"period"``."""
        names = [_NAMES[i] for i in self._free]
        for arc in range(1, self.arcs):
            names += [f"{_NAMES[i]}_{arc}" for i in self._inner]
        return (*names, "period")

    def _nodes(self, unknowns: NDArray[np.float64]) -> NDArray[np.float64]:
        free, inner = self._free, self._inner
        nodes = np.zeros((self.arcs, 6))
        nodes[0, free] = unknowns[: len(free)]
        rest = unknowns[len(free) : -1].reshape(self.arcs - 1, len(inner))
        nodes[1:, inner] = rest
        return nodes

    def evaluate(
        self, unknowns: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the equations' values and their Jacobian at ``unknowns``."""
        free, inner, zero = self._free, self._inner, self._zero
        nodes = self._nodes(np.asarray(unknowns, dtype=np.float64))
        period = float(unknowns[-1])
        span = 0.5 * period / self.arcs
        size = len(free) + (self.arcs - 1) * len(inner) + 1
        rows_total = (self.arcs - 1) * len(inner) + len(zero)
        values = np.zeros(rows_total)
        jacobian = np.zeros((rows_total, size))

        row = 0
        column = 0
        for arc in range(self.arcs):
            flown = propagate(
                self.model, nodes[arc], (0.0, span), stm=True, rtol=self.rtol, atol=self.atol
            )
            assert flown.stm is not None
            end, stm = flown.x[-1], flown.stm[-1]
            rate = self.model.rhs(span, end)
            own = free if arc == 0 else inner
            last = arc == self.arcs - 1
            keep = zero if last else inner
            count = len(keep)
            values[row : row + count] = end[keep] - (0.0 if last else nodes[arc + 1][keep])
            jacobian[row : row + count, column : column + len(own)] = stm[np.ix_(keep, own)]
            if not last:
                after = column + len(own)
                jacobian[row : row + count, after : after + count] = -np.eye(count)
            # Each arc lasts period / (2 * arcs).
            jacobian[row : row + count, -1] = rate[keep] / (2.0 * self.arcs)
            row += count
            column += len(own)
        return values, jacobian

    def orbit(self, unknowns: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """Return the starting state on the symmetry set and the period."""
        vector = np.asarray(unknowns, dtype=np.float64)
        return self._nodes(vector)[0], float(vector[-1])

    def unknowns(self, x0: ArrayLike, period: float) -> NDArray[np.float64]:
        """Return the unknowns for an approximate orbit starting at ``x0``.

        Raises
        ------
        ValueError
            If ``x0`` is not a right-angle crossing of the symmetry set, or is off
            the x-y plane when ``planar`` is set.
        """
        state = np.asarray(x0, dtype=np.float64)
        if state.shape != (6,):
            raise ValueError(f"x0 must have shape (6,), got {state.shape}")
        fixed = [i for i in range(6) if i not in self._free]
        if np.any(state[fixed] != 0.0):
            names = ", ".join(_NAMES[i] for i in fixed)
            raise ValueError(f"the starting state must have {names} equal to zero")
        parts = [state[self._free]]
        if self.arcs > 1:
            times = np.linspace(0.0, 0.5 * period, self.arcs + 1)[:-1]
            flown = propagate(
                self.model, state, (0.0, times[-1]), t_eval=times, rtol=self.rtol, atol=self.atol
            )
            parts.append(flown.x[1:][:, self._inner].ravel())
        return np.concatenate([*parts, [float(period)]])


@dataclass(frozen=True)
class PeriodicShooting:
    """Shooting equations for any periodic orbit of an autonomous model.

    The orbit is cut into ``arcs`` arcs of equal duration. Each arc must end at
    the next one's starting state, and the last at the first's.

    Attributes
    ----------
    model : Model
        Dynamics that do not depend on time.
    arcs : int
        Number of arcs.
    rtol, atol : float
        Integrator tolerances.

    Notes
    -----
    The unknowns are the starting state of each arc, then the period.

    Sliding every state forward along the orbit gives another solution, so the
    equations alone leave the starting point undetermined. One more row is
    appended to the Jacobian, with a zero beside it in the values: the direction
    of that slide. A Newton step, or a step along the family, then never moves
    along the orbit. The row is the right-hand side at each arc's start.
    """

    model: Model
    arcs: int = 4
    rtol: float = DEFAULT_RTOL
    atol: float = DEFAULT_ATOL

    def __post_init__(self) -> None:
        if self.arcs < 1:
            raise ValueError("arcs must be at least 1")

    @property
    def names(self) -> tuple[str, ...]:
        """Name of each unknown; the last is ``"period"``."""
        size = self.model.state_dim
        base = _NAMES if size == 6 else tuple(f"x{i}" for i in range(size))
        names = list(base)
        for arc in range(1, self.arcs):
            names += [f"{name}_{arc}" for name in base]
        return (*names, "period")

    def evaluate(
        self, unknowns: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the equations' values and their Jacobian at ``unknowns``."""
        size = self.model.state_dim
        vector = np.asarray(unknowns, dtype=np.float64)
        nodes = vector[:-1].reshape(self.arcs, size)
        span = float(vector[-1]) / self.arcs
        total = self.arcs * size
        values = np.zeros(total + 1)
        jacobian = np.zeros((total + 1, total + 1))
        for arc in range(self.arcs):
            flown = propagate(
                self.model, nodes[arc], (0.0, span), stm=True, rtol=self.rtol, atol=self.atol
            )
            assert flown.stm is not None
            end = flown.x[-1]
            after = (arc + 1) % self.arcs
            rows = slice(arc * size, (arc + 1) * size)
            values[rows] = end - nodes[after]
            jacobian[rows, arc * size : (arc + 1) * size] += flown.stm[-1]
            jacobian[rows, after * size : (after + 1) * size] -= np.eye(size)
            jacobian[rows, -1] = self.model.rhs(span, end) / self.arcs
            # The slide along the orbit, which a step must not contain.
            jacobian[-1, arc * size : (arc + 1) * size] = self.model.rhs(0.0, nodes[arc])
        jacobian[-1] /= np.linalg.norm(jacobian[-1])
        return values, jacobian

    def orbit(self, unknowns: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
        """Return the first arc's starting state and the period."""
        vector = np.asarray(unknowns, dtype=np.float64)
        return vector[: self.model.state_dim].copy(), float(vector[-1])

    def unknowns(self, x0: ArrayLike, period: float) -> NDArray[np.float64]:
        """Return the unknowns for an approximate orbit through ``x0``."""
        state = np.asarray(x0, dtype=np.float64)
        if state.shape != (self.model.state_dim,):
            raise ValueError(f"x0 must have shape ({self.model.state_dim},), got {state.shape}")
        if self.arcs == 1:
            return np.concatenate([state, [float(period)]])
        times = np.linspace(0.0, period, self.arcs + 1)[:-1]
        flown = propagate(
            self.model, state, (0.0, times[-1]), t_eval=times, rtol=self.rtol, atol=self.atol
        )
        return np.concatenate([flown.x.ravel(), [float(period)]])


@dataclass(frozen=True)
class ShootingResult:
    """A corrected orbit.

    Attributes
    ----------
    unknowns : numpy.ndarray
        The solved unknowns, in the order of the equations' ``names``.
    x0 : numpy.ndarray
        A state on the orbit, nondimensional.
    period : float
        The orbit's period, nondimensional time.
    iterations : int
        Number of Newton updates applied. Zero if the start already met the
        tolerance.
    residual : float
        Largest absolute value among the equations at the solution.
    jacobian : numpy.ndarray
        The equations' Jacobian at the solution, without any pinned rows.
    """

    unknowns: NDArray[np.float64]
    x0: NDArray[np.float64]
    period: float
    iterations: int
    residual: float
    jacobian: NDArray[np.float64]


def correct(
    equations: ShootingEquations,
    start: ArrayLike,
    *,
    fix: Sequence[str] | str = (),
    rows: ArrayLike | None = None,
    targets: ArrayLike | None = None,
    tol: float = 1e-11,
    max_iterations: int = 20,
) -> ShootingResult:
    r"""Solve shooting equations by Newton's method from a starting estimate.

    Each step :math:`\delta` is the smallest one that satisfies the linearized
    equations :math:`DF\,\delta = -F` in the least-squares sense. With nothing
    pinned the system has more unknowns than equations, and the result is the
    orbit nearest the start.

    Parameters
    ----------
    equations : ShootingEquations
        For example :class:`SymmetricShooting` or :class:`PeriodicShooting`.
    start : array_like
        Starting unknowns; ``equations.unknowns(x0, period)`` builds them from an
        approximate orbit.
    fix : str or sequence of str
        Names of unknowns to hold at their starting values, such as ``"period"``
        to find the family member with exactly that period.
    rows, targets : array_like, optional
        Extra linear conditions ``rows @ unknowns = targets``, shapes (k, n) and
        (k,). Continuation uses one to hold the step along the family.
    tol : float
        Converged when every equation, and every extra condition, is below this
        in absolute value.
    max_iterations : int
        Give up after this many Newton updates.

    Returns
    -------
    ShootingResult

    Raises
    ------
    ValueError
        If a name in ``fix`` is not an unknown.
    ShootingError
        If the iteration does not converge, or a trial orbit cannot be flown.
    """
    vector = np.array(start, dtype=np.float64)
    names = equations.names
    if vector.shape != (len(names),):
        raise ValueError(f"start must have shape ({len(names)},), got {vector.shape}")
    pinned = [fix] if isinstance(fix, str) else list(fix)
    unknown = [name for name in pinned if name not in names]
    if unknown:
        raise ValueError(f"cannot fix {unknown}; the unknowns are {list(names)}")

    extra = np.zeros((0, vector.size)) if rows is None else np.atleast_2d(np.asarray(rows, float))
    goal = np.zeros(0) if targets is None else np.atleast_1d(np.asarray(targets, float))
    if pinned:
        pins = np.zeros((len(pinned), vector.size))
        for k, name in enumerate(pinned):
            pins[k, names.index(name)] = 1.0
        extra = np.vstack([extra, pins])
        goal = np.concatenate([goal, pins @ vector])
    if extra.shape != (goal.size, vector.size):
        raise ValueError("rows and targets must have shapes (k, n) and (k,)")

    residual = np.inf
    for iteration in range(max_iterations + 1):
        try:
            values, jacobian = equations.evaluate(vector)
        except (RuntimeError, FloatingPointError) as error:
            raise ShootingError(f"a trial orbit could not be flown: {error}") from error
        miss = np.concatenate([values, extra @ vector - goal])
        residual = float(np.abs(miss).max())
        if not np.isfinite(residual):
            raise ShootingError(f"the equations are not finite at iteration {iteration}")
        if residual < tol:
            x0, period = equations.orbit(vector)
            return ShootingResult(vector, x0, period, iteration, residual, jacobian)
        if iteration == max_iterations:
            break
        step = np.linalg.lstsq(np.vstack([jacobian, extra]), -miss, rcond=None)[0]
        vector = vector + step

    raise ShootingError(
        f"no convergence after {max_iterations} iterations; residual {residual:.3e}"
    )
