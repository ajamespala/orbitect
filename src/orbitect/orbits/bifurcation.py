r"""Bifurcations: where a family of periodic orbits changes stability and others branch off.

Along a family the stability indices change continuously (see
:mod:`orbitect.orbits.stability`). A pair of multipliers can leave the unit
circle only by passing through :math:`+1` or :math:`-1`, which is an index
passing through :math:`+1` or :math:`-1`, or by colliding with the other pair.
The first two are where other families of periodic orbits meet this one.

**Index through +1.** Two more multipliers arrive at 1. Either the family's
Jacobi constant has an extremum there and nothing new appears (a *fold*), or a
second family with the same period crosses this one (a *branch point*). The
halo family leaves the planar Lyapunov family at a branch point.

**Index through -1: period doubling.** There is a deviation :math:`v` that one
revolution turns into its opposite, :math:`M v = -v`. After two revolutions it is
back, so nearby there are orbits that close after two turns: a family with twice
the period branches off. The butterfly family leaves the halo family this way.

:func:`find_bifurcations` locates each of these along a :class:`Family` by
solving for the member whose index equals :math:`\pm 1`, and
:func:`branch_family` steps off along the new direction and continues the family
it finds.

The direction of the new family is the vector the monodromy matrix leaves
unchanged (branch point) or reverses (period doubling). If the parent orbit
mirrors itself and the direction respects the mirror, the new family is
symmetric too and is continued with the symmetric equations; otherwise the
general equations are used.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.orbits.catalog import PeriodicOrbit
from orbitect.orbits.continuation import ContinuationError
from orbitect.orbits.family import Family, continue_family
from orbitect.orbits.shooting import (
    PeriodicShooting,
    ShootingEquations,
    ShootingError,
    SymmetricShooting,
    correct,
)
from orbitect.orbits.stability import stability_indices
from orbitect.propagate.propagator import propagate, time_limit
from orbitect.verify.propagation import monodromy

__all__ = ["Bifurcation", "Bifurcations", "branch_family", "find_bifurcations"]

Kind = Literal["fold", "branch", "period_doubling"]

_LABELS: dict[str, str] = {
    "fold": "the Jacobi constant turns around; no new family",
    "branch": "another family with the same period crosses here",
    "period_doubling": "a family with twice the period branches off",
}

# Components that vanish at a right-angle crossing, for each mirror symmetry.
_ZERO = {"xz_plane": [1, 3, 5], "x_axis": [1, 2, 3]}


@dataclass(frozen=True)
class Bifurcation:
    """A member of a family at which a stability index equals +1 or -1.

    Attributes
    ----------
    kind : {"fold", "branch", "period_doubling"}
        ``"fold"``: an index passes +1 where the Jacobi constant has an extremum;
        no family branches. ``"branch"``: an index passes +1 and a family with
        the same period crosses. ``"period_doubling"``: an index passes -1 and a
        family with twice the period branches off.
    arclength : float
        Where it is, as distance along the family.
    orbit : PeriodicOrbit
        The family member there.
    direction : numpy.ndarray or None
        Unit deviation from ``orbit.x0`` along which the new family leaves,
        shape (d,). None for a fold.
    multiple : int
        Period of the new family in units of this orbit's: 1 or 2.
    """

    kind: Kind
    arclength: float
    orbit: PeriodicOrbit
    direction: NDArray[np.float64] | None
    multiple: int

    @property
    def label(self) -> str:
        """What happens here, in plain words."""
        return _LABELS[self.kind]

    def summary(self) -> dict[str, Any]:
        """Plain numbers for a table or a front end; keys end in their unit."""
        return {
            "kind": self.kind,
            "label": self.label,
            "arclength": self.arclength,
            "state": [float(v) for v in self.orbit.x0],
            "period_days": self.orbit.period_days,
            "jacobi": self.orbit.jacobi,
            "new_family_period_days": (
                self.multiple * self.orbit.period_days if self.direction is not None else None
            ),
        }

    def __str__(self) -> str:
        return (
            f"{self.kind.replace('_', ' ')} at a period of {self.orbit.period_days:.4f} days, "
            f"Jacobi constant {self.orbit.jacobi:.6f}: {self.label}"
        )


def _null_direction(
    matrix: NDArray[np.float64], avoid: list[NDArray[np.float64]]
) -> NDArray[np.float64]:
    """Return the unit vector the matrix sends closest to zero, at right angles to ``avoid``."""
    _, _, rows = np.linalg.svd(matrix)
    # The directions to avoid are themselves sent to zero, so the one wanted is
    # among the last few right singular vectors.
    candidates = rows[-(len(avoid) + 1) :]
    for known in avoid:
        unit = known / np.linalg.norm(known)
        candidates = candidates - np.outer(candidates @ unit, unit)
    best = candidates[int(np.argmax(np.linalg.norm(candidates, axis=1)))]
    direction: NDArray[np.float64] = best / np.linalg.norm(best)
    if direction[int(np.argmax(np.abs(direction)))] < 0.0:
        direction = -direction
    return direction


class Bifurcations(list["Bifurcation"]):
    """The bifurcations found along a family: a list, with whether the search finished.

    Attributes
    ----------
    complete : bool
        False if a time limit cut the search short; the list then holds what
        had been found.
    """

    complete: bool = True


def find_bifurcations(
    family: Family,
    *,
    xtol: float = 1e-10,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Bifurcations:
    """Locate the folds, branch points and period doublings along a family.

    Each is found where a stability index is on opposite sides of +1 or -1 at
    two neighboring members, and refined by solving for the member whose index
    equals that value.

    Parameters
    ----------
    family : Family
        A family built with its stability indices.
    xtol : float
        Tolerance on each bifurcation's distance along the family.
    max_seconds : float, optional
        Wall-clock limit in seconds. The search is done one stability index
        and one critical value at a time, and stops between them; the result
        then has ``complete`` False and holds what was found.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        each of those searches.

    Returns
    -------
    Bifurcations
        A list of :class:`Bifurcation` in order along the family, with a
        ``complete`` flag.

    Raises
    ------
    ValueError
        If the family has no stability indices.

    Notes
    -----
    An index that touches +1 or -1 without crossing is not found, and neither is
    a pair of crossings between two neighboring members; a finer family finds
    those. Where the two indices collide and become complex no periodic family
    branches, and nothing is reported.
    """
    if family.indices is None:
        raise ValueError("this family was built without stability indices")
    model = family.model
    count = family.indices.shape[1]
    trivial = family.x0.shape[1] // 2 - count
    real = np.abs(family.indices.imag) <= 1e-6

    found: list[Bifurcation] = []
    watch = Watch(max_seconds, progress)
    complete = True
    done = 0
    for column in range(count):

        def index(x0: NDArray[np.float64], period: float, column: int = column) -> float:
            pairs = stability_indices(monodromy(model, x0, period), trivial=trivial)
            return float(pairs[column].real)

        values = family.indices[:, column].real
        for value in (1.0, -1.0):
            if watch.expired:
                complete = False
                break
            # Only between members whose indices are both real: a complex pair's
            # real part crossing 1 is not a bifurcation.
            usable = np.where(real[:, column], values, np.nan)
            for s in _crossings(family, index, value, usable, xtol):
                found.append(_describe(family, s, value))
            done += 1
            watch.tell(done, 2 * count, f"{len(found)} found after {done} of {2 * count} searches")
    result = Bifurcations(sorted(found, key=lambda item: item.arclength))
    result.complete = complete
    return result


def _crossings(
    family: Family,
    quantity: Callable[[NDArray[np.float64], float], float],
    value: float,
    known: NDArray[np.float64],
    xtol: float,
) -> list[float]:
    """Crossings of ``value`` on each stretch of the family where ``known`` is finite."""
    safe = np.where(np.isfinite(known), known, value)
    # A member where the quantity is not usable is treated as sitting on the
    # value, and the brackets next to it are then dropped.
    found = []
    for s in family.locate(quantity, value, xtol=xtol, known=safe):
        k = int(np.searchsorted(family.arclength, s, side="right")) - 1
        k = min(max(k, 0), len(family) - 2)
        if np.isfinite(known[k]) and np.isfinite(known[k + 1]):
            found.append(s)
    return found


def _describe(family: Family, s: float, value: float) -> Bifurcation:
    orbit = family.member(s)
    matrix = monodromy(family.model, orbit.x0, orbit.period)
    flow = family.model.rhs(0.0, np.asarray(orbit.x0))
    size = matrix.shape[0]
    if value < 0.0:
        direction = _null_direction(matrix + np.eye(size), [])
        return Bifurcation("period_doubling", s, orbit, direction, 2)

    # At +1: a fold if the Jacobi constant turns around here, a branch otherwise.
    lengths = family.arclength
    reach = 0.05 * float(np.diff(lengths).mean()) if len(family) > 1 else 0.0
    before = family.member(max(lengths[0], s - reach)).jacobi
    after = family.member(min(lengths[-1], s + reach)).jacobi
    turns = (before - orbit.jacobi) * (after - orbit.jacobi) > 0.0
    if turns:
        return Bifurcation("fold", s, orbit, None, 1)
    return Bifurcation("branch", s, orbit, _null_direction(matrix - np.eye(size), [flow]), 1)


def branch_family(
    family: Family,
    bifurcation: Bifurcation,
    *,
    offset: float = 1e-3,
    name: str | None = None,
    **options: Any,
) -> Family:
    """Continue the family that branches off at a bifurcation.

    The new family's first member is found by stepping a small distance from
    the bifurcation orbit along the new direction and correcting. The walk then
    heads away from the parent family.

    Parameters
    ----------
    family : Family
        The parent family.
    bifurcation : Bifurcation
        A branch point or period doubling of it, from :func:`find_bifurcations`.
    offset : float
        Size of the first step off the parent, in the model's units, measured in
        the largest component of the new direction. Its sign picks the side: a
        branch point sends the new family off in both directions. For a period
        doubling the two sides are the same orbits.
    name : str, optional
        Label for the new family.
    **options
        Passed to :func:`~orbitect.orbits.family.continue_family`, such as
        ``step``, ``max_members``, ``stop`` and ``stability``.

    Returns
    -------
    Family
        Its equations are symmetric if the parent's are and the new direction
        respects the symmetry, and general otherwise.

    Raises
    ------
    ValueError
        If the bifurcation is a fold: no family branches there.
    ContinuationError
        If the step off the parent comes back to the parent. Try another
        ``offset``.
    """
    if bifurcation.direction is None:
        raise ValueError("no family branches at a fold")
    if offset == 0.0:
        raise ValueError("offset must not be zero")
    model = family.model
    parent = family.equations
    x0 = np.array(bifurcation.orbit.x0, dtype=np.float64)
    period = bifurcation.orbit.period
    direction = bifurcation.direction
    multiple = bifurcation.multiple

    equations: ShootingEquations
    if isinstance(parent, SymmetricShooting):
        zero = _ZERO[parent.symmetry]
        if np.abs(direction[zero]).max() > 1e-6 and multiple == 2:
            # The deviation breaks the mirror at this crossing. A doubled orbit
            # then makes its right-angle crossings at the parent's other one,
            # half a period on.
            flown = propagate(model, x0, (0.0, 0.5 * period), stm=True)
            assert flown.stm is not None
            carried = flown.stm[-1] @ direction
            x0 = flown.x[-1]
            x0[zero] = 0.0
            direction = carried / np.linalg.norm(carried)
        if np.abs(direction[zero]).max() <= 1e-6:
            direction = direction.copy()
            direction[zero] = 0.0
            leaves_plane = bool(np.abs(direction[[2, 5]]).max() > 1e-9)
            equations = dataclasses.replace(parent, planar=parent.planar and not leaves_plane)
        else:
            equations = PeriodicShooting(
                model, arcs=4 * multiple, rtol=parent.rtol, atol=parent.atol
            )
    elif isinstance(parent, PeriodicShooting):
        equations = dataclasses.replace(parent, arcs=parent.arcs * multiple)
    else:
        raise ValueError("branching is supported from symmetric and general shooting equations")

    # Step off along the new direction, holding the component that moves most.
    pivot = int(np.argmax(np.abs(direction)))
    start = x0 + (offset / direction[pivot]) * direction
    unknown = equations.names[_position(equations, pivot)]
    try:
        with time_limit(options.get("max_seconds")):
            first = correct(
                equations,
                equations.unknowns(start, multiple * period),
                fix=unknown,
                tol=options.get("tol", family.tol),
            )
    except ShootingError as error:
        raise ContinuationError(f"the step off the parent family failed: {error}") from error
    moved = first.x0 - x0
    along = float(moved @ direction) / float(np.linalg.norm(moved))
    if abs(along) < 0.8:
        raise ContinuationError(
            "the step off the parent family came back to it; try another offset"
        )

    label = name if name is not None else f"{family.name} {bifurcation.kind.replace('_', ' ')}"
    settings: dict[str, Any] = {"system": family.system, "tol": family.tol, **options}
    return continue_family(
        equations,
        first.x0,
        first.period,
        name=label,
        toward=(unknown, 1 if offset > 0.0 else -1),
        **settings,
    )


def _position(equations: ShootingEquations, component: int) -> int:
    """Index among the unknowns of a component of the starting state."""
    wanted = ("x", "y", "z", "vx", "vy", "vz")[component]
    return equations.names.index(wanted)
