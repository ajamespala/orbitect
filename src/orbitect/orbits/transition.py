r"""Carrying an orbit from one model into the next by multiple shooting.

A periodic orbit of the CR3BP is not an orbit of a model with the Sun in it, or
of the ephemeris. What survives is a nearby trajectory that keeps the orbit's
shape for as long as it is asked to: quasi-periodic, never quite repeating.
Finding it is a correction problem, and the method is the same at every step
of fidelity.

**The method.** Lay the orbit down revolution after revolution as a chain of
nodes: states :math:`X_k` at times :math:`t_k`. In the new model the arc flown
from one node no longer arrives at the next, and the gaps are the defects

.. math::

    F_k = \varphi(t_k \to t_{k+1};\, X_k) - X_{k+1} .

Newton's method drives them to zero. Each arc's state transition matrix
:math:`\Phi_k` gives the defect's slope, :math:`dF_k = \Phi_k\,dX_k -
dX_{k+1}`. There are six more unknowns than equations (the trajectory has six
degrees of freedom), so among all corrections that close the gaps the smallest
is taken,

.. math::

    dX = -J^T (J J^T)^{-1} F ,

which is what keeps the answer near the orbit it started from instead of
drifting to some other trajectory of the new model. The matrix :math:`J J^T`
is banded, so years of nodes cost no more per node than a week.

**From the CR3BP to a dated model.** Three things change at once, and each
needs care:

- *The frame.* CR3BP states are carried over through the rotating frame of
  the real bodies at each node's date, in pulsating units, so the orbit keeps
  its place relative to the Moon as the Moon's distance breathes
  (:mod:`orbitect.core.synodic`).
- *The clock.* The CR3BP's time is an angle of the Moon about the Earth. The
  real Moon speeds up and slows down, so node times follow the same pulsating
  convention: :func:`pulsating_times` solves
  :math:`d\tau = dt / \sqrt{d(t)^3 / GM}` for the dates at which the real
  system has turned as far as the CR3BP has.
- *The nodes.* An arc through perilune multiplies an error many thousands of
  times, and a node placed at perilune starts from the least reliable state.
  Keep nodes away from it; three a revolution, starting at apolune, does.

**Pitfalls.**

- **Convergence is not existence.** The corrector returns a continuous
  trajectory of the requested length. It says nothing about what happens a
  revolution later, and an unstable orbit will leave soon after the last node.
  A flight needs station-keeping; this gives it a reference to keep to.
- **The first steps can go the wrong way.** Far from a solution the linear
  correction overshoots. ``step_limit`` caps how far any node moves in one
  step, which is what makes long chains converge.
- **Skipping the clock mapping** leaves a timing error that grows by hours
  over a year, and at perilune an hour is thousands of km.

Reference: Dei Tos and Topputo, "Trajectory refinement of three-body orbits in
the real solar system model", *Advances in Space Research* 59 (2017).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as sparse_linalg
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.base import Model
from orbitect.propagate.propagator import PropagationError, Trajectory, propagate

__all__ = [
    "RefinedTrajectory",
    "carry_into",
    "continue_through",
    "pulsating_times",
    "refine_in_stages",
    "refine_trajectory",
    "stack_revolutions",
]


@dataclass(frozen=True)
class RefinedTrajectory:
    """A chain of nodes made continuous in a model.

    Attributes
    ----------
    model : Model
        The model the trajectory is continuous in.
    t : numpy.ndarray
        Node times, shape (N,), nondimensional.
    x : numpy.ndarray
        Node states, shape (N, n), nondimensional, in the model's frame.
    defects : numpy.ndarray
        The gap left at the end of each arc, shape (N - 1, n).
    history : tuple of float
        Largest defect before each iteration and after the last, nondimensional.
    moved : float
        Largest distance any node's position moved from the starting chain,
        nondimensional.
    converged : bool
        Whether every defect is below the tolerance.
    reason : str
        Why the iteration stopped, in plain words.
    scales : UnitScales
        Units for values in km, m/s and days.
    """

    model: Model
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    defects: NDArray[np.float64]
    history: tuple[float, ...]
    moved: float
    converged: bool
    reason: str
    scales: UnitScales

    @property
    def passed(self) -> bool:
        """True if the trajectory is continuous to the tolerance."""
        return self.converged

    @property
    def iterations(self) -> int:
        """Corrections applied."""
        return len(self.history) - 1

    @property
    def span_days(self) -> float:
        """Length of the trajectory, in days."""
        return float(units.time_to_days(self.t[-1] - self.t[0], self.scales))

    @property
    def defect_km(self) -> float:
        """Largest position gap between arcs, in km."""
        return float(units.length_to_km(np.abs(self.defects[:, :3]).max(), self.scales))

    @property
    def defect_ms(self) -> float:
        """Largest velocity gap between arcs, in m/s."""
        return 1e3 * float(units.velocity_to_kms(np.abs(self.defects[:, 3:6]).max(), self.scales))

    def summary(self) -> dict[str, Any]:
        """Return the result as plain data; keys that hold a quantity end in its unit.

        Returns
        -------
        dict
            ``passed``, ``verdict``, ``converged``, ``reason``, ``iterations``,
            ``nodes``, ``span_days``, ``defect_km``, ``defect_ms`` and
            ``moved_km``, the farthest any node moved from where it started.
        """
        verdict = (
            f"Continuous over {self.span_days:.0f} days to {1e3 * self.defect_km:.2g} m"
            if self.converged
            else f"Not converged: {self.reason}"
        )
        return {
            "passed": self.passed,
            "verdict": verdict,
            "converged": self.converged,
            "reason": self.reason,
            "iterations": self.iterations,
            "nodes": int(self.t.size),
            "span_days": self.span_days,
            "defect_km": self.defect_km,
            "defect_ms": self.defect_ms,
            "moved_km": float(units.length_to_km(self.moved, self.scales)),
        }

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per node.

        Keys: ``t_days``, ``state``, ``position_km`` and ``velocity_kms``.
        """
        days = np.asarray(units.time_to_days(self.t - self.t[0], self.scales))
        dimensional = units.state_to_dim(self.x[:, :6], self.scales)
        return [
            {
                "t_days": float(days[k]),
                "state": [float(v) for v in self.x[k]],
                "position_km": [float(v) for v in dimensional[k, :3]],
                "velocity_kms": [float(v) for v in dimensional[k, 3:]],
            }
            for k in range(self.t.size)
        ]

    def fly(self, samples: int = 20, **settings: Any) -> Trajectory:
        """Fly every arc from its node and join them into one path to draw.

        Parameters
        ----------
        samples : int
            States stored along each arc.
        **settings
            Passed to :func:`~orbitect.propagate.propagator.propagate`.

        Returns
        -------
        Trajectory
            Times and states along the whole chain. At each node the path
            restarts from the node's state, so it jumps there by the defect.
        """
        times, states = [], []
        for k in range(self.t.size - 1):
            grid = np.linspace(self.t[k], self.t[k + 1], samples + 1)
            leg = propagate(self.model, self.x[k], (grid[0], grid[-1]), t_eval=grid, **settings)
            keep = slice(None) if k == self.t.size - 2 else slice(0, -1)
            times.append(leg.t[keep])
            states.append(leg.x[keep])
        return Trajectory(np.concatenate(times), np.concatenate(states), None, (), (), False)

    def __str__(self) -> str:
        return ("PASS: " if self.passed else "FAIL: ") + str(self.summary()["verdict"])


def stack_revolutions(
    model: Model,
    x0: ArrayLike,
    period: float,
    revolutions: int,
    *,
    nodes_per_revolution: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lay a periodic orbit down as a chain of nodes, revolution after revolution.

    Parameters
    ----------
    model : Model
        The model the orbit is periodic in.
    x0 : array_like
        A state on the orbit, nondimensional. Start at the point farthest from
        any body: with an odd number of nodes a revolution, none then falls at
        the closest pass half a period later.
    period : float
        The orbit's period, nondimensional.
    revolutions : int
        How many revolutions to lay down.
    nodes_per_revolution : int
        Nodes in each revolution, evenly spaced in time.

    Returns
    -------
    times : numpy.ndarray, shape (N,)
        Node times from zero, ``N = revolutions * nodes_per_revolution + 1``.
    states : numpy.ndarray, shape (N, n)
        The orbit's state at each, repeated every revolution exactly.
    """
    if revolutions < 1 or nodes_per_revolution < 1:
        raise ValueError("revolutions and nodes_per_revolution must be at least 1")
    grid = np.linspace(0.0, period, nodes_per_revolution + 1)
    once = propagate(model, x0, (0.0, period), t_eval=grid).x[:-1]
    count = revolutions * nodes_per_revolution + 1
    times = np.arange(count) * period / nodes_per_revolution
    return times, once[np.arange(count) % nodes_per_revolution]


def pulsating_times(
    model: Any,
    times: ArrayLike,
    *,
    primary: str = "EARTH",
    secondary: str = "MOON",
    samples_per_unit: float = 100.0,
) -> NDArray[np.float64]:
    r"""Map CR3BP times to the times at which the real bodies have turned as far.

    Solves :math:`d\tau/dt = 1/\sqrt{d(t)^3}` (nondimensional, :math:`GM = 1`)
    for :math:`t(\tau)`, with :math:`d` the distance between the two bodies in
    the model.

    Parameters
    ----------
    model : EphemerisModel
        A model with ``body_state(name, t)``. Its span must cover the result.
    times : array_like
        CR3BP times :math:`\tau` from zero, nondimensional, increasing.
    primary, secondary : str
        The two bodies whose rotating frame the CR3BP states are in.
    samples_per_unit : float
        Points per nondimensional time unit at which the distance is sampled.

    Returns
    -------
    numpy.ndarray
        Model times, nondimensional from the model's epoch, with zero mapped
        to zero.
    """
    tau = np.asarray(times, dtype=np.float64)
    if tau.ndim != 1 or tau[0] != 0.0 or np.any(np.diff(tau) <= 0.0):
        raise ValueError("times must start at zero and increase")
    # The real month is within a few percent of the CR3BP's, so 10% more model
    # time than CR3BP time always covers it.
    grid = np.linspace(0.0, 1.1 * tau[-1], int(1.1 * tau[-1] * samples_per_unit) + 2)
    found = []
    for t in grid:
        try:
            first, second = model.body_state(primary, t), model.body_state(secondary, t)
        except ValueError:
            # Past the end of the model's span; what was sampled may still do.
            break
        found.append(np.linalg.norm(second[:3] - first[:3]))
    grid = grid[: len(found)]
    separation = np.array(found)
    if grid.size < 2:
        raise ValueError("the model's span does not cover these times")
    rate = separation**-1.5
    turned = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(grid))])
    if turned[-1] < tau[-1]:
        raise ValueError("the model's span does not cover these times")
    return np.interp(tau, turned, grid)


def carry_into(
    model: Any,
    times: ArrayLike,
    states: ArrayLike,
    *,
    units: str = "pulsating",
    primary: str = "EARTH",
    secondary: str = "MOON",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Carry a chain of CR3BP nodes into a dated model's frame and clock.

    Parameters
    ----------
    model : EphemerisModel
        The target model, with ``from_rotating`` and ``body_state``.
    times, states : array_like
        The chain in the CR3BP: times from zero and rotating-frame states.
    units : {"pulsating", "fixed"}
        The convention for both the frame and the clock. With ``"fixed"`` the
        times are unchanged.

    Returns
    -------
    times : numpy.ndarray
        Node times in the model.
    states : numpy.ndarray
        Node states in the model's frame, nondimensional.
    """
    tau = np.asarray(times, dtype=np.float64)
    chain = np.asarray(states, dtype=np.float64)
    when = (
        pulsating_times(model, tau, primary=primary, secondary=secondary)
        if units == "pulsating"
        else tau
    )
    carried = np.array(
        [
            model.from_rotating(
                chain[k], when[k], units=units, primary=primary, secondary=secondary
            )
            for k in range(tau.size)
        ]
    )
    return when, carried


def refine_trajectory(
    model: Model,
    times: ArrayLike,
    states: ArrayLike,
    *,
    tol: float = 1e-10,
    step_limit: float = 0.02,
    max_iterations: int = 100,
    reference: ArrayLike | None = None,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    scales: UnitScales = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> RefinedTrajectory:
    """Make a chain of nodes continuous in a model, moving them as little as possible.

    Parameters
    ----------
    model : Model
        The model to be continuous in.
    times : array_like, shape (N,)
        Node times, nondimensional, increasing. They are held fixed.
    states : array_like, shape (N, n)
        Starting node states, in the model's frame.
    tol : float
        Largest defect allowed, in any state component, nondimensional. The
        default is 4 cm and 1e-7 m/s in the Earth-Moon system.
    step_limit : float
        Farthest any node's position may move in one correction,
        nondimensional. The default is 7,800 km in the Earth-Moon system.
    max_iterations : int
        Most corrections to apply.
    reference : array_like, shape (N, n), optional
        A chain to stay close to. With it, each correction is the one that
        closes the gaps and leaves the nodes nearest the reference, so the
        answer is the continuous trajectory closest to it. Without it, each
        correction is merely the smallest, and over many corrections the
        trajectory can wander: a near-rectilinear orbit's perilune can sink
        below the surface.
    rtol, atol : float
        Integrator tolerances for the arcs.
    scales : UnitScales
        Units for the result's values in km and days.
    max_seconds : float, optional
        Wall-clock limit in seconds, checked between corrections.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        each correction; its message gives the largest defect.

    Returns
    -------
    RefinedTrajectory
        With ``converged`` False and the reason if the tolerance was not met.
    """
    t = np.asarray(times, dtype=np.float64)
    x = np.array(states, dtype=np.float64)
    n = model.state_dim
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0.0):
        raise ValueError("times must be at least two and increasing")
    if x.shape != (t.size, n):
        raise ValueError(f"states must have shape {(t.size, n)}, got {x.shape}")
    if not (tol > 0.0 and step_limit > 0.0):
        raise ValueError("tol and step_limit must be positive")
    start = x.copy()
    anchor = None if reference is None else np.asarray(reference, dtype=np.float64)
    if anchor is not None and anchor.shape != x.shape:
        raise ValueError(f"reference must have shape {x.shape}, got {anchor.shape}")
    arcs = t.size - 1
    watch = Watch(max_seconds, progress)
    history: list[float] = []
    reason = f"{max_iterations} corrections were not enough"
    converged = False
    defects = np.zeros((arcs, n))
    block = np.arange(n)
    for iteration in range(max_iterations + 1):
        rows: list[NDArray[np.intp]] = []
        cols: list[NDArray[np.intp]] = []
        values: list[NDArray[np.float64]] = []
        try:
            for k in range(arcs):
                leg = propagate(model, x[k], (t[k], t[k + 1]), stm=True, rtol=rtol, atol=atol)
                assert leg.stm is not None
                defects[k] = leg.x[-1] - x[k + 1]
                rows.append(np.repeat(n * k + block, n))
                cols.append(np.tile(n * k + block, n))
                values.append(leg.stm[-1].ravel())
                rows.append(n * k + block)
                cols.append(n * (k + 1) + block)
                values.append(-np.ones(n))
        except PropagationError:
            reason = "an arc could not be flown"
            break
        worst = float(np.abs(defects).max())
        history.append(worst)
        if worst <= tol:
            converged, reason = True, "every defect is below the tolerance"
            break
        if iteration == max_iterations:
            break
        if watch.expired:
            reason = watch.reason
            break
        jacobian = sparse.csr_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n * arcs, n * t.size),
        )
        # Smallest change that closes the gaps; with a reference, the change
        # that closes them and ends nearest the reference.
        pull = np.zeros(x.size) if anchor is None else (anchor - x).ravel()
        multipliers = sparse_linalg.spsolve(
            (jacobian @ jacobian.T).tocsc(), -defects.ravel() - jacobian @ pull
        )
        change = (pull + jacobian.T @ multipliers).reshape(t.size, n)
        largest = float(np.linalg.norm(change[:, :3], axis=1).max())
        x = x + change * min(1.0, step_limit / largest) if largest > 0.0 else x
        watch.tell(iteration + 1, None, f"correction {iteration + 1}: largest defect {worst:.2e}")
    if not history:
        history.append(float("inf"))
    moved = float(np.linalg.norm(x[:, :3] - start[:, :3], axis=1).max())
    return RefinedTrajectory(
        model, t, x, defects.copy(), tuple(history), moved, converged, reason, scales
    )


def refine_in_stages(
    model: Model,
    times: ArrayLike,
    states: ArrayLike,
    *,
    nodes_per_stage: int = 30,
    stay_close: bool = True,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
    **settings: Any,
) -> RefinedTrajectory:
    """Make a long chain continuous by growing it: a stretch first, then more, then more.

    A chain of a hundred revolutions corrected all at once starts with every
    arc wrong, and the corrections fight each other for many iterations. Grown
    a stretch at a time, all but the newest nodes are already continuous, and
    each stage converges in a few steps.

    Parameters
    ----------
    model : Model
        The model to be continuous in.
    times, states : array_like
        The whole starting chain, as for :func:`refine_trajectory`.
    nodes_per_stage : int
        Nodes added at each stage. Thirty is ten revolutions at three nodes
        each.
    stay_close : bool
        Keep the answer as near the starting chain as continuity allows; see
        ``reference`` in :func:`refine_trajectory`.
    max_seconds : float, optional
        Wall-clock limit in seconds for all stages together.
    progress : callable, optional
        Called after each stage with the number of nodes done and in all.
    **settings
        Passed to :func:`refine_trajectory` at every stage.

    Returns
    -------
    RefinedTrajectory
        For the longest chain reached. If a stage fails or time runs out it
        covers the nodes up to there, with ``converged`` False.
    """
    t = np.asarray(times, dtype=np.float64)
    chain = np.array(states, dtype=np.float64)
    original = chain.copy()
    if nodes_per_stage < 1:
        raise ValueError("nodes_per_stage must be at least 1")
    watch = Watch(max_seconds, progress)
    history: list[float] = []
    reach = 0
    result: RefinedTrajectory | None = None
    while reach < t.size:
        reach = min(t.size, reach + nodes_per_stage)
        if t.size - reach < 2:
            reach = t.size
        result = refine_trajectory(
            model,
            t[:reach],
            chain[:reach],
            reference=original[:reach] if stay_close else None,
            max_seconds=watch.remaining,
            **settings,
        )
        history.extend(result.history)
        watch.tell(reach, t.size, f"{reach} of {t.size} nodes: {result.reason}")
        if not result.converged:
            break
        chain[:reach] = result.x
    assert result is not None
    moved = float(
        np.linalg.norm(
            result.x[:, :3] - np.asarray(states, dtype=np.float64)[: result.t.size, :3], axis=1
        ).max()
    )
    return RefinedTrajectory(
        result.model,
        result.t,
        result.x,
        result.defects,
        tuple(history),
        moved,
        result.converged and result.t.size == t.size,
        result.reason
        if result.t.size == t.size
        else f"stopped at {result.t.size} nodes: {result.reason}",
        result.scales,
    )


def continue_through(
    models: Sequence[Model],
    times: ArrayLike,
    states: ArrayLike,
    **settings: Any,
) -> list[RefinedTrajectory]:
    """Carry a chain through a sequence of models that share a frame, one after another.

    Each model starts from the nodes the one before ended with, so a large
    change in the dynamics is taken in steps: for example the four-body model
    with the Sun's mass at a quarter, a half and then all of its real value.

    Parameters
    ----------
    models : sequence of Model
        The models, in order of increasing difference from where the chain
        came from. They must share a frame and a clock.
    times, states : array_like
        The starting chain.
    **settings
        Passed to :func:`refine_trajectory`.

    Returns
    -------
    list of RefinedTrajectory
        One per model. It stops early at the first that does not converge.
    """
    results: list[RefinedTrajectory] = []
    chain = np.asarray(states, dtype=np.float64)
    for model in models:
        result = refine_trajectory(model, times, chain, **settings)
        results.append(result)
        if not result.converged:
            break
        chain = result.x
    return results
