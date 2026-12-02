r"""Invariant manifolds of periodic orbits, and the push that grows fastest.

An unstable periodic orbit has trajectories that leave it and trajectories that
arrive at it, each without thrust. Those that leave form its *unstable
manifold*: run backward in time they approach the orbit. Those that arrive form
its *stable manifold*. For an orbit with one growing mode each is a
two-dimensional surface, a tube or band of trajectories.

**The frame that moves with the orbit.** Let :math:`v_u` be the growing
direction at the orbit's starting state (see :mod:`orbitect.orbits.stability`),
with multiplier :math:`\lambda`. Carried around the orbit by the state
transition matrix, and with the growth taken out, it gives a direction at every
phase :math:`t`:

.. math::

    e(t) = \frac{\Phi(t, 0)\, v_u}{|\lambda|^{t/T}} .

A small deviation along it has an *amplitude* :math:`a`, the number in
:math:`\delta x = a\, e(t)`, and that amplitude does one thing only: it grows by
:math:`|\lambda|` every revolution,

.. math::

    a(t) = a_0\, |\lambda|^{(t - t_0)/T} .

After a full revolution :math:`e` comes back as itself if :math:`\lambda > 0`
and as its opposite if :math:`\lambda < 0`.

**Reading an amplitude.** A deviation is never purely along :math:`e`. The
amplitude is picked out by the *adjoint* direction :math:`w(t)`, the left
eigenvector of the monodromy matrix carried around the orbit and scaled so that
:math:`w \cdot e = 1`:

.. math::

    a = w(t) \cdot \delta x .

It is blind to everything that does not grow, including a shift along the
orbit, which matters: a kicked spacecraft runs ahead of or behind the orbit, and
near a close pass that harmless timing shift is far larger than the deviation
that counts.

**The best push.** A burn changes velocity, so a small burn :math:`\Delta v` at
phase :math:`t` starts the growing mode at amplitude
:math:`a_0 = w_v(t) \cdot \Delta v`, where :math:`w_v` is the velocity half of
:math:`w`. The best direction to burn is therefore along :math:`w_v(t)`, the
amplitude gained per unit of delta-v is :math:`|w_v(t)|`, and the best place on
the orbit is where that is largest. :func:`floquet_frame` computes all of it.

**The manifold itself.** :func:`manifold` steps a small distance off the orbit
along :math:`e` (or along the decaying direction, for the stable manifold) at
points around it and flies each start, forward for the unstable manifold and
backward for the stable one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.base import Model
from orbitect.orbits.stability import Floquet, floquet
from orbitect.propagate.propagator import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    PropagationError,
    Trajectory,
    propagate,
)

__all__ = [
    "FloquetFrame",
    "Manifold",
    "Region",
    "SphereRegion",
    "floquet_frame",
    "fly_to_regions",
    "manifold",
]

Kind = Literal["unstable", "stable"]


class Region(Protocol):
    """A named region of state space, given by a margin that is positive inside it.

    :class:`orbitect.optimize.problem.Constraint` is one, so a problem's path and
    terminal constraints can be passed wherever regions are asked for.
    """

    @property
    def name(self) -> str:
        """Label for reports."""
        ...

    def margin(self, x: ArrayLike) -> NDArray[np.float64]:
        """How far inside the region a state is; positive means inside."""
        ...


@dataclass(frozen=True)
class SphereRegion:
    """The space outside a sphere, or inside it: a keepout zone, a surface, a goal.

    Attributes
    ----------
    name : str
        Label for reports.
    center : array_like
        Center of the sphere, nondimensional, in the frame of the state, shape (3,).
    radius : float
        Radius, nondimensional.
    inside : bool
        False (the default): the region is everything outside the sphere, as
        for a body's surface or a keepout zone. True: it is the sphere's inside.
    """

    name: str
    center: ArrayLike
    radius: float
    inside: bool = False

    def margin(self, x: ArrayLike) -> NDArray[np.float64]:
        """Distance inside the region, nondimensional; negative outside it."""
        center = np.asarray(self.center, dtype=np.float64)
        distance = np.linalg.norm(np.asarray(x, dtype=np.float64)[..., :3] - center, axis=-1)
        gap = distance - self.radius
        return np.asarray(-gap if self.inside else gap)


@dataclass(frozen=True)
class FloquetFrame:
    """The growing and decaying directions of a periodic orbit, at points around it.

    Attributes
    ----------
    stability : Floquet
        The orbit's linear stability.
    multiplier : float
        Multiplier of the mode the frame follows: a deviation along ``growing``
        is multiplied by it every revolution.
    times : numpy.ndarray
        Phases around the orbit, as time from its starting state, shape (n,).
        Nondimensional, from 0 up to but not including the period.
    states : numpy.ndarray
        The orbit's state at each phase, shape (n, d).
    growing : numpy.ndarray
        The growing direction at each phase with its growth taken out, shape
        (n, d). At phase 0 it is a unit vector; elsewhere its length is whatever
        the flow makes it, so that an amplitude means the same thing all the way
        round.
    decaying : numpy.ndarray
        The decaying direction at each phase, scaled the same way, shape (n, d).
    adjoint : numpy.ndarray
        At each phase, the vector whose dot product with a small deviation is
        that deviation's amplitude along ``growing``, shape (n, d).
    system : UnitScales
        Unit scales, for reporting.
    """

    stability: Floquet
    multiplier: float
    times: NDArray[np.float64]
    states: NDArray[np.float64]
    growing: NDArray[np.float64]
    decaying: NDArray[np.float64]
    adjoint: NDArray[np.float64]
    system: UnitScales = EARTH_MOON

    @property
    def period(self) -> float:
        """The orbit's period, nondimensional time."""
        return self.stability.period

    @property
    def growth(self) -> float:
        """Factor by which an amplitude grows over one revolution."""
        return abs(self.multiplier)

    @property
    def gain(self) -> NDArray[np.float64]:
        """Amplitude started per unit of delta-v by the best burn at each phase, shape (n,).

        The amplitude is in the units of ``growing``; the delta-v is in the
        model's velocity unit.
        """
        half = self.adjoint.shape[1] // 2
        result: NDArray[np.float64] = np.linalg.norm(self.adjoint[:, half:], axis=1)
        return result

    @property
    def best_push(self) -> NDArray[np.float64]:
        """Unit direction of the burn that grows fastest at each phase, shape (n, d/2).

        Burning along it starts a positive amplitude and against it a negative
        one; the two leave the orbit on opposite sides.
        """
        half = self.adjoint.shape[1] // 2
        velocity = self.adjoint[:, half:]
        result: NDArray[np.float64] = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
        return result

    def amplitude(self, index: int, deviation: ArrayLike) -> float:
        """Amplitude of a small deviation from the orbit at phase ``times[index]``."""
        return float(self.adjoint[index] @ np.asarray(deviation, dtype=np.float64))

    def amplitude_after(self, amplitude: float, elapsed: float) -> float:
        """Size an amplitude grows to after a time, nondimensional. The sign is kept."""
        return float(amplitude * self.growth ** (elapsed / self.period))

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per phase, for a table or a front end.

        ``gain`` is the amplitude started per unit of delta-v, as a fraction of
        its largest value around the orbit.
        """
        gain = self.gain
        push = self.best_push
        return [
            {
                "phase_days": float(units.time_to_days(self.times[k], self.system)),
                "state": [float(v) for v in self.states[k]],
                "gain": float(gain[k] / gain.max()),
                "best_push": [float(v) for v in push[k]],
            }
            for k in range(self.times.size)
        ]


def floquet_frame(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    samples: int = 200,
    mode: int | None = None,
    system: UnitScales = EARTH_MOON,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> FloquetFrame:
    """Compute a periodic orbit's growing and decaying directions all the way round.

    Parameters
    ----------
    model : Model
        Dynamics the orbit is periodic in.
    x0 : array_like
        A state on the orbit, nondimensional. Phases are counted from it.
    period : float
        The orbit's period, nondimensional time.
    samples : int
        Number of phases, evenly spaced in time. A burn's effect can peak
        sharply at a close pass, so use enough to resolve it.
    mode : int, optional
        Which of the orbit's modes to follow, as an index into
        ``floquet(...).modes``. Defaults to the one that grows fastest.
    system : UnitScales
        Unit scales, for reporting.
    rtol, atol : float
        Integrator tolerances.

    Returns
    -------
    FloquetFrame

    Raises
    ------
    ValueError
        If the mode does not grow along one real direction: the orbit is stable,
        or the mode grows while rotating.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    start = np.asarray(x0, dtype=np.float64)
    stability = floquet(model, start, period, system=system, rtol=rtol, atol=atol)
    chosen = stability.dominant if mode is None else stability.modes[mode]
    if chosen.unstable is None or chosen.stable is None:
        raise ValueError(
            f"this mode has no single growing direction: it {chosen.label}. "
            "Manifolds are computed for modes that grow along one real direction"
        )
    multiplier = chosen.multiplier.real
    growth = abs(multiplier)

    # The adjoint at the start: the left eigenvector for the same multiplier,
    # scaled so its product with the growing direction is 1.
    values, vectors = np.linalg.eig(stability.monodromy.T)
    left = vectors[:, int(np.argmin(np.abs(values - multiplier)))]
    adjoint_start: NDArray[np.float64] = np.real(left / left[int(np.argmax(np.abs(left)))])
    adjoint_start = adjoint_start / (adjoint_start @ chosen.unstable)

    times = np.linspace(0.0, period, samples, endpoint=False)
    if samples == 1:
        only = FloquetFrame(
            stability,
            multiplier,
            times,
            start[None, :],
            chosen.unstable[None, :],
            chosen.stable[None, :],
            adjoint_start[None, :],
            system,
        )
        return only
    forward = propagate(
        model, start, (0.0, float(times[-1])), t_eval=times, stm=True, rtol=rtol, atol=atol
    )
    assert forward.stm is not None
    # The decaying direction grows when carried backward, so it is carried
    # backward: from the start, the short way round in reverse to each phase.
    back_times = times[::-1] - period
    backward = propagate(
        model,
        start,
        (0.0, float(back_times[-1])),
        t_eval=back_times,
        stm=True,
        rtol=rtol,
        atol=atol,
    )
    assert backward.stm is not None

    scale = growth ** (times / period)
    growing = np.einsum("kij,j->ki", forward.stm, chosen.unstable) / scale[:, None]
    adjoint = np.array(
        [np.linalg.solve(forward.stm[k].T, adjoint_start) * scale[k] for k in range(samples)]
    )
    decaying = np.empty_like(growing)
    decaying[0] = chosen.stable
    for k in range(1, samples):
        # backward.stm[samples - 1 - k] maps a deviation at the start to one at
        # phase k, a time period - times[k] earlier. The sign makes the result
        # continuous with the direction at phase 0, as ``growing`` is.
        carried = backward.stm[samples - 1 - k] @ chosen.stable
        decaying[k] = np.sign(multiplier) * carried / growth ** ((period - times[k]) / period)
    return FloquetFrame(
        stability, multiplier, times, forward.x, growing, decaying, adjoint, system
    )


def fly_to_regions(
    model: Model,
    start: ArrayLike,
    duration: float,
    *,
    stay_in: Sequence[Region] = (),
    reach: Sequence[Region] = (),
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: float = math.inf,
) -> tuple[str, Trajectory]:
    """Fly a state without thrust until it arrives, breaks a limit or runs out of time.

    Parameters
    ----------
    model : Model
        Dynamics to fly.
    start : array_like
        Starting state, nondimensional.
    duration : float
        Longest flight, nondimensional time. Negative flies backward.
    stay_in : sequence of Region
        Regions the trajectory must stay inside, such as "outside a keepout
        sphere". Leaving one ends the flight.
    reach : sequence of Region
        Regions to arrive in. The flight ends when it is inside all of them.
    rtol, atol : float
        Integrator tolerances.
    max_step : float
        Largest step between stored states, nondimensional time. The integrator
        takes long steps on a quiet coast, too few to draw a smooth curve from;
        a cap gives a path dense enough to draw. No cap by default.

    Returns
    -------
    outcome : str
        ``"reached"``, ``"timeout"``, ``"failed"`` (the integration broke down),
        or the name of the region that was left.
    trajectory : Trajectory
        The flight up to where it ended.
    """
    state = np.asarray(start, dtype=np.float64)

    def clear(t: float, x: NDArray[np.float64]) -> float:
        return min(float(region.margin(x)) for region in stay_in)

    def arrived(t: float, x: NDArray[np.float64]) -> float:
        return min(float(region.margin(x)) for region in reach)

    clear.terminal = True  # type: ignore[attr-defined]
    clear.direction = -1  # type: ignore[attr-defined]
    arrived.terminal = True  # type: ignore[attr-defined]
    arrived.direction = 1  # type: ignore[attr-defined]
    events = ([clear] if stay_in else []) + ([arrived] if reach else [])

    if stay_in and clear(0.0, state) < 0.0:
        worst = min(stay_in, key=lambda region: float(region.margin(state)))
        return worst.name, propagate(model, state, (0.0, 0.0), rtol=rtol, atol=atol)
    if reach and arrived(0.0, state) >= 0.0:
        return "reached", propagate(model, state, (0.0, 0.0), rtol=rtol, atol=atol)
    try:
        flown = propagate(
            model,
            state,
            (0.0, duration),
            events=events,
            rtol=rtol,
            atol=atol,
            max_step=max_step,
        )
    except PropagationError:
        return "failed", propagate(model, state, (0.0, 0.0), rtol=rtol, atol=atol)
    if not flown.terminated:
        return "timeout", flown
    if reach and flown.t_events[-1].size:
        return "reached", flown
    end = flown.x[-1]
    return min(stay_in, key=lambda region: float(region.margin(end))).name, flown


@dataclass(frozen=True)
class Manifold:
    """Trajectories on the stable or unstable manifold of a periodic orbit.

    Attributes
    ----------
    kind : {"unstable", "stable"}
        Unstable: the trajectories leave the orbit, and are flown forward.
        Stable: they arrive at it, and are flown backward from it, so each one's
        times run from 0 down.
    frame : FloquetFrame
        The orbit's directions the manifold was started from.
    phases : numpy.ndarray
        Phase of the orbit each trajectory starts beside, nondimensional time,
        shape (m,).
    sides : numpy.ndarray
        +1 or -1 for each trajectory: which way it was stepped off the orbit,
        shape (m,).
    starts : numpy.ndarray
        Starting states, shape (m, d).
    trajectories : tuple of Trajectory
        The flights, one per start.
    outcomes : tuple of str
        How each flight ended: ``"reached"``, ``"timeout"``, ``"failed"`` or the
        name of the region it left.
    system : UnitScales
        Unit scales, for reporting.
    complete : bool
        False if a time limit ended the work before every start was flown. The
        trajectories it holds are then the ones it got to.
    """

    kind: Kind
    frame: FloquetFrame
    phases: NDArray[np.float64]
    sides: NDArray[np.int64]
    starts: NDArray[np.float64]
    trajectories: tuple[Trajectory, ...]
    outcomes: tuple[str, ...]
    system: UnitScales = EARTH_MOON
    complete: bool = True

    def __len__(self) -> int:
        return len(self.trajectories)

    @property
    def flight_times(self) -> NDArray[np.float64]:
        """Length of each flight, nondimensional time, positive, shape (m,)."""
        return np.array([abs(flown.t[-1] - flown.t[0]) for flown in self.trajectories])

    def closest_approach_km(self, center: ArrayLike) -> NDArray[np.float64]:
        """Smallest distance of each trajectory from a point, in km, shape (m,).

        Taken over the integrator's own steps, which are close together where
        the motion is fast, so it is good to a few km at a close pass.
        """
        point = np.asarray(center, dtype=np.float64)
        nearest = [
            float(np.linalg.norm(flown.x[:, :3] - point, axis=1).min())
            for flown in self.trajectories
        ]
        return np.asarray(units.length_to_km(np.array(nearest), self.system))

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per trajectory, for a table or a front end."""
        times = units.time_to_days(self.flight_times, self.system)
        return [
            {
                "phase_days": float(units.time_to_days(self.phases[k], self.system)),
                "side": int(self.sides[k]),
                "outcome": self.outcomes[k],
                "flight_days": float(np.asarray(times)[k]),
            }
            for k in range(len(self))
        ]


def manifold(
    model: Model,
    x0: ArrayLike,
    period: float,
    *,
    kind: Kind = "unstable",
    duration: float,
    starts: int = 40,
    sides: Sequence[int] = (1, -1),
    offset_km: float = 50.0,
    stay_in: Sequence[Region] = (),
    reach: Sequence[Region] = (),
    mode: int | None = None,
    system: UnitScales = EARTH_MOON,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: float = math.inf,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Manifold:
    """Fly the stable or unstable manifold of a periodic orbit.

    Each trajectory starts beside the orbit, a small distance along the growing
    direction (unstable) or the decaying one (stable), and is flown forward
    (unstable) or backward (stable).

    Parameters
    ----------
    model : Model
        Dynamics the orbit is periodic in.
    x0 : array_like
        A state on the orbit, nondimensional.
    period : float
        The orbit's period, nondimensional time.
    kind : {"unstable", "stable"}
        Which manifold.
    duration : float
        Longest flight of each trajectory, nondimensional time, positive.
    starts : int
        Number of points around the orbit to start from, evenly spaced in time.
    sides : sequence of int
        ``1``, ``-1`` or both: which way to step off the orbit. For a mode with
        a negative multiplier the two sides are one band, a revolution apart.
    offset_km : float
        Distance from the orbit of the start beside its starting state, in km of
        position. Every start has the same amplitude, so elsewhere round the
        orbit the step is whatever the flow makes of that one. Small enough for
        the linear direction to be good and large enough that the trajectory
        leaves in reasonable time; the error in a start is of the order of its
        step squared.
    stay_in, reach : sequence of Region
        Regions that end a flight when left or when reached; see
        :func:`fly_to_regions`.
    mode : int, optional
        Which mode's manifold; defaults to the one that grows fastest.
    system : UnitScales
        Unit scales, for ``offset_km`` and for reporting.
    rtol, atol : float
        Integrator tolerances for the flights.
    max_step : float
        Largest step between the stored states of each trajectory,
        nondimensional time. Cap it to get paths dense enough to draw: 0.02
        is two hours in the Earth-Moon system. No cap by default.
    max_seconds : float, optional
        Wall-clock limit in seconds. The work stops within one trajectory of it
        and returns those flown, with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        trajectory is flown.

    Returns
    -------
    Manifold
    """
    if kind not in ("unstable", "stable"):
        raise ValueError("kind must be 'unstable' or 'stable'")
    if not duration > 0.0:
        raise ValueError("duration must be positive")
    if not offset_km > 0.0:
        raise ValueError("offset_km must be positive")
    if not sides or any(side not in (1, -1) for side in sides):
        raise ValueError("sides must be 1, -1 or both")
    frame = floquet_frame(model, x0, period, samples=starts, mode=mode, system=system)
    directions = frame.growing if kind == "unstable" else frame.decaying
    half = directions.shape[1] // 2
    # One amplitude for every start, so they sit at the same level of the
    # manifold: the one whose step at the orbit's starting state is offset_km.
    step = float(units.length_to_nd(offset_km, system)) / float(
        np.linalg.norm(directions[0, :half])
    )
    span = duration if kind == "unstable" else -duration

    watch = Watch(max_seconds, progress)
    total = starts * len(sides)
    complete = True
    phases, signs, states, flights, outcomes = [], [], [], [], []
    for k in range(starts):
        if not complete:
            break
        for side in sides:
            if watch.expired:
                complete = False
                break
            start = frame.states[k] + side * step * directions[k]
            outcome, flown = fly_to_regions(
                model,
                start,
                span,
                stay_in=stay_in,
                reach=reach,
                rtol=rtol,
                atol=atol,
                max_step=max_step,
            )
            phases.append(frame.times[k])
            signs.append(side)
            states.append(start)
            flights.append(flown)
            outcomes.append(outcome)
            watch.tell(len(flights), total, f"trajectory {len(flights)} of {total}: {outcome}")
    return Manifold(
        kind,
        frame,
        np.array(phases),
        np.array(signs, dtype=np.int64),
        np.array(states),
        tuple(flights),
        tuple(outcomes),
        system,
        complete,
    )
