"""Burn scan: find cheap trajectories by trying one short burn at many places.

A gradient-based solver refines the trajectory it is given. It will not discover a
different kind of trajectory, such as one that gives an unstable orbit a small
push and lets the dynamics carry the spacecraft away over several revolutions.
Those have to be found another way, and the simplest is to look.

:func:`scan_burns` takes any :class:`~orbitect.optimize.problem.Problem` and flies
a grid of candidates through the propagator. Each one coasts for a while, makes a
single burn of a chosen size at the vehicle's full thrust, then coasts until it
meets the problem's terminal constraints, breaks a path constraint, or runs out
of flight time. Nothing is optimized, so a scan is fast and cannot get stuck.

The result serves three purposes:

* a **baseline**: any candidate that arrives is a flyable trajectory, so its cost
  is an upper bound on the best possible one. An optimized answer far above the
  scan's cheapest arrival is a local optimum of the wrong kind;
* a **trade study**: delta-v against flight time across everything that arrives;
* a **seed**: :meth:`BurnScan.guess` turns a candidate into a starting point for
  the optimizer, on a mesh that is already dense where the motion is fast.

Sizes, times and directions are nondimensional, in the frame of the problem's
state; :meth:`BurnScan.rows` reports m/s and days.
"""

from __future__ import annotations

import contextlib
import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.extended import position_dim
from orbitect.models.thrust import OpenLoop
from orbitect.optimize.collocation import Guess
from orbitect.optimize.problem import Problem
from orbitect.propagate.propagator import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    PropagationError,
    Trajectory,
    propagate,
)

__all__ = ["BurnCandidate", "BurnScan", "ScanError", "scan_burns"]

# The thrust ramps on and off over this fraction of the burn, so that the control
# is continuous and the optimizer can represent it exactly.
_RAMP = 0.02

# How many steps down in size a refinement tries at once before it looks elsewhere.
_STEPS_DOWN = 3


class ScanError(RuntimeError):
    """A scan has no candidate that fits the request."""


@dataclass(frozen=True)
class BurnCandidate:
    """One coast-burn-coast trajectory tried by a scan.

    Attributes
    ----------
    wait : float
        Time from the problem's ``x0`` to the start of the burn, nondimensional.
        With a departure window the trajectory begins here; otherwise it coasts
        from ``x0`` until then.
    direction : numpy.ndarray
        Unit vector of the thrust, in the frame of the state.
    delta_v : float
        Size of the burn, nondimensional velocity.
    thrust : float
        Thrust acceleration during the burn: the most the vehicle can give in
        that direction, nondimensional.
    reached : bool
        True if the trajectory met every terminal constraint.
    flight_time : float
        Time from the start of the trajectory to where it stopped: the arrival if
        ``reached``, otherwise the violation or the time limit. Nondimensional.
    outcome : str
        ``"reached"``, ``"timeout"``, ``"failed"`` (the integration broke down),
        or the name of the path constraint that was broken.
    """

    wait: float
    direction: NDArray[np.float64]
    delta_v: float
    thrust: float
    reached: bool
    flight_time: float
    outcome: str

    @property
    def burn_time(self) -> float:
        """Duration of the burn, ramps included, nondimensional."""
        return self.delta_v / self.thrust / (1.0 - _RAMP)

    @property
    def control(self) -> NDArray[np.float64]:
        """Control vector at full thrust."""
        return np.asarray(self.thrust * self.direction)


def _full_thrust(problem: Problem, direction: NDArray[np.float64]) -> float:
    """Largest thrust the problem's limits allow along a unit direction."""
    with np.errstate(divide="ignore"):
        per_axis = np.where(
            direction > 0.0,
            problem.control_upper / direction,
            np.where(direction < 0.0, problem.control_lower / direction, np.inf),
        )
    limit = float(per_axis.min())
    if problem.control_norm_max is not None:
        limit = min(limit, problem.control_norm_max)
    return limit


def _fly(
    problem: Problem,
    wait: float,
    control: NDArray[np.float64],
    burn_time: float,
    max_flight_time: float,
    rtol: float,
    atol: float,
) -> tuple[bool, str, list[Trajectory], Callable[[float], NDArray[np.float64]]]:
    """Fly one candidate and return its outcome, its legs and its control history."""
    model, t0 = problem.model, problem.t0
    zero = np.zeros(model.control_dim)
    free_start = problem.departure_window is not None
    start_time = t0 + wait if free_start else t0
    burn_start = t0 + wait
    ramp = _RAMP * burn_time
    knots = [burn_start, burn_start + ramp, burn_start + burn_time - ramp, burn_start + burn_time]
    end_time = start_time + max_flight_time

    def profile(t: float) -> NDArray[np.float64]:
        """Trapezoid: ramp up, hold at full thrust, ramp down."""
        level = float(np.interp(t, knots, [0.0, 1.0, 1.0, 0.0], left=0.0, right=0.0))
        return np.asarray(level * control)

    def clear(t: float, x: NDArray[np.float64]) -> float:
        return min((float(c.margin(x)) for c in problem.path), default=1.0)

    def arrived(t: float, x: NDArray[np.float64]) -> float:
        return min(float(c.margin(x)) for c in problem.terminal)

    clear.terminal = True  # type: ignore[attr-defined]
    clear.direction = -1  # type: ignore[attr-defined]
    arrived.terminal = True  # type: ignore[attr-defined]
    arrived.direction = 1  # type: ignore[attr-defined]

    def broken(x: NDArray[np.float64]) -> str:
        worst = min(problem.path, key=lambda c: float(c.margin(x)))
        return worst.name

    state = problem.start_state(wait) if free_start else np.array(problem.x0)
    spans = [(start_time, knots[0]), *itertools.pairwise(knots), (knots[3], end_time)]
    legs: list[Trajectory] = []
    try:
        for index, (a, b) in enumerate(spans):
            if not b > a:
                continue
            coasting_out = index == len(spans) - 1
            if coasting_out and arrived(a, state) >= 0.0:
                return True, "reached", legs, profile
            # Each leg ends at a corner of the thrust profile, so the integrator
            # never steps across one.
            flown = OpenLoop(model, profile if 0 < index < 4 else lambda t: zero)
            events = [clear, arrived] if coasting_out else [clear]
            leg = propagate(flown, state, (a, b), events=events, rtol=rtol, atol=atol)
            legs.append(leg)
            state = leg.x[-1]
            if leg.terminated:
                if coasting_out and leg.t_events[1].size:
                    return True, "reached", legs, profile
                return False, broken(state), legs, profile
    except PropagationError:
        return False, "failed", legs, profile
    return False, "timeout", legs, profile


def _candidate(
    problem: Problem,
    wait: float,
    direction: NDArray[np.float64],
    size: float,
    limit: float,
    rtol: float,
    atol: float,
) -> BurnCandidate | None:
    """Fly one burn and report it, or None if the vehicle cannot thrust that way."""
    thrust = _full_thrust(problem, direction)
    if not thrust > 0.0:
        return None
    burn_time = size / thrust / (1.0 - _RAMP)
    reached, outcome, legs, _ = _fly(
        problem, wait, thrust * direction, burn_time, limit, rtol, atol
    )
    start = problem.t0 + (wait if problem.departure_window is not None else 0.0)
    stop = legs[-1].t[-1] if legs else start
    return BurnCandidate(
        wait=wait,
        direction=np.array(direction),
        delta_v=size,
        thrust=thrust,
        reached=reached,
        flight_time=float(stop - start),
        outcome=outcome,
    )


def _neighbors(
    problem: Problem, best: BurnCandidate, time_step: float, angle_step: float
) -> list[tuple[float, NDArray[np.float64]]]:
    """Return burns a step away from one: earlier, later, and turned each way it can turn."""
    window = problem.departure_window
    low, high = (0.0, np.inf) if window is None else window
    near: list[tuple[float, NDArray[np.float64]]] = [
        (wait, best.direction)
        for wait in (best.wait - time_step, best.wait + time_step)
        if low <= wait <= high
    ]
    # The directions at right angles to the burn: the null space of its direction.
    _, _, rows = np.linalg.svd(best.direction[None, :])
    for across in rows[1:]:
        for sign in (1.0, -1.0):
            turned = best.direction + sign * np.tan(angle_step) * across
            near.append((best.wait, turned / np.linalg.norm(turned)))
    return near


@dataclass(frozen=True)
class BurnScan:
    """Everything a scan tried, and what became of it.

    Attributes
    ----------
    problem : Problem
        The problem that was scanned.
    candidates : tuple of BurnCandidate
        Every candidate, in the order tried.
    max_flight_time : float
        Longest flight the scan allowed, nondimensional.
    complete : bool
        False if a time limit ended the scan before every candidate was flown.
        The candidates it holds are then the ones it got to.
    """

    problem: Problem
    candidates: tuple[BurnCandidate, ...]
    max_flight_time: float
    complete: bool = True

    def arrivals(self) -> list[BurnCandidate]:
        """Candidates that reached the goal, cheapest first, then fastest."""
        reached = [c for c in self.candidates if c.reached]
        return sorted(reached, key=lambda c: (c.delta_v, c.flight_time))

    def cheapest(self, max_flight_time: float | None = None) -> BurnCandidate:
        """Return the smallest burn that arrives, optionally within a flight time.

        Raises
        ------
        ScanError
            If nothing arrives in time.
        """
        for candidate in self.arrivals():
            if max_flight_time is None or candidate.flight_time <= max_flight_time:
                return candidate
        raise ScanError("no candidate in this scan reaches the goal in the time allowed")

    def refine(
        self,
        candidate: BurnCandidate,
        *,
        max_flight_time: float | None = None,
        shrink: float = 0.7,
        min_gain: float = 0.02,
        time_step: float | None = None,
        angle_step: float = 0.1,
        max_trials: int = 300,
        rtol: float = DEFAULT_RTOL,
        atol: float = DEFAULT_ATOL,
    ) -> BurnCandidate:
        """Shrink a burn that arrives as far as it will go and still arrive in time.

        A scan tries burns on a grid, so the cheapest one it finds is only as
        good as the grid. This starts from a candidate that arrives and looks
        for a smaller burn that still does, moving the burn a little earlier or
        later and turning it a little as needed. Every trial is flown through
        the propagator, so nothing is linearized: it works where the flight is
        too sensitive for an optimizer to follow.

        The search is local. It finds the smallest burn near the candidate, not
        the smallest there is, and the smallest burn depends on the time
        allowed: the longer the flight may take, the less it takes to start it.

        Parameters
        ----------
        candidate : BurnCandidate
            A candidate of this scan that arrives.
        max_flight_time : float, optional
            Longest flight to allow, nondimensional. Defaults to the scan's.
        shrink : float
            Factor each step tries to shrink the burn by, between 0 and 1.
        min_gain : float
            The search stops when it can no longer shrink the burn by this
            fraction.
        time_step : float, optional
            First step in the time of the burn, nondimensional. Defaults to a
            two-hundredth of the flight time allowed. It is halved, twice, when
            no neighbor arrives.
        angle_step : float
            First step in the direction of the burn, in radians. Halved likewise.
        max_trials : int
            Most trajectories to fly.
        rtol, atol : float
            Integrator tolerances. The defaults are the propagator's, so the
            result is a trajectory :meth:`guess` reproduces.

        Returns
        -------
        BurnCandidate
            The smallest burn found that arrives in time. It is the candidate
            itself, flown again, if nothing smaller does.

        Raises
        ------
        ScanError
            If the candidate does not arrive in the time allowed when flown at
            these tolerances.
        """
        if not 0.0 < shrink < 1.0:
            raise ValueError(f"shrink must be between 0 and 1, got {shrink!r}")
        if not 0.0 < min_gain < 1.0:
            raise ValueError(f"min_gain must be between 0 and 1, got {min_gain!r}")
        limit = self.max_flight_time if max_flight_time is None else float(max_flight_time)
        step = 0.005 * limit if time_step is None else float(time_step)
        problem = self.problem
        best = _candidate(
            problem, candidate.wait, candidate.direction, candidate.delta_v, limit, rtol, atol
        )
        if best is None or not best.reached:
            raise ScanError("the candidate does not arrive in the time allowed")
        trials = 1
        factor = shrink
        while trials < max_trials and 1.0 - factor >= min_gain:
            size = best.delta_v * factor
            found: BurnCandidate | None = None
            # The same burn, only smaller; then its neighbors, nearer each time.
            for scale in (0.0, 1.0, 0.5, 0.25):
                if scale == 0.0:
                    # A few steps down at once: where the motion is unstable, a
                    # smaller burn can arrive in time when a larger one does not.
                    points = [
                        (best.wait, best.direction, size * factor**k) for k in range(_STEPS_DOWN)
                    ]
                else:
                    near = _neighbors(problem, best, scale * step, scale * angle_step)
                    points = [(wait, direction, size) for wait, direction in near]
                arrived = []
                for wait, direction, burn in points[: max_trials - trials]:
                    tried = _candidate(problem, wait, direction, burn, limit, rtol, atol)
                    trials += 1
                    if tried is not None and tried.reached:
                        arrived.append(tried)
                if arrived:
                    # The smallest; of equals, the soonest, which leaves the most room.
                    found = min(arrived, key=lambda c: (c.delta_v, c.flight_time))
                    break
                if trials >= max_trials:
                    break
            if found is None:
                # Too big a step down: try a gentler one.
                factor = math.sqrt(factor)
            else:
                best = found
        return best

    def trade(self, flight_times: ArrayLike, **settings: Any) -> list[BurnCandidate]:
        """Return the smallest burn found for each of several limits on flight time.

        Together they are the trade between propellant and time: what waiting
        longer saves. The limits are taken from the shortest up. Each is
        refined with :meth:`refine` twice, from the cheapest arrival of this
        scan within it and from the answer to the limit before, and the
        smaller result is kept. A longer limit therefore never gets a larger
        burn.

        Parameters
        ----------
        flight_times : array_like
            Limits on the flight time, nondimensional.
        **settings
            Passed to :meth:`refine`.

        Returns
        -------
        list of BurnCandidate
            One per limit that some burn meets, in the order the limits were
            given. :meth:`rows` turns them into a table.
        """
        limits = np.atleast_1d(np.asarray(flight_times, dtype=np.float64))
        found: dict[int, BurnCandidate] = {}
        carried: BurnCandidate | None = None
        for i in np.argsort(limits, kind="stable"):
            limit = float(limits[i])
            starts = [] if carried is None else [carried]
            with contextlib.suppress(ScanError):
                starts.append(self.cheapest(max_flight_time=limit))
            # A burn that arrives within a shorter limit arrives within this one too.
            for start in starts:
                try:
                    refined = self.refine(start, max_flight_time=limit, **settings)
                except ScanError:
                    # A scanned arrival can fail when flown again more tightly.
                    continue
                if int(i) not in found or refined.delta_v < found[int(i)].delta_v:
                    found[int(i)] = refined
            carried = found.get(int(i), carried)
        return [found[i] for i in sorted(found)]

    def frontier(self) -> list[BurnCandidate]:
        """Return the arrivals that no other arrival beats on both delta-v and flight time.

        This is the trade between propellant and time: along it, arriving sooner
        always costs more.
        """
        best: list[BurnCandidate] = []
        for candidate in self.arrivals():
            if not best or candidate.flight_time < best[-1].flight_time:
                best.append(candidate)
        return best

    def rows(self, candidates: Sequence[BurnCandidate] | None = None) -> list[dict[str, object]]:
        """Report candidates in engineering units; the arrivals by default.

        Returns
        -------
        list of dict
            ``delta_v_ms``, ``burn_start_days`` (after the problem's ``x0``),
            ``burn_hours``, ``direction``, ``flight_days`` and ``outcome``.
        """
        scales = self.problem.scales
        chosen = self.arrivals() if candidates is None else candidates
        return [
            {
                "delta_v_ms": 1e3 * float(units.velocity_to_kms(c.delta_v, scales)),
                "burn_start_days": float(units.time_to_days(c.wait, scales)),
                "burn_hours": 24.0 * float(units.time_to_days(c.burn_time, scales)),
                "direction": tuple(float(v) for v in np.round(c.direction, 3)),
                "flight_days": float(units.time_to_days(c.flight_time, scales)),
                "outcome": c.outcome,
            }
            for c in chosen
        ]

    def __str__(self) -> str:
        reached = len(self.arrivals())
        lines = [
            f"{reached} of {len(self.candidates)} candidates reach the goal",
            f"{'delta-v [m/s]':>14}  {'burn starts [d]':>15}  {'arrives [d]':>11}",
        ]
        for row in self.rows(self.frontier()):
            size, start, arrival = row["delta_v_ms"], row["burn_start_days"], row["flight_days"]
            lines.append(f"{size:14.2f}  {start:15.2f}  {arrival:11.1f}")
        return "\n".join(lines)

    def guess(
        self,
        candidate: BurnCandidate,
        *,
        rtol: float = DEFAULT_RTOL,
        atol: float = DEFAULT_ATOL,
        refine: int = 4,
    ) -> Guess:
        """Turn a candidate into a starting point for the optimizer.

        The candidate is flown again at the given, tighter tolerances. Its time
        grid follows the integrator's own steps, each cut into ``refine`` pieces,
        so it is dense where the motion is fast: pass ``guess.mesh`` as the mesh
        to start the solve on the same grid.

        Raises
        ------
        ScanError
            If the candidate no longer arrives when flown at these tolerances. A
            trajectory that sensitive to rounding is not a usable seed.
        """
        if refine < 1:
            raise ValueError(f"refine must be at least 1, got {refine}")
        reached, _, legs, profile = _fly(
            self.problem,
            candidate.wait,
            candidate.control,
            candidate.burn_time,
            self.max_flight_time,
            rtol,
            atol,
        )
        if not reached:
            raise ScanError(
                "this candidate does not arrive when flown at tighter tolerances; "
                "it is too sensitive to seed a solve"
            )
        times = [legs[0].t[:1]]
        states = [legs[0].x[:1]]
        model = self.problem.model
        for leg in legs:
            # Refill each integrator step with evenly spaced points.
            grid = np.concatenate(
                [
                    np.linspace(a, b, refine, endpoint=False)[1:]
                    for a, b in itertools.pairwise(leg.t)
                ]
                + [leg.t[1:]]
            )
            grid.sort()
            flown = OpenLoop(model, profile)
            dense = propagate(
                flown, leg.x[0], (leg.t[0], leg.t[-1]), t_eval=grid, rtol=rtol, atol=atol
            )
            times.append(dense.t)
            states.append(dense.x)
        t = np.concatenate(times)
        x = np.concatenate(states)
        u = np.array([profile(float(time)) for time in t])
        phase = candidate.wait if self.problem.departure_window is not None else 0.0
        return Guess(t, x, u, phase)


def scan_burns(
    problem: Problem,
    delta_vs: ArrayLike,
    waits: ArrayLike,
    *,
    directions: Literal["velocity"] | ArrayLike = "velocity",
    max_flight_time: float | None = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> BurnScan:
    """Try one burn of each size at each time, and see which trajectories arrive.

    Parameters
    ----------
    problem : Problem
        Supplies the model, the start, the vehicle's thrust limits, the path
        constraints a candidate must respect and the terminal constraints it is
        trying to meet. The cost is not used.
    delta_vs : array_like
        Burn sizes to try, nondimensional velocity.
    waits : array_like
        Times of the burn after the problem's ``x0``, nondimensional. For a
        periodic orbit, values spread over one period try every point on it. With
        a departure window they must lie inside it.
    directions : "velocity" or array_like, shape (k, m)
        ``"velocity"`` burns along and against the velocity at the start of the
        burn (the state components that follow the positions). Otherwise, a list
        of directions fixed in the frame of the state; they need not be unit length.
    max_flight_time : float, optional
        Longest flight to allow, nondimensional. Defaults to the problem's own
        limit. Cheap trajectories are often slow: raising this is the first thing
        to try when nothing arrives.
    rtol, atol : float
        Integrator tolerances. Looser than the propagator's defaults, for speed;
        :meth:`BurnScan.guess` re-flies a chosen candidate tightly.
    max_seconds : float, optional
        Wall-clock limit in seconds. The scan stops within one candidate of it
        and returns what it has flown, with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        candidate is flown.

    Returns
    -------
    BurnScan
    """
    if not problem.terminal:
        raise ValueError("the problem needs a terminal constraint to aim for")
    if problem.xf is not None:
        raise ValueError("a fixed final state cannot be reached by a single burn and a coast")
    sizes = np.atleast_1d(np.asarray(delta_vs, dtype=np.float64))
    times = np.atleast_1d(np.asarray(waits, dtype=np.float64))
    if sizes.size == 0 or np.any(sizes <= 0.0):
        raise ValueError("delta_vs must be positive")
    window = problem.departure_window
    if window is None and np.any(times < 0.0):
        raise ValueError("waits must not be negative unless the problem has a departure window")
    if window is not None and (np.any(times < window[0]) or np.any(times > window[1])):
        raise ValueError("waits must lie inside the problem's departure window")
    limit = problem.tf_bounds[1] - problem.t0 if max_flight_time is None else max_flight_time
    if not limit > 0.0:
        raise ValueError(f"max_flight_time must be positive, got {limit!r}")
    m = problem.model.control_dim
    fixed: NDArray[np.float64] | None = None
    if not isinstance(directions, str):
        fixed = np.atleast_2d(np.asarray(directions, dtype=np.float64))
        sizes_of = np.linalg.norm(fixed, axis=1, keepdims=True)
        if fixed.shape[1] != m or np.any(sizes_of == 0.0):
            raise ValueError(f"directions must be nonzero vectors with {m} components")
        fixed = fixed / sizes_of
    elif directions != "velocity":
        raise ValueError(f"directions must be 'velocity' or an array, got {directions!r}")

    watch = Watch(max_seconds, progress)
    per_time = 2 if fixed is None else len(fixed)
    total = int(times.size * per_time * sizes.size)
    complete = True
    candidates: list[BurnCandidate] = []
    for wait in times:
        if not complete:
            break
        if fixed is None:
            # The velocity where the burn begins sets the two directions to try.
            at_burn = problem.start_state(float(wait))
            half = position_dim(problem.model)
            velocity = at_burn[half : half + m]
            speed = float(np.linalg.norm(velocity))
            options = np.array([velocity, -velocity]) / speed if speed > 0.0 else np.empty((0, m))
        else:
            options = fixed
        for direction in options:
            thrust = _full_thrust(problem, direction)
            if not thrust > 0.0:
                continue
            for size in sizes:
                if watch.expired:
                    complete = False
                    break
                burn_time = float(size) / thrust / (1.0 - _RAMP)
                reached, outcome, legs, _ = _fly(
                    problem, float(wait), thrust * direction, burn_time, limit, rtol, atol
                )
                start = problem.t0 + (float(wait) if window is not None else 0.0)
                stop = legs[-1].t[-1] if legs else start
                candidates.append(
                    BurnCandidate(
                        wait=float(wait),
                        direction=np.array(direction),
                        delta_v=float(size),
                        thrust=thrust,
                        reached=reached,
                        flight_time=float(stop - start),
                        outcome=outcome,
                    )
                )
                watch.tell(len(candidates), total, f"burn {len(candidates)} of {total}: {outcome}")
    return BurnScan(problem, tuple(candidates), float(limit), complete)
