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

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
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
    """

    problem: Problem
    candidates: tuple[BurnCandidate, ...]
    max_flight_time: float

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
        burn (the second half of the state). Otherwise, a list of directions fixed
        in the frame of the state; they need not be unit length.
    max_flight_time : float, optional
        Longest flight to allow, nondimensional. Defaults to the problem's own
        limit. Cheap trajectories are often slow: raising this is the first thing
        to try when nothing arrives.
    rtol, atol : float
        Integrator tolerances. Looser than the propagator's defaults, for speed;
        :meth:`BurnScan.guess` re-flies a chosen candidate tightly.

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

    candidates: list[BurnCandidate] = []
    for wait in times:
        if fixed is None:
            # The velocity where the burn begins sets the two directions to try.
            at_burn = problem.start_state(float(wait))
            velocity = at_burn[-m:]
            speed = float(np.linalg.norm(velocity))
            options = np.array([velocity, -velocity]) / speed if speed > 0.0 else np.empty((0, m))
        else:
            options = fixed
        for direction in options:
            thrust = _full_thrust(problem, direction)
            if not thrust > 0.0:
                continue
            for size in sizes:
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
    return BurnScan(problem, tuple(candidates), float(limit))
