r"""Low-energy departures aimed by the unstable manifold.

A spacecraft on an unstable periodic orbit can leave it for almost nothing: a
small burn starts a deviation that the orbit itself multiplies on every
revolution. A burn scan finds such departures by trying burns on a grid.
:func:`map_departures` computes them instead, from two pieces of the orbit's own
dynamics (see :mod:`orbitect.orbits.manifolds`).

**Where a deviation goes.** Once a deviation along the growing direction is
large enough to notice, the spacecraft is on the orbit's unstable manifold, and
its future depends on one number only: the deviation's amplitude :math:`A` when
it next passes the orbit's starting point. Amplitudes that differ by the orbit's
multiplier are the same trajectory a revolution apart. So one sweep of
amplitudes across a single factor of the multiplier, on each side of the orbit,
covers every trajectory that leaves. Each is flown once, without thrust, against
the problem's own path and terminal constraints. That is the *departure map*:
for each amplitude, whether it arrives and how long it takes.

**What a burn starts.** A burn :math:`\Delta v` at phase :math:`t` starts an
amplitude :math:`a_0 = w_v(t)\cdot\Delta v`, which then grows by the multiplier's
size :math:`|\lambda|` each revolution of period :math:`T`. After :math:`n`
passes of the starting point it has reached

.. math::

    A = a_0\, |\lambda|^{(nT - t)/T}\, \operatorname{sign}(\lambda)^n ,

and the map says what happens next.

Put together, the smallest burn that arrives within a flight time
:math:`t_{\max}` follows directly. For a mapped amplitude :math:`A` that arrives
a time :math:`\tau` after its pass, the burn may be made
:math:`n = \lfloor (t_{\max} - \tau)/T \rfloor` passes earlier, and

.. math::

    \Delta v = \frac{|A|}{|w_v(t)|\; |\lambda|^{(nT - t)/T}} .

Every revolution of patience divides the burn by :math:`|\lambda|`. The cost of
leaving is a straight line on a logarithmic scale, with its slope set by the
multiplier and its height by the map and by where on the orbit a burn is most
effective.

**The neighboring orbit.** One correction to the linear picture matters in
practice. A burn changes the Jacobi constant by :math:`\delta C = -2\, v \cdot
\Delta v`, so afterward the spacecraft is beside a *neighboring* member of the
orbit's family, and it is that member's growth and period that apply. The
family's slopes :math:`d\ln|\lambda|/dC` and :math:`dT/dC` at the orbit, taken
from two neighbors found by continuation, supply the difference. The effect is
of second order, but it compounds over every revolution of the wait, and the
burn that does the most, along the velocity at the closest pass, is also the
one that changes the Jacobi constant most.

The prediction is still a local theory, so every aim is then flown through the
propagator with the problem's own vehicle, mass included, and reported as an
ordinary burn candidate. The theory holds for burns small enough that the
deviation is still small when it first passes the starting point; larger burns
are outside its range and belong to the burn scan and the optimizer.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.optimize.problem import Constraint, Problem
from orbitect.optimize.scan import (
    _RAMP,
    BurnCandidate,
    BurnScan,
    ScanError,
    _candidate,
    _full_thrust,
)
from orbitect.orbits.continuation import trace_curve
from orbitect.orbits.manifolds import FloquetFrame, floquet_frame, fly_to_regions
from orbitect.orbits.shooting import PeriodicShooting
from orbitect.orbits.stability import multiplier_of, stability_indices
from orbitect.propagate.propagator import DEFAULT_ATOL, DEFAULT_RTOL, propagate
from orbitect.verify.propagation import monodromy

__all__ = ["Aim", "DepartureMap", "map_departures"]


@dataclass(frozen=True)
class Aim:
    """A burn chosen from the departure map, with what theory says it will do.

    Attributes
    ----------
    wait : float
        Time from the problem's ``x0`` to the middle of the burn, nondimensional.
    direction : numpy.ndarray
        Unit vector of the burn, in the frame of the state.
    delta_v : float
        Size of the burn, nondimensional velocity.
    flight_time : float
        Predicted time from ``x0`` to arrival, nondimensional.
    passes : int
        Which pass of the orbit's starting point the map takes over at, counted
        from ``x0``. For a large burn it can be zero or negative: the deviation
        is then already past the map's amplitudes when the burn is made.
    amplitude : float
        Amplitude of the deviation at that pass, with its sign.
    """

    wait: float
    direction: NDArray[np.float64]
    delta_v: float
    flight_time: float
    passes: int
    amplitude: float


class _Padded:
    """A constraint seen from the unpowered model, whose state has no mass."""

    def __init__(self, constraint: Constraint, tail: NDArray[np.float64]) -> None:
        self._constraint = constraint
        self._tail = tail
        self.name = constraint.name

    def margin(self, x: ArrayLike) -> NDArray[np.float64]:
        state = np.asarray(x, dtype=np.float64)
        tail = np.broadcast_to(self._tail, (*state.shape[:-1], self._tail.size))
        return self._constraint.margin(np.concatenate([state, tail], axis=-1))


@dataclass(frozen=True)
class DepartureMap:
    """Where the trajectories that leave a periodic orbit go, and what burn starts each.

    Attributes
    ----------
    problem : Problem
        Supplies the vehicle, the path constraints a departure must respect and
        the terminal constraints it is trying to meet.
    frame : FloquetFrame
        The orbit's growing direction, and the effect of a burn, at each phase.
    amplitudes : numpy.ndarray
        Amplitudes at the orbit's starting point that were flown, with their
        signs, shape (m,). On each side they span one factor of the orbit's
        growth per revolution, which covers every trajectory that leaves.
    outcomes : tuple of str
        How each one ended: ``"reached"``, ``"timeout"``, ``"failed"`` or the
        name of the path constraint it broke.
    coast_times : numpy.ndarray
        Time each took from the starting point to that end, nondimensional,
        shape (m,).
    max_coast : float
        Longest coast that was allowed, nondimensional.
    settle : float
        Factor by which a burn's deviation must grow before the map takes over.
    growth_slope : float
        How fast the logarithm of the orbit's growth per revolution changes with
        the Jacobi constant along its family. Zero for a model with no Jacobi
        constant.
    period_slope : float
        How fast the period changes with the Jacobi constant along the family,
        nondimensional time.
    noise : float
        Amplitude of the growing mode that the stored orbit's own failure to
        close exactly amounts to at ``x0``.
    complete : bool
        False if a time limit ended the mapping before every amplitude was
        flown. Those not reached have the outcome ``"not flown"``, and aims are
        drawn only from the ones that were.
    """

    problem: Problem
    frame: FloquetFrame
    amplitudes: NDArray[np.float64]
    outcomes: tuple[str, ...]
    coast_times: NDArray[np.float64]
    max_coast: float
    settle: float = 10.0
    growth_slope: float = 0.0
    period_slope: float = 0.0
    noise: float = 0.0
    complete: bool = True

    @property
    def reached(self) -> NDArray[np.bool_]:
        """Which mapped amplitudes arrive, shape (m,)."""
        return np.array([outcome == "reached" for outcome in self.outcomes])

    @property
    def offset(self) -> float:
        """Top of the map: the amplitude it was asked to reach up to.

        The map covers amplitudes from this down to this divided by the growth.
        """
        sizes = np.abs(self.amplitudes)
        per_side = max(1, int(np.count_nonzero(self.amplitudes > 0.0)))
        return float(sizes.max() * self.frame.growth ** (0.5 / per_side))

    @property
    def smallest_burn(self) -> float:
        """Smallest burn worth aiming, nondimensional velocity.

        The stored orbit does not close exactly, and its own miss grows like any
        other deviation. A burn that starts less than a hundred times that miss
        is lost in it.
        """
        return 100.0 * self.noise / float(self.frame.gain.max())

    @property
    def largest_burn(self) -> float:
        """Largest burn the theory covers, nondimensional velocity.

        The burn that starts, where burns are most effective, an amplitude
        ``settle`` times below the top of the map. Larger ones belong to the
        burn scan and the optimizer.
        """
        return self.offset / self.settle / float(self.frame.gain.max())

    def _after_burn(self, wait: float, burn: NDArray[np.float64]) -> tuple[float, float]:
        """Growth per revolution and period of the family member a burn leads to."""
        frame = self.frame
        phase = wait - math.floor(wait / frame.period) * frame.period
        half = frame.states.shape[1] // 2
        times = np.append(frame.times, frame.period)
        table = np.vstack([frame.states[:, half:], frame.states[:1, half:]])
        velocity = np.array([np.interp(phase, times, table[:, i]) for i in range(half)])
        shift = -2.0 * float(velocity @ burn) - float(burn @ burn)
        growth = frame.growth * math.exp(self.growth_slope * shift)
        return growth, frame.period + self.period_slope * shift

    def _adjoint_velocity(self, wait: float) -> NDArray[np.float64]:
        """Velocity half of the adjoint at a time after ``x0``, continuous across revolutions."""
        frame = self.frame
        turns = math.floor(wait / frame.period)
        phase = wait - turns * frame.period
        half = frame.adjoint.shape[1] // 2
        # The adjoint comes back as itself or its opposite after a revolution.
        wrap = math.copysign(1.0, frame.multiplier)
        times = np.append(frame.times, frame.period)
        table = np.vstack([frame.adjoint[:, half:], wrap * frame.adjoint[:1, half:]])
        value = np.array([np.interp(phase, times, table[:, i]) for i in range(half)])
        return value * wrap**turns

    def _lookup(self, amplitude: float) -> int | None:
        """Index of the mapped amplitude nearest to one inside the map's range."""
        side = np.flatnonzero(np.sign(self.amplitudes) == math.copysign(1.0, amplitude))
        if side.size == 0:
            return None
        gap = np.abs(np.log(np.abs(self.amplitudes[side])) - math.log(abs(amplitude)))
        return int(side[int(np.argmin(gap))])

    def predict(self, wait: float, direction: ArrayLike, delta_v: float) -> tuple[str, float]:
        """Say what theory expects of one burn.

        Parameters
        ----------
        wait : float
            Time from the problem's ``x0`` to the burn, nondimensional.
        direction : array_like
            Direction of the burn, in the frame of the state.
        delta_v : float
            Size of the burn, nondimensional velocity.

        Returns
        -------
        outcome : str
            The outcome of the mapped trajectory the burn leads to, or
            ``"beyond the linear range"`` if the burn is too large for the
            theory, or ``"no growth"`` if it does not excite the growing mode.
        flight_time : float
            Predicted time from ``x0`` to that outcome, nondimensional. Infinite
            when there is no prediction.
        """
        frame = self.frame
        unit = np.asarray(direction, dtype=np.float64)
        unit = unit / np.linalg.norm(unit)
        start = float(self._adjoint_velocity(wait) @ unit) * delta_v
        if start == 0.0:
            return "no growth", math.inf
        growth, period = self._after_burn(wait, delta_v * unit)
        # The pass of the starting point at which the amplitude is inside the
        # map. For a large burn that pass lies before the burn: the trajectory is
        # then the mapped one, already part of the way along.
        turns = wait / frame.period
        bottom = self.offset / frame.growth
        passes = math.ceil(turns + math.log(bottom / abs(start)) / math.log(growth) - 1e-9)
        amplitude = start * growth ** (passes - turns)
        amplitude *= math.copysign(1.0, frame.multiplier) ** passes
        index = self._lookup(amplitude)
        if index is None or abs(amplitude) < self.settle * abs(start):
            return "beyond the linear range", math.inf
        arrival = wait + (passes - turns) * period + float(self.coast_times[index])
        return self.outcomes[index], arrival

    def aims(self, max_flight_time: float) -> list[Aim]:
        """Burns that theory says arrive within a flight time, smallest first.

        Each mapped amplitude that arrives gives one aim: the burn is made at
        the phase where it does the most, as many revolutions ahead as the time
        allows.

        Parameters
        ----------
        max_flight_time : float
            Longest flight from the problem's ``x0``, nondimensional.

        Returns
        -------
        list of Aim
            Empty if no mapped trajectory arrives, or none can in the time.
        """
        frame = self.frame
        period, growth = frame.period, frame.growth
        wrap = math.copysign(1.0, frame.multiplier)
        # A burn early in the revolution has longer to grow before the next pass
        # of the starting point, so the best phase weighs both.
        effect = frame.gain * growth ** (-frame.times / period)
        best = int(np.argmax(effect))
        when = float(frame.times[best])
        gain = float(frame.gain[best])
        push = frame.best_push[best]
        turns = when / period
        found = []
        for j in np.flatnonzero(self.reached):
            amplitude = float(self.amplitudes[j])
            coast = float(self.coast_times[j])
            # Take as many passes as the time allows; one fewer if the neighbor
            # orbit's longer period would make the arrival late.
            most = math.floor((max_flight_time - coast) / period + 1e-12)
            for passes in (most, most - 1):
                sign = math.copysign(1.0, amplitude) * wrap**passes
                # The burn sets the growth it will have, so solve for its size.
                size = abs(amplitude) / gain / growth ** (passes - turns)
                grown, turn_time = growth, period
                for _ in range(50):
                    if size * gain * self.settle > abs(amplitude):
                        break
                    grown, turn_time = self._after_burn(when, sign * size * push)
                    updated = abs(amplitude) / gain / grown ** (passes - turns)
                    if abs(updated - size) <= 1e-13 * size:
                        break
                    size = updated
                arrival = when + (passes - turns) * turn_time + coast
                if size * gain * self.settle > abs(amplitude) or arrival <= when:
                    break
                if size * gain < 100.0 * self.noise:
                    # The orbit's own rounding would leave before this burn did.
                    continue
                if arrival <= max_flight_time:
                    found.append(Aim(when, sign * push, size, arrival, passes, amplitude))
                    break
        return sorted(found, key=lambda aim: (aim.delta_v, aim.flight_time))

    def fly(
        self,
        aim: Aim,
        max_flight_time: float | None = None,
        *,
        rtol: float = DEFAULT_RTOL,
        atol: float = DEFAULT_ATOL,
        problem: Problem | None = None,
    ) -> BurnCandidate:
        """Fly an aim through the propagator with the problem's own vehicle.

        The burn is made at the vehicle's full thrust, centered on the aim's
        time, and the trajectory is checked against every path and terminal
        constraint, exactly as a burn scan does.

        Parameters
        ----------
        aim : Aim
            The burn to fly.
        max_flight_time : float, optional
            Longest flight to allow, nondimensional. Defaults to the aim's
            predicted flight time plus two revolutions.
        rtol, atol : float
            Integrator tolerances.
        problem : Problem, optional
            Fly the aim in this problem instead of the map's own: the same
            burn at the same time, under another model, vehicle or set of
            limits. It answers whether a departure aimed in one model survives
            in a higher-fidelity one.

        Returns
        -------
        BurnCandidate
        """
        problem = self.problem if problem is None else problem
        thrust = _full_thrust(problem, aim.direction)
        if not thrust > 0.0:
            raise ScanError("the vehicle cannot thrust in the direction of this aim")
        burn_time = aim.delta_v / thrust / (1.0 - _RAMP)
        wait = max(0.0, aim.wait - 0.5 * burn_time)
        limit = (
            aim.flight_time + 2.0 * self.frame.period
            if max_flight_time is None
            else max_flight_time
        )
        flown = _candidate(problem, wait, aim.direction, aim.delta_v, limit, rtol, atol)
        assert flown is not None
        return flown

    def trade(
        self,
        flight_times: ArrayLike,
        *,
        tries: int = 8,
        rtol: float = DEFAULT_RTOL,
        atol: float = DEFAULT_ATOL,
    ) -> BurnScan:
        """Find the smallest burn that arrives within each of several flight times.

        For each limit the aims are flown from the smallest up, and the first
        that arrives in time is kept. Theory and flight differ a little near the
        edges of the map, so the very smallest aim does not always arrive.

        Parameters
        ----------
        flight_times : array_like
            Flight-time limits, nondimensional.
        tries : int
            Most aims to fly for each limit.
        rtol, atol : float
            Integrator tolerances.

        Returns
        -------
        BurnScan
            One arrival per limit that has one, in the order given, with every
            tool a scan offers: ``rows``, ``frontier``, ``guess``, ``refine``.

        Raises
        ------
        ScanError
            If no mapped trajectory arrives at all; the message says how they
            ended instead.
        """
        limits = np.atleast_1d(np.asarray(flight_times, dtype=np.float64))
        if not self.reached.any():
            tally = Counter(self.outcomes).most_common()
            ended = ", ".join(f"{count} ended as {outcome!r}" for outcome, count in tally)
            raise ScanError(
                f"no trajectory that leaves this orbit arrives: of {len(self.outcomes)}, {ended}"
            )
        kept: list[BurnCandidate] = []
        for limit in limits:
            for aim in self.aims(float(limit))[:tries]:
                flown = self.fly(aim, float(limit), rtol=rtol, atol=atol)
                if flown.reached:
                    kept.append(flown)
                    break
        return BurnScan(self.problem, tuple(kept), float(limits.max()))

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per mapped amplitude, for a table or a front end.

        ``burn_ms`` is the burn that starts that amplitude one revolution ahead,
        made where burns are most effective.
        """
        scales = self.problem.scales
        gain = float(self.frame.gain.max())
        return [
            {
                "amplitude": float(self.amplitudes[j]),
                "outcome": self.outcomes[j],
                "coast_days": float(units.time_to_days(self.coast_times[j], scales)),
                "burn_ms": 1e3
                * float(
                    units.velocity_to_kms(
                        abs(self.amplitudes[j]) / gain / self.frame.growth, scales
                    )
                ),
            }
            for j in range(self.amplitudes.size)
        ]

    def __str__(self) -> str:
        scales = self.problem.scales
        tally = Counter(self.outcomes).most_common()
        lines = [
            f"Departure map: {int(self.reached.sum())} of {self.amplitudes.size} "
            "trajectories that leave the orbit arrive"
        ]
        lines += [f"  {count:3d}  {outcome}" for outcome, count in tally]
        if self.reached.any():
            quickest = float(units.time_to_days(self.coast_times[self.reached].min(), scales))
            tenfold = self.frame.stability.tenfold_days
            lines.append(
                f"Quickest arrival {quickest:.0f} days after the deviation reaches the map; "
                f"each tenfold smaller burn takes {tenfold:.1f} days longer"
            )
        return "\n".join(lines)


def map_departures(
    problem: Problem,
    period: float,
    *,
    offset: float = 1e-2,
    samples: int = 30,
    max_coast: float | None = None,
    frame_samples: int = 200,
    settle: float = 10.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> DepartureMap:
    """Map where the trajectories that leave a periodic orbit go.

    Parameters
    ----------
    problem : Problem
        Its ``x0`` must lie on an unstable periodic orbit of the unpowered model.
        Its path constraints are what a departure must respect, and its terminal
        constraints are what it is trying to meet.
    period : float
        The orbit's period, nondimensional time.
    offset : float
        Largest amplitude of the map, in the units of the growing direction at
        ``x0``, which is a unit vector of the state. The map covers amplitudes
        from this down to this divided by the orbit's growth per revolution. It
        must be small enough for the growing direction to be a good start: 1e-2
        is about 3,900 km and 10 m/s in the Earth-Moon system. A smaller offset
        is safer and lengthens the mapped coasts, so the map then starts at
        longer flights and smaller burns.
    samples : int
        Amplitudes flown on each side of the orbit, evenly spaced in logarithm.
    max_coast : float, optional
        Longest unpowered flight of a mapped trajectory, nondimensional.
        Defaults to the problem's longest flight.
    frame_samples : int
        Phases at which the effect of a burn is computed; see
        :func:`~orbitect.orbits.manifolds.floquet_frame`.
    settle : float
        Factor by which a burn's deviation must grow before the map takes over.
        A burn also disturbs the orbit in ways that do not grow, and those have
        to be small beside the growing part by then, or the trajectory is not
        the mapped one. Burns too large to leave that room are not aimed.
    rtol, atol : float
        Integrator tolerances for the mapped flights.
    max_seconds : float, optional
        Wall-clock limit in seconds. Mapping stops within one flight of it and
        the map is returned with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        mapped trajectory is flown.

    Returns
    -------
    DepartureMap

    Raises
    ------
    ValueError
        If the problem has no terminal constraint or a free point of departure,
        if ``x0`` is not on a periodic orbit of that period, or if the orbit has
        no single growing direction.
    """
    if not problem.terminal:
        raise ValueError("the problem needs a terminal constraint to aim for")
    if problem.departure_window is not None:
        raise ValueError("departures are mapped from the problem's x0; drop the departure window")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    if not offset > 0.0:
        raise ValueError("offset must be positive")
    ballistic = problem.model.model  # type: ignore[attr-defined]
    size = ballistic.state_dim
    start = np.array(problem.x0[:size], dtype=np.float64)
    tail = np.array(problem.x0[size:], dtype=np.float64)
    closure = float(np.abs(propagate(ballistic, start, (0.0, period)).x[-1] - start).max())
    if closure > 1e-6:
        raise ValueError(
            f"x0 does not return to itself after the period given (it misses by {closure:.1e})"
        )
    frame = floquet_frame(ballistic, start, period, samples=frame_samples, system=problem.scales)
    # What the orbit's own miss after one revolution amounts to at its start.
    miss = propagate(ballistic, start, (0.0, period)).x[-1] - start
    noise = abs(float(frame.adjoint[0] @ miss)) / frame.growth
    limit = problem.tf_bounds[1] - problem.t0 if max_coast is None else max_coast
    if not limit > 0.0:
        raise ValueError("max_coast must be positive")
    stay_in = [_Padded(constraint, tail) for constraint in problem.path]
    reach = [_Padded(constraint, tail) for constraint in problem.terminal]

    steps = offset / frame.growth ** ((np.arange(samples) + 0.5) / samples)
    amplitudes = np.concatenate([steps, -steps])
    watch = Watch(max_seconds, progress)
    complete = True
    outcomes = []
    coasts = []
    for amplitude in amplitudes:
        if watch.expired:
            complete = False
            outcomes.append("not flown")
            coasts.append(0.0)
            continue
        outcome, flown = fly_to_regions(
            ballistic,
            start + amplitude * frame.growing[0],
            limit,
            stay_in=stay_in,
            reach=reach,
            rtol=rtol,
            atol=atol,
        )
        outcomes.append(outcome)
        coasts.append(float(flown.t[-1] - flown.t[0]))
        watch.tell(len(outcomes), amplitudes.size, f"departure {len(outcomes)}: {outcome}")
    growth_slope, period_slope = _family_slopes(ballistic, start, period, frame)
    return DepartureMap(
        problem,
        frame,
        amplitudes,
        tuple(outcomes),
        np.array(coasts),
        float(limit),
        settle,
        growth_slope,
        period_slope,
        noise,
        complete,
    )


def _family_slopes(
    model: Any, start: NDArray[np.float64], period: float, frame: FloquetFrame
) -> tuple[float, float]:
    """Slopes of the growth's logarithm and of the period against the Jacobi constant.

    Taken across two neighbors of the orbit in its family, one on each side,
    found by continuation with no symmetry assumed.
    """
    constant = getattr(model, "jacobi_constant", None)
    if constant is None:
        return 0.0, 0.0
    equations = PeriodicShooting(model, arcs=2)
    neighbors = []
    for sign in (1, -1):
        curve = trace_curve(
            equations,
            equations.unknowns(start, period),
            toward=("period", sign),
            step=2e-3,
            max_step=2e-3,
            max_points=2,
        )
        state, time = equations.orbit(curve.points[-1])
        indices = stability_indices(monodromy(model, state, time))
        growth = max(abs(multiplier_of(index)) for index in indices)
        neighbors.append((float(constant(state)), math.log(growth), time))
    (c_up, g_up, t_up), (c_down, g_down, t_down) = neighbors
    spread = c_up - c_down
    if spread == 0.0:
        return 0.0, 0.0
    return (g_up - g_down) / spread, (t_up - t_down) / spread
