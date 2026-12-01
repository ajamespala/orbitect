r"""Connections between periodic orbits: transfers that ride one manifold onto another.

A trajectory on the unstable manifold of one orbit came from that orbit. A
trajectory on the stable manifold of another will arrive at that one. A
trajectory on both does both, without thrust: a *heteroclinic connection*, a
transfer from the first orbit to the second that costs nothing.

They are found on a Poincaré section (see :mod:`orbitect.orbits.poincare`). The
unstable manifold of the departure orbit is flown forward to the section and
the stable manifold of the arrival orbit backward to it. Each trajectory is
labeled by the phase of its orbit that it left from or arrives at, so the two
manifolds cut the section in two curves, :math:`P_u(\tau_1)` and
:math:`P_s(\tau_2)`. A connection is a pair of phases at which they meet,

.. math::

    P_s(\tau_2) - P_u(\tau_1) = 0 .

That is as many equations as the section has coordinates, in two unknowns. In
the planar problem at one Jacobi constant the section has two free coordinates,
so the curves generically cross at isolated points and each crossing is a free
transfer. :func:`find_connections` locates where the curves come closest and
refines each place by Gauss-Newton steps, with derivatives from the state
transition matrix.

Where the two orbits have different Jacobi constants, or in three dimensions,
where the section has four free coordinates and two curves generally miss, the
same search returns the closest approach of the two manifolds instead: a
transfer with a small gap in position and a small burn at the section. The gap
and the burn are reported, so nothing is called free that is not.

An exact connection takes forever: it leaves its first orbit, and reaches its
second, only in the limit. A computed one starts a small step off the first
orbit and ends a small step off the second, and its flight time is the time
between those two steps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.models.base import Model
from orbitect.orbits.catalog import PeriodicOrbit
from orbitect.orbits.manifolds import Region, floquet_frame
from orbitect.orbits.poincare import Crossing, Section, first_crossing
from orbitect.orbits.stability import floquet
from orbitect.propagate.propagator import Trajectory, propagate

__all__ = ["Connection", "find_connections"]


@dataclass(frozen=True)
class _Leg:
    """One orbit's manifold, as a function of the phase a trajectory starts beside."""

    model: Model
    x0: NDArray[np.float64]
    period: float
    direction: NDArray[np.float64]
    multiplier: float
    amplitude: float
    stable: bool

    def start(self, phase: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return the start beside the orbit at a phase, and its derivative in the phase."""
        period = self.period
        growth = abs(self.multiplier)
        rate = math.log(growth) / period
        turns = math.floor(phase / period)
        local = phase - turns * period
        wrap = math.copysign(1.0, self.multiplier) ** turns
        if self.stable:
            # Carried backward from the orbit's start, the short way round in
            # reverse: the decaying direction grows that way, so it stays exact.
            flown = propagate(self.model, self.x0, (0.0, local - period), stm=True)
            assert flown.stm is not None
            scale = math.copysign(1.0, self.multiplier) / growth ** ((period - local) / period)
            sign = 1.0
        else:
            flown = propagate(self.model, self.x0, (0.0, local), stm=True)
            assert flown.stm is not None
            scale = 1.0 / growth ** (local / period)
            sign = -1.0
        state = flown.x[-1]
        along = wrap * scale * (flown.stm[-1] @ self.direction)
        jacobian = self.model.jacobian(0.0, state)
        slope = jacobian @ along + sign * rate * along
        begin = state + self.amplitude * along
        # A step along the direction changes the Jacobi constant by the square
        # of its size. Put the start back on the orbit's own value by trimming
        # its speed, a change of the same order as the step's own error. Two
        # legs then share one Jacobi constant exactly and can meet exactly.
        constant = getattr(self.model, "jacobi_constant", None)
        if constant is not None:
            half = begin.size // 2
            excess = float(constant(begin)) - float(constant(self.x0))
            speed_squared = float(begin[half:] @ begin[half:])
            if speed_squared > 0.0 and speed_squared + excess > 0.0:
                begin[half:] *= math.sqrt(1.0 + excess / speed_squared)
        return begin, self.model.rhs(0.0, state) + self.amplitude * slope

    def crossing(
        self,
        phase: float,
        section: Section,
        duration: float,
        which: int,
        stay_in: Sequence[Region],
    ) -> tuple[Crossing, NDArray[np.float64], NDArray[np.float64]] | None:
        """Return the crossing of the section, its derivative in the phase, and the start."""
        begin, slope = self.start(phase)
        span = -duration if self.stable else duration
        found = first_crossing(
            self.model, begin, section, span, crossing=which, stay_in=stay_in, sensitivity=True
        )
        if found is None or found.sensitivity is None:
            return None
        return found, found.sensitivity @ slope, begin


@dataclass(frozen=True)
class Connection:
    """A transfer from one periodic orbit to another along their manifolds.

    Attributes
    ----------
    departure, arrival : PeriodicOrbit
        The two orbits.
    departure_phase, arrival_phase : float
        Phase of each orbit the transfer leaves from and arrives at, as time
        from the orbit's stored state, nondimensional.
    start : numpy.ndarray
        State at the start of the transfer, a small step off the departure
        orbit along its growing direction.
    end : numpy.ndarray
        State at the end, a small step off the arrival orbit along its decaying
        direction.
    section_out, section_in : numpy.ndarray
        State at the section, reached forward from ``start`` and backward from
        ``end``. Equal for a free transfer.
    time_out, time_in : float
        Flight time from ``start`` to the section and from the section to
        ``end``, nondimensional, both positive.
    """

    departure: PeriodicOrbit
    arrival: PeriodicOrbit
    departure_phase: float
    arrival_phase: float
    start: NDArray[np.float64]
    end: NDArray[np.float64]
    section_out: NDArray[np.float64]
    section_in: NDArray[np.float64]
    time_out: float
    time_in: float

    @property
    def mismatch(self) -> NDArray[np.float64]:
        """State arriving at the section from behind minus state leaving it ahead."""
        result: NDArray[np.float64] = self.section_in - self.section_out
        return result

    @property
    def position_gap_km(self) -> float:
        """Distance between the two legs at the section, in km."""
        half = self.start.size // 2
        gap = float(np.linalg.norm(self.mismatch[:half]))
        return float(units.length_to_km(gap, self.departure.system))

    @property
    def delta_v_ms(self) -> float:
        """Burn at the section that joins the two legs, in m/s. Zero for a free transfer."""
        half = self.start.size // 2
        jump = float(np.linalg.norm(self.mismatch[half:]))
        return 1e3 * float(units.velocity_to_kms(jump, self.departure.system))

    @property
    def flight_time(self) -> float:
        """Time from ``start`` to ``end``, nondimensional."""
        return self.time_out + self.time_in

    @property
    def flight_days(self) -> float:
        """Time from ``start`` to ``end``, in days."""
        return float(units.time_to_days(self.flight_time, self.departure.system))

    def is_free(self, tolerance_ms: float = 1e-5, tolerance_km: float = 1e-2) -> bool:
        """Whether the two legs meet at the section: no burn and no gap, to a tolerance.

        The defaults are a hundredth of a millimetre per second and ten metres.
        Each leg starts a small step off its orbit, which leaves the two with
        Jacobi constants that differ by the square of that step, and so a gap of
        that order however well the phases are solved.
        """
        return self.delta_v_ms <= tolerance_ms and self.position_gap_km <= tolerance_km

    def fly(self, model: Model, *, rtol: float = 3e-14, atol: float = 1e-14) -> Trajectory:
        """Fly the transfer as one unpowered trajectory, from ``start`` for its whole time.

        Only the start is used, so this is an independent check: for a free
        transfer the flight ends beside the arrival orbit, at ``end``, as closely
        as the sensitivity of the motion allows.
        """
        return propagate(model, self.start, (0.0, self.flight_time), rtol=rtol, atol=atol)

    def summary(self) -> dict[str, Any]:
        """Plain numbers for a table or a front end; keys end in their unit."""
        system = self.departure.system
        return {
            "departure_phase_days": float(units.time_to_days(self.departure_phase, system)),
            "arrival_phase_days": float(units.time_to_days(self.arrival_phase, system)),
            "flight_days": self.flight_days,
            "days_to_section": float(units.time_to_days(self.time_out, system)),
            "delta_v_ms": self.delta_v_ms,
            "position_gap_km": self.position_gap_km,
            "free": self.is_free(),
            "section_state": [float(v) for v in self.section_out],
        }

    def __str__(self) -> str:
        kind = "free transfer" if self.is_free() else f"transfer with {self.delta_v_ms:.3g} m/s"
        return (
            f"{kind} in {self.flight_days:.1f} days, leaving the first orbit "
            f"{units.time_to_days(self.departure_phase, self.departure.system):.2f} days after "
            "its stored state"
        )


def _leg(
    model: Model, orbit: PeriodicOrbit, stable: bool, side: int, offset_km: float, mode: int | None
) -> _Leg:
    x0 = np.asarray(orbit.x0, dtype=np.float64)
    stability = floquet(model, x0, orbit.period, system=orbit.system)
    chosen = stability.dominant if mode is None else stability.modes[mode]
    if chosen.unstable is None or chosen.stable is None:
        raise ValueError(
            f"the {orbit.name} orbit has no single growing direction to connect along: "
            f"it {chosen.label}"
        )
    direction = chosen.stable if stable else chosen.unstable
    half = x0.size // 2
    step = float(units.length_to_nd(offset_km, orbit.system))
    amplitude = side * step / float(np.linalg.norm(direction[:half]))
    return _Leg(model, x0, orbit.period, direction, chosen.multiplier.real, amplitude, stable)


def find_connections(
    model: Model,
    departure: PeriodicOrbit,
    arrival: PeriodicOrbit,
    section: Section,
    *,
    duration: float,
    departure_side: int = 1,
    arrival_side: int = -1,
    samples: int = 120,
    offset_km: float = 20.0,
    crossing: int = 1,
    stay_in: Sequence[Region] = (),
    candidates: int = 4,
    position_weight: float = 1e3,
    tol: float = 1e-11,
    max_iterations: int = 30,
) -> list[Connection]:
    """Find transfers from one periodic orbit to another along their manifolds.

    Parameters
    ----------
    model : Model
        Dynamics both orbits are periodic in.
    departure, arrival : PeriodicOrbit
        The orbit to leave and the orbit to reach. For a free transfer they
        need the same Jacobi constant.
    section : Section
        The plane on which the two manifolds are compared. It must lie between
        the orbits, so that the departure orbit's unstable manifold reaches it
        flying forward and the arrival orbit's stable manifold flying backward.
    duration : float
        Longest flight of either leg to the section, nondimensional time.
    departure_side, arrival_side : int
        +1 or -1: which way to step off each orbit. One side of a
        libration-point orbit's manifold heads toward the smaller body and the
        other away from it.
    samples : int
        Phases of each orbit at which its manifold is flown to the section in
        the first pass.
    offset_km : float
        Size of the step off each orbit, in km of position at the orbit's
        stored state.
    crossing : int
        Which crossing of the section each leg stops at, counting from 1.
    stay_in : sequence of Region
        Regions both legs must stay inside, such as "outside a keepout sphere".
    candidates : int
        Number of closest approaches of the two cuts to refine.
    position_weight : float
        How much more a gap in position counts than a jump in velocity when the
        two legs cannot be made to meet. A jump in velocity is a burn; a gap in
        position is not a trajectory at all. With the default the legs are
        brought together in position and the burn is the smallest that allows.
        It makes no difference to a free transfer.
    tol : float
        A refinement stops when the two legs meet to this at the section, or
        when its step is this small.
    max_iterations : int
        Gauss-Newton steps allowed for each refinement.

    Returns
    -------
    list of Connection
        From the smallest mismatch at the section up; free transfers first.
        Empty if either manifold does not reach the section.

    Raises
    ------
    ValueError
        If an orbit is stable, or the two belong to different systems.
    """
    if departure.system != arrival.system:
        raise ValueError("the two orbits must belong to the same system")
    if not duration > 0.0:
        raise ValueError("duration must be positive")
    if samples < 3:
        raise ValueError("samples must be at least 3")
    out = _leg(model, departure, False, departure_side, offset_km, None)
    back = _leg(model, arrival, True, arrival_side, offset_km, None)

    def sample(leg: _Leg) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # One pass round the orbit gives every start; each is then flown once.
        frame = floquet_frame(model, leg.x0, leg.period, samples=samples)
        directions = frame.decaying if leg.stable else frame.growing
        span = -duration if leg.stable else duration
        phases, states = [], []
        for k in range(samples):
            begin = frame.states[k] + leg.amplitude * directions[k]
            found = first_crossing(
                model,
                begin,
                section,
                span,
                crossing=crossing,
                stay_in=stay_in,
                rtol=1e-10,
                atol=1e-12,
            )
            if found is not None:
                phases.append(float(frame.times[k]))
                states.append(found.state)
        return np.array(phases), np.array(states).reshape(-1, leg.x0.size)

    phases_out, cut_out = sample(out)
    phases_in, cut_in = sample(back)
    if phases_out.size < 3 or phases_in.size < 3:
        return []

    # Closest approaches of the two cuts, with every coordinate on the same footing.
    scale = np.maximum(np.std(np.vstack([cut_out, cut_in]), axis=0), 1e-12)
    apart = np.linalg.norm((cut_out[:, None, :] - cut_in[None, :, :]) / scale, axis=2)
    seeds = []
    rows, columns = apart.shape
    for i in range(rows):
        for j in range(columns):
            near = [
                apart[(i + di) % rows, (j + dj) % columns]
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                if (di, dj) != (0, 0)
            ]
            if apart[i, j] <= min(near):
                seeds.append((float(apart[i, j]), float(phases_out[i]), float(phases_in[j])))
    seeds.sort()

    half = out.x0.size // 2
    weights = np.concatenate([np.full(half, position_weight), np.ones(out.x0.size - half)])
    found: list[Connection] = []
    for _, first, second in seeds[:candidates]:
        refined = _refine(
            out,
            back,
            first,
            second,
            section,
            duration,
            crossing,
            stay_in,
            tol,
            max_iterations,
            weights,
        )
        if refined is None:
            continue
        phase_out, phase_in, leg_out, leg_in = refined
        phase_out %= out.period
        phase_in %= back.period
        repeat = any(
            abs(_wrapped(phase_out - known.departure_phase, out.period)) < 1e-6 * out.period
            and abs(_wrapped(phase_in - known.arrival_phase, back.period)) < 1e-6 * back.period
            for known in found
        )
        if repeat:
            continue
        found.append(
            Connection(
                departure,
                arrival,
                phase_out,
                phase_in,
                leg_out[2],
                leg_in[2],
                leg_out[0].state,
                leg_in[0].state,
                abs(leg_out[0].time),
                abs(leg_in[0].time),
            )
        )
    return sorted(found, key=lambda item: float(np.linalg.norm(weights * item.mismatch)))


def _wrapped(difference: float, period: float) -> float:
    """Return a phase difference brought into the half period either side of zero."""
    return (difference + 0.5 * period) % period - 0.5 * period


def _refine(
    out: _Leg,
    back: _Leg,
    first: float,
    second: float,
    section: Section,
    duration: float,
    crossing: int,
    stay_in: Sequence[Region],
    tol: float,
    max_iterations: int,
    weights: NDArray[np.float64],
) -> tuple[float, float, Any, Any] | None:
    """Gauss-Newton on the two phases, to bring the legs together at the section."""
    phase_out, phase_in = first, second
    best = None
    for _ in range(max_iterations + 1):
        leg_out = out.crossing(phase_out, section, duration, crossing, stay_in)
        leg_in = back.crossing(phase_in, section, duration, crossing, stay_in)
        if leg_out is None or leg_in is None:
            break
        miss = leg_in[0].state - leg_out[0].state
        # Least squares: the steps below minimize the sum of squares, so that is
        # what "best so far" has to mean.
        size = float(np.linalg.norm(weights * miss))
        if best is None or size < best[0]:
            best = (size, phase_out, phase_in, leg_out, leg_in)
        if float(np.abs(miss).max()) < tol:
            break
        jacobian = np.column_stack([-leg_out[1], leg_in[1]]) * weights[:, None]
        step = np.linalg.lstsq(jacobian, -weights * miss, rcond=None)[0]
        # Keep each step small beside the orbits' periods: the cuts bend.
        limit = 0.05 * min(out.period, back.period)
        largest = float(np.abs(step).max())
        if largest > limit:
            step = step * (limit / largest)
        if largest < tol:
            break
        phase_out += float(step[0])
        phase_in += float(step[1])
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]
