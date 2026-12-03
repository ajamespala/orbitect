r"""A feedback law for low-thrust transfers between orbits (Q-law), for starting guesses.

A many-revolution low-thrust transfer needs a starting guess that already gets
there. The Q-law makes one without solving anything: at every instant it points
the thrust where a single number, :math:`Q`, falls fastest. :math:`Q` measures
how far the orbit still is from its target, each element's error weighed by the
best rate at which thrust could ever change that element:

.. math::

    Q = \sum_{j \in \{a, e, i\}} W_j \left(
        \frac{\alpha_j - \alpha_j^{T}}{\dot\alpha_j^{\max}} \right)^2 ,

so :math:`\sqrt{Q}` is roughly the time still to go. With the elements' rates
linear in the thrust, :math:`\dot\alpha = B(\alpha, L)\, u`, the rate of
:math:`Q` is :math:`\nabla Q^T B\, u`, and the thrust that lowers :math:`Q`
fastest is at full size along :math:`-B^T \nabla Q`. The best rates over one
revolution, for a thrust acceleration :math:`F`, are

.. math::

    \dot a^{\max} = 2 F \sqrt{\frac{a^3 (1 + e)}{\mu (1 - e)}}, \qquad
    \dot e^{\max} = \frac{2 p F}{h}, \qquad
    \dot i^{\max} = \frac{p F}{h (1 - e)},

with :math:`h = \sqrt{\mu p}`. (The last is a simple bound that does not depend
on where the periapsis lies.)

What it is good for: a flyable trajectory, in seconds, from any orbit to any
target semi-major axis, eccentricity and inclination, to seed the optimizer.
What it is not: optimal. This form thrusts at full size until the last
stretch, so it is close to the fastest transfer and spends more than a
transfer that coasts where thrust pays little. It also ends within a tolerance
of the target, not on it; the optimizer closes the gap.

Pitfalls. Near the target a full-size thrust would flip ever faster, so the
thrust fades over the last half revolution and the flight stops at a tolerance.
The weights :math:`W_j` set which element is corrected first and change the
answer; equal weights are a reasonable start. The elements steered are size,
shape and tilt only: the node, the periapsis direction and the place on the
orbit are left free.

Reference: Petropoulos, "Low-thrust orbit transfers using candidate Lyapunov
functions with a mechanism for coasting", AIAA 2004-5089 (2004).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import casadi as ca
import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core.progress import ProgressCallback, Watch
from orbitect.models.equinoctial import EquinoctialThrust, equinoctial_to_elements
from orbitect.optimize.collocation import Guess
from orbitect.propagate.propagator import PropagationError, propagate

__all__ = ["QLawFlight", "qlaw"]

# Keeps the eccentricity and the tilt differentiable on a circular or untilted orbit.
_SMOOTH = 1e-12


@dataclass(frozen=True)
class _ClosedLoop:
    """The model under the feedback law, as an unpowered model for the propagator."""

    rate: ca.Function
    state_dim: int

    def rhs(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array(self.rate(x)).ravel()

    def jacobian(self, t: float, x: NDArray[np.float64]) -> NDArray[np.float64]:
        raise NotImplementedError("the feedback law is flown without a transition matrix")


@dataclass(frozen=True)
class QLawFlight:
    """A transfer flown under the Q-law.

    Attributes
    ----------
    model : EquinoctialThrust
        The model it was flown in, with time as the independent variable.
    t : numpy.ndarray
        Times, shape (k,).
    x : numpy.ndarray
        States at those times, shape (k, n); see
        :class:`orbitect.models.equinoctial.EquinoctialThrust`.
    u : numpy.ndarray
        Thrust at those times, shape (k, 3): radial, transverse, normal.
    converged : bool
        True if the orbit came within the tolerance of its target.
    miss : float
        Largest remaining error of a targeted element, as a fraction of its
        scale (the target semi-major axis, one for eccentricity, one radian).
    """

    model: EquinoctialThrust
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    u: NDArray[np.float64]
    converged: bool
    miss: float

    @property
    def delta_v(self) -> float:
        """Delta-v spent, in the model's velocity unit."""
        index = self.model.delta_v_index
        return float(self.x[-1, index] - self.x[0, index])

    @property
    def duration(self) -> float:
        """Flight time, in the model's time unit."""
        return float(self.t[-1] - self.t[0])

    @property
    def revolutions(self) -> float:
        """Revolutions flown: the true longitude gained over two pi."""
        return float(self.x[-1, 5] - self.x[0, 5]) / (2.0 * math.pi)

    def angle(self) -> NDArray[np.float64]:
        """Return the angle that clocks the flight in the angle domain, at each time.

        It starts at the true longitude and advances as the longitude would
        without thrust; see the model.
        """
        p, f, g, longitude = (self.x[:, i] for i in (0, 1, 2, 5))
        w = 1.0 + f * np.cos(longitude) + g * np.sin(longitude)
        turn = np.sqrt(self.model.mu * p) * (w / p) ** 2
        steps = 0.5 * np.diff(self.t) * (turn[:-1] + turn[1:])
        return np.asarray(self.x[0, 5] + np.concatenate([[0.0], np.cumsum(steps)]))

    def guess(self, independent: str = "angle") -> Guess:
        """Return the flight as a starting guess for the optimizer.

        Parameters
        ----------
        independent : {"angle", "time"}
            The independent variable of the model the guess is for. The states
            are the same in both.
        """
        if independent == "time":
            return Guess(self.t, self.x, self.u)
        if independent != "angle":
            raise ValueError(f"independent must be 'angle' or 'time', got {independent!r}")
        return Guess(self.angle(), self.x, self.u)

    def summary(self, velocity_ms: float = 1.0, time_days: float = 1.0) -> dict[str, Any]:
        """Return the flight's headline numbers in m/s and days.

        Parameters
        ----------
        velocity_ms, time_days : float
            What one unit of the model's velocity is in m/s, and of its time in days.

        Returns
        -------
        dict
            ``converged``, ``miss``, ``delta_v_ms``, ``flight_days``,
            ``revolutions`` and the final ``semi_major_axis`` (model units),
            ``eccentricity`` and ``inclination_deg``; with a mass
            ``propellant_fraction``.
        """
        final = equinoctial_to_elements(self.x[-1])
        summary: dict[str, Any] = {
            "converged": bool(self.converged),
            "miss": float(self.miss),
            "delta_v_ms": self.delta_v * velocity_ms,
            "flight_days": self.duration * time_days,
            "revolutions": self.revolutions,
            "semi_major_axis": final.a,
            "eccentricity": final.e,
            "inclination_deg": math.degrees(final.i),
        }
        mass = self.model.mass_index
        if mass is not None:
            summary["propellant_fraction"] = float(1.0 - self.x[-1, mass] / self.x[0, mass])
        return summary


def _elements(x: Any) -> tuple[Any, Any, Any]:
    """Semi-major axis, eccentricity and inclination from a symbolic state."""
    p, f, g, h, k = (x[i] for i in range(5))
    e = ca.sqrt(f * f + g * g + _SMOOTH)
    return p / (1.0 - f * f - g * g), e, 2.0 * ca.atan(ca.sqrt(h * h + k * k + _SMOOTH))


def qlaw(
    model: EquinoctialThrust,
    x0: ArrayLike,
    *,
    thrust: float,
    semi_major_axis: float | None = None,
    eccentricity: float | None = None,
    inclination: float | None = None,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    tolerance: float = 1e-3,
    fade: float = 0.5,
    max_time: float | None = None,
    samples_per_revolution: int = 24,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> QLawFlight:
    """Fly a transfer under the Q-law, from a state toward target elements.

    Parameters
    ----------
    model : EquinoctialThrust
        The dynamics, with time as the independent variable.
    x0 : array_like
        Starting state of that model.
    thrust : float
        Thrust acceleration, or with a mass the thrust per unit of initial
        mass; applied at full size until it fades near the target.
    semi_major_axis, eccentricity, inclination : float, optional
        The targets, in model units and rad. An element left out is not steered.
    weights : tuple of float
        How much the errors in semi-major axis, eccentricity and inclination
        count.
    tolerance : float
        The flight ends when every targeted element is within this fraction of
        its scale: the target semi-major axis, one for eccentricity, one radian.
    fade : float
        The thrust fades from full once the time still to go, as the law
        estimates it, falls below this many orbital periods.
    max_time : float, optional
        Longest flight, in model time. By default three times what a spiral at
        this thrust would take to change the circular speed by as much.
    samples_per_revolution : int
        States stored per starting revolution's worth of time; later, wider
        revolutions get more.
    max_seconds : float, optional
        Wall-clock limit. The flight so far is returned, not converged.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each
        stretch of flight.

    Returns
    -------
    QLawFlight
        Check ``converged``.
    """
    if model.independent != "time":
        raise ValueError("the Q-law is flown with time as the independent variable")
    targets = (semi_major_axis, eccentricity, inclination)
    if all(target is None for target in targets):
        raise ValueError("give at least one target element")
    if not (math.isfinite(thrust) and thrust > 0.0):
        raise ValueError(f"thrust must be finite and positive, got {thrust!r}")
    start = np.asarray(x0, dtype=np.float64)
    n, mu = model.state_dim, model.mu
    first = equinoctial_to_elements(start)
    scales = (abs(semi_major_axis) if semi_major_axis is not None else abs(first.a), 1.0, 1.0)

    # --- The law, built once from the model's own equations ----------------------
    x = ca.SX.sym("x", n)
    u = ca.SX.sym("u", 3)
    paid = ca.SX.sym("paid")
    rate = ca.vertcat(*model.equations(0.0, [x[i] for i in range(n)], [u[0], u[1], u[2]], paid))
    a, e, tilt = _elements(x)
    p = x[0]
    spin = ca.sqrt(mu * p)
    best = (
        2.0 * thrust * ca.sqrt(a**3 * (1.0 + e) / (mu * (1.0 - e))),
        2.0 * thrust * p / spin,
        thrust * p / (spin * (1.0 - e)),
    )
    q = ca.SX(0.0)
    miss = []
    for value, target, fastest, weight, scale in zip(
        (a, e, tilt), targets, best, weights, scales, strict=True
    ):
        if target is None:
            continue
        q += weight * ((value - target) / fastest) ** 2
        miss.append((value - target) / scale)
    # The elements' rates are linear in the thrust: pull the gradient of Q back
    # through them, and thrust at full size against the result.
    pull = ca.jtimes(rate[:5], u, ca.SX.eye(3), False).T @ ca.gradient(q, x)[:5]
    size = ca.sqrt(ca.sumsqr(pull) + 1e-300)
    # Full thrust far from the target, fading over the last stretch: the square
    # root of Q is about the time still to go, compared here with the orbit's
    # period. Without the fade the thrust flips ever faster as Q nears zero.
    turn_time = 2.0 * math.pi * ca.sqrt(ca.fabs(a) ** 3 / mu)
    throttle = ca.tanh(ca.sqrt(q + 1e-300) / (fade * turn_time))
    command = -thrust * throttle * pull / size
    law = ca.Function("law", [x], [command])
    spent = thrust * throttle
    closed = ca.Function("closed", [x], [ca.substitute([rate], [u, paid], [command, spent])[0]])
    far = ca.Function("far", [x], [ca.mmax(ca.fabs(ca.vertcat(*miss)))])

    def remaining(t: float, state: NDArray[np.float64]) -> float:
        return float(far(state)) - tolerance

    remaining.terminal = True  # type: ignore[attr-defined]
    period = 2.0 * math.pi * math.sqrt(abs(first.a) ** 3 / mu)
    if max_time is None:
        goal = semi_major_axis if semi_major_axis is not None else first.a
        change = abs(math.sqrt(mu / abs(first.a)) - math.sqrt(mu / abs(goal)))
        max_time = 3.0 * max(change, math.sqrt(mu / abs(first.a))) / thrust

    # --- Flight, one revolution's worth of time at a stretch ---------------------
    watch = Watch(max_seconds, progress)
    flow = _ClosedLoop(closed, n)
    times, states = [np.array([0.0])], [start[None, :]]
    now, state, converged = 0.0, start, float(far(start)) <= tolerance
    while not converged and now < max_time and not watch.expired:
        until = min(now + period, max_time)
        grid = np.linspace(now, until, samples_per_revolution + 1)
        try:
            leg = propagate(flow, state, (now, until), t_eval=grid, events=[remaining])
        except PropagationError:
            break
        keep = leg.t > now
        times.append(leg.t[keep])
        states.append(leg.x[keep])
        converged = leg.t[-1] < until - 1e-12 * max(until, 1.0)
        now, state = float(leg.t[-1]), leg.x[-1]
        watch.tell(len(times) - 1, None, f"{float(far(state)):.3g} from the target")
    t_all, x_all = np.concatenate(times), np.concatenate(states)
    controls = np.array([np.array(law(row)).ravel() for row in x_all])
    return QLawFlight(model, t_all, x_all, controls, bool(converged), float(far(state)))
