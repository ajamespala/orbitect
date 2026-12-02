r"""What happens after the engine is off: a long coast, and whether it comes back.

A departure or a disposal is judged at the moment it ends. This check flies the
final state on without thrust, for years if asked, in any model, and says in
plain words whether the vehicle returns.

In the CR3BP the answer can be known in advance. A coast keeps its Jacobi
constant, and above the value at L2 the zero-velocity surface closes the gap at
L2, so a vehicle outside can never come back in: the corridor is sealed. With
the Sun in the model the Jacobi constant is no longer kept. The Sun's tide does
work on the vehicle,

.. math::

    \frac{dC}{dt} = -2\, v \cdot s(t, r),

and far from the Earth and the Moon, where the tide is largest, it changes
:math:`C` by far more than any margin a seal was built with. Whether the
vehicle comes back is then a question only a flight can answer, which is what
this module does.

**What "returns" means.** The vehicle comes back within ``return_radius`` of
the frame's origin. The default is the distance of L2 from the barycenter:
inside it, the vehicle is back among the Earth, the Moon and their orbits.

**Pitfall.** These coasts are chaotic. A return ten years out depends on the
final state to many digits, so the verdict for one trajectory is not the
verdict for its neighbors. Ask the question for several Sun angles and several
nearby states before relying on the answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, UnitScales
from orbitect.models.base import Model
from orbitect.propagate.propagator import PropagationError, propagate

__all__ = ["CoastReport", "coast_from", "coast_on"]


@dataclass(frozen=True)
class CoastReport:
    """Result of coasting on from a state, in the model's frame and units.

    Attributes
    ----------
    t : numpy.ndarray
        Times of the stored states, shape (k,), nondimensional.
    x : numpy.ndarray
        The coast, shape (k, n), nondimensional, in the model's frame (the
        rotating frame for the three- and four-body models).
    returned : bool
        Whether the vehicle came back within ``return_radius`` of the origin.
    return_radius : float
        The distance that counts as a return, nondimensional.
    closest : float
        Smallest distance from the origin after the start, nondimensional. When
        the vehicle returned, this is the return radius: the coast stops there.
    closest_time : float
        Time of that closest pass, nondimensional.
    jacobi : numpy.ndarray or None
        The Jacobi constant at the stored states, for a model that defines one.
    complete : bool
        False if a time limit or a failed integration cut the coast short.
    scales : UnitScales
        Units for the values in km and days.
    """

    t: NDArray[np.float64]
    x: NDArray[np.float64]
    returned: bool
    return_radius: float
    closest: float
    closest_time: float
    jacobi: NDArray[np.float64] | None
    complete: bool
    scales: UnitScales

    @property
    def passed(self) -> bool:
        """True if the whole coast was flown and the vehicle did not return."""
        return self.complete and not self.returned

    @property
    def duration_days(self) -> float:
        """Length of the coast flown, in days."""
        return float(units.time_to_days(self.t[-1] - self.t[0], self.scales))

    @property
    def closest_km(self) -> float:
        """Smallest distance from the origin, in km."""
        return float(units.length_to_km(self.closest, self.scales))

    @property
    def return_days(self) -> float | None:
        """Days into the coast at which the vehicle returned; None if it did not."""
        if not self.returned:
            return None
        return self.duration_days

    @property
    def verdict(self) -> str:
        """The answer in a sentence."""
        years = self.duration_days / 365.25
        if self.returned:
            return f"Returns after {self.duration_days:.0f} days"
        if not self.complete:
            return f"Not settled: only {years:.1f} years were flown"
        return f"Stays away for {years:.1f} years; never closer than {self.closest_km:,.0f} km"

    def summary(self) -> dict[str, Any]:
        """Return the report as plain data; keys that hold a quantity end in its unit.

        Returns
        -------
        dict
            ``passed``, ``verdict``, ``returned``, ``complete``,
            ``duration_days``, ``return_radius_km``, ``closest_km``,
            ``closest_days`` (into the coast), ``return_days`` (None if it did
            not return), ``farthest_km``, and for a model with a Jacobi
            constant ``jacobi_start``, ``jacobi_min`` and ``jacobi_max``
            (nondimensional).
        """
        distance = np.linalg.norm(self.x[:, :3], axis=1)
        out: dict[str, Any] = {
            "passed": self.passed,
            "verdict": self.verdict,
            "returned": self.returned,
            "complete": self.complete,
            "duration_days": self.duration_days,
            "return_radius_km": float(units.length_to_km(self.return_radius, self.scales)),
            "closest_km": self.closest_km,
            "closest_days": float(units.time_to_days(self.closest_time - self.t[0], self.scales)),
            "return_days": self.return_days,
            "farthest_km": float(units.length_to_km(distance.max(), self.scales)),
        }
        if self.jacobi is not None:
            out["jacobi_start"] = float(self.jacobi[0])
            out["jacobi_min"] = float(self.jacobi.min())
            out["jacobi_max"] = float(self.jacobi.max())
        return out

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per stored state.

        Returns
        -------
        list of dict
            ``t_days`` into the coast, ``position_km`` (three values, the
            model's frame), ``distance_km`` from the origin, and ``jacobi`` for
            a model that defines one.
        """
        days = np.asarray(units.time_to_days(self.t - self.t[0], self.scales))
        position = np.asarray(units.length_to_km(self.x[:, :3], self.scales))
        rows = []
        for k in range(self.t.size):
            row: dict[str, Any] = {
                "t_days": float(days[k]),
                "position_km": [float(v) for v in position[k]],
                "distance_km": float(np.linalg.norm(position[k])),
            }
            if self.jacobi is not None:
                row["jacobi"] = float(self.jacobi[k])
            rows.append(row)
        return rows

    def __str__(self) -> str:
        return ("PASS: " if self.passed else "FAIL: ") + self.verdict


def coast_from(
    model: Model,
    t0: float,
    x0: ArrayLike,
    duration: float,
    *,
    return_radius: float | None = None,
    scales: UnitScales = EARTH_MOON,
    legs: int = 20,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> CoastReport:
    """Coast from a state and report whether the vehicle comes back.

    Parameters
    ----------
    model : Model
        The unpowered dynamics to fly. Its first three state components are the
        position, measured from the point the return is judged by.
    t0 : float
        Time of the starting state, nondimensional. It matters for a model that
        depends on time, such as one with the Sun.
    x0 : array_like
        Starting state, nondimensional, in the model's frame.
    duration : float
        Length of the coast, nondimensional time.
    return_radius : float, optional
        Distance from the origin that counts as a return, nondimensional.
        Defaults to the distance of L2 for a model with Lagrange points, and is
        required otherwise.
    scales : UnitScales
        Units for the report's values in km and days.
    legs : int
        The coast is flown in this many equal pieces, with progress reported
        and the time limit checked between them.
    rtol, atol : float
        Integrator tolerances.
    max_seconds : float, optional
        Wall-clock limit in seconds. The coast stops within one leg of it and
        the report has ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after
        each leg.

    Returns
    -------
    CoastReport

    Raises
    ------
    ValueError
        If the start is already inside the return radius, or no radius is given
        for a model without Lagrange points.
    """
    if not duration > 0.0:
        raise ValueError(f"duration must be positive, got {duration!r}")
    if legs < 1:
        raise ValueError("legs must be at least 1")
    if return_radius is None:
        points = getattr(model, "lagrange_points", None)
        if points is None:
            raise ValueError("return_radius is required for a model without Lagrange points")
        return_radius = float(np.linalg.norm(points()[1]))
    if not return_radius > 0.0:
        raise ValueError(f"return_radius must be positive, got {return_radius!r}")
    state = np.array(x0, dtype=np.float64)
    if np.linalg.norm(state[:3]) <= return_radius:
        raise ValueError("the coast starts inside the return radius")
    radius = return_radius

    def back(t: float, x: NDArray[np.float64]) -> float:
        return float(np.linalg.norm(x[:3])) - radius

    back.terminal = True  # type: ignore[attr-defined]
    back.direction = -1  # type: ignore[attr-defined]

    def turning(t: float, x: NDArray[np.float64]) -> float:
        # Radial speed times distance: rising through zero at a closest pass.
        return float(x[:3] @ x[3:6])

    turning.direction = 1  # type: ignore[attr-defined]

    watch = Watch(max_seconds, progress)
    edges = t0 + duration * np.linspace(0.0, 1.0, legs + 1)
    times = [np.array([t0])]
    states = [state[None, :]]
    closest, closest_time = math.inf, t0
    returned, complete = False, True
    for index in range(legs):
        if watch.expired:
            complete = False
            break
        try:
            leg = propagate(
                model,
                state,
                (float(edges[index]), float(edges[index + 1])),
                events=[back, turning],
                rtol=rtol,
                atol=atol,
            )
        except PropagationError:
            complete = False
            break
        times.append(leg.t[1:])
        states.append(leg.x[1:])
        state = leg.x[-1]
        for when, where in zip(leg.t_events[1], leg.x_events[1], strict=True):
            near = float(np.linalg.norm(where[:3]))
            if near < closest:
                closest, closest_time = near, float(when)
        if leg.terminated:
            returned = True
            closest, closest_time = radius, float(leg.t[-1])
            watch.tell(index + 1, legs, "returned")
            break
        watch.tell(index + 1, legs, f"leg {index + 1} of {legs}: still away")
    t = np.concatenate(times)
    x = np.concatenate(states)
    if not returned:
        ends = np.linalg.norm(x[[0, -1], :3], axis=1)
        for near, when in zip(ends, (t[0], t[-1]), strict=True):
            if near < closest:
                closest, closest_time = float(near), float(when)
    constant = getattr(model, "jacobi_constant", None)
    jacobi = None if constant is None else np.asarray(constant(x[:, :6]), dtype=np.float64)
    return CoastReport(
        t=t,
        x=x,
        returned=returned,
        return_radius=radius,
        closest=closest,
        closest_time=closest_time,
        jacobi=jacobi,
        complete=complete,
        scales=scales,
    )


def coast_on(
    solution: Any,
    days: float = 3652.5,
    *,
    model: Model | None = None,
    return_radius_km: float | None = None,
    **settings: Any,
) -> CoastReport:
    """Coast on from the end of a solution and report whether the vehicle comes back.

    Parameters
    ----------
    solution : Solution
        Any solve's result. The coast starts from its last state at its last
        time, position and velocity only: a mass plays no part without thrust.
    days : float
        Length of the coast, in days. The default is ten years.
    model : Model, optional
        The unpowered model to coast in. Defaults to the one the solution was
        flown in. Passing another asks how the same ending fares in a different
        model, for example a CR3BP answer in the model with the Sun; the time
        of the last state then sets where the Sun is.
    return_radius_km : float, optional
        Distance from the origin that counts as a return, in km. Defaults to
        the distance of L2 from the barycenter.
    **settings
        Passed to :func:`coast_from`: ``legs``, ``rtol``, ``atol``,
        ``max_seconds`` and ``progress``.

    Returns
    -------
    CoastReport
    """
    problem = solution.problem
    scales = problem.scales
    ballistic = model if model is not None else problem.model.model
    radius = (
        None if return_radius_km is None else float(units.length_to_nd(return_radius_km, scales))
    )
    return coast_from(
        ballistic,
        float(solution.t[-1]),
        np.asarray(solution.x[-1], dtype=np.float64)[: ballistic.state_dim],
        float(units.days_to_nd(days, scales)),
        return_radius=radius,
        scales=scales,
        **settings,
    )
