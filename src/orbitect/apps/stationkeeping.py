r"""Station-keeping on an unstable orbit: x-axis crossing control, flown as a Monte Carlo.

**The idea.** A halo or near-rectilinear halo orbit is symmetric about the
x-z plane of the rotating frame: it crosses that plane at right angles, with
no velocity along x, at apolune and at perilune. An orbit that drifts off the
reference shows it first as a growing :math:`v_x` at those crossings. So a
maneuver at one apolune is chosen to make :math:`v_x = 0` at a crossing some
revolutions downstream, and nothing else. It does not chase the reference's
position; it keeps the orbit's shape, and the dynamics do the rest.

One condition and three unknowns: the smallest burn that meets it is

.. math::

    g(\Delta v) = v_x(t_c) = 0, \qquad
    \Delta v_{k+1} = \Delta v_k - \frac{g}{|\nabla g|^2}\, \nabla g,

where the crossing time :math:`t_c` moves with the burn. With :math:`\Phi`
the state transition matrix to the crossing and :math:`f` the dynamics
there, the derivative of :math:`v_x` at the moving crossing (where
:math:`y = 0`) is

.. math::

    \nabla g = \Phi_{v_x, v} - \frac{\dot v_x}{\dot y}\, \Phi_{y, v} .

**The Monte Carlo.** The vehicle's state is never known exactly: each burn is
computed from the true state plus a navigation error, and carried out with an
execution error proportional to its size. Each trial flies a number of
revolutions in the truth model, which can be the CR3BP or the bicircular
model with the Sun. The statistics of the delta-v per revolution and per
year, over many trials, are the station-keeping budget.

**With the Sun.** The orbit to keep must be an orbit of the model flown in.
With the Sun the CR3BP's orbit is not one: flown in the bicircular model it
drifts thousands of kilometres in a revolution, and burns aimed at it would
fight the Sun and not the instability. So the orbit is first carried into the
model (:func:`carry_reference`): laid down as a chain of nodes and made
continuous there, as near the original as continuity allows
(:mod:`orbitect.orbits.transition`). The carried orbit no longer crosses the
x-z plane at right angles: the Sun gives it a :math:`v_x` of a few metres per
second at each crossing, different every revolution. The control is the same
with one change. Each burn aims at the carried orbit's own :math:`v_x` at the
crossing downstream,

.. math::

    g(\Delta v) = v_x(t_c) - v_x^{ref}(\text{that crossing}) = 0 ,

and the vehicle counts as lost when it is far from the carried orbit's state
at the same crossing, not from one fixed point.

**Pitfalls.** The target must be far enough downstream for the instability to
show (several revolutions), and not so far that the linear step stops
converging. A navigation error sets a floor on every burn: the budget is
mostly the cost of not knowing where the vehicle is. Without control the
orbit is left within a few revolutions, which the uncontrolled baseline
shows. Results scatter; quote percentiles, not one trial.

Reference: Guzzetti, Zimovan, Howell and Davis, "Stationkeeping analysis for
spacecraft in lunar near rectilinear halo orbits", AAS 17-395 (2017), for
x-axis crossing control on these orbits.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.progress import ProgressCallback, Watch
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.transition import RefinedTrajectory, refine_in_stages, stack_revolutions
from orbitect.propagate import propagate

__all__ = [
    "CarriedReference",
    "StationKeeping",
    "Trial",
    "carry_reference",
    "crossing_sensitivity",
    "station_keeping",
    "target_burn",
]

RTOL, ATOL = 1e-11, 1e-12


def _crossings(
    model: Any, t0: float, x0: NDArray[np.float64], count: int, span: float, gap: float
) -> tuple[float, NDArray[np.float64]] | None:
    """Fly until the ``count``-th x-z plane crossing; return its time and state, or None."""

    def plane(t: float, x: NDArray[np.float64]) -> float:
        return float(x[1])

    flight = propagate(model, x0, (t0, t0 + span), events=[plane], rtol=RTOL, atol=ATOL)
    times, states = flight.t_events[0], flight.x_events[0]
    # A state a little off the plane crosses it at once; only crossings a
    # quarter of the way round or later count, so the k-th is k half turns on.
    keep = times > t0 + gap
    times, states = times[keep], states[keep]
    if len(times) < count:
        return None
    return float(times[count - 1]), np.asarray(states[count - 1])


def crossing_sensitivity(
    model: Any,
    t0: float,
    x0: NDArray[np.float64],
    count: int,
    span: float,
    gap: float = 1e-9,
) -> tuple[float, NDArray[np.float64]] | None:
    """Return v_x at a downstream x-z plane crossing and its gradient in the starting velocity.

    Parameters
    ----------
    model : Model
        The unpowered dynamics, with a state transition matrix.
    t0 : float
        Starting time, nondimensional.
    x0 : numpy.ndarray
        Starting state, shape (6,), nondimensional, rotating frame.
    count : int
        Which crossing of the plane y = 0 to aim at, counting from the start.
    span : float
        Longest time to fly looking for it, nondimensional.
    gap : float
        Crossings sooner than this after the start do not count, nondimensional.

    Returns
    -------
    tuple or None
        ``(v_x, gradient)``, the gradient of shape (3,) with respect to the
        velocity at the start, the crossing's time allowed to move; None if the
        crossing is not reached.
    """
    found = _crossings(model, t0, x0, count, span, gap)
    if found is None:
        return None
    tc, xc = found
    flight = propagate(model, x0, (t0, tc), stm=True, rtol=RTOL, atol=ATOL)
    assert flight.stm is not None
    phi = flight.stm[-1]
    rate = model.rhs(tc, xc)
    gradient = phi[3, 3:6] - (rate[3] / rate[1]) * phi[1, 3:6]
    return float(xc[3]), np.asarray(gradient)


def target_burn(
    model: Any,
    t0: float,
    x0: NDArray[np.float64],
    count: int,
    span: float,
    *,
    gap: float = 1e-9,
    tolerance: float = 1e-10,
    iterations: int = 8,
    target: float = 0.0,
) -> NDArray[np.float64] | None:
    """Return the smallest burn that gives v_x its target value at a downstream crossing.

    Parameters
    ----------
    model, t0, x0, count, span, gap
        As for :func:`crossing_sensitivity`.
    tolerance : float
        Largest miss in v_x at the crossing accepted, nondimensional.
    target : float
        The v_x to have at the crossing, nondimensional: zero for an orbit
        symmetric about the plane, the reference's own value otherwise.
    iterations : int
        Most Newton steps.

    Returns
    -------
    numpy.ndarray or None
        The burn, shape (3,), nondimensional velocity; None if it did not converge.
    """
    burn = np.zeros(3)
    for _ in range(iterations):
        state = np.array(x0, dtype=float)
        state[3:6] += burn
        found = crossing_sensitivity(model, t0, state, count, span, gap)
        if found is None:
            return None
        value, gradient = found
        miss = value - target
        if abs(miss) < tolerance:
            return burn
        burn = burn - miss * gradient / float(gradient @ gradient)
    return None


@dataclass(frozen=True)
class CarriedReference:
    """A periodic orbit carried into another model, and where it crosses the x-z plane.

    Attributes
    ----------
    trajectory : RefinedTrajectory
        The chain of nodes made continuous in the model.
    times : numpy.ndarray
        Time of each crossing of the plane y = 0, shape (k,), nondimensional,
        starting with one far from the smaller body.
    states : numpy.ndarray
        The state at each crossing, shape (k, 6): far and near passes in turn.
    """

    trajectory: RefinedTrajectory = field(repr=False)
    times: NDArray[np.float64]
    states: NDArray[np.float64]

    @property
    def converged(self) -> bool:
        """True if the carried orbit is continuous in the model."""
        return bool(self.trajectory.converged)

    @property
    def revolutions(self) -> int:
        """Whole revolutions between the first and the last far crossing."""
        return max(len(self.times) - 1, 0) // 2

    def summary(self, system: System = EARTH_MOON) -> dict[str, Any]:
        """Headline numbers of the carried orbit.

        Returns
        -------
        dict
            ``converged``, ``revolutions``, ``moved_km`` (farthest any node
            moved from the original orbit), ``largest_vx_ms`` (largest speed
            along x at a far crossing, zero for a symmetric orbit) and
            ``far_crossing_spread_km`` (how far the far crossings scatter).
        """
        far = self.states[::2]
        to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))
        to_km = float(units.length_to_km(1.0, system))
        return {
            "converged": self.converged,
            "revolutions": self.revolutions,
            "moved_km": float(self.trajectory.moved) * to_km,
            "largest_vx_ms": float(np.abs(far[:, 3]).max(initial=0.0)) * to_ms,
            "far_crossing_spread_km": (
                float(np.linalg.norm(np.ptp(far[:, :3], axis=0))) * to_km if len(far) else 0.0
            ),
        }


def carry_reference(
    orbit: str,
    model: Any,
    revolutions: int,
    *,
    stages: Sequence[Any] | None = None,
    system: System = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> CarriedReference:
    """Carry a shipped periodic orbit into another model of the same rotating frame.

    Parameters
    ----------
    orbit : str
        A shipped orbit's name, starting on the x-z plane at its far point.
    model : Model
        The model to carry it into, such as the bicircular model with the Sun.
    revolutions : int
        Revolutions wanted between the first and the last far crossing.
    stages : sequence of Model, optional
        Models to pass through on the way, in order. By default, for a model
        with a ``sun_mass``, one stage at half of it.
    system : System
        The three-body system and its units.
    max_seconds : float, optional
        Wall-clock limit on the continuation.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` as each stage grows.

    Returns
    -------
    CarriedReference
        Check ``converged``.

    Raises
    ------
    ValueError
        If the carried orbit's crossings of the plane do not alternate between
        far and near passes, so it is no longer an orbit of the same kind.
    """
    from orbitect.orbits.catalog import load_orbit

    if revolutions < 1:
        raise ValueError("revolutions must be at least 1")
    reference = load_orbit(orbit)
    period = float(reference.period)
    if stages is None:
        heavy = getattr(model, "sun_mass", 0.0)
        stages = (dataclasses.replace(model, sun_mass=0.5 * heavy),) if heavy > 0.0 else ()
    watch = Watch(max_seconds, progress)
    # Two more than asked: the first far crossing can fall just before the
    # chain starts, and the last arc ends on one.
    times, chain = stack_revolutions(
        CR3BP(system.mu), reference.x0, period, revolutions=revolutions + 2
    )
    carried: RefinedTrajectory | None = None
    for step in (*stages, model):
        carried = refine_in_stages(
            step, times, chain, max_seconds=watch.remaining, progress=progress, scales=system
        )
        if not carried.converged:
            break
        chain = carried.x
    assert carried is not None
    if not carried.converged:
        # Not an orbit of the model: there are no crossings to speak of.
        return CarriedReference(carried, np.zeros(0), np.zeros((0, 6)))

    def plane(t: float, x: NDArray[np.float64]) -> float:
        return float(x[1])

    found_t: list[float] = []
    found_x: list[NDArray[np.float64]] = []
    for k in range(len(carried.t) - 1):
        arc = propagate(
            carried.model,
            carried.x[k],
            (float(carried.t[k]), float(carried.t[k + 1])),
            events=[plane],
            rtol=RTOL,
            atol=ATOL,
        )
        for when, state in zip(arc.t_events[0], arc.x_events[0], strict=True):
            if not found_t or when - found_t[-1] > 1e-3 * period:
                found_t.append(float(when))
                found_x.append(np.asarray(state))
    states = np.array(found_x).reshape(-1, 6)
    body = np.array([1.0 - system.mu, 0.0, 0.0])
    distance = np.linalg.norm(states[:, :3] - body, axis=1)
    far = distance > 0.5 * (distance.max(initial=0.0) + distance.min(initial=0.0))
    first = int(np.argmax(far)) if far.any() else 0
    far, states, when = far[first:], states[first:], np.array(found_t)[first:]
    if len(when) < 3 or not (np.all(far[::2]) and not np.any(far[1::2])):
        raise ValueError(
            "the carried orbit does not cross the x-z plane at far and near passes in turn"
        )
    keep = 2 * min(revolutions, (len(when) - 1) // 2) + 1
    return CarriedReference(carried, when[:keep], states[:keep])


@dataclass(frozen=True)
class Trial:
    """One Monte Carlo trial.

    Attributes
    ----------
    burns : numpy.ndarray
        Each revolution's burn as carried out, shape (k, 3), nondimensional.
    revolutions : int
        Revolutions flown before the trial ended.
    held : bool
        True if every targeting step converged and the vehicle was held for all
        revolutions asked.
    """

    burns: NDArray[np.float64]
    revolutions: int
    held: bool


@dataclass(frozen=True)
class StationKeeping:
    """A station-keeping Monte Carlo and its uncontrolled baseline.

    Attributes
    ----------
    trials : list of Trial
        The controlled trials.
    uncontrolled_revolutions : list of int
        For each trial's first navigation error, revolutions until the
        uncontrolled orbit has drifted away (no burns at all).
    period_days : float
        The reference orbit's period.
    revolutions : int
        Revolutions asked of each trial.
    mass_kg, exhaust_velocity_ms : float or None
        The vehicle, for propellant; None reports delta-v alone.
    complete : bool
        False if a time limit cut the work short.
    """

    trials: list[Trial] = field(repr=False)
    uncontrolled_revolutions: list[int]
    period_days: float
    revolutions: int
    to_ms: float
    mass_kg: float | None = None
    exhaust_velocity_ms: float | None = None
    complete: bool = True
    reference: CarriedReference | None = field(default=None, repr=False)

    def _per_trial_ms(self) -> NDArray[np.float64]:
        return np.array(
            [self.to_ms * float(np.linalg.norm(t.burns, axis=1).sum()) for t in self.trials]
        )

    def rows(self) -> list[dict[str, Any]]:
        """One plain dictionary per trial.

        Returns
        -------
        list of dict
            ``trial``, ``held``, ``revolutions``, ``delta_v_ms`` (all burns),
            ``delta_v_per_revolution_ms``, ``delta_v_per_year_ms``,
            ``largest_burn_ms``, ``burns`` (how many were not zero) and, with a
            vehicle, ``propellant_kg``.
        """
        rows = []
        per_year = 365.25 / self.period_days
        for k, trial in enumerate(self.trials):
            sizes = self.to_ms * np.linalg.norm(trial.burns, axis=1)
            total = float(sizes.sum())
            revs = max(trial.revolutions, 1)
            row: dict[str, Any] = {
                "trial": k,
                "held": trial.held,
                "revolutions": trial.revolutions,
                "delta_v_ms": total,
                "delta_v_per_revolution_ms": total / revs,
                "delta_v_per_year_ms": total / revs * per_year,
                "largest_burn_ms": float(sizes.max()) if len(sizes) else 0.0,
                "burns": int(np.count_nonzero(sizes)),
            }
            if self.mass_kg is not None and self.exhaust_velocity_ms is not None:
                row["propellant_kg"] = self.mass_kg * (
                    1.0 - math.exp(-total / self.exhaust_velocity_ms)
                )
            rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
        """Statistics over the trials.

        Returns
        -------
        dict
            ``trials``, ``held`` (how many held for every revolution),
            ``revolutions``, ``period_days``, ``mean_per_revolution_ms``,
            ``p95_per_revolution_ms``, ``mean_per_year_ms``,
            ``p95_per_year_ms``, ``mean_propellant_per_year_kg`` (with a
            vehicle), ``uncontrolled_median_revolutions``, ``complete`` and
            ``check`` ("pass" if every trial held). With a model other than
            the CR3BP also ``reference_converged``, ``reference_moved_km``
            and ``reference_largest_vx_ms``, of the orbit carried into it.
        """
        rows = self.rows()
        per_rev = np.array([row["delta_v_per_revolution_ms"] for row in rows])
        per_year = per_rev * 365.25 / self.period_days
        held = sum(1 for row in rows if row["held"])
        summary: dict[str, Any] = {
            "trials": len(rows),
            "held": held,
            "revolutions": self.revolutions,
            "period_days": self.period_days,
            "mean_per_revolution_ms": float(per_rev.mean()) if len(rows) else float("nan"),
            "p95_per_revolution_ms": float(np.percentile(per_rev, 95))
            if len(rows)
            else float("nan"),
            "mean_per_year_ms": float(per_year.mean()) if len(rows) else float("nan"),
            "p95_per_year_ms": float(np.percentile(per_year, 95)) if len(rows) else float("nan"),
        }
        if self.mass_kg is not None and self.exhaust_velocity_ms is not None and len(rows):
            mean_year = float(per_year.mean())
            summary["mean_propellant_per_year_kg"] = self.mass_kg * (
                1.0 - math.exp(-mean_year / self.exhaust_velocity_ms)
            )
        summary["uncontrolled_median_revolutions"] = (
            float(np.median(self.uncontrolled_revolutions))
            if self.uncontrolled_revolutions
            else float("nan")
        )
        summary["complete"] = self.complete
        carried = True
        if self.reference is not None:
            about = self.reference.summary()
            carried = bool(about["converged"])
            summary["reference_converged"] = carried
            summary["reference_moved_km"] = about["moved_km"]
            summary["reference_largest_vx_ms"] = about["largest_vx_ms"]
        ok = rows and held == len(rows) and self.complete and carried
        summary["check"] = "pass" if ok else "fail"
        return summary


def _drifted(reference: NDArray[np.float64], state: NDArray[np.float64], limit: float) -> bool:
    return bool(np.linalg.norm(state[:3] - reference[:3]) > limit)


def station_keeping(
    orbit: str = "nrho_9_2_l2_southern",
    *,
    trials: int = 20,
    revolutions: int = 12,
    target_half_revolutions: int = 13,
    nav_position_km: float = 1.0,
    nav_velocity_ms: float = 0.01,
    execution_fraction: float = 0.015,
    min_burn_ms: float = 0.0,
    drift_limit_km: float = 2000.0,
    model: Any | None = None,
    reference: CarriedReference | None = None,
    mass_kg: float | None = 1000.0,
    exhaust_velocity_ms: float | None = 3000.0,
    seed: int = 0,
    system: System = EARTH_MOON,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> StationKeeping:
    """Fly station-keeping on a periodic orbit as a Monte Carlo, with x-axis crossing control.

    Parameters
    ----------
    orbit : str
        A shipped orbit's name, symmetric about the x-z plane and starting on it
        (every halo and near-rectilinear halo in the catalog). Burns are made
        each time it comes back to that starting point.
    trials : int
        Monte Carlo trials.
    revolutions : int
        Revolutions each trial flies.
    target_half_revolutions : int
        Which crossing of the x-z plane downstream each burn aims at, counted in
        half revolutions: 13 is the crossing six and a half revolutions on.
    nav_position_km, nav_velocity_ms : float
        One-sigma navigation error on each axis, in km and m/s.
    execution_fraction : float
        One-sigma error in each burn, as a fraction of its size, on each axis.
    min_burn_ms : float
        Burns smaller than this are skipped, in m/s.
    drift_limit_km : float
        The orbit counts as lost when, at a starting point, the vehicle is
        farther than this from the reference's.
    model : Model, optional
        The truth model to fly in, such as the bicircular model with the Sun.
        Defaults to the CR3BP of the system. With one, the orbit is first
        carried into it (:func:`carry_reference`) and each burn aims at the
        carried orbit's own crossing; if the carried orbit is not continuous
        no trial is flown and the check fails.
    reference : CarriedReference, optional
        The orbit already carried into ``model``, to save carrying it again.
        It must cover ``revolutions`` and the target beyond. The uncontrolled
        baseline is flown for four times ``revolutions`` or as far as the
        reference goes, whichever is less.
    mass_kg, exhaust_velocity_ms : float or None
        The vehicle, for propellant. None for either reports delta-v alone.
    seed : int
        Seed of the random numbers, so a run can be repeated.
    system : System
        The three-body system and its units.
    max_seconds : float, optional
        Wall-clock limit; checked between revolutions.
    progress : callable, optional
        Handed a :class:`orbitect.core.progress.ProgressUpdate` after each trial.

    Returns
    -------
    StationKeeping
    """
    from orbitect.orbits.catalog import load_orbit

    if trials < 1 or revolutions < 1 or target_half_revolutions < 1:
        raise ValueError("trials, revolutions and target_half_revolutions must be positive")
    shipped = load_orbit(orbit)
    x_ref = np.asarray(shipped.x0, dtype=float)
    if abs(x_ref[1]) > 1e-9 or abs(x_ref[3]) > 1e-9:
        raise ValueError("the orbit must start on the x-z plane with no velocity along x")
    truth = model if model is not None else CR3BP(system.mu)
    period = float(shipped.period)
    watch = Watch(max_seconds, progress)
    to_ms = 1e3 * float(units.velocity_to_kms(1.0, system))
    vehicle = (
        mass_kg if exhaust_velocity_ms is not None else None,
        exhaust_velocity_ms if mass_kg is not None else None,
    )
    period_days = float(units.time_to_days(period, system))
    # The last burn aims several revolutions past the end.
    needed = revolutions + (target_half_revolutions + 1) // 2 + 1
    if model is not None and reference is None:
        reference = carry_reference(
            orbit, model, needed, system=system, max_seconds=watch.remaining
        )
    if reference is not None and (not reference.converged or reference.revolutions < needed):
        # No orbit of this model to keep: nothing is flown.
        return StationKeeping(
            [], [], period_days, revolutions, to_ms, *vehicle, complete=False, reference=reference
        )
    # The uncontrolled baseline flies up to four times as long, or as far as
    # a carried reference goes: a long chain of nodes wanders from the orbit.
    baseline = 4 * revolutions
    if reference is not None:
        baseline = min(baseline, reference.revolutions - 1)
    t_start = 0.0 if reference is None else float(reference.times[0])
    x_start = x_ref if reference is None else np.array(reference.states[0])

    def place(crossing: int) -> NDArray[np.float64]:
        """Return the reference's state at a crossing counted from the start."""
        if reference is None:
            return x_ref
        return np.asarray(reference.states[crossing])

    def aim(crossing: int) -> float:
        """Return the reference's v_x at a crossing counted from the start."""
        return 0.0 if reference is None else float(reference.states[crossing, 3])

    span = (0.5 * target_half_revolutions + 0.75) * period
    quarter = 0.25 * period
    nav_r = float(units.length_to_nd(nav_position_km, system))
    nav_v = nav_velocity_ms / to_ms
    limit = float(units.length_to_nd(drift_limit_km, system))
    rng = np.random.default_rng(seed)

    def one_revolution(
        t: float, x: NDArray[np.float64]
    ) -> tuple[float, NDArray[np.float64]] | None:
        # Back at the start: the second crossing of the plane.
        return _crossings(truth, t, x, 2, 1.5 * period, quarter)

    results: list[Trial] = []
    uncontrolled: list[int] = []
    complete = True
    for k in range(trials):
        if watch.expired:
            complete = False
            break
        error = np.concatenate([rng.normal(0.0, nav_r, 3), rng.normal(0.0, nav_v, 3)])
        # The uncontrolled baseline, from the same first error.
        t, x, flown = t_start, x_start + error, 0
        while flown < baseline:
            found = one_revolution(t, x)
            if found is None or _drifted(place(2 * (flown + 1)), found[1], limit):
                break
            t, x = found
            flown += 1
        uncontrolled.append(flown)
        # The controlled trial: the truth starts on the reference.
        t, x = t_start, x_start.copy()
        burns: list[NDArray[np.float64]] = []
        held = True
        for turn in range(revolutions):
            if watch.expired:
                complete = False
                held = False
                break
            known = x + np.concatenate([rng.normal(0.0, nav_r, 3), rng.normal(0.0, nav_v, 3)])
            planned = target_burn(
                truth,
                t,
                known,
                target_half_revolutions,
                span,
                gap=quarter,
                target=aim(2 * turn + target_half_revolutions),
            )
            if planned is None:
                held = False
                break
            size = float(np.linalg.norm(planned))
            if size * to_ms < min_burn_ms:
                planned = np.zeros(3)
            done = planned * (1.0 + rng.normal(0.0, execution_fraction, 3))
            x = x.copy()
            x[3:6] += done
            burns.append(done)
            found = one_revolution(t, x)
            if found is None or _drifted(place(2 * (turn + 1)), found[1], limit):
                held = False
                break
            t, x = found
        results.append(Trial(np.array(burns).reshape(-1, 3), len(burns), held))
        watch.tell(k + 1, trials, f"trial {k + 1} of {trials}")
    return StationKeeping(
        results, uncontrolled, period_days, revolutions, to_ms, *vehicle, complete, reference
    )
