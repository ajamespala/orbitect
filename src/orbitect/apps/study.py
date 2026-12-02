"""Study one periodic orbit: how it holds together, where it leads, what it can reach.

A family ribbon answers "which orbits are there". A study answers the questions
a mission designer asks next about one of them, in plain terms:

- **Stability.** How fast a small error grows, in days, and what each mode does
  (:func:`orbitect.orbits.stability.floquet`).
- **Where a push works best.** At each point of the orbit, the direction of the
  burn that grows the unstable mode fastest and how well it works there, from
  the orbit's Floquet frame (:func:`orbitect.orbits.manifolds.floquet_frame`).
- **Tubes.** The trajectories that leave the orbit without thrust and those that
  arrive at it (:func:`orbitect.orbits.manifolds.manifold`), each with how it
  ends: it hits the Moon, falls to the Earth, leaves Earth-Moon space or is still
  nearby when the clock runs out.
- **The Hill region.** The space a spacecraft with the orbit's Jacobi constant
  can never enter, and which gateways past the libration points are open
  (:mod:`orbitect.orbits.hill`).
- **Its own checks.** The orbit closes on itself after one period, and it clears
  the Moon's surface.

Everything uses the one CR3BP model with JPL's Earth-Moon values. States are
nondimensional and in the rotating frame; results are in km and days.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from orbitect.apps.missions import MissionError, Progress, _Watch, orbit_path
from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.family import closest_approach
from orbitect.orbits.hill import (
    ZeroVelocitySurface,
    gateways,
    open_gateways,
    zero_velocity_curve,
    zero_velocity_surface,
)
from orbitect.orbits.manifolds import FloquetFrame, Manifold, SphereRegion, floquet_frame, manifold
from orbitect.orbits.stability import Floquet, floquet
from orbitect.propagate.propagator import propagate

__all__ = [
    "AWAY_KM",
    "DEFAULT_STARTS",
    "DEFAULT_TUBE_DAYS",
    "GATEWAY_LABELS",
    "OUTCOMES",
    "HillRegion",
    "OrbitStudy",
    "Tube",
    "check_request",
    "hill_region",
    "study_orbit",
]

DEFAULT_TUBE_DAYS = 120.0
"""How long each trajectory of a tube is flown, in days."""

DEFAULT_STARTS = 16
"""Points around the orbit each tube starts from, on each side of it."""

TUBE_DAYS_RANGE = (10.0, 365.0)
STARTS_RANGE = (4, 40)

AWAY_KM = 1.5e6
"""Distance from the Earth-Moon barycenter beyond which a trajectory has left
Earth-Moon space, in km: about the Earth's Hill sphere in the Sun's field, and
the distance the escape destinations use."""

CLOSES_WITHIN_KM = 1.0
"""Largest gap between an orbit's start and where it is one period later, in km,
for the orbit to count as closing on itself."""

POINTS_PER_TRAJECTORY = 100
PUSH_SAMPLES = 72
HILL_SAMPLES = 25

# How each way a flight can end reads, for a tube that leaves the orbit
# (flown forward) and one that arrives at it (flown backward).
OUTCOMES: dict[str, dict[str, str]] = {
    "moon": {
        "unstable": "Hits the Moon",
        "stable": "Starts from the Moon's surface",
    },
    "earth": {
        "unstable": "Falls to the Earth",
        "stable": "Starts from the Earth's surface",
    },
    "away": {
        "unstable": "Leaves Earth-Moon space",
        "stable": "Arrives from beyond Earth-Moon space",
    },
    "timeout": {
        "unstable": "Still near the Earth and Moon at the end",
        "stable": "Near the Earth and Moon as far back as it was flown",
    },
    "failed": {
        "unstable": "Could not be followed",
        "stable": "Could not be followed",
    },
}

# What it means for each gateway to be open, and shut.
GATEWAY_LABELS: dict[str, tuple[str, str]] = {
    "L1": (
        "The way between the Earth and the Moon is open",
        "The way between the Earth and the Moon is shut",
    ),
    "L2": (
        "The way out past the Moon is open",
        "The way out past the Moon is shut",
    ),
    "L3": (
        "The way out on the far side of the Earth is open",
        "The way out on the far side of the Earth is shut",
    ),
    "L4": (
        "Nothing in the plane of the Moon's orbit is out of reach",
        "Two regions around L4 and L5 are out of reach",
    ),
}


def _model() -> CR3BP:
    return CR3BP(EARTH_MOON.mu)


@dataclass(frozen=True)
class HillRegion:
    """The space a spacecraft with one Jacobi constant can never enter.

    Attributes
    ----------
    jacobi : float
        The Jacobi constant, nondimensional.
    gateways : dict
        Jacobi constant at which each libration point opens, ``"L1"`` to ``"L5"``.
    open : dict
        Which libration points a spacecraft with this Jacobi constant can pass.
    surface : ZeroVelocitySurface
        The boundary of the forbidden region in 3D, nondimensional, rotating frame.
    curves : list of numpy.ndarray
        The same boundary in the plane of the Moon's orbit: closed lines, each of
        shape (n, 3), nondimensional, rotating frame.
    """

    jacobi: float
    gateways: dict[str, float]
    open: dict[str, bool]
    surface: ZeroVelocitySurface
    curves: list[NDArray[np.float64]]

    @property
    def labels(self) -> list[str]:
        """The gateways in plain words, from the Earth-Moon way outward."""
        said = [GATEWAY_LABELS[name][0 if self.open[name] else 1] for name in ("L1", "L2", "L3")]
        said.append(GATEWAY_LABELS["L4"][0 if self.open["L4"] else 1])
        return said


def hill_region(jacobi: float, *, samples: int = HILL_SAMPLES) -> HillRegion:
    """Trace the forbidden region for a Jacobi constant.

    Parameters
    ----------
    jacobi : float
        Jacobi constant, nondimensional.
    samples : int
        Grid points along each side of the surface's grid; 25 takes about 0.05 s.

    Raises
    ------
    MissionError
        If the Jacobi constant is not a finite number, or ``samples`` is not
        between 9 and 61.
    """
    if not np.isfinite(jacobi):
        raise MissionError("invalid_value", "The Jacobi constant must be a number.")
    if not 9 <= samples <= 61:
        raise MissionError("invalid_value", "A surface takes between 9 and 61 samples a side.")
    model = _model()
    return HillRegion(
        jacobi=float(jacobi),
        gateways=gateways(model),
        open=open_gateways(model, jacobi),
        surface=zero_velocity_surface(model, jacobi, samples=samples),
        curves=[np.asarray(line) for line in zero_velocity_curve(model, jacobi)],
    )


@dataclass(frozen=True)
class Tube:
    """The trajectories that leave an orbit, or arrive at it, without thrust.

    Attributes
    ----------
    kind : str
        ``"unstable"`` for those that leave, ``"stable"`` for those that arrive.
    manifold : Manifold
        The engine's account: each trajectory, where it starts and how it ends.
    duration_days : float
        How long each trajectory was flown, at most, in days.
    paths : list of tuple
        For drawing: each trajectory as ``(t, x)``, times from its start on the
        orbit (negative for an arriving one), nondimensional, and states,
        rotating frame, shape (n, 6). Points are picked from the integrator's own
        steps, evenly in distance along the path.
    """

    kind: str
    manifold: Manifold
    duration_days: float
    paths: list[tuple[NDArray[np.float64], NDArray[np.float64]]]

    def counts(self) -> dict[str, int]:
        """How many trajectories end each way, in the order of :data:`OUTCOMES`."""
        outcomes = self.manifold.outcomes
        return {key: outcomes.count(key) for key in OUTCOMES if key in outcomes}


@dataclass(frozen=True)
class OrbitStudy:
    """One periodic orbit, studied.

    Attributes
    ----------
    label : str
        What to call it, such as ``"Orbit 3 of the L2 halo family"``.
    x0 : numpy.ndarray
        A state on the orbit, nondimensional, rotating frame, shape (6,).
    period : float
        Its period, nondimensional.
    jacobi : float
        Its Jacobi constant, nondimensional.
    t, x : numpy.ndarray
        One period of it for drawing, nondimensional, rotating frame.
    stability : Floquet
        Its linear stability.
    closure_km, closure_ms : float
        How far, and how fast relative to it, the spacecraft is from its start
        after one period: the orbit's own check, in km and m/s.
    moon_closest_km : float
        Closest pass of the Moon's center, in km.
    frame : FloquetFrame or None
        Where a push grows the unstable mode fastest; None for a stable orbit.
    tubes : tuple of Tube
        The trajectories that leave it and those that arrive; empty for a
        stable orbit, which has none.
    hill : HillRegion
        The forbidden region at its Jacobi constant.
    complete : bool
        False if the time limit cut the tubes short.
    """

    label: str
    x0: NDArray[np.float64]
    period: float
    jacobi: float
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    stability: Floquet
    closure_km: float
    closure_ms: float
    moon_closest_km: float
    frame: FloquetFrame | None
    tubes: tuple[Tube, ...]
    hill: HillRegion
    complete: bool = True

    @property
    def closes(self) -> bool:
        """True if the orbit comes back to its start within :data:`CLOSES_WITHIN_KM`."""
        return self.closure_km <= CLOSES_WITHIN_KM

    @property
    def clears_moon(self) -> bool:
        """True if the orbit stays above the Moon's surface."""
        return self.moon_closest_km > MOON.radius_km


def _pick_along(t: NDArray[np.float64], x: NDArray[np.float64], points: int) -> list[int]:
    """Return the indices of about ``points`` steps, evenly spaced in distance along a path."""
    if t.size <= points:
        return list(range(t.size))
    covered = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1))])
    wanted = np.linspace(0.0, covered[-1], points)
    picked = np.unique(np.clip(np.searchsorted(covered, wanted), 0, t.size - 1))
    return sorted({0, *picked.tolist(), t.size - 1})


def _regions() -> list[SphereRegion]:
    """Return the surfaces and the edge of Earth-Moon space that end a flight."""
    mu = EARTH_MOON.mu

    def nd(km: float) -> float:
        return float(units.length_to_nd(km, EARTH_MOON))

    return [
        SphereRegion("moon", np.array([1.0 - mu, 0.0, 0.0]), nd(MOON.radius_km)),
        SphereRegion("earth", np.array([-mu, 0.0, 0.0]), nd(EARTH.radius_km)),
        SphereRegion("away", np.zeros(3), nd(AWAY_KM), inside=True),
    ]


def check_request(tube_days: float, starts: int, kinds: Sequence[str] = ("unstable",)) -> None:
    """Refuse tube lengths, start counts and kinds out of range, in plain words.

    Raises
    ------
    MissionError
        With code ``invalid_value``.
    """
    low, high = TUBE_DAYS_RANGE
    if not low <= tube_days <= high:
        raise MissionError("invalid_value", f"Tubes are flown for {low:g} to {high:g} days.")
    if not STARTS_RANGE[0] <= starts <= STARTS_RANGE[1]:
        raise MissionError(
            "invalid_value",
            f"A tube starts from {STARTS_RANGE[0]} to {STARTS_RANGE[1]} points of the orbit.",
        )
    if any(kind not in ("unstable", "stable") for kind in kinds):
        raise MissionError(
            "invalid_value", "A tube is 'unstable' (leaving) or 'stable' (arriving)."
        )


def study_orbit(
    state_nd: ArrayLike,
    period_nd: float,
    *,
    label: str = "This orbit",
    tube_days: float = DEFAULT_TUBE_DAYS,
    starts: int = DEFAULT_STARTS,
    kinds: Sequence[str] = ("unstable", "stable"),
    progress: Callable[[Progress], None] | None = None,
    time_limit_s: float | None = None,
) -> OrbitStudy:
    """Study one periodic orbit of the Earth-Moon CR3BP.

    Parameters
    ----------
    state_nd : array_like
        A state on the orbit, nondimensional, rotating frame, shape (6,).
    period_nd : float
        Its period, nondimensional.
    label : str
        What to call it.
    tube_days : float
        How long to fly each trajectory of a tube, in days.
    starts : int
        Points around the orbit each tube starts from, on each side.
    kinds : sequence of str
        Which tubes to fly: ``"unstable"`` (leaving), ``"stable"`` (arriving).
    progress : callable, optional
        Called with a :class:`~orbitect.apps.missions.Progress` as the work goes.
    time_limit_s : float, optional
        Longest the study may take, in seconds. Tubes cut short by it are kept,
        with ``complete`` False.

    Raises
    ------
    MissionError
        If the request is out of range, or the state does not lie on a periodic
        orbit, or the time limit runs out before the tubes are begun.
    """
    x0 = np.asarray(state_nd, dtype=np.float64)
    if x0.shape != (6,) or not np.all(np.isfinite(x0)):
        raise MissionError("invalid_value", "An orbit's state is six numbers.")
    if not (np.isfinite(period_nd) and period_nd > 0.0):
        raise MissionError("invalid_value", "An orbit's period must be a positive number.")
    check_request(tube_days, starts, kinds)

    watch = _Watch(progress, time_limit_s)
    model = _model()
    period = float(period_nd)
    moon = np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])

    watch.tell("measure", "Checking the orbit", 0.0)
    end = propagate(model, x0, (0.0, period)).x[-1]
    closure_km = float(units.length_to_km(np.linalg.norm(end[:3] - x0[:3]), EARTH_MOON))
    closure_ms = 1e3 * float(units.velocity_to_kms(np.linalg.norm(end[3:] - x0[3:]), EARTH_MOON))
    if closure_km > 1e3:
        raise MissionError(
            "not_periodic",
            f"This state does not come back to itself after one period: it ends "
            f"{closure_km:,.0f} km away.",
        )
    t, x = orbit_path(model, x0, period)
    nearest = float(units.length_to_km(closest_approach(model, x0, period, moon), EARTH_MOON))
    stability = floquet(model, x0, period)
    hill = hill_region(float(model.jacobi_constant(x0)))

    frame: FloquetFrame | None = None
    tubes: list[Tube] = []
    complete = True
    if not stability.stable:
        watch.tell("measure", "Finding where a push works best", 0.1)
        frame = floquet_frame(model, x0, period, samples=PUSH_SAMPLES)
        regions = _regions()
        duration = float(units.days_to_nd(tube_days, EARTH_MOON))
        share = 0.85 / max(1, len(kinds))
        for n, kind in enumerate(kinds):
            first = 0.15 + n * share
            word = "leaving" if kind == "unstable" else "arriving at"

            def tell(update: ProgressUpdate, first: float = first, word: str = word) -> None:
                if progress is not None:
                    progress(
                        Progress(
                            "measure",
                            f"Flying the trajectories {word} the orbit: {update.message}",
                            fraction=first + share * update.done / max(1, update.total or 1),
                        )
                    )

            watch.tell("measure", f"Flying the trajectories {word} the orbit", first)
            flown = manifold(
                model,
                x0,
                period,
                kind=kind,  # type: ignore[arg-type]
                duration=duration,
                starts=starts,
                stay_in=regions,
                max_seconds=watch.remaining,
                progress=tell,
            )
            paths = []
            for trajectory in flown.trajectories:
                keep = _pick_along(trajectory.t, trajectory.x, POINTS_PER_TRAJECTORY)
                paths.append((trajectory.t[keep] - trajectory.t[0], trajectory.x[keep]))
            tubes.append(Tube(kind, flown, tube_days, paths))
            if not flown.complete:
                complete = False
                break

    return OrbitStudy(
        label=label,
        x0=x0,
        period=period,
        jacobi=float(model.jacobi_constant(x0)),
        t=t,
        x=x,
        stability=stability,
        closure_km=closure_km,
        closure_ms=closure_ms,
        moon_closest_km=nearest,
        frame=frame,
        tubes=tuple(tubes),
        hill=hill,
        complete=complete,
    )
