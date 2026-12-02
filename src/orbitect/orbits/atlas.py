r"""An atlas of orbit families, each computed from first principles.

:func:`compute_family` builds a family for any three-body system from nothing
but the model: no catalog and no stored orbit. It takes the same arguments as
:func:`orbitect.orbits.jpl.fetch_family`, so a computed family and a downloaded
one can stand in for each other.

Each family starts from a seed that simple physics supplies and the corrector
then makes exact:

Lyapunov orbits
    Near a collinear libration point the motion is nearly linear. The model's
    own Jacobian there has a pair of imaginary eigenvalues in the plane,
    :math:`\pm i\omega`; the matching eigenvector is a small ellipse around the
    point with period :math:`2\pi/\omega`. That ellipse is the seed.

Halo orbits
    They leave the Lyapunov family at its first branch point, where the
    out-of-plane stability index reaches +1, straight out of the plane.

Butterfly orbits
    They leave the L2 halo family at its period doubling nearest the smaller
    body.

Distant retrograde orbits
    Close to the smaller body the larger one hardly matters, and a circular
    two-body orbit flown against the frame's rotation is nearly periodic.

Resonant orbits
    Far from the smaller body a two-body ellipse around the larger one, with a
    period that is a ratio of small whole numbers to the system's, repeats in
    the rotating frame.

The families that grow out of others can be given their parent, so a family
already computed is not computed again.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from orbitect.core.bodies import EARTH, MOON
from orbitect.core.progress import ProgressCallback, TimeLimitReachedError, Watch
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.bifurcation import branch_family, find_bifurcations
from orbitect.orbits.family import Family, closest_approach, continue_family
from orbitect.orbits.shooting import SymmetricShooting
from orbitect.orbits.stability import stability_indices
from orbitect.verify.propagation import monodromy

__all__ = [
    "ATLAS_FAMILIES",
    "compute_family",
    "lyapunov_seed",
    "resonant_seed",
    "retrograde_seed",
]

ATLAS_FAMILIES = ("lyapunov", "halo", "butterfly", "dro", "resonant")
"""Families :func:`compute_family` can build."""

Stop = Callable[[NDArray[np.float64], float], bool]


def lyapunov_seed(
    model: CR3BP, libration_point: int, amplitude: float = 1e-4
) -> tuple[NDArray[np.float64], float]:
    r"""Seed a small planar orbit around a collinear libration point.

    The linearized motion in the plane has a center: an eigenvalue pair
    :math:`\pm i\omega` of the model's Jacobian at the point. Its eigenvector,
    rotated in phase so the motion starts on the x-axis moving straight across
    it, is a small ellipse of period :math:`2\pi/\omega`.

    Parameters
    ----------
    model : CR3BP
        The three-body model.
    libration_point : int
        1, 2 or 3.
    amplitude : float
        Distance of the starting point from the libration point along x,
        nondimensional. The start is on the side away from the smaller body.

    Returns
    -------
    x0 : numpy.ndarray
        Starting state ``[x, 0, 0, 0, vy, 0]``, nondimensional, rotating frame.
    period : float
        Period of the linear motion, nondimensional time.
    """
    if libration_point not in (1, 2, 3):
        raise ValueError("Lyapunov orbits exist around libration points 1, 2 and 3")
    point = np.concatenate([model.lagrange_points()[libration_point - 1], np.zeros(3)])
    values, vectors = np.linalg.eig(model.jacobian(0.0, point))
    centers = [
        (values[k].imag, vectors[:, k])
        for k in range(6)
        if abs(values[k].real) < 1e-9 and values[k].imag > 0.0
    ]
    in_plane = [(rate, vector) for rate, vector in centers if np.abs(vector[[2, 5]]).max() < 1e-9]
    if len(in_plane) != 1:
        raise ValueError("the libration point does not have one in-plane center")
    rate, vector = in_plane[0]
    # Turn the complex eigenvector so that y = 0 at the start.
    turned = (np.exp(1j * (0.5 * math.pi - np.angle(vector[1]))) * vector).real
    turned *= amplitude / abs(turned[0])
    # Away from the smaller body: outward at L2, toward the larger body at L1,
    # and outward again at L3 on the far side.
    away = 1.0 if libration_point == 2 else -1.0
    offset = turned * away * np.sign(turned[0])
    state = point + offset
    state[[1, 2, 3, 5]] = 0.0
    return state, 2.0 * math.pi / rate


def retrograde_seed(mu: float, radius: float) -> tuple[NDArray[np.float64], float]:
    r"""Seed a retrograde orbit around the smaller body from two-body motion.

    A circular orbit of radius :math:`r` around the smaller body, flown against
    the frame's rotation, has speed :math:`\sqrt{\mu/r}` in a nonrotating frame
    and :math:`\sqrt{\mu/r} + r` in the rotating one. It comes around again in
    the rotating frame after :math:`2\pi / (n + 1)` with :math:`n = \sqrt{\mu/r^3}`.

    Parameters
    ----------
    mu : float
        Mass ratio of the system.
    radius : float
        Orbit radius around the smaller body, nondimensional. Good while it is
        well inside the body's sphere of influence.

    Returns
    -------
    x0 : numpy.ndarray
        Starting state on the x-axis between the bodies, moving in ``+y``.
    period : float
        Period in the rotating frame, nondimensional time.
    """
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    speed = math.sqrt(mu / radius)
    rate = math.sqrt(mu / radius**3)
    state = np.array([1.0 - mu - radius, 0.0, 0.0, 0.0, speed + radius, 0.0])
    return state, 2.0 * math.pi / (rate + 1.0)


def resonant_seed(
    mu: float, revolutions: int, months: int, eccentricity: float
) -> tuple[NDArray[np.float64], float]:
    r"""Seed a resonant orbit around the larger body from two-body motion.

    The orbit makes ``revolutions`` turns around the larger body while the
    smaller body makes ``months``. Its semi-major axis follows from Kepler's
    third law, :math:`a^3 = (1 - \mu)\,(\text{months}/\text{revolutions})^2`,
    and it starts at its closest point to the larger body, on the x-axis on the
    side of the smaller one, moving with the frame's rotation.

    Parameters
    ----------
    mu : float
        Mass ratio of the system.
    revolutions, months : int
        The resonance, such as 3 and 1 for 3:1.
    eccentricity : float
        Eccentricity of the ellipse, from 0 up to but not including 1. It picks
        the member of the family.

    Returns
    -------
    x0 : numpy.ndarray
        Starting state ``[x, 0, 0, 0, vy, 0]``, nondimensional, rotating frame.
    period : float
        ``2 pi months``: the time after which the two-body motion repeats in the
        rotating frame.
    """
    if revolutions < 1 or months < 1:
        raise ValueError("the resonance needs positive whole numbers")
    if not 0.0 <= eccentricity < 1.0:
        raise ValueError("eccentricity must be in [0, 1)")
    axis = ((1.0 - mu) * (months / revolutions) ** 2) ** (1.0 / 3.0)
    closest = axis * (1.0 - eccentricity)
    speed = math.sqrt((1.0 - mu) * (1.0 + eccentricity) / closest)
    state = np.array([-mu + closest, 0.0, 0.0, 0.0, speed - closest, 0.0])
    return state, 2.0 * math.pi * months


def _surface_stop(
    model: CR3BP, system: System, radii_km: tuple[float, float] | None
) -> Stop | None:
    """Stop a walk at the first member that passes below either body's surface."""
    if radii_km is None:
        return None
    centers = [np.array([system.x_primary, 0.0, 0.0]), np.array([system.x_secondary, 0.0, 0.0])]
    radii = [radius / system.LU_km for radius in radii_km]

    def below(x0: NDArray[np.float64], period: float) -> bool:
        return any(
            closest_approach(model, x0, period, center) < radius
            for center, radius in zip(centers, radii, strict=True)
        )

    return below


def _either(first: Stop | None, second: Stop | None) -> Stop | None:
    if first is None or second is None:
        return first or second

    def both(x0: NDArray[np.float64], period: float) -> bool:
        return first(x0, period) or second(x0, period)

    return both


def compute_family(
    family: str,
    *,
    system: System = EARTH_MOON,
    libration_point: int | None = None,
    branch: str | None = None,
    parent: Family | None = None,
    radii_km: tuple[float, float] | None = None,
    keep_below_surface: bool = True,
    stop: Stop | None = None,
    max_members: int = 150,
    step: float = 0.01,
    max_step: float = 0.05,
    stability: bool = True,
    tol: float = 1e-11,
    amplitude: float | None = None,
    start_radius_km: float = 20_000.0,
    eccentricity: float | None = None,
    max_seconds: float | None = None,
    progress: ProgressCallback | None = None,
) -> Family:
    """Compute a family of periodic orbits of a three-body system from its model.

    Parameters
    ----------
    family : str
        One of :data:`ATLAS_FAMILIES`.
    system : System
        The three-body system. Any mass ratio works.
    libration_point : int, optional
        1, 2 or 3, for the Lyapunov and halo families. The butterfly family
        grows from the L2 halos.
    branch : str, optional
        ``"N"`` or ``"S"`` for halo and butterfly orbits: whether the orbit
        reaches furthest north or south of the bodies' orbital plane. For
        resonant orbits the resonance as two digits, such as ``"31"`` for three
        revolutions a month.
    parent : Family, optional
        The family this one grows from, if already computed: the Lyapunov family
        for halos, the halo family for butterflies. It must reach the point
        where the new family branches off.
    radii_km : (float, float), optional
        Radii of the larger and the smaller body, in km. A walk ends at the
        first member that passes below either surface. Defaults to the Earth's
        and the Moon's for the Earth-Moon system and to no such limit otherwise.
    keep_below_surface : bool
        Whether the family keeps that first member below a surface. True marks
        where the family meets the body. False ends the family at the last
        member that clears both surfaces, so every member can be flown.
    stop : callable, optional
        ``stop(x0, period)`` returns True to end the walk, in addition to the
        surfaces.
    max_members : int
        Most members of the family asked for. Parents are walked as far as they
        need to be.
    step, max_step, stability, tol
        Passed to :func:`~orbitect.orbits.family.continue_family`.
    amplitude : float, optional
        For Lyapunov orbits: size of the first orbit around the libration point,
        nondimensional. Defaults to a thousandth of the point's distance from
        the nearer body, small enough for the linear seed to be good in any
        system.
    start_radius_km : float
        For distant retrograde orbits: radius of the first orbit around the
        smaller body, in km. The family is walked outward from it.
    eccentricity : float, optional
        For resonant orbits: eccentricity of the two-body ellipse the walk
        starts from. The family is walked both ways from it. The default is
        0.35 for an orbit inside the smaller body's, and for a wider one the
        value that puts its closest point halfway out to the smaller body, so
        that the first orbit does not start on top of it.

    max_seconds : float, optional
        Wall-clock limit in seconds, for the whole call, parents included. If it
        runs out while the family asked for is being walked, the family is
        returned as far as it got, with ``complete`` False.
    progress : callable, optional
        Called with a :class:`~orbitect.core.progress.ProgressUpdate` after each
        member is found, of a parent family or of the one asked for; the message
        names the family.

    Returns
    -------
    Family

    Raises
    ------
    ValueError
        If the family is not in the atlas, or an argument it needs is missing.
    TimeLimitReachedError
        If the time limit runs out while a parent family is still being walked,
        so that there is nothing of the family asked for to return.
    """
    if family not in ATLAS_FAMILIES:
        raise ValueError(f"unknown family {family!r}; choose from {list(ATLAS_FAMILIES)}")
    model = CR3BP(system.mu)
    if radii_km is None and system == EARTH_MOON:
        radii_km = (EARTH.radius_km, MOON.radius_km)
    surface = _surface_stop(model, system, radii_km)
    # The member below a surface either ends the family or is left out of it.
    halt = stop if not keep_below_surface else _either(surface, stop)
    clear = surface if not keep_below_surface else None
    watch = Watch(max_seconds, progress)
    walk: dict[str, Any] = {
        "system": system,
        "step": step,
        "max_step": max_step,
        "tol": tol,
        "stability": stability,
        "progress": progress,
    }

    def parent_family(kind: str, **settings: Any) -> Family:
        found = compute_family(
            kind,
            system=system,
            radii_km=radii_km,
            step=step,
            max_step=max_step,
            tol=tol,
            amplitude=amplitude,
            max_seconds=watch.remaining,
            progress=progress,
            **settings,
        )
        if not found.complete:
            raise TimeLimitReachedError(
                f"{watch.reason} while the {kind} family was still being walked to the "
                f"point where the {family} family leaves it"
            )
        return found

    if family == "lyapunov":
        point = _libration_point(libration_point)
        center = model.lagrange_points()[point - 1][0]
        if amplitude is None:
            gap = min(abs(center - system.x_primary), abs(center - system.x_secondary))
            amplitude = 1e-3 * gap
        state, period = lyapunov_seed(model, point, amplitude)
        return _limit_named(
            watch,
            continue_family(
                SymmetricShooting(model, planar=True),
                state,
                period,
                name="lyapunov",
                toward=("x", 1 if state[0] > center else -1),
                stop=halt,
                stop_before=clear,
                max_members=max_members,
                max_seconds=watch.remaining,
                **walk,
            ),
        )

    if family == "halo":
        side = _north_or_south(branch)
        point = _libration_point(libration_point)
        lyapunovs = parent
        if lyapunovs is None:
            # Walk the Lyapunov family until the out-of-plane index has crossed +1.
            def crossed(x0: NDArray[np.float64], period: float) -> bool:
                indices = stability_indices(monodromy(model, x0, period))
                return bool(indices[1].real > 1.0)

            lyapunovs = parent_family(
                "lyapunov", libration_point=point, stop=crossed, max_members=200
            )
        branches = [item for item in find_bifurcations(lyapunovs) if item.kind == "branch"]
        if not branches:
            raise ValueError("the Lyapunov family does not reach the point where halos leave it")
        return _limit_named(
            watch,
            branch_family(
                lyapunovs,
                branches[0],
                offset=side * 1e-3,
                name="halo",
                stop=halt,
                stop_before=clear,
                max_members=max_members,
                max_seconds=watch.remaining,
                **{key: value for key, value in walk.items() if key != "system"},
            ),
        )

    if family == "butterfly":
        side = _north_or_south(branch)
        if libration_point not in (None, 2):
            raise ValueError("the butterfly family grows from the L2 halos")
        halos = parent
        if halos is None:
            halos = parent_family("halo", libration_point=2, branch=branch, max_members=400)
        elif side * halos.x0[0, 2] < 0.0:
            raise ValueError("the parent halo family is on the other side of the plane")
        doublings = [item for item in find_bifurcations(halos) if item.kind == "period_doubling"]
        if not doublings:
            raise ValueError(
                "the halo family does not reach the period doubling where butterflies leave it"
            )
        return _limit_named(
            watch,
            branch_family(
                halos,
                doublings[-1],
                offset=-1e-3,
                name="butterfly",
                stop=halt,
                stop_before=clear,
                max_members=max_members,
                max_seconds=watch.remaining,
                **{key: value for key, value in walk.items() if key != "system"},
            ),
        )

    if family == "dro":
        state, period = retrograde_seed(system.mu, start_radius_km / system.LU_km)
        return _limit_named(
            watch,
            continue_family(
                SymmetricShooting(model, planar=True),
                state,
                period,
                name="dro",
                toward=("x", -1),
                stop=halt,
                stop_before=clear,
                max_members=max_members,
                max_seconds=watch.remaining,
                **walk,
            ),
        )

    if branch is None or len(branch) != 2 or not branch.isdigit():
        raise ValueError('give the resonance as two digits, such as branch="31" for 3:1')
    revolutions, months = int(branch[0]), int(branch[1])
    if eccentricity is None:
        # An orbit wider than the Moon's has to start well inside it: at 0.35
        # the 1:2 orbit's closest point is the Moon itself.
        axis = ((1.0 - system.mu) * (months / revolutions) ** 2) ** (1.0 / 3.0)
        eccentricity = 0.35 if axis < 1.0 else 1.0 - 0.5 / axis
    state, period = resonant_seed(system.mu, revolutions, months, eccentricity)
    return _limit_named(
        watch,
        continue_family(
            SymmetricShooting(model, planar=True),
            state,
            period,
            name=f"resonant {branch[0]}:{branch[1]}",
            toward=("x", -1),
            both_ways=True,
            stop=halt,
            stop_before=clear,
            max_members=max_members,
            max_seconds=watch.remaining,
            **walk,
        ),
    )


def _limit_named(watch: Watch, family: Family) -> Family:
    """Give a family cut short the limit its caller set, not the share a walk was handed."""
    if family.complete:
        return family
    curve = dataclasses.replace(family.curve, reason=watch.reason)
    return dataclasses.replace(family, curve=curve)


def _libration_point(libration_point: int | None) -> int:
    if libration_point not in (1, 2, 3):
        raise ValueError("give libration_point as 1, 2 or 3")
    return libration_point


def _north_or_south(branch: str | None) -> float:
    if branch not in ("N", "S"):
        raise ValueError('give branch as "N" or "S"')
    return 1.0 if branch == "N" else -1.0
