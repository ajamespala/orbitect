"""Benchmark problems with published answers.

MOONSET
    The minimum-propellant disposal of a spacecraft from a southern L2 halo orbit
    out of the Earth-Moon system, from Chapter 3 of the MOONSET thesis. The thesis
    solved it with DIDO; here it is the acceptance test for the open optimal
    control engine.

The problem as the thesis poses it (Table 3.1 and Eq. 3.7):

* start at the apolune of the halo orbit from JPL's catalog;
* control acceleration bounded on each rotating-frame axis by 0.001 m/s^2
  (1 N on 1,000 kg);
* stay at least 62,112 km from the Moon;
* end at least 1.5 million km from the Earth-Moon barycenter, at any time;
* minimize the per-axis control effort, the integral of ``|ux| + |uy| + |uz|``.

Two things in the thesis text differ from what is solved here. Its keepout
constraint (Eq. 3.5) compares the radius with a squared distance; the constraint
used here is distance >= radius, which is what its figures show. And its headline
264.7 m/s is the Euclidean delta-v of the solution, not the minimized cost, which
is 0.3317 in nondimensional units (337.5 m/s). Both are kept as references.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl, ImpulsiveControl, ThrustWithMass
from orbitect.optimize.problem import Constraint, Cost, Problem, outside_sphere, surface_floors
from orbitect.orbits.catalog import PeriodicOrbit, load_orbit
from orbitect.propagate.propagator import propagate

__all__ = ["MOONSET_PART1", "MOONSET_PART2", "MoonsetReference", "moonset_problem"]


@dataclass(frozen=True)
class MoonsetReference:
    """Published results for one MOONSET case.

    Attributes
    ----------
    delta_v_ms : float
        Euclidean delta-v of the solution, in m/s (thesis Table 3.4).
    cost : float
        The minimized per-axis control effort, nondimensional (thesis Table 3.4,
        "DIDO Cost").
    duration_days : float
        Approximate flight time, in days.
    average_position_error_km, endpoint_position_error_km : float
        Re-propagation errors of the thesis solution (Table 3.2).
    propellant_kg : float
        Propellant for 1,000 kg at 3,000 m/s exhaust velocity (Table 3.4).
    """

    delta_v_ms: float
    cost: float
    duration_days: float
    average_position_error_km: float
    endpoint_position_error_km: float
    propellant_kg: float


MOONSET_PART1 = MoonsetReference(
    delta_v_ms=264.7,
    cost=0.3317,
    duration_days=44.0,
    average_position_error_km=51.2,
    endpoint_position_error_km=131.7,
    propellant_kg=84.4,
)
"""Thesis results for Part 1: 0.001 m/s^2 with the lunar keepout sphere."""

MOONSET_PART2 = MoonsetReference(
    delta_v_ms=283.7,
    cost=0.3509,
    duration_days=48.5,
    average_position_error_km=102.2,
    endpoint_position_error_km=234.1,
    propellant_kg=90.2,
)
"""Thesis results for Part 2: Part 1 plus a final Jacobi constant that closes the
L2 corridor (Tables 4.5 and 4.7)."""


def moonset_problem(
    *,
    orbit: str | PeriodicOrbit = "halo_l2_southern",
    a_max_ms2: float = 1e-3,
    keepout_km: float | None = 62112.0,
    final_radius_km: float = 1.5e6,
    min_days: float = 1.0,
    max_days: float = 120.0,
    close_corridor: bool = False,
    corridor_margin: float = 1e-3,
    single_thruster: bool = False,
    free_departure: bool = False,
    cost: Cost | None = None,
    exhaust_velocity_ms: float | None = None,
    impulsive: bool = False,
    max_burn_ms: float = 1000.0,
) -> Problem:
    """Build the MOONSET disposal problem: Part 1, or Part 2 with ``close_corridor``.

    Parameters
    ----------
    orbit : str or PeriodicOrbit
        The orbit to leave from, starting at its catalog state: a shipped orbit's
        name or any Earth-Moon periodic orbit. The default is the thesis's halo;
        any other choice is the same disposal posed from a different start.
    a_max_ms2 : float
        Largest control acceleration on each axis, in m/s^2.
    keepout_km : float or None
        Radius of the keepout sphere around the Moon, in km. None removes it,
        leaving only the Moon's own surface as the limit. The Earth's surface is
        always off limits.
    final_radius_km : float
        Distance from the Earth-Moon barycenter that counts as disposed, in km.
        The default is the Hill radius of the Earth-Moon system about the Sun.
    min_days, max_days : float
        Shortest and longest allowed flight, in days.
    close_corridor : bool
        Part 2: also require a final Jacobi constant above that of L2, so the
        spacecraft cannot coast back in through the L2 corridor.
    corridor_margin : float
        How far above L2's Jacobi constant the final value must be, nondimensional.
        The thesis uses 0.001.

    single_thruster : bool
        Model one engine that can point anywhere: ``a_max_ms2`` bounds the
        magnitude of the acceleration and the cost is the delta-v. The default is
        the thesis's form, with ``a_max_ms2`` on each axis and a per-axis cost.

    free_departure : bool
        Let the trajectory leave the halo at any point instead of at apolune. With
        a keepout sphere the choice is limited to the stretch of the orbit around
        apolune that lies outside it; without one it is the whole orbit.
    cost : Cost, optional
        What to minimize. Defaults to the per-axis effort, or to the delta-v with
        ``single_thruster``. Any cost can be combined with either vehicle.
    exhaust_velocity_ms : float, optional
        Carry the vehicle's mass, with this exhaust velocity in m/s. The state
        gains the mass as a fraction of the initial mass, ``a_max_ms2`` becomes
        the thrust per unit of initial mass (0.001 is 1 N on 1,000 kg), the
        acceleration grows as propellant is spent, and the fuel costs measure
        propellant. The thesis could not get this case to converge and quotes
        its propellant at 3,000 m/s from the rocket equation instead.
    impulsive : bool
        Treat every burn as an instant change of velocity: the limit of an engine
        with thrust to spare. ``a_max_ms2`` then plays no part, and the cost is
        the sum of the burns: their magnitudes with ``single_thruster``, their
        per-axis components otherwise.
    max_burn_ms : float
        With ``impulsive``: the largest velocity change of one burn on each axis,
        in m/s. It only needs to be comfortably more than any burn expected.

    Returns
    -------
    Problem
        Earth-Moon CR3BP, rotating frame, nondimensional.

    Raises
    ------
    ValueError
        If the orbit's starting state is inside the keepout sphere, the orbit
        belongs to another system, or ``impulsive`` is combined with
        ``exhaust_velocity_ms``.
    """
    system = EARTH_MOON
    if isinstance(orbit, str):
        orbit = load_orbit(orbit)
    if orbit.system != system:
        raise ValueError(f"orbit must belong to the {system.name} system")
    a_max = float(units.accel_to_nd(a_max_ms2 * 1e-3, system))
    path: list[Constraint] = []
    earth_floor, moon_floor = surface_floors(system, EARTH, MOON)
    if keepout_km is None:
        path.append(moon_floor)
    elif keepout_km < MOON.radius_km:
        raise ValueError(
            f"keepout_km must be at least the Moon's radius, {MOON.radius_km} km, "
            f"got {keepout_km!r}"
        )
    else:
        path.append(
            outside_sphere(
                "Lunar keepout",
                [system.x_secondary, 0.0, 0.0],
                float(units.length_to_nd(keepout_km, system)),
                scales=system,
            )
        )
    path.append(earth_floor)
    disposed = outside_sphere(
        "Final distance from barycenter",
        [0.0, 0.0, 0.0],
        float(units.length_to_nd(final_radius_km, system)),
        scales=system,
    )
    cr3bp = CR3BP(system.mu)
    terminal = [disposed]
    if close_corridor:
        l2 = cr3bp.lagrange_points()[1]
        c_l2 = float(cr3bp.jacobi_constant([*l2, 0.0, 0.0, 0.0]))
        terminal.append(
            Constraint(
                "Final Jacobi constant",
                # The first six state components; a model with mass has a seventh.
                lambda x: cr3bp.jacobi_expression(x[:6]),
                lower=c_l2 + corridor_margin,
                tolerance=1e-6,
            )
        )
    window = None
    if free_departure:
        half = 0.5 * orbit.period
        window = (-half, half)
        if keepout_km is not None:
            # The halo is outside the keepout sphere only near apolune. Find where
            # it crosses the sphere on each side.
            def clearance(t: float, x: NDArray[np.float64]) -> float:
                return float(path[0].margin(x))

            clearance.terminal = True  # type: ignore[attr-defined]
            crossings = [
                propagate(cr3bp, orbit.x0, (0.0, end), events=[clearance]).t[-1] for end in window
            ]
            window = (float(crossings[0]), float(crossings[1]))
    model: AccelerationControl | ThrustWithMass | ImpulsiveControl = AccelerationControl(cr3bp)
    x0 = np.array(orbit.x0)
    if impulsive:
        if exhaust_velocity_ms is not None:
            raise ValueError(
                "instant burns carry no mass: their delta-v gives the propellant "
                "through the rocket equation exactly"
            )
        model = ImpulsiveControl(cr3bp)
        a_max = float(units.velocity_to_nd(max_burn_ms * 1e-3, system))
    if exhaust_velocity_ms is not None:
        model = ThrustWithMass(
            cr3bp,
            float(units.velocity_to_nd(exhaust_velocity_ms * 1e-3, system)),
            thrusters="single" if single_thruster else "per_axis",
        )
        x0 = np.append(x0, 1.0)
    return Problem(
        model=model,
        x0=x0,
        cost=cost or (Cost.DELTA_V if single_thruster else Cost.L1_CONTROL),
        control_lower=-a_max * np.ones(3),
        control_upper=a_max * np.ones(3),
        control_norm_max=a_max if single_thruster and not impulsive else None,
        departure_window=window,
        tf_bounds=(
            float(units.days_to_nd(min_days, system)),
            float(units.days_to_nd(max_days, system)),
        ),
        path=tuple(path),
        terminal=tuple(terminal),
        scales=system,
    )
