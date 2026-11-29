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

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import AccelerationControl
from orbitect.optimize.problem import Constraint, Cost, Problem, outside_sphere
from orbitect.orbits.catalog import load_orbit

__all__ = ["MOONSET_PART1", "MoonsetReference", "moonset_problem"]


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


def moonset_problem(
    *,
    a_max_ms2: float = 1e-3,
    keepout_km: float | None = 62112.0,
    final_radius_km: float = 1.5e6,
    max_days: float = 120.0,
) -> Problem:
    """Build the MOONSET Part 1 disposal problem.

    Parameters
    ----------
    a_max_ms2 : float
        Largest control acceleration on each axis, in m/s^2.
    keepout_km : float or None
        Radius of the keepout sphere around the Moon, in km. None removes it.
    final_radius_km : float
        Distance from the Earth-Moon barycenter that counts as disposed, in km.
        The default is the Hill radius of the Earth-Moon system about the Sun.
    max_days : float
        Longest allowed flight, in days.

    Returns
    -------
    Problem
        Earth-Moon CR3BP, rotating frame, nondimensional.
    """
    system = EARTH_MOON
    orbit = load_orbit("halo_l2_southern")
    a_max = float(units.accel_to_nd(a_max_ms2 * 1e-3, system))
    path: list[Constraint] = []
    if keepout_km is not None:
        path.append(
            outside_sphere(
                "Lunar keepout",
                [system.x_secondary, 0.0, 0.0],
                float(units.length_to_nd(keepout_km, system)),
                scales=system,
            )
        )
    disposed = outside_sphere(
        "Final distance from barycenter",
        [0.0, 0.0, 0.0],
        float(units.length_to_nd(final_radius_km, system)),
        scales=system,
    )
    return Problem(
        model=AccelerationControl(CR3BP(system.mu)),
        x0=orbit.x0,
        cost=Cost.L1_CONTROL,
        control_lower=-a_max * np.ones(3),
        control_upper=a_max * np.ones(3),
        tf_bounds=(
            float(units.days_to_nd(1.0, system)),
            float(units.days_to_nd(max_days, system)),
        ),
        path=tuple(path),
        terminal=(disposed,),
        scales=system,
    )
