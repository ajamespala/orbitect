"""Reference problems: posed once, with reference values to check the engine against.

escape
    Leaving the Earth-Moon system from a periodic orbit on the least propellant:
    a disposal, or the first leg of a departure. It is the acceptance problem
    for the optimal control engine, and every choice in it is a setting.

The reference case:

* start at the apolune of the southern L2 halo orbit from JPL's catalog;
* control acceleration bounded on each rotating-frame axis by 0.001 m/s^2
  (1 N on 1,000 kg);
* stay at least 62,112 km from the Moon;
* end at least 1.5 million km from the Earth-Moon barycenter, at any time;
* minimize the per-axis control effort, the integral of ``|ux| + |uy| + |uz|``.

Its reference values are 264.7 m/s of Euclidean delta-v and a minimized cost of
0.3317 in nondimensional units (337.5 m/s). The delta-v is a measure of the
answer, not the quantity minimized.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from orbitect.core import units
from orbitect.core.bodies import EARTH, MOON
from orbitect.core.systems import EARTH_MOON
from orbitect.models.base import SymbolicModel
from orbitect.models.cr3bp import CR3BP
from orbitect.models.thrust import (
    AccelerationControl,
    ImpulsiveControl,
    PowerLimitedThrust,
    ThrustWithMass,
)
from orbitect.optimize.problem import (
    Constraint,
    Cost,
    EndCost,
    Problem,
    outside_sphere,
    surface_floors,
)
from orbitect.orbits.catalog import PeriodicOrbit, load_orbit
from orbitect.propagate.propagator import propagate

__all__ = [
    "ESCAPE_REFERENCE",
    "SEALED_REFERENCE",
    "EscapeReference",
    "escape_problem",
    "propellant_on_board",
]


@dataclass(frozen=True)
class EscapeReference:
    """Reference values for one case of the escape problem.

    Attributes
    ----------
    delta_v_ms : float
        Euclidean delta-v of the solution, in m/s.
    cost : float
        The minimized per-axis control effort, nondimensional.
    duration_days : float
        Approximate flight time, in days.
    average_position_error_km, endpoint_position_error_km : float
        Re-propagation errors of the reference solution.
    propellant_kg : float
        Propellant for 1,000 kg at 3,000 m/s exhaust velocity, by the delta-v
        convention of the reference values: the rocket equation applied to the
        Euclidean delta-v. No vehicle here burns this amount. The reference
        vehicle has a thruster on each axis and pays for the per-axis effort:
        106.2 kg by the rocket equation on its 337 m/s, and 102.9 kg when the
        mass is carried in the model and the trajectory optimized with it. A
        single engine of the same peak thrust flies a different trajectory and
        burns a different amount again. The figure is kept as a reference
        value, for comparison with other sources that quote it.
    """

    delta_v_ms: float
    cost: float
    duration_days: float
    average_position_error_km: float
    endpoint_position_error_km: float
    propellant_kg: float


ESCAPE_REFERENCE = EscapeReference(
    delta_v_ms=264.7,
    cost=0.3317,
    duration_days=44.0,
    average_position_error_km=51.2,
    endpoint_position_error_km=131.7,
    propellant_kg=84.4,
)
"""Reference values for the escape: 0.001 m/s^2 with the lunar keepout sphere."""

SEALED_REFERENCE = EscapeReference(
    delta_v_ms=283.7,
    cost=0.3509,
    duration_days=48.5,
    average_position_error_km=102.2,
    endpoint_position_error_km=234.1,
    propellant_kg=90.2,
)
"""Reference values for the sealed escape: the same, plus a final Jacobi constant
that closes the L2 corridor."""


def propellant_on_board(fraction: float, initial_mass_kg: float = 1.0) -> Constraint:
    """Build the terminal constraint that a flight spends no more than its tank holds.

    For any problem whose last state component is the mass as a fraction of
    the initial mass, which is how every mass-carrying model here keeps it.

    Parameters
    ----------
    fraction : float
        Propellant on board as a fraction of the initial mass, between 0 and 1.
    initial_mass_kg : float
        The initial mass, so that the margin is reported in kg. With the
        default of 1 the margin is a fraction of the initial mass.

    Returns
    -------
    Constraint
        Named "Propellant on board": the final mass fraction must be at least
        ``1 - fraction``. Its margin is the propellant left.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be between 0 and 1, got {fraction!r}")
    floor = 1.0 - fraction

    def left(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray((x[..., -1] - floor) * initial_mass_kg)

    return Constraint(
        "Propellant on board",
        lambda x: x[-1],
        lower=floor,
        margin_function=left,
        margin_unit="kg" if initial_mass_kg != 1.0 else "of initial mass",
        tolerance=1e-6 * initial_mass_kg,
    )


def escape_problem(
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
    power_w: float | None = None,
    exhaust_velocity_range_ms: tuple[float, float] | None = None,
    efficiency: float = 1.0,
    initial_mass_kg: float = 1000.0,
    propellant_kg: float | None = None,
    model: SymbolicModel | None = None,
) -> Problem:
    """Build the escape problem, or the sealed escape with ``close_corridor``.

    Parameters
    ----------
    orbit : str or PeriodicOrbit
        The orbit to leave from, starting at its catalog state: a shipped orbit's
        name or any Earth-Moon periodic orbit. The default is the southern L2 halo;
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
        Also require a final Jacobi constant above that of L2, so the
        spacecraft cannot coast back in through the L2 corridor.
    corridor_margin : float
        How far above L2's Jacobi constant the final value must be, nondimensional.
        The reference case uses 0.001.

    single_thruster : bool
        Model one engine that can point anywhere: ``a_max_ms2`` bounds the
        magnitude of the acceleration and the cost is the delta-v. The default is
        the reference case, with ``a_max_ms2`` on each axis and a per-axis cost.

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
        propellant.
    impulsive : bool
        Treat every burn as an instant change of velocity: the limit of an engine
        with thrust to spare. ``a_max_ms2`` then plays no part, and the cost is
        the sum of the burns: their magnitudes with ``single_thruster``, their
        per-axis components otherwise.
    max_burn_ms : float
        With ``impulsive``: the largest velocity change of one burn on each axis,
        in m/s. It only needs to be comfortably more than any burn expected.
    power_w : float, optional
        Fly an electric engine at constant power that trades thrust against
        exhaust velocity: this much electrical power, in W. The state gains
        the mass as a fraction of the initial mass, ``a_max_ms2`` bounds the
        thrust per unit of initial mass in magnitude, and the cost is the
        thrust energy, which for this engine is the propellant; no other cost
        is accepted.
    exhaust_velocity_range_ms : tuple of float, optional
        With ``power_w``: the lowest and highest exhaust velocity the engine
        can run at, in m/s. At constant power the lowest caps the thrust at
        ``2 P / lowest`` (and ``a_max_ms2`` still applies); the highest is a
        smallest thrust while firing, ``2 P / highest``, below which the engine
        pulses. With it the cost is the propellant itself, minus the final mass
        (``Cost.END``), since the flow is no longer the thrust energy.
    efficiency : float
        With ``power_w``: the share of the electrical power that reaches the
        jet, between 0 and 1.
    initial_mass_kg : float
        The vehicle's mass at the start, in kg, for ``power_w`` and
        ``propellant_kg``.
    propellant_kg : float, optional
        Propellant on board, in kg. The flight may not spend more: the final
        mass must be at least ``initial_mass_kg - propellant_kg``. It needs a
        vehicle that carries its mass (``exhaust_velocity_ms`` or
        ``power_w``). Like any limit it has a price in the Pontryagin report,
        under the name "Propellant on board".
    model : SymbolicModel, optional
        The ballistic model the vehicle flies in, in the Earth-Moon rotating
        frame and its units. The default is the CR3BP. Pass
        :class:`~orbitect.models.bcr4bp.BCR4BP` to add the Sun; its
        ``sun_phase`` is then the Sun's angle at the moment of the starting
        state. The start is the same state either way, and the corridor's
        Jacobi constant is the Earth-Moon one, which the Sun goes on changing
        after the flight ends.

    Returns
    -------
    Problem
        Earth-Moon rotating frame, nondimensional.

    Raises
    ------
    ValueError
        If the orbit's starting state is inside the keepout sphere, the orbit
        belongs to another system, ``impulsive`` is combined with
        ``exhaust_velocity_ms``, or ``power_w`` is combined with either of
        those or with a cost other than the thrust energy.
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
    ballistic: SymbolicModel = cr3bp if model is None else model
    if getattr(ballistic, "mu", system.mu) != system.mu:
        raise ValueError(f"model must be of the {system.name} system")
    controlled: AccelerationControl | ThrustWithMass | ImpulsiveControl | PowerLimitedThrust
    controlled = AccelerationControl(ballistic)
    x0 = np.array(orbit.x0)
    if impulsive:
        if exhaust_velocity_ms is not None:
            raise ValueError(
                "instant burns carry no mass: their delta-v gives the propellant "
                "through the rocket equation exactly"
            )
        controlled = ImpulsiveControl(ballistic)
        a_max = float(units.velocity_to_nd(max_burn_ms * 1e-3, system))
    if exhaust_velocity_ms is not None:
        controlled = ThrustWithMass(
            ballistic,
            float(units.velocity_to_nd(exhaust_velocity_ms * 1e-3, system)),
            thrusters="single" if single_thruster else "per_axis",
        )
        x0 = np.append(x0, 1.0)
    electric = power_w is not None
    end_cost: EndCost | None = None
    tank: list[Constraint] = []
    if propellant_kg is not None:
        if exhaust_velocity_ms is None and power_w is None:
            raise ValueError(
                "a propellant limit needs a vehicle that carries its mass: "
                "give exhaust_velocity_ms or power_w"
            )
        if not 0.0 < propellant_kg < initial_mass_kg:
            raise ValueError("propellant_kg must be positive and less than initial_mass_kg")
        tank.append(propellant_on_board(propellant_kg / initial_mass_kg, initial_mass_kg))
    if power_w is not None:
        if impulsive or exhaust_velocity_ms is not None:
            raise ValueError(
                "an engine at constant power chooses its own exhaust velocity: "
                "leave out impulsive and exhaust_velocity_ms"
            )
        if cost not in (None, Cost.CONTROL_ENERGY):
            raise ValueError(
                "an engine at constant power spends propellant as thrust energy: "
                "the cost must be Cost.CONTROL_ENERGY"
            )
        if not (power_w > 0.0 and 0.0 < efficiency <= 1.0 and initial_mass_kg > 0.0):
            raise ValueError(
                "power_w and initial_mass_kg must be positive and efficiency between 0 and 1"
            )
        jet_wkg = power_w * efficiency / initial_mass_kg
        power = float(units.specific_power_to_nd(jet_wkg, system))
        floor = 0.0
        if exhaust_velocity_range_ms is not None:
            lowest, highest = exhaust_velocity_range_ms
            if not 0.0 < lowest < highest:
                raise ValueError(
                    "exhaust_velocity_range_ms must be two increasing positive values"
                )
            to_nd = float(units.velocity_to_nd(1e-3, system))
            floor = 2.0 * power / (highest * to_nd)
            a_max = min(a_max, 2.0 * power / (lowest * to_nd))
            if floor >= a_max:
                raise ValueError(
                    "the smallest thrust while firing, 2 P / highest exhaust velocity, "
                    "is not below the largest thrust allowed"
                )
        controlled = PowerLimitedThrust(ballistic, power, floor)
        x0 = np.append(x0, 1.0)
        if floor > 0.0:
            cost = Cost.END
            end_cost = EndCost("Propellant", lambda x: -x[6], "kg", factor=initial_mass_kg)
        else:
            cost = Cost.CONTROL_ENERGY
    elif exhaust_velocity_range_ms is not None:
        raise ValueError("exhaust_velocity_range_ms goes with power_w")
    return Problem(
        model=controlled,
        x0=x0,
        cost=cost or (Cost.DELTA_V if single_thruster else Cost.L1_CONTROL),
        control_lower=-a_max * np.ones(3),
        control_upper=a_max * np.ones(3),
        control_norm_max=a_max if (single_thruster or electric) and not impulsive else None,
        departure_window=window,
        tf_bounds=(
            float(units.days_to_nd(min_days, system)),
            float(units.days_to_nd(max_days, system)),
        ),
        path=tuple(path),
        terminal=(*terminal, *tank),
        end_cost=end_cost,
        scales=system,
    )
