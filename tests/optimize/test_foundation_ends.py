"""The new problem features at both ends: a direct escape and a long low-energy coast.

The direct end is the reference escape from the L2 halo, with the keepout
sphere, with and without the vehicle's mass. The low-energy end is a 0.5 m/s
departure without the sphere that coasts for months, again with and without the
mass. Collocation does not yet refine such a flight (an open problem in the
roadmap), so there the extra states are tested where they can be: flown by the
propagator along the scan's own trajectory.
"""

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.extended import Extended, Total
from orbitect.models.smooth import smooth_step
from orbitect.optimize import Cost, EndCost, burn_coast_guess, scan_burns, solve, state_limit
from orbitect.orbits.catalog import load_orbit
from orbitect.propagate import propagate_control
from orbitect.verify.benchmarks import escape_problem
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

MOON_X = 1.0 - EARTH_MOON.mu
# Two posings of one optimum, each on its own refined mesh: refinement places
# thrust switches to a thousandth of the flight.
REFINED_MESH_COST_RTOL = 1e-3
DAYS = float(units.time_to_days(1.0, EARTH_MOON))


def time_within(km: float, name: str) -> Total:
    """Days spent within ``km`` of the Moon's center, as a smooth total."""
    reach = float(units.length_to_nd(km, EARTH_MOON))

    def rate(t: object, x: list, u: object, paid: object, constants: object) -> object:
        squared = (x[0] - MOON_X) ** 2 + x[1] ** 2 + x[2] ** 2
        # One inside, zero outside, over a band a few percent of the radius wide.
        return smooth_step(reach * reach - squared, 0.05 * reach * reach)

    return Total(name, rate, "days", DAYS)


def test_direct_end_with_mass_minimizing_propellant_itself_gives_the_fuel_cost_answer() -> None:
    # 102.9 kg of 1,000 at 3,000 m/s, found by minimizing per-axis thrust. The
    # same flight posed as "end with the most mass" must find the same number.
    plain = escape_problem(exhaust_velocity_ms=3000.0)
    fuel = solve(plain, burn_coast_guess(plain), mesh=30, method="radau")
    assert fuel.success
    # A cost at the end has no price on flight time, so the flight is capped
    # at the fuel answer's own duration.
    propellant = EndCost("Propellant", lambda x: -x[6], "of the initial mass")
    posed = plain.replace(
        cost=Cost.END, end_cost=propellant, tf_bounds=(plain.tf_bounds[0], float(fuel.t[-1]))
    )
    end = solve(posed, fuel.as_guess(), mesh=fuel.mesh, method="radau", warm_start=True)
    assert end.success
    assert end.propellant_fraction == pytest.approx(
        fuel.propellant_fraction, rel=REFINED_MESH_COST_RTOL
    )
    assert 1000.0 * end.propellant_fraction == pytest.approx(102.9, abs=0.2)
    assert end.measures()["minimized"] == "Propellant"
    assert feasibility_report(end).passed
    report = pontryagin_report(end)
    assert report.passed, str(report)
    # The costate of the mass ends at the cost's own slope, minus one.
    assert report.costate[-1, 6] == pytest.approx(-1.0, abs=1e-6)


@pytest.mark.slow
def test_direct_end_a_budget_on_time_near_the_moon_is_met_and_priced() -> None:
    # The reference escape, mass-agnostic, spends 8.4 days within 100,000 km of
    # the Moon. Allowed 80% of that it must leave faster, and pays for it.
    plain = escape_problem()
    model = Extended(model=plain.model, totals=(time_within(100000.0, "Time near the Moon"),))
    base = plain.replace(model=model, x0=model.start(plain.x0))
    free = solve(base, burn_coast_guess(base), mesh=30, method="radau")
    assert free.success
    # Carrying a total that nothing limits leaves the answer where it was.
    assert free.delta_v_ms == pytest.approx(264.6, abs=0.5)
    near_days = free.measures()["total: Time near the Moon [days]"]
    assert near_days == pytest.approx(8.4, abs=0.2)
    assert feasibility_report(free).passed and pontryagin_report(free).passed

    budget = 0.8 * float(free.end_state[6])
    limited = base.replace(
        terminal=(*base.terminal, state_limit(model, "Time near the Moon", upper=budget))
    )
    held = solve(limited, free.as_guess(), mesh=30, method="radau")
    assert held.success
    assert held.end_state[6] == pytest.approx(budget, abs=1e-7)
    assert held.cost > free.cost * 1.05
    flown = feasibility_report(held)
    assert flown.passed, str(flown)
    assert flown["Time near the Moon: margin at the end"].passed
    report = pontryagin_report(held)
    assert report.passed, str(report)
    price = report.price("Time near the Moon")
    assert price.active == "at the end" and price.unit == "m/s per days"
    # A day more near the Moon would save tens of metres per second.
    assert 20.0 < price.value < 500.0
    # The total's costate is that price, constant along the flight.
    assert np.ptp(report.costate[:, 6]) < 1e-6 * abs(report.costate[:, 6]).max()


@pytest.mark.slow
@pytest.mark.parametrize("exhaust_velocity_ms", [None, 3000.0])
def test_low_energy_end_extra_states_ride_along_a_months_long_coast(
    exhaust_velocity_ms: float | None,
) -> None:
    # No keepout sphere: a 0.5 m/s burn, then months of unpowered flight. The
    # same control is flown with and without a total and a clock attached.
    vehicle: dict = {"keepout_km": None, "max_days": 150.0, "single_thruster": True}
    if exhaust_velocity_ms is not None:
        vehicle["exhaust_velocity_ms"] = exhaust_velocity_ms
    plain = escape_problem(**vehicle)
    ms = float(units.velocity_to_nd(1e-3))
    waits = np.linspace(0.0, load_orbit("halo_l2_southern").period, 8, endpoint=False)
    scan = scan_burns(plain, [0.5 * ms], waits)
    assert scan.arrivals()
    guess = scan.guess(scan.cheapest())
    assert float(units.time_to_days(guess.t[-1] - guess.t[0], EARTH_MOON)) > 60.0

    model = Extended(
        model=plain.model,
        totals=(time_within(62112.0, "Time inside the keepout zone"),),
        clock=True,
    )
    n = plain.model.state_dim
    t, x = propagate_control(plain.model, guess.x[0], guess.t, guess.u)
    _, extended = propagate_control(
        model, model.start(guess.x[0], t0=guess.t[0]), guess.t, guess.u
    )
    # The halo multiplies a difference tenfold every 24 days, and the two
    # flights take different integrator steps. Compare over the first month,
    # where rounding has grown a thousandfold at most.
    month = t - t[0] <= 30.0 / DAYS
    np.testing.assert_allclose(extended[month, :n], x[month], atol=1e-7)
    # The clock keeps the time, and the total matches a direct count of the
    # days the plain flight spends inside the zone over that month.
    np.testing.assert_allclose(extended[:, -1], t, atol=1e-9)
    reach = float(units.length_to_nd(62112.0, EARTH_MOON))
    distance = np.linalg.norm(x[month, :3] - [MOON_X, 0.0, 0.0], axis=1)
    inside = smooth_step(reach**2 - distance**2, 0.05 * reach**2)
    counted = float(np.trapezoid(inside, t[month]))
    at_month = extended[month, -2][-1]
    assert counted > 1.0 / DAYS
    assert at_month == pytest.approx(counted, rel=2e-2)
    if exhaust_velocity_ms is not None:
        # The mass is where the inner model keeps it, and 0.17 kg was spent.
        assert model.mass_index == 6
        assert 1000.0 * (1.0 - extended[-1, 6]) == pytest.approx(0.17, abs=0.02)
