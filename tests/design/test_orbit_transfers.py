"""Transfers from one periodic orbit to another, direct and low-energy."""

import numpy as np
import pytest

from orbitect.apps.orbit_transfers import (
    CircularOrbit,
    descent_seeds,
    design_transfer,
    manifold_seeds,
    optimize_descent,
    orbit_tables,
    refine_two_burn,
    scan_two_burn,
    two_burn_arc,
)
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.models.extended import Extended
from orbitect.models.thrust import ImpulsiveControl
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import PeriodicOrbit, load_orbit
from orbitect.orbits.poincare import Section
from orbitect.propagate import propagate
from orbitect.verify.feasibility import feasibility_report
from orbitect.verify.pontryagin import pontryagin_report

CR = CR3BP(EARTH_MOON.mu)
DAY = float(units.days_to_nd(1.0))
TO_MS = 1e3 * float(units.velocity_to_kms(1.0))
MOON = np.array([1.0 - EARTH_MOON.mu, 0.0, 0.0])
LOW_LUNAR = CircularOrbit(1737.4 + 100.0, "Low lunar orbit")
THROUGH_MOON = Section(
    "x", EARTH_MOON.x_secondary, direction=1, keep=lambda state: bool(state[1] < 0.0)
)


def lyapunov(point: int, jacobi: float = 3.15) -> PeriodicOrbit:
    family = compute_family(
        "lyapunov",
        libration_point=point,
        max_members=60,
        stability=False,
        stop=lambda x0, period: bool(float(CR.jacobi_constant(x0)) < jacobi - 0.01),
    )
    (orbit,) = family.at(jacobi=jacobi)
    return orbit


@pytest.fixture(scope="module")
def pair() -> tuple[PeriodicOrbit, PeriodicOrbit]:
    """The L1 and L2 Lyapunov orbits with a Jacobi constant of 3.15."""
    return lyapunov(1), lyapunov(2)


def test_the_two_point_solver_recovers_a_known_coast() -> None:
    # A stretch of the halo itself: from its start to where it is two days
    # later. Started from a velocity that is 2% off, Newton's method finds the
    # halo's own velocity.
    halo = load_orbit("halo_l2_southern")
    later = propagate(CR, halo.x0, (0.0, 2.0 * DAY)).x[-1]
    found = two_burn_arc(CR, halo.x0, later[:3], 2.0 * DAY, 1.02 * halo.x0[3:])
    assert found is not None
    np.testing.assert_allclose(found, halo.x0[3:], atol=1e-8)
    # A place that cannot be reached in the time: no answer, not a wrong one.
    assert two_burn_arc(CR, halo.x0, [5.0, 5.0, 5.0], 0.01 * DAY, halo.x0[3:]) is None


def test_orbit_tables_follow_the_orbit_through_its_fast_pass() -> None:
    nrho = load_orbit("nrho_9_2_l2_southern")
    tables = orbit_tables(CR, nrho)
    times = np.linspace(-0.4 * nrho.period, 1.4 * nrho.period, 37)
    for when in times:
        flown = propagate(CR, nrho.x0, (0.0, float(when))).x[-1] if when else nrho.x0
        tabled = np.array([float(table(when)) for table in tables])
        # Positions to a kilometre and velocities to a centimetre per second,
        # perilune included.
        assert np.abs(tabled[:3] - flown[:3]).max() * EARTH_MOON.LU_km < 1.0
        assert np.abs(tabled[3:] - flown[3:]).max() * TO_MS < 0.01


def test_instant_burns_take_constants_and_a_clock_but_no_totals() -> None:
    model = Extended(model=ImpulsiveControl(CR), constants={"Arrival point": 0.3}, clock=True)
    assert model.impulsive and model.state_dim == 8
    kick = model.kick_matrix
    assert kick.shape == (8, 3)
    np.testing.assert_array_equal(kick[:6], ImpulsiveControl(CR).kick_matrix)
    assert not kick[6:].any()
    x = model.start(load_orbit("halo_l2_southern").x0, t0=1.0)
    rate = model.rhs(0.0, x, np.zeros(3))
    np.testing.assert_allclose(rate[:6], CR.rhs(1.0, x[:6]), rtol=1e-14)
    assert rate[6:].tolist() == [0.0, 1.0]
    from orbitect.models.extended import Total

    with pytest.raises(ValueError, match="not totals"):
        Extended(model=ImpulsiveControl(CR), totals=(Total("t", lambda *a: 1.0),))


@pytest.mark.slow
def test_gate_a_transfer_between_libration_point_orbits_both_ways(
    pair: tuple[PeriodicOrbit, PeriodicOrbit],
) -> None:
    # L1 Lyapunov to L2 Lyapunov at one Jacobi constant: a direct route in six
    # days for a burn at each end, and a free one along the manifolds in four
    # weeks, with propellant and flight time for each.
    first, second = pair
    trade = design_transfer(
        first,
        second,
        flight_days=(6.0,),
        points=6,
        section=THROUGH_MOON,
        mass_kg=1000.0,
        floor_km=LOW_LUNAR.radius_km,
    )
    assert trade.complete
    (direct,) = trade.of_kind("direct")
    assert direct.flyable and direct.optimal
    assert direct.flight_days == pytest.approx(6.0, abs=1e-6)
    # Refining over where to leave and where to arrive lowers the scan's best coast.
    assert direct.delta_v_ms < direct.seed_delta_v_ms
    assert direct.delta_v_ms == pytest.approx(144.4, abs=1.0)
    assert direct.propellant_kg == pytest.approx(45.0, abs=0.5)
    solution = direct.solution
    assert len(solution.burns()) == 2
    # The end state is on the second orbit, at the arrival point the solver chose.
    arrived = float(solution.x[0, 6])
    there = propagate(CR, second.x0, (0.0, arrived)).x[-1] if arrived else second.x0
    assert np.abs(solution.end_state[:3] - there[:3]).max() * EARTH_MOON.LU_km < 1.0
    assert feasibility_report(solution)["On the second orbit, x"].passed
    assert pontryagin_report(solution)["Transversality: values chosen at the start"].passed

    free = trade.of_kind("low-energy")
    assert len(free) == 2
    for option in free:
        assert option.delta_v_ms < 1e-3 and option.flyable and option.burns == 0
        assert option.flight_days == pytest.approx(28.25, abs=0.1)
        assert option.propellant_kg == pytest.approx(0.0, abs=1e-6)
    # One trade: time buys delta-v down to nothing.
    summary = trade.summary()
    assert summary["direct_flight_days"] < summary["low_energy_flight_days"]
    assert summary["direct_delta_v_ms"] > summary["low_energy_delta_v_ms"]
    assert summary["all_checks_passed"] is True
    assert [row["kind"] for row in trade.rows()] == ["direct", "low-energy", "low-energy"]


def test_a_scan_maps_two_burn_coasts_and_stops_on_time(
    pair: tuple[PeriodicOrbit, PeriodicOrbit],
) -> None:
    first, second = pair
    scan = scan_two_burn(CR, first, second, [6.0 * DAY], points=3)
    assert scan.complete and np.isfinite(scan.delta_v).sum() >= 6
    best = scan.best(0)
    assert best is not None and best is scan.best()
    # Each coast really joins the two orbits: flown, it ends at its arrival point.
    flown = propagate(CR, best.start, (0.0, best.flight_time)).x[-1]
    there = propagate(CR, second.x0, (0.0, best.arrival)).x[-1] if best.arrival else second.x0
    assert np.abs(flown[:3] - there[:3]).max() * EARTH_MOON.LU_km < 0.01
    np.testing.assert_allclose(best.burns[1], there[3:] - flown[3:], atol=1e-7)
    rows = scan.rows()
    assert len(rows) == len(scan.arcs)
    assert rows[0]["delta_v_ms"] == pytest.approx(
        rows[0]["first_burn_ms"] + rows[0]["second_burn_ms"]
    )
    cut = scan_two_burn(CR, first, second, [6.0 * DAY], points=3, max_seconds=1e-3)
    # The clock is checked after each departure point, so one row may be there.
    assert not cut.complete and np.isnan(cut.delta_v).any()
    # Without refinement the trade is the scan's coasts as found.
    quick = design_transfer(first, second, flight_days=(6.0,), points=3, refine=False)
    (option,) = quick.options
    assert option.kind == "direct" and option.flyable is None and "not refined" in option.note
    assert option.delta_v_ms == pytest.approx(best.delta_v * TO_MS)
    assert quick.summary()["all_checks_passed"] is None


@pytest.mark.slow
def test_refinement_frees_where_to_leave_and_arrive(
    pair: tuple[PeriodicOrbit, PeriodicOrbit],
) -> None:
    first, second = pair
    seed = scan_two_burn(CR, first, second, [6.0 * DAY], points=6).best()
    assert seed is not None
    solution = refine_two_burn(CR, first, second, seed)
    assert solution.success and solution.delta_v < seed.delta_v
    # Both ends moved from the scan's grid points.
    assert abs(solution.departure_phase) > 1e-3
    assert abs(solution.x[0, 6] - seed.arrival) > 1e-3
    assert feasibility_report(solution).passed and pontryagin_report(solution).passed


def test_a_circular_orbit_is_three_end_conditions() -> None:
    radius = LOW_LUNAR.radius_km / EARTH_MOON.LU_km
    speed = np.sqrt(EARTH_MOON.mu / radius)
    # A polar circular orbit about the Moon, seen in the rotating frame.
    position = MOON + np.array([0.0, 0.0, radius])
    still = np.array([speed, 0.0, 0.0])
    state = np.concatenate([position, still - np.cross([0.0, 0.0, 1.0], position - MOON)])
    for condition in LOW_LUNAR.conditions(CR, EARTH_MOON):
        assert condition.value(state) == pytest.approx(0.0, abs=1e-12)
        assert condition.margin(state) == pytest.approx(0.0, abs=1e-6)
    # Ten kilometres high, or ten metres per second fast, shows in the margins.
    high = state.copy()
    high[2] += 10.0 / EARTH_MOON.LU_km
    radius_row, _, speed_row = LOW_LUNAR.conditions(CR, EARTH_MOON)
    assert radius_row.margin(high) == pytest.approx(-10.0, rel=1e-6)
    fast = state.copy()
    fast[3] += 10.0 / TO_MS
    assert speed_row.margin(fast) == pytest.approx(-10.0, rel=1e-6)


def test_descents_from_the_gateway_orbit_reach_low_lunar_orbit() -> None:
    nrho = load_orbit("nrho_9_2_l2_southern")
    seeds = descent_seeds(CR, nrho, LOW_LUNAR, points=4)
    assert len(seeds) >= 3
    for seed in seeds:
        # Flown, the coast's closest pass is at the target radius and the second
        # burn leaves the vehicle on a circular orbit there.
        end = propagate(CR, seed.start, (0.0, seed.flight_time), rtol=1e-12, atol=1e-13).x[-1]
        assert np.linalg.norm(end[:3] - MOON) * EARTH_MOON.LU_km == pytest.approx(
            LOW_LUNAR.radius_km, abs=1e-3
        )
        after = np.concatenate([end[:3], end[3:] + seed.burns[1]])
        for condition in LOW_LUNAR.conditions(CR, EARTH_MOON):
            assert abs(condition.margin(after)) < 1e-2
        # A small burn to drop the pass and about 650 m/s to stay: the published
        # range for this transfer is 650 to 750 m/s.
        first, second = (np.linalg.norm(burn) * TO_MS for burn in seed.burns)
        assert first < 100.0 and 630.0 < second < 670.0
        assert 660.0 < seed.delta_v * TO_MS < 750.0
        assert 0.5 < seed.flight_time / DAY < 6.0


@pytest.mark.slow
def test_a_descent_optimized_by_shooting_is_cheaper_and_still_arrives() -> None:
    nrho = load_orbit("nrho_9_2_l2_southern")
    seeds = descent_seeds(CR, nrho, LOW_LUNAR, points=8)
    seed = max(seeds, key=lambda arc: arc.delta_v)
    best = optimize_descent(CR, nrho, LOW_LUNAR, seed)
    assert best.delta_v <= seed.delta_v
    assert best.closest_km == pytest.approx(LOW_LUNAR.radius_km, abs=1e-3)
    trade = design_transfer(nrho, LOW_LUNAR, points=4, mass_kg=1000.0, refine=False)
    assert trade.options and all(option.flyable for option in trade.options)
    assert all(option.optimal is None for option in trade.options)
    cheapest = trade.cheapest()
    assert 660.0 < cheapest.delta_v_ms < 700.0 and 180.0 < cheapest.propellant_kg < 210.0
    days = [option.flight_days for option in trade.options]
    assert days == sorted(days)


def test_manifold_seeds_leave_for_almost_nothing() -> None:
    halo, butterfly = load_orbit("halo_l2_southern"), load_orbit("butterfly_northern")
    seeds = manifold_seeds(
        CR,
        halo,
        butterfly,
        duration=45.0 * DAY,
        starts=6,
        offset_km=300.0,
        near_km=8000.0,
        floor_km=LOW_LUNAR.radius_km,
    )
    assert seeds
    costs = [seed.delta_v for seed in seeds]
    assert costs == sorted(costs)
    for seed in seeds:
        # The first "burn" is the step off the orbit, metres per second; the
        # second is the whole cost, and here it is hundreds.
        first, second = (np.linalg.norm(burn) * TO_MS for burn in seed.burns)
        assert first < 5.0 and second > 100.0
        assert seed.flight_time > 20.0 * DAY and seed.closest_km >= LOW_LUNAR.radius_km
    # A stable orbit has nothing to leave along.
    with pytest.raises(ValueError):
        manifold_seeds(CR, butterfly, halo, duration=10.0 * DAY, starts=4)


def test_a_stable_orbit_is_not_searched_for_manifolds_and_says_so() -> None:
    # The butterfly is stable: no manifold to arrive along. The search skips it,
    # keeps the direct routes and says why in a row and in the trade's notes.
    halo, butterfly = load_orbit("halo_l2_southern"), load_orbit("butterfly_northern")
    trade = design_transfer(
        halo, butterfly, flight_days=(3.0,), points=3, section=THROUGH_MOON, refine=False
    )
    (skipped,) = trade.of_kind("low-energy: not searched")
    assert "butterfly_northern is stable" in skipped.note
    assert np.isnan(skipped.delta_v_ms) and np.isnan(skipped.flight_days)
    assert trade.notes and "not searched" in trade.notes[0]
    assert trade.summary()["notes"] == list(trade.notes)
    assert not trade.of_kind("low-energy")
    # The skipped row is last and never the cheapest.
    assert trade.options[-1] is skipped
    assert np.isfinite(trade.cheapest().delta_v_ms)
    assert trade.rows()[-1]["kind"] == "low-energy: not searched"
