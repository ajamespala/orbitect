"""Connections between periodic orbits along their manifolds.

The third Phase 4 gate is here: a transfer from an L1 Lyapunov orbit to an L2
Lyapunov orbit that needs no burn, found on a Poincaré section.
"""

import math

import numpy as np
import pytest

from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import PeriodicOrbit, load_orbit
from orbitect.orbits.connections import Connection, _leg, find_connections
from orbitect.orbits.manifolds import SphereRegion
from orbitect.orbits.poincare import Section
from orbitect.orbits.stability import floquet
from orbitect.propagate import propagate

from orbits_support import CR, MOON_CENTER

DAY = float(units.days_to_nd(1.0))
JACOBI = 3.15
SURFACE = SphereRegion("Moon surface", MOON_CENTER, 1737.4 / EARTH_MOON.LU_km)
THROUGH_MOON = Section(
    "x",
    EARTH_MOON.x_secondary,
    direction=1,
    keep=lambda state: bool(state[1] < 0.0),
    name="plane through the Moon",
)


def lyapunov(point: int, jacobi: float) -> PeriodicOrbit:
    """The Lyapunov orbit of a libration point with a given Jacobi constant."""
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
def orbits() -> dict[int, PeriodicOrbit]:
    """The L1 and L2 Lyapunov orbits with a Jacobi constant of 3.15."""
    return {point: lyapunov(point, JACOBI) for point in (1, 2)}


@pytest.fixture(scope="module")
def connections(orbits: dict[int, PeriodicOrbit]) -> list[Connection]:
    return find_connections(
        CR, orbits[1], orbits[2], THROUGH_MOON, duration=30.0 * DAY, stay_in=[SURFACE]
    )


def distance_to_orbit(orbit: PeriodicOrbit, state: np.ndarray) -> float:
    """Smallest distance in position from a state to an orbit, in km."""
    times = np.linspace(0.0, orbit.period, 4000)
    flown = propagate(CR, orbit.x0, (0.0, orbit.period), t_eval=times)
    nearest = np.linalg.norm(flown.x[:, :3] - state[:3], axis=1).min()
    return float(nearest * EARTH_MOON.LU_km)


# --- Gate 3 ------------------------------------------------------------------------


def test_the_two_orbits_share_a_jacobi_constant_with_both_gateways_open(
    orbits: dict[int, PeriodicOrbit],
) -> None:
    for orbit in orbits.values():
        assert orbit.jacobi == pytest.approx(JACOBI, abs=1e-10)
    assert orbits[1].period_days == pytest.approx(12.61, abs=0.01)
    assert orbits[2].period_days == pytest.approx(15.16, abs=0.01)
    # Below the Jacobi constant of L2, 3.1722, so the way past both points is open.
    points = CR.lagrange_points()
    at_l2 = float(CR.jacobi_constant(np.concatenate([points[1], np.zeros(3)])))
    assert JACOBI < at_l2 == pytest.approx(3.17216, abs=1e-5)


@pytest.mark.slow
def test_gate_a_free_transfer_from_an_l1_to_an_l2_lyapunov_orbit(
    orbits: dict[int, PeriodicOrbit], connections: list[Connection]
) -> None:
    # Two transfers that stay clear of the Moon. A third passes 124 km from its
    # center and is left out by the surface.
    assert len(connections) == 2
    for found in connections:
        assert found.is_free()
        # The legs meet at the section to a millimetre and a tenth of a
        # micrometre per second. Measured: 0.08 and 0.11 mm, 4 and 8 nanometres
        # per second, which is the integrator's rounding over 28 days.
        assert found.position_gap_km < 1e-6
        assert found.delta_v_ms < 1e-7
        assert np.abs(found.mismatch).max() < 1e-10
        # On the plane through the Moon, below it, heading outward.
        assert found.section_out[0] == EARTH_MOON.x_secondary
        assert found.section_out[1] < 0.0 < found.section_out[3]
        # Both ends are a few tens of km from their orbits (the step is 20 km at
        # each orbit's stored state) and carry their Jacobi constant.
        assert 5.0 < distance_to_orbit(orbits[1], found.start) < 60.0
        assert 5.0 < distance_to_orbit(orbits[2], found.end) < 60.0
        # Each start is trimmed in speed to its orbit's own Jacobi constant.
        for state in (found.start, found.end, found.section_out):
            assert float(CR.jacobi_constant(state)) == pytest.approx(JACOBI, abs=1e-10)
        assert 0.0 <= found.departure_phase < orbits[1].period
        assert 0.0 <= found.arrival_phase < orbits[2].period

    flights = sorted(found.flight_days for found in connections)
    assert flights == pytest.approx([28.22, 28.28], abs=0.02)
    # Twelve days to the section and sixteen on from it.
    assert connections[0].time_out / DAY == pytest.approx(12.3, abs=0.1)
    assert connections[0].time_in / DAY == pytest.approx(15.9, abs=0.1)
    passes = sorted(
        float(np.linalg.norm(found.section_out[:3] - MOON_CENTER) * EARTH_MOON.LU_km)
        for found in connections
    )
    assert passes == pytest.approx([19_170.0, 30_644.0], abs=5.0)


@pytest.mark.slow
def test_gate_the_transfer_flown_in_one_piece_arrives(
    orbits: dict[int, PeriodicOrbit], connections: list[Connection]
) -> None:
    # Keep only the start, 20 km from the L1 orbit, and fly it for 28 days with
    # no burn and no use of the arrival leg.
    for found in connections:
        flown = found.fly(CR)
        assert flown.t[-1] == pytest.approx(found.flight_time)
        assert np.ptp(CR.jacobi_constant(flown.x)) < 1e-10
        # It ends within a kilometre of where the arrival leg ends, beside the
        # L2 orbit. Measured 16 m and 70 m.
        miss_km = np.linalg.norm(flown.x[-1, :3] - found.end[:3]) * EARTH_MOON.LU_km
        assert miss_km < 1.0
        assert distance_to_orbit(orbits[2], flown.x[-1]) < 60.0
        # It never comes near the Moon's surface.
        nearest = np.linalg.norm(flown.x[:, :3] - MOON_CENTER, axis=1).min() * EARTH_MOON.LU_km
        assert nearest > 19_000.0


@pytest.mark.slow
def test_summary_and_text(connections: list[Connection]) -> None:
    found = connections[0]
    summary = found.summary()
    assert summary["free"] is True
    assert summary["flight_days"] == pytest.approx(found.flight_days)
    assert summary["days_to_section"] == pytest.approx(found.time_out / DAY)
    assert summary["delta_v_ms"] < 1e-7
    assert len(summary["section_state"]) == 6
    assert str(found).startswith("free transfer in 28.")
    assert not found.is_free(tolerance_ms=1e-13)


# --- How it is found ---------------------------------------------------------------


@pytest.mark.parametrize("stable", [False, True])
def test_leg_derivatives_match_finite_differences(
    orbits: dict[int, PeriodicOrbit], stable: bool
) -> None:
    # The derivative of a leg's crossing with respect to the phase it starts
    # from comes from the state transition matrix and the model's Jacobian.
    orbit = orbits[2] if stable else orbits[1]
    leg = _leg(CR, orbit, stable, -1 if stable else 1, 20.0, None)
    phase = 0.55 * orbit.period
    step = 1e-6
    begin, slope = leg.start(phase)
    ahead, _ = leg.start(phase + step)
    behind, _ = leg.start(phase - step)
    # The derivative leaves out the small trim of the start's speed that puts it
    # on the orbit's Jacobi constant, which is of the size of the step off the
    # orbit, 5e-5. Newton's method does not need it: the mismatch it drives to
    # zero is exact.
    np.testing.assert_allclose(slope, (ahead - behind) / (2.0 * step), rtol=1e-3, atol=1e-6)

    here = leg.crossing(phase, THROUGH_MOON, 30.0 * DAY, 1, [])
    up = leg.crossing(phase + step, THROUGH_MOON, 30.0 * DAY, 1, [])
    down = leg.crossing(phase - step, THROUGH_MOON, 30.0 * DAY, 1, [])
    assert here is not None and up is not None and down is not None
    numeric = (up[0].state - down[0].state) / (2.0 * step)
    assert np.abs(here[1] - numeric).max() < 2e-3 * np.abs(numeric).max()
    np.testing.assert_allclose(here[2], begin)


@pytest.mark.slow
def test_a_smaller_step_off_the_orbits_takes_longer(
    orbits: dict[int, PeriodicOrbit], connections: list[Connection]
) -> None:
    # An exact connection takes forever: it leaves and arrives only in the limit.
    # Start and end four times closer to the orbits, and the transfer is longer
    # by the time each orbit takes to grow a deviation fourfold.
    closer = find_connections(
        CR,
        orbits[1],
        orbits[2],
        THROUGH_MOON,
        duration=40.0 * DAY,
        offset_km=5.0,
        samples=60,
        candidates=2,
        stay_in=[SURFACE],
    )
    assert len(closer) == 2
    assert all(found.is_free() for found in closer)
    extra = 0.0
    for orbit in orbits.values():
        growth = floquet(CR, orbit.x0, orbit.period, directions=False).growth
        extra += orbit.period * math.log(4.0) / math.log(growth)
    longer = min(found.flight_time for found in closer) - min(
        found.flight_time for found in connections
    )
    assert longer == pytest.approx(extra, rel=0.02)
    assert extra / DAY == pytest.approx(5.3, abs=0.1)
    # The same two transfers: they cross the section at the same points.
    here = sorted(found.section_out[1] for found in connections)
    there = sorted(found.section_out[1] for found in closer)
    np.testing.assert_allclose(there, here, atol=1e-6)


# --- With and without constraints, and where there is no free transfer -----------


def test_the_keepout_sphere_leaves_no_transfer(orbits: dict[int, PeriodicOrbit]) -> None:
    # Both transfers pass 19,000 to 31,000 km from the Moon, and the L1 orbit
    # itself lies inside a 62,112 km sphere.
    keepout = SphereRegion("Lunar keepout", MOON_CENTER, 62_112.0 / EARTH_MOON.LU_km)
    assert (
        find_connections(
            CR,
            orbits[1],
            orbits[2],
            THROUGH_MOON,
            duration=30.0 * DAY,
            samples=20,
            stay_in=[keepout],
        )
        == []
    )


def test_orbits_with_different_jacobi_constants_need_a_burn(
    orbits: dict[int, PeriodicOrbit],
) -> None:
    # Arrive instead at the L2 orbit with a Jacobi constant of 3.16. The two
    # manifolds can be brought together in position but not in velocity, and the
    # result says what joining them costs.
    other = lyapunov(2, 3.16)
    found = find_connections(
        CR,
        orbits[1],
        other,
        THROUGH_MOON,
        duration=30.0 * DAY,
        samples=40,
        candidates=1,
        max_iterations=8,
        stay_in=[SURFACE],
    )
    assert len(found) == 1
    best = found[0]
    assert not best.is_free()
    assert "transfer with" in str(best)
    assert best.summary()["free"] is False
    # Changing the Jacobi constant by 0.01 at the speed of the crossing takes at
    # least 11 m/s. The closest approach of the two manifolds has 56 m/s and a
    # 50 km gap: a place to start an optimizer from, not a transfer.
    speed = float(np.linalg.norm(best.section_out[3:]))
    energy_only = 1e3 * float(units.velocity_to_kms(0.01 / (2.0 * speed)))
    assert energy_only == pytest.approx(11.5, abs=1.0)
    assert best.delta_v_ms > energy_only
    assert best.delta_v_ms == pytest.approx(55.0, abs=10.0)


def test_bad_requests_are_refused(orbits: dict[int, PeriodicOrbit]) -> None:
    stable = load_orbit("distant_retrograde")
    with pytest.raises(ValueError, match="no single growing direction"):
        find_connections(CR, stable, orbits[2], THROUGH_MOON, duration=1.0)
    with pytest.raises(ValueError, match="duration"):
        find_connections(CR, orbits[1], orbits[2], THROUGH_MOON, duration=0.0)
    with pytest.raises(ValueError, match="samples"):
        find_connections(CR, orbits[1], orbits[2], THROUGH_MOON, duration=1.0, samples=2)
    # A flight too short to reach the section finds nothing.
    assert (
        find_connections(CR, orbits[1], orbits[2], THROUGH_MOON, duration=1.0 * DAY, samples=6)
        == []
    )
