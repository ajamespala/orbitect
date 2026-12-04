"""Poincaré sections: crossings of a plane, their sensitivity, and manifold cuts."""

import math

import numpy as np
import pytest

from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.atlas import compute_family
from orbitect.orbits.catalog import PeriodicOrbit, load_orbit
from orbitect.orbits.manifolds import SphereRegion, manifold
from orbitect.orbits.poincare import Section, crossings, cut_manifold, first_crossing
from orbitect.propagate import propagate

from orbits_support import CR, MOON_CENTER

HALO = load_orbit("halo_l2_southern")


class Spring:
    """x'' = -x. From (1, 0) the motion is (cos t, -sin t)."""

    state_dim = 2

    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0]])

    def jacobian(self, t: float, x: np.ndarray) -> np.ndarray:
        return np.array([[0.0, 1.0], [-1.0, 0.0]])


# --- Sections and crossings --------------------------------------------------------


def test_section_names_its_component() -> None:
    assert Section("x", 0.5).index == 0
    assert Section("vy", 0.0).index == 4
    assert Section(1, 0.0).index == 1
    assert Section("y", 0.2).offset([0.0, 0.5, 0.0]) == pytest.approx(0.3)
    with pytest.raises(ValueError, match="unknown axis"):
        Section("w", 0.0)
    with pytest.raises(ValueError, match="direction"):
        Section("x", 0.0, direction=2)


def test_crossings_of_a_spring_fall_at_the_exact_times() -> None:
    # x = cos t crosses zero falling at pi/2 and rising at 3 pi/2, every turn.
    both = crossings(Spring(), [1.0, 0.0], Section(0, 0.0), 4.0 * math.pi)
    times = np.array([found.time for found in both])
    np.testing.assert_allclose(times, [0.5 * math.pi, 1.5 * math.pi, 2.5 * math.pi, 3.5 * math.pi])
    np.testing.assert_allclose([found.state[1] for found in both], [-1, 1, -1, 1], atol=1e-10)
    rising = crossings(Spring(), [1.0, 0.0], Section(0, 0.0, direction=1), 4.0 * math.pi)
    np.testing.assert_allclose([found.time for found in rising], [1.5 * math.pi, 3.5 * math.pi])
    falling = crossings(Spring(), [1.0, 0.0], Section(0, 0.0, direction=-1), 4.0 * math.pi)
    np.testing.assert_allclose([found.time for found in falling], [0.5 * math.pi, 2.5 * math.pi])
    # A filter on the crossing's state: keep only those moving up.
    kept = Section(0, 0.0, keep=lambda state: bool(state[1] > 0.0))
    assert len(crossings(Spring(), [1.0, 0.0], kept, 4.0 * math.pi)) == 2


def test_direction_keeps_its_forward_sense_on_a_backward_flight() -> None:
    # Flown backward from (1, 0), x reaches zero at t = -pi/2 where, in forward
    # time, it is rising.
    back = crossings(Spring(), [1.0, 0.0], Section(0, 0.0, direction=1), -2.0 * math.pi)
    np.testing.assert_allclose([found.time for found in back], [-0.5 * math.pi])
    assert back[0].state[1] == pytest.approx(1.0)
    falling = crossings(Spring(), [1.0, 0.0], Section(0, 0.0, direction=-1), -2.0 * math.pi)
    np.testing.assert_allclose([found.time for found in falling], [-1.5 * math.pi])


def test_a_flight_that_starts_on_the_plane_does_not_count_its_start() -> None:
    found = crossings(Spring(), [0.0, 1.0], Section(0, 0.0), 1.5 * math.pi)
    np.testing.assert_allclose([item.time for item in found], [math.pi])


def test_first_crossing_picks_one_and_gives_up_cleanly() -> None:
    section = Section(0, 0.0)
    second = first_crossing(Spring(), [1.0, 0.0], section, 10.0, crossing=2)
    assert second is not None
    assert second.time == pytest.approx(1.5 * math.pi)
    assert second.state[0] == 0.0
    assert second.sensitivity is None
    assert first_crossing(Spring(), [1.0, 0.0], section, 1.0) is None
    assert first_crossing(Spring(), [1.0, 0.0], section, 10.0, crossing=9) is None
    with pytest.raises(ValueError, match="crossing"):
        first_crossing(Spring(), [1.0, 0.0], section, 10.0, crossing=0)


def test_crossing_sensitivity_of_a_spring_is_exact() -> None:
    # On the plane x = 0 the only free coordinate is v, and energy fixes it:
    # v = -sqrt(x0^2 + v0^2) at the first crossing. So dv/dx0 = -x0/r, dv/dv0 = -v0/r.
    start = np.array([0.8, 0.3])
    found = first_crossing(Spring(), start, Section(0, 0.0), 5.0, sensitivity=True)
    assert found is not None and found.sensitivity is not None
    radius = float(np.hypot(*start))
    np.testing.assert_allclose(found.sensitivity[0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(found.sensitivity[1], -start / radius, rtol=1e-9)


def test_crossing_sensitivity_matches_finite_differences_in_the_cr3bp() -> None:
    # The halo's return to the x-z plane at perilune, from a tenth of a period
    # after apolune. Starting off the plane keeps the crossing the same one for
    # every nudged start.
    section = Section("y", 0.0)
    start = propagate(CR, HALO.x0, (0.0, 0.1 * HALO.period)).x[-1]
    found = first_crossing(CR, start, section, 0.7 * HALO.period, sensitivity=True)
    assert found is not None and found.sensitivity is not None
    assert found.time == pytest.approx(0.4 * HALO.period, rel=1e-9)
    step = 1e-7
    numeric = np.empty((6, 6))
    for k in range(6):
        shift = np.zeros(6)
        shift[k] = step
        ahead = first_crossing(CR, start + shift, section, 0.7 * HALO.period)
        behind = first_crossing(CR, start - shift, section, 0.7 * HALO.period)
        assert ahead is not None and behind is not None
        numeric[:, k] = (ahead.state - behind.state) / (2.0 * step)
    # Entries reach 2,000 at this close pass of the Moon. Measured 3e-7 relative.
    scale = np.abs(found.sensitivity).max()
    assert np.abs(found.sensitivity - numeric).max() < 1e-5 * scale
    # The crossing stays on the plane whatever the start: no y component.
    np.testing.assert_allclose(found.sensitivity[1], 0.0, atol=1e-9 * scale)


def test_first_crossing_respects_regions() -> None:
    # The halo dips to 2,600 km from the Moon's center before it next crosses the
    # x-z plane, so a 10,000 km sphere it must stay out of stops the flight.
    section = Section("y", 0.0)
    keepout = SphereRegion("Keepout", MOON_CENTER, 10_000.0 / EARTH_MOON.LU_km)
    assert first_crossing(CR, HALO.x0, section, HALO.period) is not None
    assert first_crossing(CR, HALO.x0, section, HALO.period, stay_in=[keepout]) is None


# --- Manifold cuts ------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_lyapunov() -> PeriodicOrbit:
    """The L1 Lyapunov orbit with a Jacobi constant of 3.15: 12.6 days, well clear of the Moon."""
    family = compute_family(
        "lyapunov",
        libration_point=1,
        max_members=40,
        stability=False,
        stop=lambda x0, period: bool(float(CR.jacobi_constant(x0)) < 3.14),
    )
    (orbit,) = family.at(jacobi=3.15)
    return orbit


@pytest.mark.slow
def test_cut_of_a_planar_manifold_is_a_closed_curve_at_one_jacobi_constant(
    small_lyapunov: PeriodicOrbit,
) -> None:
    orbit = small_lyapunov
    through_moon = Section(
        "x", EARTH_MOON.x_secondary, direction=1, keep=lambda state: bool(state[1] < 0.0)
    )
    tube = manifold(CR, orbit.x0, orbit.period, duration=1e-3, starts=60, offset_km=20.0)
    cut = cut_manifold(CR, tube, through_moon, 3.0 * orbit.period, side=1)
    assert len(cut) > 40
    assert np.all(cut.sides == 1)
    assert np.all(cut.times > 0.0)
    np.testing.assert_allclose(cut.states[:, 0], EARTH_MOON.x_secondary)
    assert np.all(cut.states[:, 1] < 0.0)
    assert np.all(cut.states[:, 3] > 0.0)
    # Every point has the orbit's Jacobi constant, to the square of the 20 km step.
    constants = CR.jacobi_constant(cut.states)
    assert np.abs(constants - 3.15).max() < 1e-6
    # So two numbers, y and vy, describe each point: vx follows from the constant.
    omega = 0.5 * (cut.states[:, 0] ** 2 + cut.states[:, 1] ** 2)
    radius_1 = np.hypot(cut.states[:, 0] + EARTH_MOON.mu, cut.states[:, 1])
    radius_2 = np.hypot(cut.states[:, 0] - 1.0 + EARTH_MOON.mu, cut.states[:, 1])
    omega += (1.0 - EARTH_MOON.mu) / radius_1 + EARTH_MOON.mu / radius_2
    speed_x = np.sqrt(2.0 * omega - constants - cut.states[:, 4] ** 2)
    np.testing.assert_allclose(cut.states[:, 3], speed_x, rtol=1e-9)

    rows = cut.rows()
    assert len(rows) == len(cut)
    assert set(rows[0]) == {"phase_days", "side", "flight_days", "state"}
    # The cut is a closed curve, but part of it belongs to trajectories that
    # pass through the Moon, where speeds are enormous. Leave those out and what
    # remains is one unbroken arc: neighboring starts land next to each other.
    surface = SphereRegion("Moon surface", MOON_CENTER, 1737.4 / EARTH_MOON.LU_km)
    clear = cut_manifold(CR, tube, through_moon, 3.0 * orbit.period, side=1, stay_in=[surface])
    assert 20 < len(clear) < len(cut)
    gaps = np.diff(np.append(clear.phases, clear.phases[0] + orbit.period))
    first = (int(np.argmax(gaps)) + 1) % len(clear)
    order = np.roll(np.arange(len(clear)), -first)
    arc = clear.states[order][:, [1, 4]]
    arc = arc / np.ptp(arc, axis=0)
    assert np.linalg.norm(np.diff(arc, axis=0), axis=1).max() < 0.3
    assert np.linalg.norm(clear.states[:, :3] - MOON_CENTER, axis=1).min() > surface.radius
    # The other side of the manifold leaves toward the Earth and does not get
    # here in three revolutions.
    assert len(cut_manifold(CR, tube, through_moon, 3.0 * orbit.period, side=-1)) == 0
    with pytest.raises(ValueError, match="duration"):
        cut_manifold(CR, tube, through_moon, 0.0)


def test_stable_manifold_is_cut_flying_backward() -> None:
    # The halo's stable manifold, cut where it last crossed the x-z plane before
    # arriving: times are negative, and flying forward from a cut point for that
    # long lands back on the manifold's start.
    tube = manifold(CR, HALO.x0, HALO.period, kind="stable", duration=1e-3, starts=6, sides=(1,))
    cut = cut_manifold(CR, tube, Section("y", 0.0), HALO.period)
    assert len(cut) == 6
    assert np.all(cut.times < 0.0)
    for k in range(len(cut)):
        landed = propagate(CR, cut.states[k], (0.0, -cut.times[k])).x[-1]
        # Measured 3e-10.
        np.testing.assert_allclose(landed, tube.starts[k], atol=1e-7)
