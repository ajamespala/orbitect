"""The family atlas: each family computed from the model alone."""

import math
import os
import time

import numpy as np
import pytest

from orbitect.core.progress import ProgressUpdate, TimeLimitReachedError
from orbitect.core.systems import EARTH_MOON, System
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.atlas import (
    ATLAS_FAMILIES,
    compute_family,
    lyapunov_seed,
    resonant_seed,
    retrograde_seed,
)
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.family import Family
from orbitect.orbits.jpl import OrbitFamily, fetch_family, sample_family
from orbitect.orbits.shooting import SymmetricShooting, correct
from orbitect.propagate import propagate
from orbitect.verify import propagation as vp

from orbits_support import CR, on_plane

DAY = EARTH_MOON.TU_s / 86400.0
KEEPOUT_KM = 62_112.0


def miss(family: Family, catalog: OrbitFamily, k: int) -> float:
    """Distance from a catalog member to the computed family, at equal Jacobi constant.

    A symmetric orbit crosses the x-z plane at a right angle twice, and a catalog
    may list either crossing, so both are tried.
    """
    target = on_plane(catalog.x0[k])
    best = math.inf
    for orbit in family.at(jacobi=catalog.jacobi[k]):
        other = propagate(family.model, orbit.x0, (0.0, 0.5 * orbit.period)).x[-1]
        best = min(best, np.abs(orbit.x0 - target).max(), np.abs(other - target).max())
    return best


# --- Seeds ---------------------------------------------------------------------------


@pytest.mark.parametrize("mu", [EARTH_MOON.mu, 3.0e-6, 0.3])
@pytest.mark.parametrize("point", [1, 2, 3])
def test_lyapunov_seed_has_the_period_of_the_linearized_motion(mu: float, point: int) -> None:
    model = CR3BP(mu)
    state, period = lyapunov_seed(model, point, 1e-5)
    # The textbook frequency of the in-plane oscillation at a collinear point,
    # from the potential's second derivative there. The seed takes it from the
    # eigenvalues of the model's own Jacobian.
    x = model.lagrange_points()[point - 1][0]
    c2 = (1.0 - mu) / abs(x + mu) ** 3 + mu / abs(x - 1.0 + mu) ** 3
    rate = math.sqrt(0.5 * (2.0 - c2 + math.sqrt(9.0 * c2 * c2 - 8.0 * c2)))
    assert period == pytest.approx(2.0 * math.pi / rate, rel=1e-10)
    # It starts on the x-axis, moving straight across it, away from the smaller body.
    assert state[[1, 2, 3, 5]].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert abs(state[0] - x) == pytest.approx(1e-5, rel=1e-9)
    assert (state[0] > x) == (point == 2)
    # A linear seed is off by the square of its size, measured against the
    # distance to the nearer body, so the corrector barely moves it. The worst
    # case is the small mass ratio, where that distance is 0.01: 0.1 percent.
    equations = SymmetricShooting(model, planar=True)
    fixed = correct(equations, equations.unknowns(state, period), fix="x")
    assert fixed.x0[4] == pytest.approx(state[4], rel=3e-3)
    assert fixed.period == pytest.approx(period, rel=1e-5)


def test_seed_refusals() -> None:
    with pytest.raises(ValueError, match="1, 2 and 3"):
        lyapunov_seed(CR, 4)
    with pytest.raises(ValueError, match="radius"):
        retrograde_seed(EARTH_MOON.mu, 0.0)
    with pytest.raises(ValueError, match="whole numbers"):
        resonant_seed(EARTH_MOON.mu, 0, 1, 0.3)
    with pytest.raises(ValueError, match="eccentricity"):
        resonant_seed(EARTH_MOON.mu, 3, 1, 1.0)


def test_two_body_seeds_obey_two_body_motion() -> None:
    mu = EARTH_MOON.mu
    # Retrograde around the Moon: remove the frame's rotation and the Moon's own
    # motion, and what is left is circular speed, clockwise.
    radius = 0.03
    state, period = retrograde_seed(mu, radius)
    assert state[0] == pytest.approx(1.0 - mu - radius)
    around_moon = state[4] - radius  # +y on the Earth side of the Moon is clockwise
    assert around_moon == pytest.approx(math.sqrt(mu / radius))
    assert period == pytest.approx(2.0 * math.pi / (math.sqrt(mu / radius**3) + 1.0))

    # 3:1 around the Earth: the vis-viva equation gives back the semi-major axis
    # of an orbit with a third of the Moon's period.
    state, period = resonant_seed(mu, 3, 1, 0.35)
    distance = state[0] + mu
    speed = state[4] + distance  # add the frame's rotation back
    axis = 1.0 / (2.0 / distance - speed**2 / (1.0 - mu))
    assert axis == pytest.approx(((1.0 - mu) / 9.0) ** (1.0 / 3.0), rel=1e-12)
    assert distance == pytest.approx(axis * 0.65, rel=1e-12)
    assert period == pytest.approx(2.0 * math.pi)


# --- Families against JPL's catalog -----------------------------------------------


@pytest.mark.parametrize(("point", "members"), [(1, 30), (2, 25), (3, 12)])
def test_lyapunov_families_from_the_linearization_match_jpl(point: int, members: int) -> None:
    family = compute_family("lyapunov", libration_point=point, max_members=members)
    catalog = sample_family("lyapunov", libration_point=point)
    assert family.name == "lyapunov"
    assert isinstance(family.equations, SymmetricShooting)
    assert family.equations.planar
    # The family starts just off the libration point, at nearly its Jacobi
    # constant and the period of the linearized motion, as JPL's does.
    assert family.jacobi[0] == pytest.approx(catalog.jacobi.max(), abs=1e-5)
    assert family.period[0] == pytest.approx(catalog.period.min(), rel=1e-5)
    low, high = family.jacobi.min(), family.jacobi.max()
    reached = [k for k in range(len(catalog)) if low < catalog.jacobi[k] < high]
    assert reached
    # Measured worst case 1.4e-12.
    assert max(miss(family, catalog, k) for k in reached) < 1e-9


def test_halo_family_from_the_linearization_is_the_one_from_the_catalog_seed(
    halos: Family,
) -> None:
    # Linearize at L2, walk the Lyapunov family to its branch point, step out of
    # the plane: no catalog orbit is used anywhere. The result is the family the
    # first gate continued from JPL's seed.
    computed = compute_family("halo", libration_point=2, branch="S", max_members=6)
    assert computed.name == "halo"
    assert np.all(computed.x0[:, 2] < 0.0)
    assert not computed.equations.planar  # type: ignore[attr-defined]
    for i in (2, 5):
        (same,) = halos.at(x=computed.x0[i, 0])
        # Measured 4e-11.
        np.testing.assert_allclose(same.x0, computed.x0[i], rtol=0.0, atol=1e-9)
        assert same.period == pytest.approx(computed.period[i], abs=1e-9)


@pytest.mark.parametrize("branch", ["N", "S"])
def test_l1_halos_have_jpls_north_and_south(branch: str) -> None:
    computed = compute_family("halo", libration_point=1, branch=branch, max_members=5)
    catalog = sample_family("halo", libration_point=1, branch=branch)
    # JPL's member at the planar end of the family starts 386 km out of the plane
    # and the computed family's first member 390 km, on the same side, so the two
    # agree to the difference between those steps.
    first = int(np.argmax(catalog.jacobi))
    assert abs(catalog.x0[first, 2]) * EARTH_MOON.LU_km == pytest.approx(386.0, abs=1.0)
    np.testing.assert_allclose(computed.x0[0], on_plane(catalog.x0[first]), rtol=0.0, atol=2e-5)
    assert computed.period[0] == pytest.approx(catalog.period[first], rel=1e-6)
    assert np.all((computed.x0[:, 2] > 0.0) == (branch == "N"))


def test_butterfly_family_from_a_halo_family_already_computed(
    halos: Family, butterflies: Family
) -> None:
    computed = compute_family("butterfly", branch="S", parent=halos, max_members=3)
    assert computed.name == "butterfly"
    np.testing.assert_allclose(computed.x0, butterflies.x0[:3], rtol=0.0, atol=1e-9)
    with pytest.raises(ValueError, match="other side of the plane"):
        compute_family("butterfly", branch="N", parent=halos)
    with pytest.raises(ValueError, match="grows from the L2 halos"):
        compute_family("butterfly", branch="S", libration_point=1, parent=halos)
    # A parent that stops short of the branch point cannot grow the family.
    short = compute_family("halo", libration_point=2, branch="S", max_members=3)
    with pytest.raises(ValueError, match="does not reach the period doubling"):
        compute_family("butterfly", branch="S", parent=short)


@pytest.fixture(scope="module")
def retrogrades() -> Family:
    """Distant retrograde orbits from 20,000 km out to a period of 15 days."""
    return compute_family("dro", stop=lambda x0, period: bool(period * DAY > 15.0))


def test_distant_retrograde_family_from_a_two_body_seed(retrogrades: Family) -> None:
    assert retrogrades.name == "dro"
    # It starts 20,000 km from the Moon on the Earth side and is walked outward.
    moon = EARTH_MOON.x_secondary
    # The two-body seed is corrected to the nearest true orbit, 1 percent away.
    assert (moon - retrogrades.x0[0, 0]) * EARTH_MOON.LU_km == pytest.approx(20_000.0, rel=0.02)
    assert np.all(np.diff(retrogrades.x0[:, 0]) < 0.0)
    # Every member is stable, and the family passes through the shipped orbit.
    assert retrogrades.stable.all()
    shipped = load_orbit("distant_retrograde")
    (found,) = retrogrades.at(period=shipped.period)
    # Measured 2e-13.
    np.testing.assert_allclose(found.x0, on_plane(shipped.x0), rtol=0.0, atol=1e-9)
    assert found.jacobi == pytest.approx(shipped.jacobi, abs=1e-10)


def test_resonant_family_from_a_two_body_seed() -> None:
    family = compute_family("resonant", branch="31", max_members=6)
    assert family.name == "resonant 3:1"
    # Walked both ways from the seed, which sits in the middle.
    assert len(family) == 11
    assert np.all(np.diff(family.x0[:, 0]) < 0.0)
    # Three turns a month: the period stays within a few percent of 2 pi.
    np.testing.assert_allclose(family.period, 2.0 * math.pi, rtol=0.05)
    shipped = load_orbit("resonant_3_1")
    (found,) = family.at(jacobi=shipped.jacobi)
    # Measured 4e-13.
    np.testing.assert_allclose(found.x0, on_plane(shipped.x0), rtol=0.0, atol=1e-9)
    assert found.period == pytest.approx(shipped.period, abs=1e-9)
    with pytest.raises(ValueError, match="two digits"):
        compute_family("resonant", branch="3:1")


# --- Another system -----------------------------------------------------------------


def test_atlas_works_for_another_mass_ratio() -> None:
    # A Sun-Earth-like system: mass ratio 3e-6, 4,000 times smaller than
    # Earth-Moon. No body radii are known for it, so no surface ends the walk.
    system = System("Sun-planet", mu=3.0e-6, LU_km=1.496e8, TU_s=5.022e6)
    model = CR3BP(system.mu)
    family = compute_family("lyapunov", system=system, libration_point=2, max_members=5)
    assert family.system == system
    assert len(family) == 5
    _, period = lyapunov_seed(model, 2)
    assert family.period[0] == pytest.approx(period, rel=1e-5)
    for i in range(len(family)):
        # Measured worst case 4e-11.
        assert vp.periodicity_error(model, family.x0[i], family.period[i]) < 1e-9
    # The orbits are strongly unstable, as libration-point orbits are.
    assert family.stability.min() > 100.0
    assert family.period_days[0] == pytest.approx(period * 5.022e6 / 86400.0, rel=1e-5)


@pytest.mark.network
@pytest.mark.skipif(not os.environ.get("ORBITECT_NETWORK_TESTS"), reason="needs JPL access")
def test_sun_earth_lyapunov_family_matches_the_live_catalog(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ORBITECT_CACHE", str(tmp_path))
    catalog = fetch_family("lyapunov", system="sun-earth", libration_point=2)
    family = compute_family("lyapunov", system=catalog.system, libration_point=2, max_members=12)
    low, high = family.jacobi.min(), family.jacobi.max()
    reached = [k for k in range(len(catalog)) if low < catalog.jacobi[k] < high]
    assert len(reached) > 10
    picks = reached[:: max(1, len(reached) // 5)]
    assert max(miss(family, catalog, k) for k in picks) < 1e-8


# --- Which orbits stay clear of a keepout sphere ------------------------------------


def test_which_members_stay_outside_the_keepout_sphere(
    halos: Family, butterflies: Family, retrogrades: Family
) -> None:
    # A 62,112 km sphere around the Moon. L2 itself is 65,405 km away.
    # No southern L2 halo stays outside: the nearest any member comes to staying
    # clear is its start near the Lyapunov orbits, which passes at 51,650 km.
    assert not halos.outside(KEEPOUT_KM).any()
    assert halos.closest_approach_km().max() == pytest.approx(51_650.0, abs=100.0)
    assert not butterflies.outside(KEEPOUT_KM).any()

    # Distant retrograde orbits wider than the sphere stay outside it, and they
    # are stable: nothing grows there to ride away on.
    wide = retrogrades.outside(KEEPOUT_KM)
    assert wide.any() and not wide.all()
    assert np.all(np.diff(wide.astype(int)) >= 0)
    assert retrogrades.stable[wide].all()
    edge = retrogrades.closest_approach_km()[wide].min()
    assert KEEPOUT_KM < edge < KEEPOUT_KM + 5_000.0

    # Only the smallest L2 Lyapunov orbits fit between the sphere and L2: those
    # reaching less than 3,010 km beyond the point. They are far more unstable
    # than the halos: a deviation grows over 1,400 times a revolution.
    small = compute_family(
        "lyapunov", libration_point=2, max_members=14, step=0.002, max_step=0.006
    )
    clear = small.outside(KEEPOUT_KM)
    assert clear[0] and not clear[-1]
    assert np.all(np.diff(clear.astype(int)) <= 0)
    reach_km = (small.x0[:, 0] - CR.lagrange_points()[1][0]) * EARTH_MOON.LU_km
    assert reach_km[clear].max() < 3_010.0 < reach_km[~clear].min()
    assert not small.stable.any()
    assert small.indices is not None
    assert small.indices[clear, 0].real.min() > 700.0


def test_unknown_requests_are_refused() -> None:
    assert ATLAS_FAMILIES == ("lyapunov", "halo", "butterfly", "dro", "resonant")
    with pytest.raises(ValueError, match="unknown family 'spiral'"):
        compute_family("spiral")
    with pytest.raises(ValueError, match="libration_point as 1, 2 or 3"):
        compute_family("lyapunov")
    with pytest.raises(ValueError, match='branch as "N" or "S"'):
        compute_family("halo", libration_point=2)


# --- Progress and time limits ------------------------------------------------------


def test_atlas_reports_progress_through_parents_and_child() -> None:
    seen: list[ProgressUpdate] = []
    family = compute_family(
        "halo", libration_point=2, branch="S", max_members=3, progress=seen.append
    )
    assert family.complete and len(family) == 3
    # The Lyapunov family is walked first, to the point where the halos leave it,
    # and each message names the family it belongs to.
    names = [update.message.split(" member ")[0] for update in seen]
    assert names[0] == "lyapunov" and names[-1] == "halo"
    assert names.count("halo") == 3
    assert names == sorted(names, key=lambda name: name != "lyapunov")
    assert all("period" in update.message and "days" in update.message for update in seen)


def test_atlas_stops_at_its_time_limit() -> None:
    # Cut short while the family asked for is being walked: a partial family,
    # with the limit the caller set named as the reason.
    partial = compute_family("dro", max_members=400, max_seconds=1.0)
    assert not partial.complete
    assert partial.reason == "the time limit of 1 s was reached"
    assert 1 <= len(partial) < 400
    assert partial.stable.all()
    # Cut short while a parent is still being walked: nothing to return.
    with pytest.raises(TimeLimitReachedError, match="lyapunov family was still being walked"):
        compute_family("halo", libration_point=2, branch="S", max_seconds=0.3)
    # A limit with room to spare changes nothing.
    assert compute_family("dro", max_members=3, max_seconds=60.0).complete


@pytest.mark.slow
def test_a_family_can_end_before_it_goes_below_the_surface() -> None:
    # The southern L2 halos run down to the Moon. By default the family keeps
    # the first member that passes below the surface, which marks where it
    # meets the Moon; asked not to, it ends one member sooner and every member
    # clears the surface.
    moon_radius_km = 1737.4
    kept = compute_family("halo", libration_point=2, branch="S")
    clear = compute_family("halo", libration_point=2, branch="S", keep_below_surface=False)
    lowest = kept.closest_approach_km()
    assert lowest.min() < moon_radius_km
    assert np.count_nonzero(lowest < moon_radius_km) == 1
    assert clear.closest_approach_km().min() > moon_radius_km
    assert len(clear) == len(kept) - 1
    assert "stopping condition" in clear.reason
    # The members they share are the same orbits.
    below = int(np.argmin(lowest))
    shared = np.delete(np.arange(len(kept)), below)
    np.testing.assert_allclose(clear.x0, kept.x0[shared], rtol=0, atol=1e-12)


def test_a_resonance_wider_than_the_moons_orbit_starts_clear_of_the_moon() -> None:
    # At the old default eccentricity the 1:2 orbit's closest point was the
    # Moon itself and its first orbit could not be corrected. The default now
    # starts halfway out, and the family found is the catalog's 1:2.
    family = compute_family("resonant", branch="12", max_members=6)
    assert len(family) >= 6
    catalog = sample_family("resonant", branch="12")
    k = int(np.argmin(np.abs(catalog.x0[:, 0] - 0.5)))
    nearest = int(np.argmin(np.abs(family.x0[:, 0] - catalog.x0[k, 0])))
    assert abs(family.x0[nearest, 0] - catalog.x0[k, 0]) < 0.02
    assert family.period[nearest] == pytest.approx(catalog.period[k], rel=2e-3)
    assert family.x0[nearest, 4] == pytest.approx(catalog.x0[k, 4], rel=0.05)
    # Inside the Moon's orbit the default is what it was.
    inner = compute_family("resonant", branch="31", max_members=2)
    assert len(inner) >= 2


def test_a_family_that_dives_at_a_body_keeps_to_its_time_limit() -> None:
    # The L3 Lyapunov family grows until it grazes the Earth, where each trial
    # orbit gets slow to fly. The limit must hold there too.
    began = time.monotonic()
    family = compute_family("lyapunov", libration_point=3, max_seconds=4.0)
    assert time.monotonic() - began < 5.5
    assert len(family) > 5


@pytest.mark.slow
def test_the_l3_lyapunov_family_ends_on_its_own() -> None:
    began = time.monotonic()
    family = compute_family("lyapunov", libration_point=3)
    assert time.monotonic() - began < 240.0
    assert family.complete
    assert len(family) > 45
