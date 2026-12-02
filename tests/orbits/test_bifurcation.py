"""Bifurcations along orbit families, and the families that branch off.

The second Phase 4 gate is here: the point where the butterfly family leaves the
southern L2 halo family.
"""

import numpy as np
import pytest

from orbitect.core.bodies import MOON
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.orbits.bifurcation import Bifurcation, branch_family, find_bifurcations
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.continuation import ContinuationError
from orbitect.orbits.family import Family, closest_approach, continue_family
from orbitect.orbits.jpl import sample_family
from orbitect.orbits.shooting import SymmetricShooting
from orbitect.orbits.stability import stability_indices
from orbitect.propagate import propagate
from orbitect.verify import propagation as vp

from orbits_support import CR, MOON_CENTER, on_plane

DAY = EARTH_MOON.TU_s / 86400.0
HALOS = sample_family("halo", libration_point=2, branch="S")
BUTTERFLIES = sample_family("butterfly", branch="S")


def indices_of(bifurcation: Bifurcation) -> np.ndarray:
    orbit = bifurcation.orbit
    return stability_indices(vp.monodromy(CR, orbit.x0, orbit.period)).real


# --- The halo family's bifurcations ------------------------------------------------


def test_halo_family_has_a_fold_and_two_period_doublings(
    halo_bifurcations: list[Bifurcation],
) -> None:
    assert [item.kind for item in halo_bifurcations] == [
        "fold",
        "period_doubling",
        "period_doubling",
    ]
    fold, first, second = halo_bifurcations
    assert fold.arclength < first.arclength < second.arclength
    # Each sits where an index is exactly +1 or -1. Measured 7e-11.
    assert indices_of(fold)[0] == pytest.approx(1.0, abs=1e-8)
    assert indices_of(first)[1] == pytest.approx(-1.0, abs=1e-8)
    assert indices_of(second)[1] == pytest.approx(-1.0, abs=1e-8)
    assert first.orbit.period_days == pytest.approx(9.6148, abs=1e-4)
    assert first.multiple == second.multiple == 2


def test_fold_is_the_minimum_of_the_jacobi_constant(
    halos: Family, halo_bifurcations: list[Bifurcation]
) -> None:
    fold = halo_bifurcations[0]
    assert fold.direction is None
    assert fold.multiple == 1
    assert "no new family" in fold.label
    # The index reaches +1 exactly where the Jacobi constant turns around. It
    # lies below every member of the family and of JPL's whole catalog family,
    # whose lowest member has 3.0151776746.
    assert fold.orbit.jacobi < halos.jacobi.min()
    assert fold.orbit.jacobi < HALOS.jacobi.min()
    assert fold.orbit.jacobi == pytest.approx(HALOS.jacobi.min(), abs=1e-7)
    assert fold.orbit.period_days == pytest.approx(10.5593, abs=1e-4)
    with pytest.raises(ValueError, match="no family branches at a fold"):
        branch_family(halos, fold)


# --- Gate 2 ------------------------------------------------------------------------


def test_gate_the_butterfly_family_branches_off_at_the_second_period_doubling(
    halo_bifurcations: list[Bifurcation],
) -> None:
    doubling = halo_bifurcations[-1]
    orbit = doubling.orbit
    assert doubling.kind == "period_doubling"
    assert orbit.period_days == pytest.approx(6.091918, abs=1e-6)
    assert orbit.jacobi == pytest.approx(3.05802218, abs=1e-8)
    np.testing.assert_allclose(
        orbit.x0, [1.01182891, 0.0, -0.17391370, 0.0, -0.07993102, 0.0], atol=1e-8
    )

    # The butterfly family starts here with twice this period. JPL's butterfly
    # with the shortest period is the catalog's first step along that family, so
    # it agrees in period and Jacobi constant, which change slowly at the start,
    # to more digits than in state. Measured: period 2.5e-8 relative, Jacobi
    # constant 5.7e-9, state 3.8e-5.
    first = int(np.argmin(BUTTERFLIES.period))
    assert 2.0 * orbit.period == pytest.approx(BUTTERFLIES.period[first], rel=1e-7)
    assert orbit.jacobi == pytest.approx(BUTTERFLIES.jacobi[first], abs=1e-7)
    np.testing.assert_allclose(orbit.x0, on_plane(BUTTERFLIES.x0[first]), atol=1e-4)

    # The direction of the new family: one revolution reverses it. Measured 2e-11.
    assert doubling.direction is not None
    matrix = vp.monodromy(CR, orbit.x0, orbit.period)
    assert np.abs(matrix @ doubling.direction + doubling.direction).max() < 1e-8
    assert np.linalg.norm(doubling.direction) == pytest.approx(1.0)
    # It keeps the mirror symmetry: no y, vx or vz.
    assert np.abs(doubling.direction[[1, 3, 5]]).max() < 1e-9

    # The branch point is 120 km above the lunar surface.
    nearest = closest_approach(CR, orbit.x0, orbit.period, MOON_CENTER) * EARTH_MOON.LU_km
    assert nearest == pytest.approx(1857.9, abs=0.1)
    assert nearest > MOON.radius_km

    summary = doubling.summary()
    assert summary["kind"] == "period_doubling"
    assert summary["new_family_period_days"] == pytest.approx(2.0 * orbit.period_days)
    assert "period doubling at a period of 6.0919 days" in str(doubling)


def test_gate_the_branch_is_the_butterfly_family(butterflies: Family) -> None:
    assert butterflies.name == "butterfly"
    assert isinstance(butterflies.equations, SymmetricShooting)
    # Its first member closes after two turns of the halo and not after one.
    start, period = butterflies.x0[0], butterflies.period[0]
    assert period * DAY == pytest.approx(12.184, abs=1e-3)
    assert vp.periodicity_error(CR, start, period) < 1e-10
    assert vp.periodicity_error(CR, start, 0.5 * period) > 1e-3

    # Every JPL butterfly in the stretch that was continued lies on the family.
    # A butterfly crosses the plane at a right angle twice, half a period apart,
    # and the catalog lists most members at one crossing and a few, close to the
    # branch point, at the other. Either is accepted.
    inside = [
        k
        for k in range(len(BUTTERFLIES))
        if butterflies.period[0] < BUTTERFLIES.period[k] < butterflies.period[-1]
    ]
    assert len(inside) == 9
    at_other_crossing = 0
    for k in inside:
        (found,) = butterflies.at(period=BUTTERFLIES.period[k])
        other = propagate(CR, found.x0, (0.0, 0.5 * found.period)).x[-1]
        target = on_plane(BUTTERFLIES.x0[k])
        miss = min(np.abs(found.x0 - target).max(), np.abs(other - target).max())
        at_other_crossing += int(np.abs(other - target).max() < np.abs(found.x0 - target).max())
        # Measured worst case 1.3e-11 in state and 3e-13 in the Jacobi constant.
        assert miss < 1e-8
        assert found.jacobi == pytest.approx(BUTTERFLIES.jacobi[k], abs=1e-10)
    assert at_other_crossing == 1

    # So does the shipped butterfly, which is the northern mirror image.
    shipped = load_orbit("butterfly_northern")
    (found,) = butterflies.at(period=shipped.period)
    mirror = np.array([1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
    np.testing.assert_allclose(found.x0 * mirror, on_plane(shipped.x0), rtol=0.0, atol=1e-9)
    assert found.stability == pytest.approx(1.0, abs=1e-6)


def test_butterflies_start_slightly_unstable_and_have_doublings_of_their_own(
    butterflies: Family,
) -> None:
    assert butterflies.indices is not None
    # At the branch point the doubled halo has an index of exactly +1; the
    # butterflies leave with it just above.
    assert 1.0 < butterflies.indices[0, 0].real < 1.01
    assert not butterflies.stable[0]
    assert butterflies.indices[:, 0].real.max() > 10.0
    found = find_bifurcations(butterflies)
    doublings = [item for item in found if item.kind == "period_doubling"]
    assert doublings
    assert doublings[0].orbit.period_days == pytest.approx(15.79, abs=0.01)
    assert indices_of(doublings[0])[1] == pytest.approx(-1.0, abs=1e-8)


def test_both_sides_of_a_period_doubling_are_the_same_orbits(
    halos: Family, halo_bifurcations: list[Bifurcation], butterflies: Family
) -> None:
    # A doubled orbit crosses the plane at a right angle twice, once on each side
    # of the halo's crossing. Stepping off the other way finds the same orbits at
    # their other crossing.
    other = branch_family(
        halos, halo_bifurcations[-1], offset=1e-3, max_members=3, stability=False
    )
    assert other.x0[0, 0] > halo_bifurcations[-1].orbit.x0[0] > butterflies.x0[0, 0]
    (same,) = butterflies.at(period=other.period[2])
    assert same.jacobi == pytest.approx(other.jacobi[2], abs=1e-10)
    # Half a period along one is the starting point of the other. Measured 1e-11.
    halfway = propagate(CR, other.x0[2], (0.0, 0.5 * other.period[2])).x[-1]
    np.testing.assert_allclose(halfway, same.x0, rtol=0.0, atol=1e-8)


def test_first_period_doubling_branches_from_the_halos_other_crossing(
    halos: Family, halo_bifurcations: list[Bifurcation]
) -> None:
    # At the first doubling the new direction breaks the mirror at the halo's
    # starting crossing (it has y, vx and vz only), so the doubled orbits make
    # their right-angle crossings near the halo's other one, close to the Moon.
    doubling = halo_bifurcations[1]
    assert doubling.direction is not None
    assert np.abs(doubling.direction[[0, 2, 4]]).max() < 1e-9
    branch = branch_family(halos, doubling, max_members=3, stability=False)
    assert isinstance(branch.equations, SymmetricShooting)
    other_crossing = propagate(CR, doubling.orbit.x0, (0.0, 0.5 * doubling.orbit.period)).x[-1]
    np.testing.assert_allclose(branch.x0[0], on_plane(other_crossing), atol=2e-3)
    assert branch.period[0] * DAY == pytest.approx(19.23, abs=0.01)
    assert vp.periodicity_error(CR, branch.x0[0], branch.period[0]) < 1e-9
    assert vp.periodicity_error(CR, branch.x0[0], 0.5 * branch.period[0]) > 1e-3


# --- A branch point: halos leaving the Lyapunov orbits -----------------------------


@pytest.fixture(scope="module")
def lyapunovs() -> Family:
    """A stretch of the planar L2 Lyapunov family around where the halos leave it."""
    catalog = sample_family("lyapunov", libration_point=2)
    start = int(np.argmin(catalog.period))
    return continue_family(
        SymmetricShooting(CR, planar=True),
        [catalog.x0[start, 0], 0.0, 0.0, 0.0, catalog.x0[start, 4], 0.0],
        catalog.period[start],
        name="lyapunov",
        toward=("period", 1),
        stop=lambda x0, period: bool(period * DAY > 16.5),
    )


def test_halos_leave_the_lyapunov_family_at_a_branch_point(lyapunovs: Family) -> None:
    (branch,) = find_bifurcations(lyapunovs)
    assert branch.kind == "branch"
    assert branch.multiple == 1
    assert "same period" in branch.label
    assert indices_of(branch)[1] == pytest.approx(1.0, abs=1e-8)
    # The new family leaves straight out of the plane.
    assert branch.direction is not None
    np.testing.assert_allclose(np.abs(branch.direction), [0, 0, 1, 0, 0, 0], atol=1e-9)

    # JPL's halo with the longest period starts 40 km out of the plane, one small
    # step along the halo family from this orbit. Measured: x 1e-8, vy 6e-8,
    # period 2.5e-8 relative, Jacobi constant 5e-8.
    first = int(np.argmax(HALOS.period))
    assert abs(HALOS.x0[first, 2]) * EARTH_MOON.LU_km < 50.0
    assert branch.orbit.x0[0] == pytest.approx(HALOS.x0[first, 0], abs=1e-6)
    assert branch.orbit.x0[4] == pytest.approx(HALOS.x0[first, 4], abs=1e-6)
    assert branch.orbit.period == pytest.approx(HALOS.period[first], rel=1e-6)
    assert branch.orbit.jacobi == pytest.approx(HALOS.jacobi[first], abs=1e-7)


def test_branching_off_the_lyapunov_family_gives_both_halo_families(
    lyapunovs: Family, halos: Family
) -> None:
    (branch,) = find_bifurcations(lyapunovs)
    options = {"max_members": 4, "stability": False}
    south = branch_family(lyapunovs, branch, offset=-1e-3, name="halo", **options)
    north = branch_family(lyapunovs, branch, offset=1e-3, name="halo", **options)
    # The planar equations cannot hold a halo: the new family's are spatial.
    assert isinstance(south.equations, SymmetricShooting)
    assert not south.equations.planar
    assert np.all(south.x0[:, 2] < 0.0)
    assert np.all(north.x0[:, 2] > 0.0)
    # North and south mirror each other, here to the last digit.
    np.testing.assert_allclose(north.x0[:, 2], -south.x0[:, 2], atol=1e-9)
    np.testing.assert_allclose(north.period, south.period, atol=1e-9)
    # And the southern one is the family the first gate continued from JPL's seed.
    (same,) = halos.at(x=south.x0[3, 0])
    np.testing.assert_allclose(same.x0, south.x0[3], rtol=0.0, atol=1e-9)
    assert same.period == pytest.approx(south.period[3], abs=1e-9)


# --- Refusals ----------------------------------------------------------------------


def test_bad_requests_are_refused(halos: Family, halo_bifurcations: list[Bifurcation]) -> None:
    bare = continue_family(
        SymmetricShooting(CR),
        halos.x0[5],
        halos.period[5],
        toward=("x", -1),
        max_members=2,
        stability=False,
    )
    with pytest.raises(ValueError, match="without stability"):
        find_bifurcations(bare)
    with pytest.raises(ValueError, match="offset must not be zero"):
        branch_family(halos, halo_bifurcations[-1], offset=0.0)
    # A step off the parent so large that the corrector cannot find the branch.
    with pytest.raises(ContinuationError):
        branch_family(halos, halo_bifurcations[-1], offset=0.3, max_members=2)


def test_time_limit_and_progress(halos: Family) -> None:
    updates: list[ProgressUpdate] = []
    found = find_bifurcations(halos, progress=updates.append)
    assert found.complete and len(found) >= 3
    assert [u.done for u in updates] == list(range(1, updates[-1].total + 1))
    assert "found after" in updates[-1].message
    cut = find_bifurcations(halos, max_seconds=1e-9)
    assert not cut.complete and len(cut) == 0
    assert isinstance(cut, list)
