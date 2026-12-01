"""Families of periodic orbits built by continuation.

The first Phase 4 gate is here: the southern L2 halo family continued from one
orbit near L2 into the near-rectilinear halo orbits, matching JPL's catalog
members along the way.
"""

import numpy as np
import pytest

from orbitect.core.bodies import MOON
from orbitect.core.progress import ProgressUpdate
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.family import Family, closest_approach, continue_family
from orbitect.orbits.jpl import sample_family
from orbitect.orbits.shooting import PeriodicShooting, SymmetricShooting
from orbitect.propagate import propagate
from orbitect.verify import propagation as vp

from orbits_support import hits_the_moon, on_plane

CR = CR3BP(EARTH_MOON.mu)
MOON_CENTER = np.array([EARTH_MOON.x_secondary, 0.0, 0.0])
MOON_RADIUS = MOON.radius_km / EARTH_MOON.LU_km
JPL = sample_family("halo", libration_point=2, branch="S")


# --- Gate 1 ------------------------------------------------------------------------


def test_gate_halo_family_reaches_the_nrhos_matching_jpl_on_the_way(halos: Family) -> None:
    # The walk ends at the first member that would hit the Moon.
    assert halos.reason == "the stopping condition was met"
    assert halos.period_days[0] == pytest.approx(15.14, abs=0.01)
    assert halos.period_days[-1] < 6.0
    nearest = halos.closest_approach_km()
    assert nearest[-1] < MOON.radius_km < nearest[-2]

    # Every catalog member above the surface is a member of the continued family:
    # ask the family for its orbit with the same starting x and compare the rest.
    above = [k for k in range(len(JPL)) if not hits_the_moon(JPL.x0[k], JPL.period[k])]
    assert len(above) == 34
    worst = np.zeros(5)
    for k in above:
        found = halos.at(x=JPL.x0[k, 0])
        assert len(found) == 1
        orbit = found[0]
        miss = [
            abs(orbit.x0[2] - JPL.x0[k, 2]),
            abs(orbit.x0[4] - JPL.x0[k, 4]),
            abs(orbit.period - JPL.period[k]),
            abs(orbit.jacobi - JPL.jacobi[k]),
            abs(orbit.stability - JPL.stability[k]) / JPL.stability[k],
        ]
        worst = np.maximum(worst, miss)
    # Measured worst cases: z 3e-12, vy 7e-12, period 6e-12, Jacobi constant
    # 4e-12, stability index 3e-9 relative. The gate asks for 1e-8, 1e-8, 1e-8,
    # 1e-10 and 1e-5.
    assert worst[0] < 1e-9
    assert worst[1] < 1e-9
    assert worst[2] < 1e-9
    assert worst[3] < 1e-10
    assert worst[4] < 1e-6


def test_family_contains_the_shipped_halo_and_the_gateway_orbit(halos: Family) -> None:
    for name in ("halo_l2_southern", "nrho_9_2_l2_southern"):
        shipped = load_orbit(name)
        (found,) = halos.at(period=shipped.period)
        np.testing.assert_allclose(found.x0, on_plane(shipped.x0), rtol=0.0, atol=1e-9)
        assert found.jacobi == pytest.approx(shipped.jacobi, abs=1e-10)
        assert found.stability == pytest.approx(shipped.stability, rel=1e-6)
        assert found.family == "halo"
    (by_days,) = halos.at(period_days=load_orbit("halo_l2_southern").period_days)
    assert by_days.period == pytest.approx(load_orbit("halo_l2_southern").period, rel=1e-13)


def test_family_passes_the_fold_in_the_jacobi_constant(halos: Family) -> None:
    # The Jacobi constant falls to a minimum and rises again, so stepping in it
    # would stall. JPL's lowest member has 3.015178.
    lowest = int(np.argmin(halos.jacobi))
    assert 0 < lowest < len(halos) - 1
    assert halos.jacobi[lowest] == pytest.approx(3.01518, abs=2e-5)
    assert np.all(np.diff(halos.jacobi[: lowest + 1]) < 0.0)
    assert np.all(np.diff(halos.jacobi[lowest:]) > 0.0)
    # A value above the minimum is met twice, once on each side of the fold.
    pair = halos.at(jacobi=3.03)
    assert len(pair) == 2
    assert pair[0].x0[0] > 1.083 > pair[1].x0[0]
    for orbit in pair:
        assert orbit.jacobi == pytest.approx(3.03, abs=1e-10)
        assert vp.periodicity_error(CR, orbit.x0, orbit.period) < 1e-9
    assert halos.at(jacobi=3.0) == []


def test_members_close_and_so_do_orbits_in_between(halos: Family) -> None:
    for i in (0, len(halos) // 2, len(halos) - 2):
        orbit = halos[i]
        assert orbit.name == f"halo_{i}"
        assert orbit.system == EARTH_MOON
        # Measured worst case 4e-11.
        assert vp.periodicity_error(CR, orbit.x0, orbit.period) < 1e-9
        assert orbit.jacobi == pytest.approx(halos.jacobi[i])
        assert orbit.stability == pytest.approx(halos.stability[i], rel=1e-9)
    # Halfway between two members, by distance along the family.
    k = len(halos) // 3
    s = 0.5 * (halos.arclength[k] + halos.arclength[k + 1])
    between = halos.member(s)
    assert vp.periodicity_error(CR, between.x0, between.period) < 1e-9
    low, high = sorted([halos.x0[k, 0], halos.x0[k + 1, 0]])
    assert low < between.x0[0] < high
    assert halos.member(halos.arclength[k]).period == halos.period[k]
    with pytest.raises(ValueError, match="s must be between"):
        halos.member(halos.arclength[-1] + 1.0)


def test_stability_along_the_family(halos: Family) -> None:
    assert halos.indices is not None
    assert halos.indices.shape == (len(halos), 2)
    large, small = halos.indices[:, 0].real, halos.indices[:, 1].real
    # Near L2 the halos are violently unstable; the index falls all the way to
    # the band between -1 and 1.
    assert large[0] > 400.0
    assert np.all(np.diff(large[:10]) < 0.0)
    # The other index goes below -1 and comes back: two crossings of -1, each a
    # period doubling. The second is where the butterflies branch off.
    below = small < -1.0
    crossings = np.flatnonzero(np.diff(below.astype(int)))
    assert len(crossings) == 2
    first, second = halos.period_days[crossings]
    assert 9.0 < first < 10.0
    assert 6.0 < second < 6.7
    assert small.min() == pytest.approx(-1.68, abs=0.02)
    # A short stretch between the fold and the first doubling is stable, and so
    # is the family beyond the second doubling.
    assert halos.stable[crossings[0]]
    assert not halos.stable[crossings[0] + 1]
    assert halos.stable[-1]
    assert not halos.stable[0]
    np.testing.assert_allclose(
        halos.stability[0], 0.5 * (2 * large[0] - 1 / (2 * large[0])), rtol=1e-4
    )


def test_closest_approach_agrees_with_a_dense_sampling() -> None:
    orbit = load_orbit("nrho_9_2_l2_southern")
    found = closest_approach(CR, orbit.x0, orbit.period, MOON_CENTER)
    times = np.linspace(0.0, orbit.period, 200_001)
    flown = propagate(CR, orbit.x0, (0.0, orbit.period), t_eval=times)
    sampled = np.linalg.norm(flown.x[:, :3] - MOON_CENTER, axis=1).min()
    # 200,000 samples resolve the pass to under a metre.
    assert found <= sampled
    assert found == pytest.approx(sampled, abs=3e-9)
    # This member passes 2,931 km from the Moon's center, about 1,200 km above
    # the surface.
    assert found * EARTH_MOON.LU_km == pytest.approx(2930.7, abs=0.1)
    # An orbit that starts at its closest point: the start is counted.
    dro = load_orbit("distant_retrograde")
    earth = np.array([EARTH_MOON.x_primary, 0.0, 0.0])
    assert closest_approach(CR, dro.x0, dro.period, earth) <= np.linalg.norm(dro.x0[:3] - earth)


def test_closest_approach_of_a_family_and_its_table(halos: Family) -> None:
    moon = halos.closest_approach_km()
    earth = halos.closest_approach_km("primary")
    assert moon.shape == earth.shape == (len(halos),)
    assert np.all(earth > 300_000.0)
    # Near L2 the halos stay tens of thousands of km from the Moon.
    assert moon[0] == pytest.approx(51_650.0, abs=100.0)
    with pytest.raises(ValueError, match="secondary"):
        halos.closest_approach_km("sun")

    rows = halos.rows()
    assert len(rows) == len(halos)
    assert set(rows[0]) == {
        "index",
        "arclength",
        "state",
        "period_days",
        "jacobi",
        "stability_indices",
        "stability_index",
        "stable",
    }
    assert rows[-1]["stable"] is True
    assert rows[0]["period_days"] == pytest.approx(halos.period_days[0])
    assert rows[3]["state"] == pytest.approx(list(halos.x0[3]))


def test_at_refuses_unclear_requests(halos: Family) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        halos.at(x=1.0, jacobi=3.0)
    with pytest.raises(ValueError, match="unknown quantity 'energy'"):
        halos.at(energy=1.0)
    assert halos.at(x=2.0) == []
    # The first and last members are found by their own values.
    assert halos.at(x=halos.x0[0, 0])[0].period == pytest.approx(halos.period[0], rel=1e-12)
    assert halos.at(x=halos.x0[-1, 0])[0].period == pytest.approx(halos.period[-1], rel=1e-12)


def test_locate_finds_a_quantity_of_ones_own(halos: Family) -> None:
    # Where does the starting point sit 75,000 km below the Moon's orbital plane?
    # Twice: the family dips to 78,900 km and comes back up.
    depth = 75_000.0 / EARTH_MOON.LU_km
    found = halos.locate(lambda x0, period: -x0[2], depth)
    assert len(found) == 2
    for s in found:
        assert halos.member(s).x0[2] == pytest.approx(-depth, abs=1e-10)
    assert found == sorted(found)


# --- Other ways of walking ---------------------------------------------------------


def test_walking_both_ways_from_an_orbit_in_the_middle() -> None:
    shipped = load_orbit("halo_l2_southern")
    family = continue_family(
        SymmetricShooting(CR),
        on_plane(shipped.x0),
        shipped.period,
        toward=("x", -1),
        both_ways=True,
        max_members=4,
        stability=False,
    )
    assert len(family) == 7
    # One direction throughout, with the start in the middle.
    assert np.all(np.diff(family.x0[:, 0]) < 0.0)
    assert np.all(np.diff(family.arclength) > 0.0)
    np.testing.assert_allclose(family.x0[3], on_plane(shipped.x0), atol=1e-10)
    assert "the other way" in family.reason
    assert family.indices is None
    with pytest.raises(ValueError, match="without stability"):
        _ = family.stability
    with pytest.raises(ValueError, match="without stability"):
        _ = family.stable
    assert "stability_index" not in family.rows()[0]
    # Without stored indices a member still gets the catalog's index.
    assert family[3].stability == pytest.approx(shipped.stability, rel=1e-6)


def test_natural_parameter_works_in_x_and_stalls_at_the_fold_in_z() -> None:
    start = int(np.argmin(np.abs(JPL.x0[:, 0] - 1.11)))
    equations = SymmetricShooting(CR)
    options = {"stability": False, "method": "natural", "step": 0.005, "max_step": 0.01}
    # x falls steadily along this family, so stepping it works.
    by_x = continue_family(
        equations,
        on_plane(JPL.x0[start]),
        JPL.period[start],
        toward=("x", -1),
        max_members=6,
        **options,
    )
    assert len(by_x) == 6
    assert np.all(np.diff(by_x.x0[:, 0]) < 0.0)
    # z reaches its lowest point at x = 1.0806 and turns back: stepping z stalls
    # there. JPL's deepest member has z = -0.202361.
    by_z = continue_family(
        equations,
        on_plane(JPL.x0[start]),
        JPL.period[start],
        toward=("z", -1),
        min_step=1e-4,
        **options,
    )
    assert "a fold" in by_z.reason
    assert by_z.x0[-1, 2] == pytest.approx(-0.202361, abs=1e-4)
    assert by_z.x0[-1, 0] == pytest.approx(1.0806, abs=5e-3)


def test_general_equations_follow_the_same_family_as_the_symmetric_ones() -> None:
    # Continue the halos with no symmetry assumed and several arcs, and compare
    # with the symmetric walk at equal periods.
    shipped = load_orbit("halo_l2_southern")
    options = {"toward": ("period", 1), "max_members": 4, "step": 0.02, "stability": False}
    general = continue_family(PeriodicShooting(CR, arcs=3), shipped.x0, shipped.period, **options)
    mirror = continue_family(
        SymmetricShooting(CR), on_plane(shipped.x0), shipped.period, **options
    )
    assert len(general) == 4
    assert np.all(np.diff(general.period) > 0.0)
    for i in range(1, 4):
        (same,) = mirror.at(period=general.period[i]) or [mirror[-1]]
        # Measured 2e-12.
        assert general.jacobi[i] == pytest.approx(same.jacobi, abs=1e-9)
        assert vp.periodicity_error(CR, general.x0[i], general.period[i]) < 1e-9


def test_family_below_the_lunar_surface_needs_a_looser_tolerance() -> None:
    # JPL's catalog follows this family to 29 km from the Moon's center. There
    # the half orbit multiplies a rounding error in its start by ten million, so
    # the equations cannot be met to 1e-11. At 1e-9 the walk goes on.
    low = np.argsort(JPL.x0[:, 0])
    start, target = low[4], low[3]
    assert hits_the_moon(JPL.x0[start], JPL.period[start])
    family = continue_family(
        SymmetricShooting(CR),
        on_plane(JPL.x0[start]),
        JPL.period[start],
        toward=("x", -1),
        stability=False,
        tol=1e-9,
        stop=lambda x0, period: bool(x0[0] < JPL.x0[target, 0]),
    )
    assert family.tol == 1e-9
    (found,) = family.at(x=JPL.x0[target, 0])
    np.testing.assert_allclose(found.x0, on_plane(JPL.x0[target]), rtol=0.0, atol=1e-8)
    assert found.period == pytest.approx(JPL.period[target], abs=1e-9)


def test_continue_family_needs_a_model() -> None:
    class Bare:
        names = ("x", "period")

    with pytest.raises(ValueError, match="give the model"):
        continue_family(Bare(), [0.0], 1.0)  # type: ignore[arg-type]


# --- Progress and time limits ------------------------------------------------------


def test_family_reports_each_member_with_its_period() -> None:
    shipped = load_orbit("halo_l2_southern")
    seen: list[ProgressUpdate] = []
    family = continue_family(
        SymmetricShooting(CR),
        on_plane(shipped.x0),
        shipped.period,
        name="halo",
        toward=("x", -1),
        both_ways=True,
        max_members=3,
        progress=seen.append,
    )
    assert family.complete
    # Three each way with the start shared: five members, each reported once.
    assert len(family) == 5
    assert [update.done for update in seen] == [1, 2, 3, 4, 5]
    assert seen[0].message == f"halo member 1: period {shipped.period_days:.3f} days"
    assert all(update.total is None for update in seen)
    # Stability is worked out as each member is found, so it is all there.
    assert family.indices is not None and family.indices.shape == (5, 2)


def test_family_stops_at_its_time_limit_with_what_it_found() -> None:
    shipped = load_orbit("halo_l2_southern")
    family = continue_family(
        SymmetricShooting(CR),
        on_plane(shipped.x0),
        shipped.period,
        toward=("x", -1),
        max_members=400,
        max_seconds=1.0,
    )
    assert not family.complete
    assert family.reason == "the time limit of 1 s was reached"
    assert 1 <= len(family) < 400
    # A partial family is a real one: its members close and have their stability.
    assert family.indices is not None and family.indices.shape == (len(family), 2)
    assert vp.periodicity_error(CR, family.x0[-1], family.period[-1]) < 1e-9
    assert len(family.rows()) == len(family)
