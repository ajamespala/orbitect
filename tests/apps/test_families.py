"""Orbit families for the browser: plain names, members in order, each one measured."""

import time

import numpy as np
import pytest

from orbitect.apps.missions import (
    DEFAULT_FAMILY,
    DEFAULT_MEMBERS,
    FamilyRibbon,
    MissionError,
    Progress,
    TimeLimitError,
    _along_family,
    browse_family,
    family_infos,
    orbit_path,
)
from orbitect.core import units
from orbitect.core.systems import EARTH_MOON
from orbitect.models.cr3bp import CR3BP
from orbitect.orbits.catalog import load_orbit
from orbitect.orbits.jpl import list_families, sample_family


@pytest.fixture(scope="module")
def halos() -> FamilyRibbon:
    """The southern L2 halos: the family the browser opens on."""
    return browse_family(DEFAULT_FAMILY)


def test_every_shipped_family_has_a_plain_entry() -> None:
    infos = family_infos()
    assert len(infos) == len(list_families()) == 42
    assert DEFAULT_FAMILY in infos
    labels = [info.label for info in infos.values()]
    assert len(set(labels)) == len(labels)
    for key, info in infos.items():
        assert key == info.id and key == key.lower() and " " not in key
        assert info.description.endswith(".") and len(info.description) > 30
        # The entry leads back to the engine's own family.
        sample = sample_family(
            info.family, libration_point=info.libration_point, branch=info.branch
        )
        assert info.members == len(sample) >= 8
        assert info.period_days == (sample.period_days.min(), sample.period_days.max())
    assert {info.group for info in infos.values()} == {
        "Around L1",
        "Around L2",
        "Around L3",
        "Around L4 and L5",
        "Around the Moon",
        "In step with the Moon",
    }
    assert infos["halo-l2-s"].label == "L2 halo orbits, southern"
    assert "NRHO" in infos["halo-l2-s"].description
    assert infos["resonant-31"].label == "3:1 resonant orbits"
    assert "3 laps for every 1" in infos["resonant-31"].description
    assert infos["lyapunov-l1"].group == "Around L1" and infos["dro"].group == "Around the Moon"
    # The families the engine's atlas can build from the model.
    computable = {key for key, info in infos.items() if info.computable}
    assert {"halo-l2-s", "lyapunov-l1", "butterfly-n", "dro", "resonant-31"} <= computable
    assert not computable & {"vertical-l1", "axial-l4", "short-l5", "dpo", "lpo-e", "dragonfly-s"}
    assert len(computable) == 23


def test_points_on_a_folded_curve_are_put_back_in_order() -> None:
    # A parabola sampled along its length, then sorted by height the way a
    # catalog sorts by Jacobi constant: the two arms come out interleaved.
    s = np.linspace(-1.0, 1.2, 23)
    curve = np.column_stack([s, s**2])
    shuffled = np.argsort(curve[:, 1], kind="stable")
    order = _along_family(curve[shuffled])
    found = shuffled[order]
    assert list(found) in (list(range(23)), list(range(22, -1, -1)))
    assert _along_family(curve[:2]) == [0, 1] and _along_family(curve[:0]) == []


def test_orbit_path_is_evenly_spaced_and_closes() -> None:
    orbit = load_orbit("nrho_9_2_l2_southern")
    t, x = orbit_path(CR3BP(orbit.system.mu), orbit.x0, orbit.period, points=121)
    assert t.shape == (121,) and x.shape == (121, 6)
    assert t[0] == 0.0 and t[-1] == orbit.period and np.all(np.diff(t) > 0.0)
    np.testing.assert_allclose(x[0], orbit.x0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(x[-1], orbit.x0, rtol=0, atol=1e-8)
    steps = np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1)
    # Even in distance, though the pass over the Moon is far faster than the rest.
    assert steps.max() / steps.min() < 1.05
    assert np.diff(t).max() / np.diff(t).min() > 10.0
    with pytest.raises(ValueError, match="at least 2"):
        orbit_path(CR3BP(orbit.system.mu), orbit.x0, orbit.period, points=1)


def test_halo_family_runs_from_l2_into_the_nrhos(halos: FamilyRibbon) -> None:
    assert halos.info.id == "halo-l2-s" and halos.source == "catalog" and len(halos) == 41
    periods = np.array([member.orbit.period_days for member in halos.members])
    # From the orbits beside the Lyapunov family down to the shortest NRHOs, in
    # order: the period falls all the way, which the catalog's own order does not.
    assert periods[0] == pytest.approx(15.14, abs=0.01)
    assert periods[-1] == pytest.approx(3.19, abs=0.01)
    assert np.all(np.diff(periods) < 0.0)
    sample = sample_family("halo", libration_point=2, branch="S")
    assert not np.all(np.diff(sample.period_days) < 0.0)
    assert sorted(periods) == sorted(sample.period_days)
    # The Jacobi constant turns around once along the family, at the fold.
    jacobi = np.array([member.orbit.jacobi for member in halos.members])
    turns = np.diff(np.sign(np.diff(jacobi)))
    assert np.count_nonzero(turns) == 1
    assert jacobi.min() == pytest.approx(3.015178, abs=2e-4)
    # Distance along the family starts at zero and only grows.
    lengths = np.array([member.arclength for member in halos.members])
    assert lengths[0] == 0.0 and np.all(np.diff(lengths) > 0.0)


def test_each_member_is_measured_with_the_engine(halos: FamilyRibbon) -> None:
    moon = np.array([EARTH_MOON.x_secondary, 0.0, 0.0])
    for member in halos.members:
        orbit = member.orbit
        # The stability is the engine's, and agrees with the catalog's index.
        assert member.stability.stability_index == pytest.approx(orbit.stability, rel=1e-4)
        np.testing.assert_allclose(member.x[0], orbit.x0, atol=1e-15)
        np.testing.assert_allclose(member.x[-1], orbit.x0, atol=1e-6)
        assert member.t[-1] == orbit.period
        # No sample of the path is closer to the Moon than the closest pass found.
        sampled = units.length_to_km(np.linalg.norm(member.x[:, :3] - moon, axis=1).min())
        assert member.moon_closest_km <= sampled + 1e-6
        assert member.moon_closest_km == pytest.approx(sampled, rel=0.05, abs=30.0)
    # Known answers: beside the Lyapunov orbits the family is violently unstable
    # and passes 51,650 km from the Moon; the nearest member to the Gateway's
    # orbit passes a few thousand km over the pole.
    first = halos.members[0]
    assert first.moon_closest_km == pytest.approx(51_650.0, rel=1e-3)
    assert first.stability.stability_index == pytest.approx(606.0, rel=1e-3)
    assert first.stability.tenfold_days == pytest.approx(4.9, abs=0.1)
    gateway = min(halos.members, key=lambda member: abs(member.orbit.period_days - 6.5625))
    assert 2_500.0 < gateway.moon_closest_km < 3_500.0 and not gateway.stability.stable
    closest = np.array([member.moon_closest_km for member in halos.members])
    assert np.all(np.diff(closest) < 0.0)


def test_no_halo_stays_outside_the_reference_keepout(halos: FamilyRibbon) -> None:
    # The family-level answer of the families page: every southern L2 halo
    # enters the 62,112 km sphere.
    assert halos.outside(62_112.0) == [False] * 41
    assert halos.outside(51_500.0) == [True, *[False] * 40]
    assert all(halos.outside(1.0))


def test_retrograde_orbits_split_at_the_keepout(
    ribbon: FamilyRibbon, family_updates: list[Progress]
) -> None:
    assert ribbon.info.id == "dro" and len(ribbon) == 8
    radii = [member.moon_closest_km for member in ribbon.members]
    # Around the Moon the small end comes first, and the orbits only widen.
    assert radii == sorted(radii) and radii[0] < 3_000.0 < 300_000.0 < radii[-1]
    outside = ribbon.outside(62_112.0)
    assert outside == [radius > 62_112.0 for radius in radii]
    assert outside[0] is False and outside[-1] is True
    assert [member.stability.stable for member in ribbon.members[:4]] == [True] * 4
    # Progress: one update per orbit, with the share done so far.
    assert [update.stage for update in family_updates] == ["measure"] * 8
    assert family_updates[0].message == "Measuring orbit 1 of 8"
    assert [update.fraction for update in family_updates] == [k / 8 for k in range(8)]


def test_resonant_family_starts_at_its_largest_jacobi_constant() -> None:
    family = browse_family("resonant-31", points=31)
    jacobi = [member.orbit.jacobi for member in family.members]
    assert jacobi[0] > jacobi[-1] and family.members[0].x.shape == (31, 6)


def test_unknown_family_and_time_limit_fail_in_plain_words() -> None:
    with pytest.raises(MissionError, match="no orbit family named 'atlantis'") as refused:
        browse_family("atlantis")
    assert refused.value.code == "unknown_family"
    with pytest.raises(TimeLimitError) as stopped:
        browse_family("dro", time_limit_s=0.0)
    assert stopped.value.code == "time_limit"


# --- Followed from the model -----------------------------------------------------------


def test_computed_halos_run_from_l2_to_the_lunar_surface(
    computed_halos: FamilyRibbon, halos: FamilyRibbon
) -> None:
    family = computed_halos
    assert family.source == "computed" and family.branch == () and family.label == halos.label
    assert family.max_members == DEFAULT_MEMBERS and 40 < len(family) <= DEFAULT_MEMBERS
    periods = np.array([member.orbit.period_days for member in family.members])
    assert periods[0] == pytest.approx(15.14, abs=0.01) and np.all(np.diff(periods) < 0.0)
    # The walk ends at the first member that dips below the Moon's surface, and
    # keeps it: every member but the last can be flown.
    closest = np.array([member.moon_closest_km for member in family.members])
    assert np.all(np.diff(closest) < 0.0)
    assert closest[-2] > 1737.4 > closest[-1] > 1737.4 - 60.0
    assert closest[0] == pytest.approx(51_650.0, rel=1e-3)
    lengths = np.array([member.arclength for member in family.members])
    assert lengths[0] == 0.0 and np.all(np.diff(lengths) > 0.0)
    # The same family as the catalog's: at equal periods, equal passes of the Moon.
    for member in halos.members[:30:6]:
        ours = np.interp(-member.orbit.period_days, -periods, closest)
        assert ours == pytest.approx(member.moon_closest_km, rel=2e-3)
    assert family.members[0].x.shape == (61, 6)


def test_computed_halos_carry_their_three_branch_points(computed_halos: FamilyRibbon) -> None:
    found = computed_halos.branch_points
    assert [point.bifurcation.kind for point in found] == [
        "fold",
        "period_doubling",
        "period_doubling",
    ]
    assert [point.title for point in found] == [
        "Turning point",
        "Period doubling",
        "Period doubling",
    ]
    # The families page: the fold, the first doubling, and the one the butterflies leave by.
    days = [point.bifurcation.orbit.period_days for point in found]
    assert days == pytest.approx([10.5593, 9.6148, 6.0919], abs=2e-4)
    jacobi = [point.bifurcation.orbit.jacobi for point in found]
    assert jacobi == pytest.approx([3.015178, 3.017144, 3.058022], abs=2e-6)
    assert [point.branch_label for point in found] == [
        None,
        "A family of orbits that close after two laps",
        "Butterfly orbits, southern",
    ]
    lengths = [point.bifurcation.arclength for point in found]
    assert lengths == sorted(lengths) and 0.0 < lengths[0] < lengths[-1]
    assert lengths[-1] < computed_halos.members[-1].arclength
    for point in found:
        np.testing.assert_allclose(point.x[0], point.bifurcation.orbit.x0, atol=1e-15)
        np.testing.assert_allclose(point.x[-1], point.x[0], atol=1e-6)


def test_following_a_family_reports_each_stage(
    computed_halos: FamilyRibbon, follow_updates: list[Progress]
) -> None:
    # The updates are filled by building computed_halos; asking for it here
    # builds it first in any run, and marks this test slow with it.
    stages = [update.stage for update in follow_updates]
    assert stages[0] == "follow" and stages[-1] == "measure" and stages.count("branch") == 1
    assert stages == sorted(stages, key=["follow", "branch", "measure"].index)
    assert follow_updates[0].message == "Finding the first orbit of the family"
    assert follow_updates[1].message == "Following the family: orbit 1"
    assert (
        follow_updates[stages.index("branch")].message == "Finding where other families leave it"
    )
    fractions = [update.fraction for update in follow_updates]
    assert fractions == sorted(fractions) and fractions[0] == 0.0 and fractions[-1] < 1.0


def test_butterflies_leave_the_halos_at_the_last_period_doubling(
    computed_halos: FamilyRibbon, butterflies: FamilyRibbon
) -> None:
    doubling = computed_halos.branch_points[2]
    assert butterflies.label == "Butterfly orbits, southern" and butterflies.branch == (2,)
    assert "wings" in butterflies.description and butterflies.info.id == "halo-l2-s"
    assert butterflies.parent_arclength == doubling.bifurcation.arclength
    assert len(butterflies) == DEFAULT_MEMBERS
    # Born with twice the halo's period, 12.1838 days, and growing from there.
    periods = np.array([member.orbit.period_days for member in butterflies.members])
    assert periods[0] == pytest.approx(2.0 * 6.0919, abs=2e-3)
    assert np.all(np.diff(periods) > -1e-9) and periods[-1] > 20.0
    # The first butterfly lies on the halo it left: each of its points is beside
    # that orbit, which it laps twice.
    halo = doubling.x[:, :3]
    first = butterflies.members[0].x[:, :3]
    gaps = np.linalg.norm(first[:, None, :] - halo[None, :, :], axis=2).min(axis=1)
    assert units.length_to_km(gaps.max()) < 3_000.0
    # And the family moves away: its last member is far from that orbit.
    last = butterflies.members[-1].x[:, :3]
    away = np.linalg.norm(last[:, None, :] - halo[None, :, :], axis=2).min(axis=1)
    assert units.length_to_km(away.max()) > 20_000.0
    # A branched family has branch points of its own, and they can be followed too.
    assert all(point.branch_label for point in butterflies.branch_points)


def test_what_cannot_be_computed_is_refused_in_plain_words(computed_halos: FamilyRibbon) -> None:
    def refused(code: str, **asked: object) -> str:
        with pytest.raises(MissionError) as error:
            browse_family(**asked)  # type: ignore[arg-type]
        assert error.value.code == code
        return error.value.message

    words = refused("not_computable", family_id="vertical-l1", source="computed")
    assert "L1 vertical orbits can be shown from the catalog only" in words
    assert "computed from the model" in refused("invalid_value", family_id="dro", branch=[0])
    refused("invalid_value", family_id="dro", source="guesswork")
    words = refused("invalid_value", family_id="dro", source="computed", max_members=2)
    assert "between 5 and 200 orbits" in words
    # The halos are already followed, so these answer at once.
    words = refused("unknown_branch", family_id="halo-l2-s", source="computed", branch=[7])
    assert words == "This family has no branch point number 8."
    words = refused("no_branch", family_id="halo-l2-s", source="computed", branch=[0])
    assert "turning point" in words
    with pytest.raises(TimeLimitError, match="The work was not finished within 0 seconds"):
        browse_family("dro", source="computed", time_limit_s=0.0)


def test_a_walk_along_a_family_stops_at_its_time_limit() -> None:
    # Forty retrograde orbits take several seconds to follow. The limit reaches
    # into the engine's walk, which stops within one orbit of it.
    seen: list[Progress] = []
    began = time.monotonic()
    with pytest.raises(TimeLimitError, match="within 1 seconds"):
        browse_family(
            "dro", source="computed", max_members=40, time_limit_s=1.0, progress=seen.append
        )
    assert time.monotonic() - began < 6.0
    assert seen and all(update.stage == "follow" for update in seen)
    assert 1 < len(seen) < 40
